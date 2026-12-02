import Darwin
import Foundation

/// Runs a program with a timeout, capturing combined stdout and stderr.
///
/// Built on `posix_spawn` instead of Foundation's `Process`, for three things
/// `Process` can't do:
///
/// - **Own process group** (`POSIX_SPAWN_SETPGROUP`). `make test` starts
///   compilers, which start more processes. On timeout we signal the whole
///   group (`kill(-pgid, …)`), not just the shell, so nothing keeps running.
/// - **No inherited file descriptors** (`POSIX_SPAWN_CLOEXEC_DEFAULT`). The
///   child gets stdin (/dev/null), stdout and stderr, nothing else from the
///   harness: no open model files, no sockets.
/// - **stdin is /dev/null**, so a command waiting for input (a pager, a
///   prompt) gets end-of-file at once instead of hanging until the timeout.
///
/// When the command ends, anything it left running in its group is stopped
/// too: an agent's `server &` shouldn't outlive the step. A process that
/// escapes the group (`setsid`, `nohup` + `disown` doesn't) can still survive;
/// M3's sandbox is the real fence.
enum Subprocess {
    struct Result: Equatable {
        enum Ending: Equatable {
            case exited(Int32)
            case signaled(Int32)
            case timedOut
            case cancelled
        }
        var ending: Ending
        /// Head and tail of the output if it was longer than the capture limit.
        var output: String
        var totalBytes: Int
        var cutBytes: Int
    }

    /// How long a group gets between SIGTERM and SIGKILL.
    static let gracePeriod: Duration = .seconds(2)

    static func run(
        _ argv: [String], cwd: String, environment: [String: String], timeout: Duration, maxCaptureBytes: Int
    ) async throws(ToolError) -> Result {
        var fds: [Int32] = [0, 0]
        guard pipe(&fds) == 0 else { throw ToolError("couldn't create a pipe: \(errnoText())") }
        let (readEnd, writeEnd) = (fds[0], fds[1])

        var actions: posix_spawn_file_actions_t?
        posix_spawn_file_actions_init(&actions)
        defer { posix_spawn_file_actions_destroy(&actions) }
        posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0)
        posix_spawn_file_actions_adddup2(&actions, writeEnd, 1)
        posix_spawn_file_actions_adddup2(&actions, writeEnd, 2)
        posix_spawn_file_actions_addchdir(&actions, cwd)  // POSIX 2024; replaced the _np version in macOS 26

        var attributes: posix_spawnattr_t?
        posix_spawnattr_init(&attributes)
        defer { posix_spawnattr_destroy(&attributes) }
        posix_spawnattr_setflags(
            &attributes, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK))
        posix_spawnattr_setpgroup(&attributes, 0)  // new group, id = child's pid
        // Default handling for the signals we send, whatever the harness has set.
        var defaults = sigset_t()
        sigemptyset(&defaults)
        for s in [SIGTERM, SIGINT, SIGPIPE, SIGHUP] { sigaddset(&defaults, s) }
        posix_spawnattr_setsigdefault(&attributes, &defaults)
        // Nothing blocked. A child inherits the spawning thread's signal mask,
        // and libdispatch's worker threads (where Swift concurrency runs) block
        // most signals: without this, the command started with SIGTERM blocked,
        // ignored the polite stop, and only the SIGKILL after the grace period
        // ended it.
        var unblocked = sigset_t()
        sigemptyset(&unblocked)
        posix_spawnattr_setsigmask(&attributes, &unblocked)

        let cArgs = argv.map { strdup($0) } + [nil]
        let cEnv = environment.map { strdup("\($0)=\($1)") } + [nil]
        defer { (cArgs + cEnv).forEach { free($0) } }

        var pid: pid_t = 0
        let spawned = posix_spawn(&pid, argv[0], &actions, &attributes, cArgs, cEnv)
        close(writeEnd)  // the child has its copy; ours would keep the pipe open forever
        guard spawned == 0 else {
            close(readEnd)
            throw ToolError("couldn't start \(argv[0]): \(String(cString: strerror(spawned)))")
        }

        let capture = Capture(limit: maxCaptureBytes)
        let reader = Task.detached { await capture.drain(readEnd) }

        // Wait for the child, the deadline, or cancellation.
        let deadline = ContinuousClock.now + timeout
        var ending: Result.Ending?
        var status: Int32 = 0
        while ending == nil {
            let r = waitpid(pid, &status, WNOHANG)
            if r == pid {
                // WIFEXITED / WEXITSTATUS / WTERMSIG are C macros Swift can't import.
                let signal = status & 0x7f
                ending = signal == 0 ? .exited((status >> 8) & 0xff) : .signaled(signal)
            } else if Task.isCancelled || ContinuousClock.now >= deadline {
                await stopGroup(pid, reapLeader: true)
                ending = Task.isCancelled ? .cancelled : .timedOut
            } else {
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        // The shell is gone; stop anything it left behind in its group.
        await stopGroup(pid, reapLeader: false)

        capture.finish()  // the reader stops once the pipe is drained
        await reader.value
        close(readEnd)
        let (text, total, cut) = capture.result()
        return Result(ending: ending!, output: text, totalBytes: total, cutBytes: cut)
    }

    /// SIGTERM to the group, then SIGKILL after the grace period if anything is
    /// left. With `reapLeader`, also collects the leader's exit status.
    private static func stopGroup(_ pgid: pid_t, reapLeader: Bool) async {
        guard kill(-pgid, SIGTERM) == 0 else { return }  // ESRCH: group already empty
        let until = ContinuousClock.now + gracePeriod
        var status: Int32 = 0
        while ContinuousClock.now < until {
            if reapLeader { _ = waitpid(pgid, &status, WNOHANG) }
            if kill(-pgid, 0) != 0 { return }  // everyone's gone
            try? await Task.sleep(for: .milliseconds(20))
        }
        kill(-pgid, SIGKILL)
        if reapLeader { _ = waitpid(pgid, &status, 0) }
    }

    private static func errnoText() -> String { String(cString: strerror(errno)) }
}

/// Collects output, keeping the first and last `limit / 2` bytes.
private final class Capture: @unchecked Sendable {
    private let lock = NSLock()
    private let half: Int
    private var head: [UInt8] = []
    private var tail: [UInt8] = []  // ring buffer once full
    private var tailStart = 0
    private var total = 0
    private var finished = false

    init(limit: Int) { half = max(1, limit / 2) }

    /// Reads until end-of-file, or until `finish()` was called and no more data
    /// arrives within 100 ms. The second case covers a process that escaped the
    /// group and still holds the pipe open.
    func drain(_ fd: Int32) async {
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            // Blocking reads belong on a plain thread, not Swift's cooperative pool.
            Thread.detachNewThread {
                var buffer = [UInt8](repeating: 0, count: 65536)
                var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                while true {
                    let ready = poll(&p, 1, 100)
                    if ready > 0 {
                        let n = read(fd, &buffer, buffer.count)
                        if n <= 0 { break }  // EOF or error
                        self.append(buffer[..<n])
                    } else if ready == 0 {
                        if self.isFinished { break }
                    } else if errno != EINTR {
                        break
                    }
                }
                done.resume()
            }
        }
    }

    func finish() { lock.withLock { finished = true } }
    private var isFinished: Bool { lock.withLock { finished } }

    private func append(_ bytes: ArraySlice<UInt8>) {
        lock.withLock {
            total += bytes.count
            var rest = bytes[...]
            if head.count < half {
                let take = min(half - head.count, rest.count)
                head += rest.prefix(take)
                rest = rest.dropFirst(take)
            }
            for b in rest {
                if tail.count < half {
                    tail.append(b)
                } else {
                    tail[tailStart] = b
                    tailStart = (tailStart + 1) % half
                }
            }
        }
    }

    /// Text, total bytes, bytes cut from the middle.
    func result() -> (String, Int, Int) {
        lock.withLock {
            let orderedTail = Array(tail[tailStart...] + tail[..<tailStart])
            let cut = total - head.count - orderedTail.count
            // Invalid UTF-8 (binary output, or a character split by the cut)
            // becomes U+FFFD rather than failing.
            let text = cut > 0
                ? String(decoding: head, as: UTF8.self) + "\n[... \(cut) bytes cut ...]\n" + String(decoding: orderedTail, as: UTF8.self)
                : String(decoding: head + orderedTail, as: UTF8.self)
            return (text, total, cut)
        }
    }
}
