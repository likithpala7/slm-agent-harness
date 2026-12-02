import AgentKit
import ArgumentParser
import Darwin
import Foundation

struct Run: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run the agent on one task in a workspace folder.",
        discussion: """
            The agent can read and list files in the workspace freely. Writing a file or running a \
            shell command asks you on the terminal first (y/N). Without a terminal, those are denied \
            unless allowed with --allow-write / --allow-command. Ctrl-C stops the run (twice to quit at once).
            Progress goes to stderr, the final answer to stdout, every step to a JSONL trace.
            For a back-and-forth conversation, use `harness chat`.
            """)

    @Argument(help: "What the agent should do.")
    var task: String

    @OptionGroup var agent: AgentOptions

    func run() async throws {
        let out = Printer()
        let built = try await agent.build(printer: out, traceName: "run")
        out.line("trace       \(displayPath(built.trace.url))")
        out.line("sampling    \(agent.samplingSummary)")

        let loop = built.loop
        let writer = built.trace
        let runTask = Task { await loop.run(task) { event in writer.write(event); out.show(event) } }
        let interrupts = cancelOnInterrupt(runTask, printer: out)
        let result = await runTask.value
        interrupts.cancel()
        switch result.outcome {
        case .answered(let text): FileHandle.standardOutput.write(Data((text + "\n").utf8))
        case .cancelled: throw ExitCode(130)  // the shell convention for "stopped by Ctrl-C"
        default: throw ExitCode.failure
        }
    }
}

/// Asks on the terminal (/dev/tty, so it works even when stdin is piped).
/// No terminal: denied, and said so. Ctrl-C while it waits: denied, and the
/// run stops (the read gives up within 100 ms, so nothing is left reading the
/// terminal and swallowing the next line you type).
struct TerminalApprover: Approver {
    let printer: Printer

    func approve(_ request: ApprovalRequest) async -> Bool {
        printer.approvalPrompt(request)
        let stopped = StopSignal()
        let answer: TTYAnswer = await withTaskCancellationHandler {
            await withCheckedContinuation { done in
                // A blocking wait; keep it off Swift's cooperative threads.
                Thread.detachNewThread { done.resume(returning: Self.readTTYLine(stopped: stopped)) }
            }
        } onCancel: {
            stopped.set()
        }
        switch answer {
        case .noTerminal:
            printer.line("  no terminal to ask: denied")
            return false
        case .stopped:
            return false  // the loop reports it as "denied (stopped)"
        case .line(let text):
            return text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("y")
        }
    }

    enum TTYAnswer { case line(String), noTerminal, stopped }

    /// One line from /dev/tty. Waits with select() in 100 ms slices so a stop is
    /// noticed. (Not poll(): on macOS it doesn't support terminals, reports them
    /// ready, and the read then blocks. The terminal delivers input a line at a
    /// time, after Enter.)
    static func readTTYLine(stopped: StopSignal) -> TTYAnswer {
        let fd = open("/dev/tty", O_RDONLY)
        guard fd >= 0 else { return .noTerminal }
        defer { close(fd) }
        var bytes: [UInt8] = []
        while true {
            if stopped.isSet { return .stopped }
            var set = fd_set()
            __darwin_fd_set(fd, &set)
            var wait = timeval(tv_sec: 0, tv_usec: 100_000)
            let ready = select(fd + 1, &set, nil, nil, &wait)
            if ready < 0 && errno != EINTR { return .line("") }
            guard ready > 0 else { continue }
            var byte: UInt8 = 0
            let n = read(fd, &byte, 1)
            if n <= 0 { return .line(String(decoding: bytes, as: UTF8.self)) }  // end of input
            if byte == UInt8(ascii: "\n") { return .line(String(decoding: bytes, as: UTF8.self)) }
            bytes.append(byte)
        }
    }
}

/// Set from a cancellation handler, read by the thread waiting on the terminal.
final class StopSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.withLock { value = true } }
    var isSet: Bool { lock.withLock { value } }
}

/// Ctrl-C for a one-shot command (`run`, `workflow`): the first press cancels
/// `task` (generation stops, a running command's process group is stopped, an
/// open approval prompt is denied); a second press quits at once.
func cancelOnInterrupt<T: Sendable>(_ task: Task<T, Never>, printer: Printer) -> DispatchSourceSignal {
    signal(SIGINT, SIG_IGN)
    let interrupts = DispatchSource.makeSignalSource(signal: SIGINT)
    var pressed = 0
    interrupts.setEventHandler {
        pressed += 1
        if pressed == 1 {
            printer.line("\nstopping... (Ctrl-C again to quit now)")
            task.cancel()
        } else {
            Darwin.exit(130)
        }
    }
    interrupts.resume()
    return interrupts
}

/// Human-readable progress on stderr.
final class Printer: @unchecked Sendable {
    private let lock = NSLock()
    private let color = isatty(2) == 1
    private var midLine = false
    /// `harness chat`: the model's text in normal weight (its `<think>` part
    /// dimmed), no per-run headers, a one-line summary after each reply.
    let chat: Bool
    private var inThink = false

    init(chat: Bool = false) { self.chat = chat }

    private func dim(_ s: String) -> String { color ? "\u{1B}[2m\(s)\u{1B}[0m" : s }
    private func bold(_ s: String) -> String { color ? "\u{1B}[1m\(s)\u{1B}[0m" : s }

    private func write(_ s: String) {
        FileHandle.standardError.write(Data(s.utf8))
    }

    func line(_ s: String) {
        lock.withLock {
            if midLine { write("\n"); midLine = false }
            write(s + "\n")
        }
    }

    func approvalPrompt(_ r: ApprovalRequest) {
        var s = "\n" + bold("? \(r.title)") + "\n"
        if !r.repairs.isEmpty {
            s += "  note: this call was repaired (\(r.repairs.map(\.rawValue).joined(separator: ", "))); this is the repaired version\n"
        }
        s += r.detail.split(separator: "\n", omittingEmptySubsequences: false).map { "  │ " + $0 }.joined(separator: "\n")
        s += "\n  approve? [y/N] "
        lock.withLock {
            if midLine { write("\n"); midLine = false }
            write(s)
        }
    }

    func show(_ event: AgentEvent) {
        switch event {
        case .runStarted(_, let backend, let workspace, _):
            if !chat { line("workspace   \(workspace)\nbackend     \(backend)") }
        case .stepStarted(let step, _):
            if chat {
                if step > 1 { line("") }
            } else {
                line("\n" + bold("── step \(step) ──"))
            }
        case .modelText(_, let text) where chat:
            lock.withLock {
                // Dim the reasoning, show the rest plainly. Tags arrive as whole tokens.
                var rest = Substring(text)
                while !rest.isEmpty {
                    let tag = inThink ? "</think>" : "<think>"
                    if let r = rest.range(of: tag) {
                        let before = String(rest[..<r.lowerBound])
                        write(inThink ? dim(before + tag) : before + dim(tag))
                        inThink.toggle()
                        rest = rest[r.upperBound...]
                    } else {
                        write(inThink ? dim(String(rest)) : String(rest))
                        rest = ""
                    }
                }
                midLine = !text.hasSuffix("\n")
            }
        case .modelText(_, let text):
            lock.withLock {
                write(dim(text))
                midLine = !text.hasSuffix("\n")
            }
        case .modelFinished(_, let c) where chat:
            lock.withLock { inThink = false }
            if c.finish == .tokenLimit { line(dim("   [stopped at --max-tokens]")) }
        case .modelFinished(_, let c):
            let u = c.usage
            line(dim("   [\(u.generatedTokens) tokens, \(String(format: "%.0f", u.decodeTokensPerSecond)) tok/s, "
                + "prompt \(u.promptTokens) (\(u.reusedPromptTokens) reused), \(c.finish.rawValue)]"))
        case .callParsed(_, let call):
            if let name = call.name {
                let repaired = call.repairs.isEmpty ? "" : "  (repaired: \(call.repairs.map(\.rawValue).joined(separator: ", ")))"
                line("→ \(name) \(call.arguments ?? "")\(repaired)")
            } else {
                line("✗ invalid call: \(call.error?.message ?? "")")
            }
        case .approvalRequested:
            break  // the approver prints its own prompt
        case .approvalDecided(_, let yes, let by):
            // `by` (the approver's type) goes to the trace; on screen only a stop needs explaining.
            line((yes ? "  ✓ approved" : "  ✗ denied") + (by == "stopped" ? " (stopped)" : ""))
        case .toolFinished(_, _, let r):
            let first = r.content.split(separator: "\n", omittingEmptySubsequences: false).first.map(String.init) ?? ""
            line("← \(r.status.rawValue): \(first.prefix(100))" + dim(r.content.count > first.count ? "  … \(r.content.count) chars" : ""))
        case .decision(_, let scores, _, _):
            line(dim("⚖ " + scores.prefix(4).map { "\($0.move) \(Int(($0.probability * 100).rounded()))%" }.joined(separator: " · ")))
        case .contextCompacted(_, let r):
            var what: [String] = []
            if r.elidedResults > 0 { what.append("shortened \(r.elidedResults) old tool result\(r.elidedResults == 1 ? "" : "s")") }
            if r.removedSteps > 0 { what.append("removed \(r.removedSteps) old step\(r.removedSteps == 1 ? "" : "s")") }
            line(dim("⇣ context budget: " + what.joined(separator: ", ") + " (about \(r.tokensBefore) → \(r.tokensAfter) tokens)"))
        case .loopMessage(_, let kind, _):
            switch kind {
            case "nudge": line("↻ nudge: asked the model to act instead of announcing")
            case "answer-only": line("↻ stuck: asked for a plain-text answer, with tool calls blocked for one turn")
            default: line("↻ \(kind)")
            }
        case .runFinished(let outcome, let s) where chat:
            let reuse = s.promptTokens > 0 ? Int(100 * Double(s.reusedPromptTokens) / Double(s.promptTokens)) : 0
            var parts = ["\(s.steps) step\(s.steps == 1 ? "" : "s")"]
            if s.calls > 0 { parts.append("\(s.calls) call\(s.calls == 1 ? "" : "s")") }
            if s.repaired + s.invalid + s.denied > 0 { parts.append("repaired \(s.repaired), invalid \(s.invalid), denied \(s.denied)") }
            if s.answerOnlyTurns > 0 { parts.append("answer-only turn") }
            if s.compactions > 0 { parts.append("context compacted \(s.compactions)×") }
            if s.writesHeld > 0 { parts.append("\(s.writesHeld) write\(s.writesHeld == 1 ? "" : "s") held until reads were seen") }
            if s.repeatsBlocked > 0 { parts.append("\(s.repeatsBlocked) repeated call\(s.repeatsBlocked == 1 ? "" : "s") not run") }
            parts.append("\(s.generatedTokens) tokens out, \(reuse)% of prompt reused")
            parts.append(String(format: "%.1f s", s.seconds))
            if case .answered = outcome {} else { parts.insert(Self.describe(outcome), at: 0) }
            line(dim("  [" + parts.joined(separator: " · ") + "]"))
        case .runFinished(let outcome, let s):
            let reuse = s.promptTokens > 0 ? Int(100 * Double(s.reusedPromptTokens) / Double(s.promptTokens)) : 0
            line("\n" + bold("── done: \(Self.describe(outcome)) ──"))
            line("steps \(s.steps), calls \(s.calls) (valid as written \(s.validAsWritten), repaired \(s.repaired), "
                + "invalid \(s.invalid), denied \(s.denied)), nudges \(s.nudges), repeats not run \(s.repeatsBlocked)\n"
                + "tokens: prompt \(s.promptTokens) (\(reuse)% reused), generated \(s.generatedTokens), "
                + String(format: "%.1f s", s.seconds))
        }
    }

    static func describe(_ o: Outcome) -> String {
        switch o {
        case .answered: "answered"
        case .stepLimit: "stopped at the step limit"
        case .repeatedInvalidCalls: "stopped: tool calls stayed invalid after a retry"
        case .outOfTokens: "stopped: the turn hit --max-tokens without a tool call or an answer"
        case .cancelled: "cancelled"
        case .backendError(let e): "backend error: \(e)"
        case .contextFull(let tokens): "stopped: the conversation doesn't fit the context budget (about \(tokens) tokens even after compacting; /reset, or a larger --context-budget)"
        }
    }
}

/// A path relative to the current directory when it's inside it (shorter, and
/// doesn't print the home folder into screenshots); absolute otherwise.
func displayPath(_ url: URL) -> String {
    let cwd = FileManager.default.currentDirectoryPath
    let path = url.path
    return path.hasPrefix(cwd + "/") ? String(path.dropFirst(cwd.count + 1)) : path
}
