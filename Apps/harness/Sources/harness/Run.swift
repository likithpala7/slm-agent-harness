import AgentKit
import ArgumentParser
import Darwin
import Foundation
import LocalBackend

struct Run: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run the agent on a task in a workspace folder.",
        discussion: """
            The agent can read and list files in the workspace freely. Writing a file or running a \
            shell command asks you on the terminal first (y/N). Without a terminal, those are denied \
            unless allowed with --allow-write / --allow-command. Ctrl-C stops the run (twice to quit at once).
            Progress goes to stderr, the final answer to stdout, every step to a JSONL trace.
            """)

    @Argument(help: "What the agent should do.")
    var task: String

    @Option(help: "The folder the agent works in. It can't touch anything outside it.")
    var workspace: String

    @Option(help: "Model directory for the in-process backend.")
    var model = "models/Qwen3-1.7B-4bit"

    @Option(help: "Use a running mlx_lm.server at this URL instead of loading the model (see `make serve`).")
    var server: String?

    @Option(name: .customLong("max-steps")) var maxSteps = 12
    @Option(name: .customLong("max-tokens"), help: "Per model turn.") var maxTokens = 1024
    @Option(help: "Default: Qwen3's recommendation, 0.7 (0.6 with --thinking). 0 is greedy.") var temp: Float?
    @Option(name: .customLong("top-p"), help: "Default 0.8 (0.95 with --thinking).") var topP: Float?
    @Option(name: .customLong("top-k"), help: "Default 20. 0 is off.") var topK: Int?
    @Option(name: .customLong("presence-penalty"), help: "Against repetition; Qwen suggests up to 1.5. Default 0.")
    var presencePenalty: Float = 0
    @Option var seed: UInt64 = 0

    @Flag(help: "Let the model reason in a <think> block each turn (more tokens; local backend only).")
    var thinking = false

    @Option(help: "How earlier turns appear: as-generated (append-only) or official (the chat template's rule).")
    var history: String = "official"

    @Option(name: .customLong("allow-write"), help: "Approve writes to this workspace-relative path without asking. Repeatable.")
    var allowWrite: [String] = []

    @Option(name: .customLong("allow-command"), help: "Approve this exact shell command without asking. Repeatable.")
    var allowCommand: [String] = []

    @Option(help: "Trace file (default: traces/run-<time>.jsonl).")
    var trace: String?

    func validate() throws {
        guard maxSteps > 0, maxTokens > 0 else { throw ValidationError("--max-steps and --max-tokens must be > 0") }
        if let temp, temp < 0 { throw ValidationError("--temp must be >= 0") }
        if let topP, !(topP > 0 && topP <= 1) { throw ValidationError("--top-p must be in (0, 1]") }
        if let topK, topK < 0 { throw ValidationError("--top-k must be >= 0") }
    }

    func run() async throws {
        let ws: Workspace
        do { ws = try Workspace(root: workspace) } catch { throw ValidationError(error.message) }

        let out = Printer()
        let backend: any ModelBackend
        if let server {
            guard let url = URL(string: server) else { throw ValidationError("--server must be a URL") }
            backend = CompletionsServerBackend(baseURL: url)
        } else {
            let dir = URL(filePath: model, relativeTo: URL.currentDirectory()).standardizedFileURL
            guard FileManager.default.fileExists(atPath: dir.appending(path: "config.json").path) else {
                throw ValidationError("no model at \(dir.path) (run `make models`, or pass --model)")
            }
            backend = try await LocalModelBackend.load(from: dir)
        }

        let approver = AllowlistApprover(
            commands: Set(allowCommand), writes: Set(allowWrite), fallback: TerminalApprover(printer: out))
        var config = AgentLoop.Config()
        config.maxSteps = maxSteps
        config.thinking = thinking
        guard let format = HistoryFormat(rawValue: history) else {
            throw ValidationError("--history must be one of: \(HistoryFormat.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        config.history = format
        var options = GenerationOptions.qwen3(thinking: thinking)
        options.maxTokens = maxTokens
        options.seed = seed
        options.presencePenalty = presencePenalty
        if let temp { options.temperature = temp }
        if let topP { options.topP = topP }
        if let topK { options.topK = topK }
        config.options = options
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: ws, approver: approver), config: config)

        let stamp = Date.now.formatted(.iso8601.year().month().day().time(includingFractionalSeconds: false))
            .replacingOccurrences(of: ":", with: "")
        let traceURL = URL(filePath: trace ?? "traces/run-\(stamp).jsonl", relativeTo: URL.currentDirectory()).standardizedFileURL
        let writer = try TraceWriter(url: traceURL)
        out.line("trace       \(traceURL.path)")
        out.line("sampling    temp \(options.temperature), top-p \(options.topP), top-k \(options.topK), "
            + "presence \(options.presencePenalty), seed \(seed), history \(format.rawValue)")

        // Ctrl-C cancels the run: generation stops, a running command's whole
        // process group is stopped. A second Ctrl-C quits immediately.
        let runTask = Task { await loop.run(task) { event in writer.write(event); out.show(event) } }
        signal(SIGINT, SIG_IGN)
        let interrupts = DispatchSource.makeSignalSource(signal: SIGINT)
        var pressed = 0
        interrupts.setEventHandler {
            pressed += 1
            if pressed == 1 {
                out.line("\nstopping... (Ctrl-C again to quit now)")
                runTask.cancel()
            } else {
                Darwin.exit(130)
            }
        }
        interrupts.resume()

        let result = await runTask.value
        interrupts.cancel()
        if case .answered(let text) = result.outcome {
            FileHandle.standardOutput.write(Data((text + "\n").utf8))
        } else {
            throw ExitCode.failure
        }
    }
}

/// Asks on the terminal (/dev/tty, so it works even when stdin is piped).
/// No terminal: denied, and said so.
struct TerminalApprover: Approver {
    let printer: Printer

    func approve(_ request: ApprovalRequest) async -> Bool {
        printer.approvalPrompt(request)
        let answer: String? = await withCheckedContinuation { done in
            // A blocking read; keep it off Swift's cooperative threads.
            Thread.detachNewThread {
                guard let tty = fopen("/dev/tty", "r") else { done.resume(returning: nil); return }
                defer { fclose(tty) }
                var line: UnsafeMutablePointer<CChar>?
                var capacity = 0
                let n = getline(&line, &capacity, tty)
                defer { free(line) }
                done.resume(returning: n > 0 ? String(cString: line!) : "")
            }
        }
        guard let answer else {
            printer.line("  no terminal to ask: denied")
            return false
        }
        return answer.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("y")
    }
}

/// Human-readable progress on stderr.
final class Printer: @unchecked Sendable {
    private let lock = NSLock()
    private let color = isatty(2) == 1
    private var midLine = false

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
            line("workspace   \(workspace)\nbackend     \(backend)")
        case .stepStarted(let step, _):
            line("\n" + bold("── step \(step) ──"))
        case .modelText(_, let text):
            lock.withLock {
                write(dim(text))
                midLine = !text.hasSuffix("\n")
            }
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
            line(yes ? "  ✓ approved (\(by))" : "  ✗ denied (\(by))")
        case .toolFinished(_, _, let r):
            let first = r.content.split(separator: "\n", omittingEmptySubsequences: false).first.map(String.init) ?? ""
            line("← \(r.status.rawValue): \(first.prefix(100))" + dim(r.content.count > first.count ? "  … \(r.content.count) chars" : ""))
        case .loopMessage(_, let kind, _):
            line("↻ \(kind): asked the model to act instead of announcing")
        case .runFinished(let outcome, let s):
            let reuse = s.promptTokens > 0 ? Int(100 * Double(s.reusedPromptTokens) / Double(s.promptTokens)) : 0
            line("\n" + bold("── done: \(Self.describe(outcome)) ──"))
            line("steps \(s.steps), calls \(s.calls) (valid as written \(s.validAsWritten), repaired \(s.repaired), "
                + "invalid \(s.invalid), denied \(s.denied)), nudges \(s.nudges)\n"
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
        }
    }
}
