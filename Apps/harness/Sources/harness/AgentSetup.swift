import AgentKit
import ArgumentParser
import Foundation
import LocalBackend

/// The flags `harness run` and `harness chat` share, and the agent they build.
struct AgentOptions: ParsableArguments {
    @Option(help: "The folder the agent works in. It can't touch anything outside it.")
    var workspace: String

    @Option(help: "Model directory for the in-process backend.")
    var model = "models/Qwen3-1.7B-4bit"

    @Option(help: "Use a running mlx_lm.server at this URL instead of loading the model (see `make serve`).")
    var server: String?

    @Option(name: .customLong("max-steps"), help: "Model turns per message.") var maxSteps = 12
    @Option(name: .customLong("max-tokens"), help: "Per model turn.") var maxTokens = 1024
    @Option(help: "Default: Qwen3's recommendation, 0.7 (0.6 with --thinking). 0 is greedy.") var temp: Float?
    @Option(name: .customLong("top-p"), help: "Default 0.8 (0.95 with --thinking).") var topP: Float?
    @Option(name: .customLong("top-k"), help: "Default 20. 0 is off.") var topK: Int?
    @Option(name: .customLong("presence-penalty"), help: "Against repetition; Qwen suggests up to 1.5. Default 0.")
    var presencePenalty: Float = 0
    @Option var seed: UInt64 = 0

    @Flag(help: "Let the model reason in a <think> block each turn (more tokens; local backend only).")
    var thinking = false

    @Option(help: "Which tools to offer: full (all six), qa (read_file, list_dir, search_files), edit (adds edit_file, write_file).")
    var profile = "full"

    @Option(help: "Comma-separated tools to offer instead of a profile (any of read_file, list_dir, search_files, edit_file, write_file, run_shell).")
    var tools: String?

    @Option(name: .customLong("tool-choice"),
            help: "free: the model writes its calls; full / fresh: score every move, force the best (local backend only; fresh decides from a short prompt).")
    var toolChoice = "free"

    @Option(name: .customLong("context-budget"), help: "Prompt plus reply, in tokens; old tool results are compacted to stay under it. 0 is no limit.")
    var contextBudget = 8192

    @Flag(name: .customLong("no-hold-writes"), help: "Run a write even when the same turn read first (to compare).")
    var noHoldWrites = false

    @Flag(name: .customLong("no-answer-only"), help: "When stuck, stop instead of forcing one plain-text answer (to compare).")
    var noAnswerOnly = false

    @Flag(name: .customLong("no-repeat-guard"), help: "Run identical repeated calls anyway (to compare; the guard is on by default).")
    var noRepeatGuard = false

    @Option(help: "How earlier turns appear: official (the chat template's rule) or as-generated (append-only).")
    var history: String = "official"

    @Option(name: .customLong("allow-write"), help: "Approve writes to this workspace-relative path without asking. Repeatable.")
    var allowWrite: [String] = []

    @Option(name: .customLong("allow-command"), help: "Approve this exact shell command without asking. Repeatable.")
    var allowCommand: [String] = []

    @Option(name: .customLong("system-file"),
            help: "Use this file as the system prompt instead of the built-in one; {workspace} becomes the path. Start from evals/prompts/system-default.txt.")
    var systemFile: String?

    @Option(help: "Trace file (default: traces/<command>-<time>.jsonl).")
    var trace: String?

    func validate() throws {
        guard maxSteps > 0, maxTokens > 0 else { throw ValidationError("--max-steps and --max-tokens must be > 0") }
        guard contextBudget == 0 || contextBudget > maxTokens + 500 else {
            throw ValidationError("--context-budget must leave room for the prompt: more than --max-tokens + 500, or 0 for no limit")
        }
        if let temp, temp < 0 { throw ValidationError("--temp must be >= 0") }
        if let topP, !(topP > 0 && topP <= 1) { throw ValidationError("--top-p must be in (0, 1]") }
        if let topK, topK < 0 { throw ValidationError("--top-k must be >= 0") }
        guard let choice = ToolChoice(rawValue: toolChoice) else { throw ValidationError("--tool-choice must be free, full or fresh") }
        if choice != .free && server != nil {
            throw ValidationError("--tool-choice \(toolChoice) needs the local backend: mlx_lm.server doesn't expose the model's probabilities")
        }
        guard ToolRegistry.profiles[profile] != nil else {
            throw ValidationError("--profile must be one of: qa, edit, full")
        }
        if let tools {
            let unknown = toolNames(tools).filter { !ToolRegistry.builtinNames.contains($0) }
            guard unknown.isEmpty else { throw ValidationError("unknown tools: \(unknown.joined(separator: ", "))") }
        }
        guard HistoryFormat(rawValue: history) != nil else {
            throw ValidationError("--history must be one of: \(HistoryFormat.allCases.map(\.rawValue).joined(separator: ", "))")
        }
    }

    func toolNames(_ list: String) -> [String] {
        list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var generationOptions: GenerationOptions {
        var o = GenerationOptions.qwen3(thinking: thinking)
        o.maxTokens = maxTokens
        o.seed = seed
        o.presencePenalty = presencePenalty
        if let temp { o.temperature = temp }
        if let topP { o.topP = topP }
        if let topK { o.topK = topK }
        return o
    }

    struct Built {
        let loop: AgentLoop
        let trace: TraceWriter
    }

    /// Loads the backend and wires up tools, approvals and the trace.
    func build(printer: Printer, traceName: String) async throws -> Built {
        let ws: Workspace
        do { ws = try Workspace(root: workspace) } catch { throw ValidationError(error.message) }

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
            commands: Set(allowCommand), writes: Set(allowWrite), fallback: TerminalApprover(printer: printer))
        var config = AgentLoop.Config()
        config.maxSteps = maxSteps
        config.thinking = thinking
        config.history = HistoryFormat(rawValue: history)!
        config.options = generationOptions
        config.blockRepeatedCalls = !noRepeatGuard
        config.answerOnlyWhenStuck = !noAnswerOnly
        config.holdWritesAfterReads = !noHoldWrites
        config.contextBudget = contextBudget > 0 ? contextBudget : nil
        config.toolChoice = ToolChoice(rawValue: toolChoice)!
        if let systemFile {
            do { config.systemPrompt = try String(contentsOfFile: systemFile, encoding: .utf8) } catch {
                throw ValidationError("can't read --system-file \(systemFile)")
            }
        }
        let registry = ToolRegistry.builtin(workspace: ws, approver: approver, only: tools.map(toolNames) ?? ToolRegistry.profiles[profile])
        let loop = AgentLoop(backend: backend, tools: registry, config: config)

        let stamp = Date.now.formatted(.iso8601.year().month().day().time(includingFractionalSeconds: false))
            .replacingOccurrences(of: ":", with: "")
        let traceURL = URL(filePath: trace ?? "traces/\(traceName)-\(stamp).jsonl", relativeTo: URL.currentDirectory())
            .standardizedFileURL
        return Built(loop: loop, trace: try TraceWriter(url: traceURL))
    }

    var samplingSummary: String {
        let o = generationOptions
        return "temp \(o.temperature), top-p \(o.topP), top-k \(o.topK), presence \(o.presencePenalty), seed \(seed), "
            + "history \(history)\(thinking ? ", thinking" : "")\(noRepeatGuard ? ", no repeat guard" : "")\(noAnswerOnly ? ", no answer-only" : "")\(noHoldWrites ? ", no hold-writes" : "")"
            + (tools.map { ", tools \($0)" } ?? ", profile \(profile)") + (toolChoice == "free" ? "" : ", tool choice \(toolChoice)") + (contextBudget > 0 ? ", context budget \(contextBudget)" : ", no context budget")
            + (systemFile.map { ", system prompt from \($0)" } ?? "")
    }
}
