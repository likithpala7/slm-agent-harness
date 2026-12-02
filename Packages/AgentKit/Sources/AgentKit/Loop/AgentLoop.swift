import CryptoKit
import Foundation

/// The agent loop:
///
///     model -> parse calls -> (approve) -> run tools -> append results -> repeat
///
/// It stops when the model answers without a tool call, at the step limit,
/// when calls stay invalid after one re-prompt, on cancellation, or on a
/// backend error. Every decision is emitted as an `AgentEvent`.
public struct AgentLoop: Sendable {
    public struct Config: Sendable {
        public var maxSteps = 12
        public var options = GenerationOptions.qwen3(thinking: false)
        /// Calls beyond this in one turn are not run (they get an error result).
        /// The gate run saw 51 identical calls in one turn from a model stuck repeating.
        public var maxCallsPerTurn = 8
        /// A step whose calls are all invalid gets their error messages as tool
        /// results: that's the re-prompt (repair ladder rung 5). If the next
        /// step's calls are all invalid again, the run stops.
        public var allowedConsecutiveInvalidSteps = 1
        /// "Let me read the file." with no tool call would end the run with that
        /// as the answer. One nudge per run asks the model to act instead.
        public var maxNudges = 1
        public var thinking = false
        /// Official by default: as-generated history made the 1.7B loop in 20 of
        /// 20 gate runs (decision 0002, revised 2026-11-30).
        public var history = HistoryFormat.official
        /// Replaces `AgentPrompt.system` (e.g. to try other wording).
        /// `{workspace}` in it becomes the workspace path.
        public var systemPrompt: String?
        public init() {}
    }

    public let backend: any ModelBackend
    public let tools: ToolRegistry
    public let config: Config

    public init(backend: any ModelBackend, tools: ToolRegistry, config: Config = .init()) {
        self.backend = backend
        self.tools = tools
        self.config = config
    }

    public struct Result: Sendable {
        public var outcome: Outcome
        public var stats: RunStats
        public var transcript: Transcript
    }

    static let nudgeText =
        "You said what you would do, but made no tool call, so nothing happened. "
        + "Make the tool call now, or give your final answer."

    /// An empty conversation with this loop's system prompt, tools and formats.
    public func newTranscript() -> Transcript {
        let root = tools.workspace.root
        let system = config.systemPrompt.map { $0.replacingOccurrences(of: "{workspace}", with: root) }
            ?? AgentPrompt.system(workspace: root)
        return Transcript(system: system, tools: tools.schemas, thinking: config.thinking, history: config.history)
    }

    /// One task in a fresh conversation.
    public func run(_ task: String, onEvent: @escaping @Sendable (AgentEvent) -> Void) async -> Result {
        await send(task, in: newTranscript(), onEvent: onEvent)
    }

    /// Adds `message` as a user turn to an existing conversation (from
    /// `newTranscript()` or an earlier `Result.transcript`) and runs the loop
    /// until the model answers. `harness chat` calls this once per message.
    public func send(_ message: String, in conversation: Transcript, onEvent: @escaping @Sendable (AgentEvent) -> Void) async -> Result {
        let start = ContinuousClock.now
        var stats = RunStats()
        var transcript = conversation
        transcript.append(.user(message))
        onEvent(.runStarted(task: message, backend: backend.name, workspace: tools.workspace.root, tools: tools.schemas.map(\.name)))

        func finish(_ outcome: Outcome) -> Result {
            stats.seconds = (ContinuousClock.now - start).seconds
            onEvent(.runFinished(outcome: outcome, stats: stats))
            return Result(outcome: outcome, stats: stats, transcript: transcript)
        }

        var invalidStreak = 0
        for step in 1...config.maxSteps {
            if Task.isCancelled { return finish(.cancelled) }
            stats.steps = step
            onEvent(.stepStarted(step: step, promptSHA256: Self.sha256(Qwen3Renderer.render(transcript).text)))

            // 1. The model's turn.
            var completion: Completion?
            do {
                for try await event in backend.complete(transcript, options: config.options) {
                    switch event {
                    case .text(let t): onEvent(.modelText(step: step, text: t))
                    case .done(let c): completion = c
                    }
                }
            } catch {
                return finish(.backendError(String(describing: error)))
            }
            guard let completion, completion.finish != .cancelled, !Task.isCancelled else { return finish(.cancelled) }
            onEvent(.modelFinished(step: step, completion: completion))
            stats.promptTokens += completion.usage.promptTokens
            stats.reusedPromptTokens += completion.usage.reusedPromptTokens
            stats.generatedTokens += completion.usage.generatedTokens

            // 2. Calls, from the raw text.
            let parsed = ToolCallParser.parse(completion.raw, tools: tools.schemas, hitTokenLimit: completion.finish == .tokenLimit)
            transcript.append(.assistant(parsed.turn))
            for call in parsed.calls { onEvent(.callParsed(step: step, call: CallRecord(call))) }

            // 3. No call: an answer, unless it only announced an action, or
            // the turn was cut off (then there's no answer to report).
            if parsed.calls.isEmpty {
                if completion.finish == .tokenLimit { return finish(.outOfTokens) }
                if stats.nudges < config.maxNudges, Self.announcesAction(parsed.content) {
                    stats.nudges += 1
                    transcript.append(.user(Self.nudgeText))
                    onEvent(.loopMessage(step: step, kind: "nudge", text: Self.nudgeText))
                    continue
                }
                return finish(.answered(parsed.content))
            }

            // 4. Run them, in order. Invalid calls get their error as the result.
            stats.calls += parsed.calls.count
            var results: [String] = []
            let stepTools = ToolRegistry(
                tools: tools.tools, workspace: tools.workspace,
                approver: ReportingApprover(inner: tools.approver, step: step, onEvent: onEvent))
            for (i, call) in parsed.calls.enumerated() {
                if i >= config.maxCallsPerTurn {
                    let skipped = ToolResult(
                        status: .error,
                        content: "Error: only \(config.maxCallsPerTurn) tool calls are run per turn; this one was skipped.")
                    onEvent(.toolFinished(step: step, tool: call.call?.name ?? "(invalid call)", result: skipped))
                    results.append(skipped.content)
                    continue
                }
                if call.error != nil {
                    stats.invalid += 1
                } else if call.repairs.isEmpty {
                    stats.validAsWritten += 1
                } else {
                    stats.repaired += 1
                }
                let result = await stepTools.execute(call)
                if result.status == .denied { stats.denied += 1 }
                onEvent(.toolFinished(step: step, tool: call.call?.name ?? "(invalid call)", result: result))
                results.append(result.content)
                if Task.isCancelled { break }
            }
            transcript.append(.toolResults(results))
            if Task.isCancelled { return finish(.cancelled) }

            // 5. The re-prompt rung: one more chance after an all-invalid step.
            if parsed.calls.allSatisfy({ $0.error != nil }) {
                invalidStreak += 1
                if invalidStreak > config.allowedConsecutiveInvalidSteps { return finish(.repeatedInvalidCalls) }
            } else {
                invalidStreak = 0
            }
        }
        return finish(.stepLimit)
    }

    /// "Let me check the file." / "I'll run the tests." with no question to the user.
    /// Deliberately narrow: a false positive costs one extra model turn, a miss
    /// ends the run early, and both are visible in the trace.
    static func announcesAction(_ text: String) -> Bool {
        let t = text.trimmingWhitespace
        guard !t.isEmpty, !t.hasSuffix("?"), t.count < 400 else { return false }
        // "Let me know if…" closes many real answers; it isn't an action.
        let withoutSignOff = t.replacing(/(?i)let me know[^.!]*[.!]?/, with: "")
        return withoutSignOff.firstMatch(of: /(?i)\b(let me|i'll|i will|i am going to|i'm going to|now i will|next,? i will)\b/) != nil
    }

    static func sha256(_ s: String) -> String {
        SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}

/// Passes approval requests through, reporting each one and its answer as events.
struct ReportingApprover: Approver {
    let inner: any Approver
    let step: Int
    let onEvent: @Sendable (AgentEvent) -> Void

    func approve(_ request: ApprovalRequest) async -> Bool {
        onEvent(.approvalRequested(step: step, request: request))
        let yes = await inner.approve(request)
        onEvent(.approvalDecided(step: step, approved: yes, by: String(describing: type(of: inner))))
        return yes
    }
}

/// Approves only exact matches: these commands, writes to these paths. Asks
/// `fallback` about everything else (`DenyAll` by default). For the eval
/// (M1.5) and scripted runs, where nobody is at the terminal.
public struct AllowlistApprover: Approver {
    public var commands: Set<String>
    public var writes: Set<String>
    public var fallback: any Approver

    public init(commands: Set<String> = [], writes: Set<String> = [], fallback: any Approver = DenyAll()) {
        self.commands = commands
        self.writes = writes
        self.fallback = fallback
    }

    public func approve(_ request: ApprovalRequest) async -> Bool {
        // A repaired call is never approved automatically: someone should look at it.
        if request.repairs.isEmpty {
            if request.tool == "run_shell", commands.contains(request.subject) { return true }
            if request.tool == "write_file", writes.contains(request.subject) { return true }
        }
        return await fallback.approve(request)
    }
}
