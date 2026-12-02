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
        /// Don't run an identical call again (same tool, same arguments) when
        /// its result can't have changed: a read with no write since, or a call
        /// that was denied or failed. The model is told why instead. The
        /// paper's "anti-loop hook" idea (arXiv 2607.08938); the 1.7B re-read
        /// one file 11 times in a row without it.
        public var blockRepeatedCalls = true
        /// A turn that reads and then writes (`write_file`, `edit_file`) wrote
        /// before it could see what it read: the 1.7B wrote file *names* into
        /// combined.txt that way. Run the reads, hold the write, and tell the
        /// model to write again now that the results are visible.
        public var holdWritesAfterReads = true
        /// Prompt plus reply, in tokens; nil means no limit. 8K keeps the KV cache
        /// under about 1 GB on the 1.7B (1.2 GB on the 4B). See `ContextBudget`.
        public var contextBudget: Int? = 8192
        /// How the next move is chosen (`ToolChoice`): free text, or
        /// decide-then-force (needs a `MoveScoringBackend`, i.e. the local backend).
        public var toolChoice = ToolChoice.free
        /// A step whose calls are all invalid gets their error messages as tool
        /// results: that's the re-prompt (repair ladder rung 5). If the next
        /// step's calls are all invalid again, the run stops.
        public var allowedConsecutiveInvalidSteps = 1
        /// After too many stuck steps (every call invalid or blocked), run one
        /// more turn with tool calls made impossible and take its text as the
        /// answer, instead of ending with no answer at all. A message the model
        /// could ignore (the repeat guard's) wasn't enough; this is enforced.
        public var answerOnlyWhenStuck = true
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
    let meter = ContextMeter()

    public init(backend: any ModelBackend, tools: ToolRegistry, config: Config = .init()) {
        self.backend = backend
        self.tools = tools
        self.config = config
    }

    public struct Result: Sendable {
        public var outcome: Outcome
        public var stats: RunStats
        /// The conversation to continue from. After a cancellation it ends at the
        /// last complete step: a reply cut off mid-way is dropped (nothing in it
        /// ran), and if no tool ran at all, so is the message (as if never sent).
        public var transcript: Transcript
    }

    /// The result for calls a cancelled turn didn't get to, so every call in
    /// the model's turn still has a result and the conversation stays well formed.
    static let notRunText = "Not run: the user stopped the run before this call ran."

    static let answerOnlyText =
        "Stop calling tools now: the last calls could not help. "
        + "Answer the user directly in plain text, using what the results above already tell you."

    static let nudgeText =
        "You said what you would do, but made no tool call, so nothing happened. "
        + "Make the tool call now, or give your final answer."

    /// An empty conversation with this loop's system prompt, tools and formats.
    public func newTranscript() -> Transcript {
        let root = tools.workspace.root
        let system = config.systemPrompt.map { $0.replacingOccurrences(of: "{workspace}", with: root) }
            ?? AgentPrompt.system(tools: tools.schemas.map(\.name))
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

        // The conversation as of the last complete step: the starting point
        // until a tool has run, then everything up to the latest results.
        var settled = conversation
        func finish(_ outcome: Outcome) -> Result {
            stats.seconds = (ContinuousClock.now - start).seconds
            onEvent(.runFinished(outcome: outcome, stats: stats))
            return Result(outcome: outcome, stats: stats, transcript: outcome == .cancelled ? settled : transcript)
        }

        var stuckStreak = 0
        var answerOnly = false
        // Calls already made in this run, by tool name + arguments, and how they went.
        var previous: [String: ToolResult.Status] = [:]
        var step = 0
        while true {
            step += 1
            // The answer-only turn may run one step past the limit: a run that got
            // stuck on its last step still ends with an answer.
            if step > config.maxSteps && !answerOnly { return finish(.stepLimit) }
            if Task.isCancelled { return finish(.cancelled) }
            stats.steps = step

            // 0. Keep the prompt within the context budget.
            if let maxTokens = config.contextBudget {
                switch ContextBudget(maxTokens: maxTokens).fit(transcript, reply: config.options.maxTokens, estimator: meter.current) {
                case .fits: break
                case .compacted(let compacted, let report):
                    transcript = compacted
                    stats.compactions += 1
                    // Removed results may be needed again: reading them again is
                    // what the stubs ask for, so the repeat guard must allow it.
                    previous = previous.filter { $0.value != .ok }
                    onEvent(.contextCompacted(step: step, report: report))
                case .tooLarge(let tokens):
                    return finish(.contextFull(tokens: tokens))
                }
            }
            let promptText = Qwen3Renderer.render(transcript).text
            onEvent(.stepStarted(step: step, promptSHA256: Self.sha256(promptText)))

            // 1. The model's turn.
            var options = config.options
            options.forbidToolCalls = answerOnly
            var decidedAnswer = false
            if config.toolChoice != .free && !answerOnly {
                guard let scorer = backend as? MoveScoringBackend else {
                    return finish(.backendError("--tool-choice \(config.toolChoice.rawValue) needs the local backend (it scores the model's moves)"))
                }
                let fresh = config.toolChoice == .fresh
                let decisionTranscript = fresh ? DecisionPrompt.fresh(from: transcript) : transcript
                let scores: [String: Double]
                do {
                    scores = try await scorer.scoreMoves(decisionTranscript, tools: tools.schemas.map(\.name), separateCache: fresh)
                } catch {
                    return finish(Task.isCancelled ? .cancelled : .backendError(String(describing: error)))
                }
                if Task.isCancelled { return finish(.cancelled) }
                let ranked = scores.map { MoveScore(move: $0.key, probability: $0.value) }
                    .sorted { $0.probability != $1.probability ? $0.probability > $1.probability : $0.move < $1.move }
                let choice = ranked.first?.move ?? "answer"
                stats.decisions += 1
                onEvent(.decision(step: step, scores: ranked, choice: choice, context: config.toolChoice.rawValue))
                if choice == "answer" {
                    options.forbidToolCalls = true
                    decidedAnswer = true
                } else {
                    options.prefix = DecisionPrompt.toolPrefix(choice)
                }
            }
            var completion: Completion?
            do {
                for try await event in backend.complete(transcript, options: options) {
                    switch event {
                    case .text(let t): onEvent(.modelText(step: step, text: t))
                    case .done(let c): completion = c
                    }
                }
            } catch {
                return finish(Task.isCancelled ? .cancelled : .backendError(String(describing: error)))
            }
            guard let completion, completion.finish != .cancelled, !Task.isCancelled else { return finish(.cancelled) }
            onEvent(.modelFinished(step: step, completion: completion))
            meter.calibrate(characters: promptText.count, tokens: completion.usage.promptTokens)
            stats.promptTokens += completion.usage.promptTokens
            stats.reusedPromptTokens += completion.usage.reusedPromptTokens
            stats.generatedTokens += completion.usage.generatedTokens

            // 2. Calls, from the raw text.
            let parsed = ToolCallParser.parse(completion.raw, tools: tools.schemas, hitTokenLimit: completion.finish == .tokenLimit)
            transcript.append(.assistant(parsed.turn))
            if answerOnly || decidedAnswer {
                // Whatever it wrote is the answer; calls are not run. (The model can
                // still spell a call out in plain characters; then that's the answer.)
                let text = parsed.content.isEmpty ? completion.raw.trimmingWhitespace : parsed.content
                if text.isEmpty && completion.finish == .tokenLimit { return finish(.outOfTokens) }
                return finish(.answered(text))
            }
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
            var stuckThisStep = 0
            var readThisTurn = false
            let stepTools = ToolRegistry(
                tools: tools.tools, workspace: tools.workspace,
                approver: ReportingApprover(inner: tools.approver, step: step, onEvent: onEvent))
            for (i, call) in parsed.calls.enumerated() {
                if Task.isCancelled {
                    let notRun = ToolResult(status: .error, content: Self.notRunText)
                    onEvent(.toolFinished(step: step, tool: call.call?.name ?? "(invalid call)", result: notRun))
                    results.append(notRun.content)
                    continue
                }
                if i >= config.maxCallsPerTurn {
                    let skipped = ToolResult(
                        status: .error,
                        content: "Error: only \(config.maxCallsPerTurn) tool calls are run per turn; this one was skipped.")
                    onEvent(.toolFinished(step: step, tool: call.call?.name ?? "(invalid call)", result: skipped))
                    results.append(skipped.content)
                    stuckThisStep += 1
                    continue
                }
                if config.blockRepeatedCalls, let c = call.call, let before = previous[Self.key(c)],
                    let reason = Self.repeatReason(c, before: before, readOnly: tools.isReadOnly(c.name))
                {
                    stats.repeatsBlocked += 1
                    stuckThisStep += 1
                    let blocked = ToolResult(status: .error, content: reason)
                    onEvent(.toolFinished(step: step, tool: c.name, result: blocked))
                    results.append(blocked.content)
                    continue
                }
                if config.holdWritesAfterReads, readThisTurn, let c = call.call, ToolRegistry.fileWriters.contains(c.name) {
                    stats.writesHeld += 1
                    let held = ToolResult(status: .error, content: Self.heldWriteText(c.name))
                    onEvent(.toolFinished(step: step, tool: c.name, result: held))
                    results.append(held.content)
                    continue
                }
                if call.error != nil {
                    stats.invalid += 1
                    stuckThisStep += 1
                } else if call.repairs.isEmpty {
                    stats.validAsWritten += 1
                } else {
                    stats.repaired += 1
                }
                var result = await stepTools.execute(call)
                if Task.isCancelled && result.status == .denied {
                    // Denied because the run was stopped at the prompt, not by a
                    // decision about this call: say so, or the model learns the
                    // user rejected it.
                    result = ToolResult(status: .denied, content: Self.notRunText)
                }
                if result.status == .denied { stats.denied += 1 }
                if let c = call.call, tools.isReadOnly(c.name), result.status == .ok { readThisTurn = true }
                if let c = call.call {
                    // Anything that may have changed files makes earlier reads and
                    // failures stale ("does not exist" may no longer be true).
                    // Only denials stand.
                    if !tools.isReadOnly(c.name) && result.status == .ok {
                        previous = previous.filter { $0.value == .denied }
                    }
                    previous[Self.key(c)] = result.status
                }
                onEvent(.toolFinished(step: step, tool: call.call?.name ?? "(invalid call)", result: result))
                results.append(result.content)
            }
            transcript.append(.toolResults(results))
            settled = transcript
            if Task.isCancelled { return finish(.cancelled) }

            // 5. Stuck: every call was invalid or blocked as a repeat. The errors
            // were the re-prompt; if that doesn't help, one answer-only turn.
            if stuckThisStep == parsed.calls.count {
                stuckStreak += 1
                if stuckStreak > config.allowedConsecutiveInvalidSteps {
                    guard config.answerOnlyWhenStuck else { return finish(.repeatedInvalidCalls) }
                    answerOnly = true
                    stats.answerOnlyTurns += 1
                    transcript.append(.user(Self.answerOnlyText))
                    onEvent(.loopMessage(step: step, kind: "answer-only", text: Self.answerOnlyText))
                }
            } else {
                stuckStreak = 0
            }
        }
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

    static func key(_ c: ToolCall) -> String { c.name + " " + c.arguments.jsonText }

    static func heldWriteText(_ tool: String) -> String {
        "Not run yet: this \(tool) was written in the same turn as the reads before it, so it couldn't use their results. "
            + "The results are above now. Call \(tool) again, using what they contain."
    }

    /// Why an identical call isn't run again, or nil if it should run.
    static func repeatReason(_ c: ToolCall, before: ToolResult.Status, readOnly: Bool) -> String? {
        switch before {
        case .ok where readOnly:
            return "Not run again: you already called \(c.name) with exactly these arguments and nothing has changed since. "
                + "Its result is above. Use it to answer the user, or take a different step."
        case .denied:
            return "Not run: the user already denied this exact action. Don't ask again. Answer the user, or try something different."
        case .error:
            return "Not run: this exact call already failed (the error is above). Change the arguments or take a different step."
        default:
            return nil  // a successful write or command may be repeated on purpose
        }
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
        // Once the run is stopped, nothing more is approved, even a "y" typed
        // at the same moment as Ctrl-C.
        let yes = await inner.approve(request) && !Task.isCancelled
        let by = Task.isCancelled ? "stopped" : String(describing: type(of: inner))
        onEvent(.approvalDecided(step: step, approved: yes, by: by))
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
            if ToolRegistry.fileWriters.contains(request.tool), writes.contains(request.subject) { return true }
        }
        return await fallback.approve(request)
    }
}
