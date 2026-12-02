import Foundation
import Testing

@testable import AgentKit

/// Replies from a script, one per step, and records every transcript it saw.
final class ScriptedBackend: ModelBackend, @unchecked Sendable {
    struct Reply { var raw: String; var finish = Completion.Finish.endOfTurn }
    let name = "scripted"
    private let lock = NSLock()
    private var replies: [Reply]
    private(set) var seen: [Transcript] = []
    private(set) var seenOptions: [GenerationOptions] = []
    var delay: Duration = .zero

    init(_ replies: [Reply]) { self.replies = replies }
    convenience init(_ raws: String...) { self.init(raws.map { Reply(raw: $0) }) }

    func complete(_ transcript: Transcript, options: GenerationOptions) -> AsyncThrowingStream<BackendEvent, Error> {
        let reply: Reply? = lock.withLock {
            seen.append(transcript)
            seenOptions.append(options)
            return replies.isEmpty ? nil : replies.removeFirst()
        }
        let delay = self.delay
        return AsyncThrowingStream { c in
            let task = Task {
                guard let reply else { c.finish(throwing: BackendError("script ran out")); return }
                if delay > .zero { try? await Task.sleep(for: delay) }
                if Task.isCancelled { c.finish(); return }
                c.yield(.text(reply.raw))
                c.yield(.done(Completion(raw: reply.raw, finish: reply.finish, usage: Usage(
                    promptTokens: 100, reusedPromptTokens: 90, generatedTokens: 10, timeToFirstToken: 0, decodeTokensPerSecond: 0))))
                c.finish()
            }
            c.onTermination = { _ in task.cancel() }
        }
    }
}

final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [AgentEvent] = []
    func add(_ e: AgentEvent) { lock.withLock { events.append(e) } }
    var all: [AgentEvent] { lock.withLock { events } }
}

func call(_ name: String, _ args: String) -> String {
    "<tool_call>\n{\"name\": \"\(name)\", \"arguments\": \(args)}\n</tool_call>"
}

struct AgentLoopTests {
    func run(_ backend: ScriptedBackend, in t: TempWorkspace, approver: any Approver = DenyAll(), config: AgentLoop.Config = .init())
        async -> (AgentLoop.Result, [AgentEvent])
    {
        let log = EventLog()
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: approver), config: config)
        let result = await loop.run("the task") { log.add($0) }
        return (result, log.all)
    }

    @Test func answerWithoutToolsEndsTheRun() async throws {
        let t = try TempWorkspace()
        let (r, events) = await run(ScriptedBackend("2 + 2 = 4."), in: t)
        #expect(r.outcome == .answered("2 + 2 = 4.") && r.stats.steps == 1)
        guard case .runStarted(_, _, _, let tools) = events.first else { Issue.record("no runStarted"); return }
        #expect(tools == ["read_file", "list_dir", "search_files", "edit_file", "write_file", "run_shell"])
        guard case .runFinished = events.last else { Issue.record("no runFinished"); return }
    }

    @Test func toolResultsGoBackToTheModel() async throws {
        let t = try TempWorkspace()
        try t.write("notes.txt", "buy milk\n")
        let backend = ScriptedBackend(call("read_file", "{\"path\": \"notes.txt\"}"), "The note says: buy milk.")
        let (r, events) = await run(backend, in: t)
        #expect(r.outcome == .answered("The note says: buy milk."))
        #expect(r.stats.steps == 2 && r.stats.calls == 1 && r.stats.validAsWritten == 1)
        // Step 2's transcript: system/tools, task, the reply as generated, the result.
        let second = backend.seen[1]
        #expect(second.messages.count == 3)
        #expect(second.messages[2] == .toolResults(["buy milk\n"]))
        if case .assistant(let turn) = second.messages[1] { #expect(turn.raw == call("read_file", "{\"path\": \"notes.txt\"}")) }
        #expect(events.contains(.toolFinished(step: 1, tool: "read_file", result: ToolResult(status: .ok, content: "buy milk\n"))))
        // Official history: everything up to the latest reply is unchanged, so
        // step 2's prompt starts with step 1's prompt minus its generation prompt.
        let p1 = Qwen3Renderer.render(backend.seen[0], generationPrompt: false).text
        let p2 = Qwen3Renderer.render(backend.seen[1], generationPrompt: false).text
        #expect(p2.hasPrefix(p1))
        #expect(p2.contains("<|im_start|>assistant\n<tool_call>"))  // the reply, without its empty think block
    }

    /// A conversation continues: the second message sees the first exchange.
    @Test func sendContinuesAConversation() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        let backend = ScriptedBackend("Hello! How can I help?", call("read_file", "{\"path\": \"a.txt\"}"), "It says A.")
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll()))
        let first = await loop.send("hi", in: loop.newTranscript()) { _ in }
        #expect(first.outcome == .answered("Hello! How can I help?"))
        let second = await loop.send("read a.txt", in: first.transcript) { _ in }
        #expect(second.outcome == .answered("It says A."))
        // The model saw: hi, its greeting, the new message.
        let seen = backend.seen[1].messages
        #expect(seen.count == 3 && seen[0] == .user("hi") && seen[2] == .user("read a.txt"))
        #expect(second.transcript.messages.count == 6)  // hi, greeting, read a.txt, call, result, answer
    }

    @Test func systemPromptCanBeReplaced() throws {
        let t = try TempWorkspace()
        var config = AgentLoop.Config()
        config.systemPrompt = "You work in {workspace}. Be brief."
        let loop = AgentLoop(backend: ScriptedBackend(), tools: .builtin(workspace: t.workspace, approver: DenyAll()), config: config)
        #expect(loop.newTranscript().system == "You work in \(t.workspace.root). Be brief.")
        #expect(AgentLoop(backend: ScriptedBackend(), tools: .builtin(workspace: t.workspace, approver: DenyAll()))
            .newTranscript().system == AgentPrompt.system(tools: ToolRegistry.builtinNames))
    }

    // MARK: - Repeat guard

    func results(_ backend: ScriptedBackend, step: Int) -> [String] {
        guard case .toolResults(let r) = backend.seen[step].messages.last else { return [] }
        return r
    }

    @Test func repeatedReadIsNotRunAgain() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        let read = call("read_file", "{\"path\": \"a.txt\"}")
        let backend = ScriptedBackend(read, read, "It says A.")
        let (r, _) = await run(backend, in: t)
        #expect(r.outcome == .answered("It says A.") && r.stats.repeatsBlocked == 1)
        #expect(results(backend, step: 1) == ["A"])
        #expect(results(backend, step: 2).first?.hasPrefix("Not run again: you already called read_file") == true)
        // Different arguments are a different call.
        let other = ScriptedBackend(read, call("read_file", "{\"path\": \"b.txt\"}"), "Done.")
        #expect(await run(other, in: t).0.stats.repeatsBlocked == 0)
    }

    @Test func duplicatesInOneTurnRunOnce() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend(String(repeating: call("list_dir", "{}") + "\n", count: 3), "Done.")
        let (r, _) = await run(backend, in: t)
        #expect(r.stats.repeatsBlocked == 2)
    }

    @Test func aWriteMakesEarlierReadsAndFailuresStale() async throws {
        let t = try TempWorkspace()
        let read = call("read_file", "{\"path\": \"new.txt\"}")
        let write = call("write_file", "{\"path\": \"new.txt\", \"content\": \"hi\"}")
        // read (fails: missing), write, read again: the second read must run.
        let backend = ScriptedBackend(read, write, read, "Done.")
        let (r, _) = await run(backend, in: t, approver: AllowlistApprover(writes: ["new.txt"]))
        #expect(r.stats.repeatsBlocked == 0)
        #expect(results(backend, step: 3) == ["hi"])
    }

    @Test func deniedActionIsNotAskedAgain() async throws {
        let t = try TempWorkspace()
        let shell = call("run_shell", "{\"command\": \"rm -rf build\"}")
        let approver = RecordingApprover(false)
        let backend = ScriptedBackend(shell, shell, "OK.")
        let (r, _) = await run(backend, in: t, approver: approver)
        #expect(await approver.requests.count == 1)
        #expect(r.stats.repeatsBlocked == 1 && r.stats.denied == 1)
        #expect(results(backend, step: 2).first?.hasPrefix("Not run: the user already denied") == true)
    }

    @Test func repeatGuardCanBeTurnedOff() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        var config = AgentLoop.Config()
        config.blockRepeatedCalls = false
        let read = call("read_file", "{\"path\": \"a.txt\"}")
        let (r, _) = await run(ScriptedBackend(read, read, "A."), in: t, config: config)
        #expect(r.stats.repeatsBlocked == 0)
    }

    @Test func stuckRunGetsAnAnswerOnlyTurn() async throws {
        let t = try TempWorkspace()
        try t.write("design.md", "The cache holds 10,000 entries.")
        // From the eval: read, then invent a tool twice, then (forced) answer.
        let invented = call("summarize_file", "{\"path\": \"design.md\"}")
        let backend = ScriptedBackend(call("read_file", "{\"path\": \"design.md\"}"), invented, invented, "It holds 10,000 entries.")
        let (r, events) = await run(backend, in: t)
        #expect(r.outcome == .answered("It holds 10,000 entries.") && r.stats.answerOnlyTurns == 1)
        #expect(backend.seenOptions.map(\.forbidToolCalls) == [false, false, false, true])
        #expect(backend.seen[3].messages.last == .user(AgentLoop.answerOnlyText))
        #expect(events.contains(.loopMessage(step: 3, kind: "answer-only", text: AgentLoop.answerOnlyText)))
    }

    @Test func answerOnlyTurnTakesWhateverTextItGets() async throws {
        let t = try TempWorkspace()
        let bad = "<tool_call>\n{'name': 'read_file'}\n</tool_call>"
        // The model spells a call out anyway (no tag): that text is the answer; nothing runs.
        let backend = ScriptedBackend(bad, bad, "{\"name\": \"list_dir\", \"arguments\": {}}")
        let (r, _) = await run(backend, in: t)
        #expect(r.outcome == .answered("{\"name\": \"list_dir\", \"arguments\": {}}") && r.stats.calls == 2)
    }

    @Test func repeatedBlocksAlsoCountAsStuck() async throws {
        let t = try TempWorkspace()
        let read = call("read_file", "{\"path\": \"missing.txt\"}")
        let backend = ScriptedBackend(read, read, read, "Sorry, missing.txt doesn't exist.")
        let (r, _) = await run(backend, in: t)
        // read fails; the repeat is blocked twice; then the answer-only turn.
        #expect(r.outcome == .answered("Sorry, missing.txt doesn't exist.") && r.stats.repeatsBlocked == 2)
    }

    @Test func stuckOnTheLastStepStillAnswers() async throws {
        let t = try TempWorkspace()
        var config = AgentLoop.Config()
        config.maxSteps = 2
        let bad = "<tool_call>\n{'name': 'read_file'}\n</tool_call>"
        let (r, _) = await run(ScriptedBackend(bad, bad, "Done."), in: t, config: config)
        #expect(r.outcome == .answered("Done.") && r.stats.steps == 3)
    }

    // MARK: - Holding writes made before the reads were seen

    /// From the eval: read, read and write in one turn; the write had file names, not contents.
    @Test func writeInTheSameTurnAsReadsIsHeld() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "Hello.")
        try t.write("b.txt", "Bye.")
        let blind = call("read_file", "{\"path\": \"a.txt\"}") + call("read_file", "{\"path\": \"b.txt\"}")
            + call("write_file", "{\"path\": \"c.txt\", \"content\": \"a.txt b.txt\"}")
        let informed = call("write_file", "{\"path\": \"c.txt\", \"content\": \"Hello.\\nBye.\"}")
        let backend = ScriptedBackend(blind, informed, "Done.")
        let (r, _) = await run(backend, in: t, approver: AllowlistApprover(writes: ["c.txt"]))
        #expect(r.stats.writesHeld == 1 && t.read("c.txt") == "Hello.\nBye.")
        #expect(results(backend, step: 1) == ["Hello.", "Bye.", AgentLoop.heldWriteText("write_file")])
    }

    @Test func writeAloneOrAfterAnEarlierTurnRuns() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "Hello.")
        let backend = ScriptedBackend(
            call("read_file", "{\"path\": \"a.txt\"}"), call("write_file", "{\"path\": \"c.txt\", \"content\": \"Hello.\"}"), "Done.")
        let (r, _) = await run(backend, in: t, approver: AllowlistApprover(writes: ["c.txt"]))
        #expect(r.stats.writesHeld == 0 && t.read("c.txt") == "Hello.")
    }

    @Test func holdingWritesCanBeTurnedOff() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "Hello.")
        var config = AgentLoop.Config()
        config.holdWritesAfterReads = false
        let turn = call("read_file", "{\"path\": \"a.txt\"}") + call("write_file", "{\"path\": \"c.txt\", \"content\": \"x\"}")
        let (r, _) = await run(ScriptedBackend(turn, "Done."), in: t, approver: AllowlistApprover(writes: ["c.txt"]), config: config)
        #expect(r.stats.writesHeld == 0 && t.read("c.txt") == "x")
    }

    @Test func invalidCallGetsOneRepromptThenTheRunStops() async throws {
        let t = try TempWorkspace()
        let bad = "<tool_call>\n{'name': 'read_file'}\n</tool_call>"
        let backend = ScriptedBackend(bad, bad, "never reached")
        var config = AgentLoop.Config()
        config.answerOnlyWhenStuck = false
        let (r, _) = await run(backend, in: t, config: config)
        #expect(r.outcome == .repeatedInvalidCalls && r.stats.steps == 2 && r.stats.invalid == 2)
        // The re-prompt is the error message, as the tool result.
        guard case .toolResults(let results) = backend.seen[1].messages.last else { Issue.record("no results"); return }
        #expect(results[0].hasPrefix("Error: the tool call was not run. Its JSON is invalid: expected a key in double quotes"))
    }

    @Test func invalidCallFixedOnRetryContinues() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        let backend = ScriptedBackend(
            call("read_file", "{\"file\": \"a.txt\"}"), call("read_file", "{\"path\": \"a.txt\"}"), "It says A.")
        let (r, _) = await run(backend, in: t)
        #expect(r.outcome == .answered("It says A."))
        #expect(r.stats.invalid == 1 && r.stats.validAsWritten == 1)
    }

    @Test func denialIsReportedAndTheRunGoesOn() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend(call("run_shell", "{\"command\": \"rm -rf build\"}"), "OK, I won't delete it.")
        let (r, events) = await run(backend, in: t, approver: DenyAll())
        #expect(r.outcome == .answered("OK, I won't delete it.") && r.stats.denied == 1)
        #expect(events.contains(.approvalDecided(step: 1, approved: false, by: "DenyAll")))
        guard case .toolResults(let results) = backend.seen[1].messages.last else { return }
        #expect(results[0].hasPrefix("The user denied this action."))
    }

    @Test func allowlistApprovesExactMatchesOnly() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend(
            call("write_file", "{\"path\": \"TODO.md\", \"content\": \"- a\\n\"}") + "\n"
                + call("write_file", "{\"path\": \"other.md\", \"content\": \"x\"}"),
            "Done.")
        let (r, _) = await run(backend, in: t, approver: AllowlistApprover(writes: ["TODO.md"]))
        #expect(t.read("TODO.md") == "- a\n" && t.read("other.md") == nil)
        #expect(r.stats.denied == 1)
    }

    @Test func repairedCallsAreNeverAutoApproved() async throws {
        let approver = AllowlistApprover(commands: ["ls"])
        #expect(await approver.approve(ApprovalRequest(tool: "run_shell", subject: "ls", title: "", detail: "ls")))
        #expect(!(await approver.approve(ApprovalRequest(tool: "run_shell", subject: "ls", title: "", detail: "ls", repairs: [.trailingCommas]))))
    }

    @Test func stepLimitStopsALoopingModel() async throws {
        let t = try TempWorkspace()
        var config = AgentLoop.Config()
        config.maxSteps = 3
        // Different calls each time (identical ones would be blocked as repeats).
        let backend = ScriptedBackend((0..<5).map { ScriptedBackend.Reply(raw: call("list_dir", "{\"path\": \"d\($0)\"}")) })
        let (r, _) = await run(backend, in: t, config: config)
        #expect(r.outcome == .stepLimit && r.stats.steps == 3 && backend.seen.count == 3)
    }

    @Test func callsBeyondThePerTurnCapAreSkipped() async throws {
        let t = try TempWorkspace()
        var config = AgentLoop.Config()
        config.maxCallsPerTurn = 2
        let backend = ScriptedBackend(String(repeating: call("list_dir", "{}") + "\n", count: 5), "Done.")
        let (r, _) = await run(backend, in: t, config: config)
        guard case .toolResults(let results) = backend.seen[1].messages.last else { Issue.record("no results"); return }
        #expect(results.count == 5)
        #expect(results.suffix(3).allSatisfy { $0.hasPrefix("Error: only 2 tool calls are run per turn") })
        #expect(r.outcome == .answered("Done."))
    }

    @Test func agentsSampleWithQwensSettingsByDefault() {
        let o = AgentLoop.Config().options
        #expect(o.temperature == 0.7 && o.topP == 0.8 && o.topK == 20 && o.presencePenalty == 0)
        #expect(AgentLoop.Config().history == .official)
    }

    @Test func announcedActionGetsOneNudge() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        let backend = ScriptedBackend("Let me read the file.", call("read_file", "{\"path\": \"a.txt\"}"), "It says A.")
        let (r, events) = await run(backend, in: t)
        #expect(r.outcome == .answered("It says A.") && r.stats.nudges == 1)
        #expect(backend.seen[1].messages.last == .user(AgentLoop.nudgeText))
        #expect(events.contains(.loopMessage(step: 1, kind: "nudge", text: AgentLoop.nudgeText)))

        // Only one per run: the second announcement is taken as the answer.
        let again = ScriptedBackend("I'll check it.", "I'll check it now.")
        let (r2, _) = await run(again, in: t)
        #expect(r2.outcome == .answered("I'll check it now.") && r2.stats.nudges == 1)
    }

    @Test(arguments: [
        ("Let me read notes.txt.", true), ("I'll run the tests now.", true), ("I will check the folder", true),
        ("The file says: buy milk.", false), ("Shall I delete it?", false), ("Let me know if you need more.", false),
        ("It says A. Let me know if you need more!", false),
    ])
    func announcementDetector(text: String, expected: Bool) {
        #expect(AgentLoop.announcesAction(text) == expected)
    }

    @Test func callCutOffAtTheTokenLimitIsNotRun() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend([
            .init(raw: "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"half", finish: .tokenLimit),
            .init(raw: "Stopping."),
        ])
        let (r, _) = await run(backend, in: t, approver: AllowlistApprover(writes: ["a.txt"]))
        #expect(t.read("a.txt") == nil)
        #expect(r.stats.invalid == 1)
    }

    /// Real failure from the gate run: thinking until the token limit, no call.
    @Test func turnCutOffWithoutACallIsNotAnAnswer() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend([.init(raw: "<think>\nSo, perhaps the steps are", finish: .tokenLimit)])
        let (r, _) = await run(backend, in: t)
        #expect(r.outcome == .outOfTokens)
    }

    @Test func cancellationStopsTheRun() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend(call("list_dir", "{}"), "never")
        backend.delay = .seconds(30)
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll()))
        let task = Task { await loop.run("x") { _ in } }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let start = ContinuousClock.now
        let r = await task.value
        #expect(r.outcome == .cancelled)
        #expect(ContinuousClock.now - start < .seconds(5))
    }

    @Test func stopDuringTheReplyDropsTheMessageFromTheConversation() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedBackend("never")
        backend.delay = .seconds(30)
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll()))
        var conversation = loop.newTranscript()
        conversation.append(.user("earlier"))
        conversation.append(.assistant(AssistantTurn(content: "Earlier answer.")))
        let before = conversation
        let task = Task { await loop.send("x", in: before) { _ in } }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let r = await task.value
        #expect(r.outcome == .cancelled)
        #expect(r.transcript == before)  // as if "x" was never sent
    }

    @Test func stopAtTheApprovalPromptDeniesAndSkipsTheRest() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        // Two calls in one turn: the write is being approved when Ctrl-C comes.
        let backend = ScriptedBackend(
            call("write_file", "{\"path\": \"b.txt\", \"content\": \"B\"}") + "\n"
                + call("read_file", "{\"path\": \"a.txt\"}"),
            "never")
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: CancelsWhileAsking()))
        let log = EventLog()
        let r = await Task { await loop.run("x") { log.add($0) } }.value
        #expect(r.outcome == .cancelled)
        #expect(t.read("b.txt") == nil)  // CancelsWhileAsking said yes, but the run was stopped
        #expect(log.all.contains { if case .approvalDecided(_, false, "stopped") = $0 { true } else { false } })
        // The turn and a result for each call stay. Neither ran, and neither says
        // "denied": the user stopped the run, they didn't reject the write.
        guard case .toolResults(let results) = r.transcript.messages.last else { Issue.record("no results"); return }
        #expect(results == [AgentLoop.notRunText, AgentLoop.notRunText])
        #expect(backend.seen.count == 1)  // no model turn after the stop
    }

    @Test func traceIsOneJSONObjectPerLine() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        let traceURL = t.url.appending(path: "trace/run.jsonl")
        let trace = try TraceWriter(url: traceURL)
        let loop = AgentLoop(
            backend: ScriptedBackend(call("read_file", "{\"path\": \"a.txt\"}"), "A."),
            tools: .builtin(workspace: t.workspace, approver: DenyAll()))
        _ = await loop.run("read a") { trace.write($0) }
        let lines = try String(contentsOf: traceURL, encoding: .utf8).split(separator: "\n")
        let kinds = try lines.map { line -> String in
            let obj = try JSONValue.parse(String(line))
            #expect(obj["time"]?.stringValue != nil)
            return obj["event"]!.objectValue!.first!.key
        }
        #expect(kinds == ["runStarted", "stepStarted", "modelFinished", "callParsed", "toolFinished",
                          "stepStarted", "modelFinished", "runFinished"])
    }
}

/// Simulates Ctrl-C at the approval prompt: the run is cancelled while the
/// approver waits, and the (late) answer is yes.
struct CancelsWhileAsking: Approver {
    func approve(_ request: ApprovalRequest) async -> Bool {
        withUnsafeCurrentTask { $0?.cancel() }
        return true
    }
}
