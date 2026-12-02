import Foundation
import Testing

@testable import AgentKit

/// A scripted backend that also scores moves, from a script.
final class ScriptedScorer: MoveScoringBackend, @unchecked Sendable {
    let inner: ScriptedBackend
    private let lock = NSLock()
    private var scores: [[String: Double]]
    private(set) var scored: [(transcript: Transcript, separateCache: Bool)] = []
    var name: String { "scripted scorer" }

    init(scores: [[String: Double]], replies: [String]) {
        self.scores = scores
        inner = ScriptedBackend(replies.map { ScriptedBackend.Reply(raw: $0) })
    }

    func complete(_ transcript: Transcript, options: GenerationOptions) -> AsyncThrowingStream<BackendEvent, Error> {
        inner.complete(transcript, options: options)
    }

    func scoreMoves(_ transcript: Transcript, tools: [String], separateCache: Bool) async throws -> [String: Double] {
        lock.withLock {
            scored.append((transcript, separateCache))
            return scores.isEmpty ? ["answer": 1] : scores.removeFirst()
        }
    }
}

struct ToolChoiceTests {
    func loop(_ backend: any ModelBackend, _ t: TempWorkspace, _ choice: ToolChoice) -> AgentLoop {
        var config = AgentLoop.Config()
        config.toolChoice = choice
        return AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll()), config: config)
    }

    @Test func winningToolIsForcedAndTheModelFillsTheArguments() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "A")
        let prefix = DecisionPrompt.toolPrefix("read_file")
        let backend = ScriptedScorer(
            scores: [["read_file": 0.9, "list_dir": 0.06, "answer": 0.04], ["answer": 0.8, "read_file": 0.2]],
            replies: [prefix + " {\"path\": \"a.txt\"}}\n</tool_call>", "It says A."])
        let log = EventLog()
        let r = await loop(backend, t, .full).run("what does a.txt say?") { log.add($0) }
        #expect(r.outcome == .answered("It says A.") && r.stats.decisions == 2)
        #expect(backend.inner.seenOptions.map(\.prefix) == [prefix, nil])
        #expect(backend.inner.seenOptions.map(\.forbidToolCalls) == [false, true])
        #expect(log.all.contains(.decision(step: 1, scores: [
            MoveScore(move: "read_file", probability: 0.9), MoveScore(move: "list_dir", probability: 0.06),
            MoveScore(move: "answer", probability: 0.04)], choice: "read_file", context: "full")))
        #expect(backend.scored.allSatisfy { !$0.separateCache })
    }

    @Test func decidedAnswerIsTakenAsTextEvenIfItLooksLikeACall() async throws {
        let t = try TempWorkspace()
        let backend = ScriptedScorer(scores: [["answer": 0.7, "list_dir": 0.3]], replies: ["{\"name\": \"list_dir\", \"arguments\": {}}"])
        let r = await loop(backend, t, .full).run("hi") { _ in }
        #expect(r.outcome == .answered("{\"name\": \"list_dir\", \"arguments\": {}}") && r.stats.calls == 0)
    }

    @Test func freshDecisionSeesTheRequestAndAShortHistory() async throws {
        let t = try TempWorkspace()
        try t.write("docs/a.md", "alpha")
        let backend = ScriptedScorer(
            scores: [["list_dir": 1], ["answer": 1]],
            replies: [DecisionPrompt.toolPrefix("list_dir") + " {\"path\": \"docs\"}}\n</tool_call>", "docs has a.md."])
        let r = await loop(backend, t, .fresh).run("what files are in docs") { _ in }
        #expect(r.outcome == .answered("docs has a.md."))
        #expect(backend.scored.allSatisfy { $0.separateCache })
        let second = backend.scored[1].transcript
        #expect(second.system == r.transcript.system && second.messages.count == 1)  // the conversation's own system prompt
        guard case .user(let text) = second.messages[0] else { Issue.record("no user message"); return }
        #expect(text == "what files are in docs\n\n[Steps already done for this request:\n- list_dir {\"path\": \"docs\"} → a.md\n]")
        guard case .user(let firstText) = backend.scored[0].transcript.messages[0] else { return }
        #expect(firstText == "what files are in docs")
    }

    @Test func scoringNeedsAScoringBackend() async throws {
        let t = try TempWorkspace()
        let r = await loop(ScriptedBackend("x"), t, .full).run("hi") { _ in }
        guard case .backendError(let message) = r.outcome else { Issue.record("expected an error"); return }
        #expect(message.contains("needs the local backend"))
    }
}
