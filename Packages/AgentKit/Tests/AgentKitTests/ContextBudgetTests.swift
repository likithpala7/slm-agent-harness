import Foundation
import Testing

@testable import AgentKit

/// Every tool result in the conversation, in order.
func allResults(_ t: Transcript) -> [String] {
    t.messages.flatMap { (m: Message) -> [String] in
        if case .toolResults(let r) = m { return r }
        return []
    }
}

struct ContextBudgetTests {
    let estimator = ContextBudget.Estimator()  // 3 characters per token until calibrated

    func transcript(steps: Int, resultSize: Int, resultsPerStep: Int = 1) -> Transcript {
        var t = Transcript(system: "You are an agent.", tools: AgentPrompt.builtinTools)
        t.append(.user("Read the files."))
        for s in 0..<steps {
            t.append(.assistant(AssistantTurn(raw: "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"f\(s)\"}}\n</tool_call>")))
            t.append(.toolResults((0..<resultsPerStep).map { r in "file \(s).\(r)\n" + String(repeating: "x", count: resultSize) }))
        }
        return t
    }

    func results(_ t: Transcript) -> [String] { allResults(t) }

    @Test func smallConversationFits() {
        #expect(ContextBudget(maxTokens: 8192).fit(transcript(steps: 2, resultSize: 500), reply: 1024, estimator: estimator) == .fits)
    }

    @Test func oldResultsBecomeStubsAndRecentOnesStay() throws {
        let t = transcript(steps: 5, resultSize: 3000)  // ~5,000 tokens of results at 3 chars/token
        let budget = ContextBudget(maxTokens: 6000)
        guard case .compacted(let c, let report) = budget.fit(t, reply: 512, estimator: estimator) else {
            Issue.record("expected a compaction")
            return
        }
        let r = results(c)
        #expect(r.suffix(2).allSatisfy { !$0.hasPrefix("[Removed") })  // the last two results kept
        #expect(r.first?.hasPrefix("[Removed to save space: an earlier tool result of 3009 characters, starting \"file 0.0\".") == true)
        #expect(report.elidedResults >= 1 && report.removedSteps == 0)
        #expect(report.tokensAfter + 512 <= Int(6000 * 0.7))
        #expect(c.messages.first == .user("Read the files."))  // user messages untouched
        #expect(estimator.tokens(c) == report.tokensAfter)
    }

    @Test func fourResultsInOneTurnCanStillBeCompacted() throws {
        let t = transcript(steps: 1, resultSize: 3000, resultsPerStep: 4)
        guard case .compacted(let c, _) = ContextBudget(maxTokens: 4500).fit(t, reply: 512, estimator: estimator) else {
            Issue.record("expected a compaction")
            return
        }
        let r = results(c)
        #expect(r.prefix(2).allSatisfy { $0.hasPrefix("[Removed") } && r.suffix(2).allSatisfy { $0.hasPrefix("file") })
    }

    @Test func manySmallStepsAreCollapsedIntoANote() throws {
        // 40 steps with short results: nothing worth eliding, so whole steps go.
        let t = transcript(steps: 40, resultSize: 150)
        guard case .compacted(let c, let report) = ContextBudget(maxTokens: 3000).fit(t, reply: 256, estimator: estimator) else {
            Issue.record("expected a compaction")
            return
        }
        #expect(report.removedSteps > 0)
        #expect(c.messages[1] == .user(ContextBudget.collapseNote))  // one note where the steps were
        #expect(c.messages.filter { $0 == .user(ContextBudget.collapseNote) }.count == 1)
        #expect(results(c).suffix(2) == results(t).suffix(2))
    }

    /// One big recent result, a tight budget: rather than give up, the older
    /// protected result is shortened too, keeping only the last one whole.
    @Test func overTheBudgetItselfKeepsOnlyTheLastResult() throws {
        let t = transcript(steps: 2, resultSize: 6000)
        let size = estimator.tokens(t)
        guard case .compacted(let c, _) = ContextBudget(maxTokens: size - 1000).fit(t, reply: 256, estimator: estimator) else {
            Issue.record("expected a compaction")
            return
        }
        #expect(results(c).first?.hasPrefix("[Removed") == true && results(c).last?.hasPrefix("file 1.0") == true)
    }

    @Test func oneHugeMessageDoesNotFit() {
        var t = Transcript(system: "x", tools: [])
        t.append(.user(String(repeating: "y", count: 60_000)))
        guard case .tooLarge(let tokens) = ContextBudget(maxTokens: 8192).fit(t, reply: 1024, estimator: estimator) else {
            Issue.record("expected tooLarge")
            return
        }
        #expect(tokens > 8192)
    }

    @Test func estimatorLearnsFromReportedSizes() {
        var e = ContextBudget.Estimator()
        e.calibrate(characters: 4000, tokens: 1000)
        #expect(e.charactersPerToken == 4.0)
        e.calibrate(characters: 300, tokens: 50)  // too small to learn from
        #expect(e.charactersPerToken == 4.0)
    }
}

struct ContextBudgetLoopTests {
    /// Reads three big files with a small budget: the loop compacts, reports it,
    /// and re-reading a file whose result was removed is allowed.
    @Test func loopCompactsAndAllowsRereadingRemovedResults() async throws {
        let t = try TempWorkspace()
        for i in 1...3 { try t.write("big\(i).txt", "secret \(i)\n" + String(repeating: "lorem ipsum ", count: 300)) }
        let read = { (i: Int) in call("read_file", "{\"path\": \"big\(i).txt\"}") }
        let backend = ScriptedBackend(read(1), read(2), read(3), read(1), "The first file says secret 1.")
        // Size the budget from the real prompt: room for the start plus about 2.6 file results.
        let task = "Read big1, big2, big3, then tell me what big1 says."
        var start = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll())).newTranscript()
        start.append(.user(task))
        let fileTokens = (3600 + 10) / 3
        var config = AgentLoop.Config()
        config.options.maxTokens = 256
        config.contextBudget = ContextBudget.Estimator().tokens(start) + fileTokens * 26 / 10 + 256
        let log = EventLog()
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll()), config: config)
        let r = await loop.run(task) { log.add($0) }

        #expect(r.outcome == .answered("The first file says secret 1."))
        #expect(r.stats.compactions >= 1 && r.stats.repeatsBlocked == 0)
        #expect(log.all.contains { if case .contextCompacted = $0 { true } else { false } })
        let last = backend.seen.last!
        let all = allResults(last)
        // The first reads were removed (a note marks the spot); big1 came back in full when re-read.
        #expect(last.messages.contains(.user(ContextBudget.collapseNote)))
        #expect(all.filter { $0.hasPrefix("secret 1") }.count == 1)
        #expect(all.last?.hasPrefix("secret 1") == true)
    }

    @Test func conversationThatCannotFitStopsCleanly() async throws {
        let t = try TempWorkspace()
        var config = AgentLoop.Config()
        config.contextBudget = 2000
        config.options.maxTokens = 256
        let loop = AgentLoop(backend: ScriptedBackend("never"), tools: .builtin(workspace: t.workspace, approver: DenyAll()), config: config)
        let r = await loop.run(String(repeating: "word ", count: 3000)) { _ in }
        guard case .contextFull = r.outcome else {
            Issue.record("expected contextFull, got \(r.outcome)")
            return
        }
    }

    @Test func noBudgetMeansNoCompaction() async throws {
        let t = try TempWorkspace()
        try t.write("big.txt", String(repeating: "lorem ipsum ", count: 600))
        var config = AgentLoop.Config()
        config.contextBudget = nil
        let backend = ScriptedBackend(call("read_file", "{\"path\": \"big.txt\"}"), "Done.")
        let loop = AgentLoop(backend: backend, tools: .builtin(workspace: t.workspace, approver: DenyAll()), config: config)
        #expect(await loop.run("read big.txt") { _ in }.stats.compactions == 0)
    }
}
