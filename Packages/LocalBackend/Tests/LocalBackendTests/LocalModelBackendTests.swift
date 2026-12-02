import AgentKit
import Foundation
import InferenceKit
import MLX
import Testing

@testable import LocalBackend

enum Repo {
    static let root = URL(filePath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    static let model = root.appending(path: "models/Qwen3-0.6B-4bit")
    static var hasModel: Bool { FileManager.default.fileExists(atPath: model.appending(path: "config.json").path) }
}

/// One copy of the weights for all tests.
actor Models {
    static let shared = Models()
    private var generator: Generator?
    func load() async throws -> Generator {
        if let generator { return generator }
        let g = try await Generator.load(from: Repo.model)
        generator = g
        return g
    }
    func backend() async throws -> LocalModelBackend { try LocalModelBackend(generator: try await load(), name: "test") }
}

func collect(_ stream: AsyncThrowingStream<BackendEvent, Error>) async throws -> ([String], Completion) {
    var pieces: [String] = []
    var done: Completion?
    for try await event in stream {
        switch event {
        case .text(let t): pieces.append(t)
        case .done(let c): done = c
        }
    }
    return (pieces, try #require(done))
}

@Suite(.serialized, .enabled(if: Repo.hasModel))
struct LocalModelBackendTests {
    /// The end-to-end check unit 06 left open: our renderer plus our encoding
    /// gives exactly the token IDs of the official chat template.
    @Test func promptTokensMatchTheOfficialTemplate() async throws {
        let backend = try await Models.shared.backend()
        let url = Repo.root.appending(path: "Packages/AgentKit/Tests/AgentKitTests/Fixtures/qwen3-chat.json")
        let root = try JSONValue.parse(String(contentsOf: url, encoding: .utf8))
        let tools = root["tools"]!.arrayValue!.map { t in
            ToolSchema(name: t["function"]!["name"]!.stringValue!, description: t["function"]!["description"]!.stringValue!,
                       parameters: t["function"]!["parameters"]!)
        }
        var checked = 0
        for c in root["cases"]!.arrayValue! where c["expect"] == "equal" && c["literal_specials"] == false {
            var t = Transcript(system: c["system"]!.stringValue, tools: c["tools"] == true ? tools : [], thinking: c["thinking"] == true)
            for m in c["messages"]!.arrayValue! {
                switch m["role"]!.stringValue! {
                case "user": t.append(.user(m["content"]!.stringValue!))
                case "assistant":
                    t.append(.assistant(AssistantTurn(
                        reasoning: m["reasoning"]!.stringValue, content: m["content"]!.stringValue!,
                        toolCalls: m["tool_calls"]!.arrayValue!.map { ToolCall(name: $0["name"]!.stringValue!, arguments: $0["arguments"]!) })))
                default: t.append(.toolResults(m["contents"]!.arrayValue!.map { $0.stringValue! }))
                }
            }
            let expected = c["ids"]!.arrayValue!.map { $0.intValue! }
            let ours = try backend.promptTokens(for: t, generationPrompt: c["generation_prompt"] == true)
            #expect(ours == expected, "\(c["name"]!.stringValue!)")
            checked += 1
        }
        #expect(checked == 8)
    }

    func agentTranscript() -> Transcript {
        var t = Transcript(system: AgentPrompt.system(workspace: "~/project"), tools: AgentPrompt.builtinTools)
        t.append(.user("Show me notes.txt"))
        return t
    }

    /// The point of the append-only design: the second step computes only
    /// what's new (end of reply, tool result, generation prompt).
    @Test func nextAgentStepReusesTheWholeCache() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 200
        var t = agentTranscript()
        let (pieces, first) = try await collect(backend.complete(t, options: options))
        #expect(first.finish == .endOfTurn)
        #expect(pieces.joined() == first.raw)
        #expect(first.usage.reusedPromptTokens == 0)

        t.append(.assistant(ToolCallParser.parse(first.raw, tools: AgentPrompt.builtinTools).turn))
        t.append(.toolResults(["buy milk\ncall Bob"]))
        let (_, second) = try await collect(backend.complete(t, options: options))
        // Everything up to and including the reply's last token was already cached.
        #expect(second.usage.reusedPromptTokens == first.usage.promptTokens + first.usage.generatedTokens)
        #expect(second.usage.promptTokens - second.usage.reusedPromptTokens < 40)
        #expect(backend.cachedTokenCount == second.usage.promptTokens + second.usage.generatedTokens)
    }

    /// Official history (the agent default): the latest reply loses its empty
    /// think block, so reuse stops just inside the previous generation prompt.
    /// Everything before it still comes from the cache.
    @Test func officialHistoryReusesAllButTheLatestReply() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 200
        var t = Transcript(system: AgentPrompt.system(workspace: "~/project"), tools: AgentPrompt.builtinTools, history: .official)
        t.append(.user("Show me notes.txt"))
        let (_, first) = try await collect(backend.complete(t, options: options))
        t.append(.assistant(ToolCallParser.parse(first.raw, tools: AgentPrompt.builtinTools).turn))
        t.append(.toolResults(["buy milk\ncall Bob"]))
        let (_, second) = try await collect(backend.complete(t, options: options))
        // Lost: the think block's few tokens, plus the reply re-processed after it.
        #expect(second.usage.reusedPromptTokens < first.usage.promptTokens)
        #expect(second.usage.reusedPromptTokens >= first.usage.promptTokens - 6)
        #expect(second.usage.promptTokens - second.usage.reusedPromptTokens < first.usage.generatedTokens + 40)
    }

    /// The same request twice: everything but the last prompt token is reused,
    /// and the computation is identical, so the reply is too.
    @Test func sameRequestTwiceGivesTheSameReply() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 40
        let (_, a) = try await collect(backend.complete(agentTranscript(), options: options))
        let (_, b) = try await collect(backend.complete(agentTranscript(), options: options))
        #expect(b.usage.reusedPromptTokens == b.usage.promptTokens - 1)
        #expect(a.raw == b.raw)
    }

    /// The model's reply comes back in the next prompt as the IDs it actually
    /// generated, not as a re-encoding of its text. They can differ: the 0.6B
    /// writes `<tool_call>` here as four ordinary tokens ("<", "tool", "_call",
    /// ">"), which re-encoding would turn into the single control token.
    @Test func repliesComeBackAsTheirOwnTokenIDs() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 200
        var t = agentTranscript()
        let (_, first) = try await collect(backend.complete(t, options: options))
        t.append(.assistant(ToolCallParser.parse(first.raw, tools: AgentPrompt.builtinTools).turn))
        t.append(.toolResults(["buy milk\ncall Bob"]))

        let prompt = try backend.promptTokens(for: t)
        let reply = try #require(backend.replyTokens(for: first.raw))
        let start = first.usage.promptTokens
        #expect(Array(prompt[start..<start + reply.count]) == reply)
        // What a backend without the IDs would send instead (recorded, not asserted:
        // whether re-encoding differs depends on what the model wrote).
        let reencoded = try await Models.shared.backend().promptTokens(for: t)
        if reencoded != prompt { print("re-encoding changed the prompt: \(prompt.count) -> \(reencoded.count) tokens") }
    }

    /// Same tokens, two ways of filling the cache: the reused path (one prefill,
    /// then the reply one token at a time, then the rest) and one big prefill.
    /// Different shapes round differently in bf16 (unit 03); measured here up
    /// to 0.375, with the same top token. Python's mlx shows up to 0.625.
    @Test func incrementalCacheMatchesOnePrefillWithinTolerance() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 200
        var t = agentTranscript()
        let (_, first) = try await collect(backend.complete(t, options: options))
        t.append(.assistant(ToolCallParser.parse(first.raw, tools: AgentPrompt.builtinTools).turn))
        t.append(.toolResults(["buy milk\ncall Bob"]))
        let ids = try backend.promptTokens(for: t)
        let model = backend.generator.model
        func batch(_ s: ArraySlice<Int>) -> MLXArray { MLXArray(s.map(Int32.init)).expandedDimensions(axis: 0) }

        let whole = [KVCache].make(for: model.config)
        _ = model(batch(ids[..<(ids.count - 1)]), cache: whole)
        let a = model(batch(ids[(ids.count - 1)...]), cache: whole)[0, -1].asType(.float32)

        let stepwise = [KVCache].make(for: model.config)
        let p1 = first.usage.promptTokens
        let replyEnd = p1 + first.usage.generatedTokens
        _ = model(batch(ids[..<(p1 - 1)]), cache: stepwise)
        for i in (p1 - 1)..<replyEnd { _ = model(batch(ids[i...i]), cache: stepwise) }
        _ = model(batch(ids[replyEnd..<(ids.count - 1)]), cache: stepwise)
        let b = model(batch(ids[(ids.count - 1)...]), cache: stepwise)[0, -1].asType(.float32)

        #expect(argMax(a).item(Int.self) == argMax(b).item(Int.self))
        #expect(abs(a - b).max().item(Float.self) <= Self.acrossShapesLongPrompt)
    }

    /// Unit 03 allowed 0.25 for short prompts; ~730 tokens through 28 layers drift a bit more.
    static let acrossShapesLongPrompt: Float = 0.5

    /// The answer-only turn: the `<tool_call>` token can't be sampled. (It doesn't
    /// stop a model that spells the tag out of ordinary tokens, "<" "tool"
    /// "_call" ">", as the 0.6B does on this very prompt; the loop takes that
    /// reply as text and runs nothing.)
    @Test func forbiddenToolCallTokenIsNeverSampled() async throws {
        let backend = try await Models.shared.backend()
        let id = try #require(backend.generator.tokenizer.id(of: "<tool_call>"))
        #expect(id == CompletionsServerBackend.toolCallTokenID)  // the server backend's fixed ID
        var options = GenerationOptions()
        options.maxTokens = 40
        options.forbidToolCalls = true
        let (_, forced) = try await collect(backend.complete(agentTranscript(), options: options))
        #expect(!(backend.replyTokens(for: forced.raw) ?? []).contains(id))
    }

    /// After the conversation shrinks (context budget, or a new conversation),
    /// the KV cache's storage shrinks with it instead of staying at its peak.
    @Test func cacheMemoryComesBackAfterTheConversationShrinks() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 8
        var long = agentTranscript()
        long.append(.toolResults([String(repeating: "lorem ipsum dolor sit amet ", count: 400)]))  // ~2,400 tokens
        _ = try await collect(backend.complete(long, options: options))
        let peak = backend.cacheCapacity
        #expect(peak >= 2048)  // 2,816 measured
        _ = try await collect(backend.complete(agentTranscript(), options: options))
        #expect(backend.cacheCapacity <= 1024)
        #expect(backend.cacheCapacity >= backend.cachedTokenCount)
    }

    /// Decide-then-force on the real model: scores sum to 1, a tool call beats
    /// answering for "show me a file" (the 0.6B prefers list_dir to read_file
    /// here, as it did in the first prompt experiment), and forcing read_file
    /// gives a valid call to it.
    @Test func scoringAndForcingAToolCall() async throws {
        let backend = try await Models.shared.backend()
        let t = agentTranscript()  // "Show me notes.txt"
        let scores = try await backend.scoreMoves(t, tools: ToolRegistry.builtinNames, separateCache: false)
        #expect(abs(scores.values.reduce(0, +) - 1) < 1e-6)
        #expect(Set(scores.keys) == Set(ToolRegistry.builtinNames + ["answer"]))
        #expect(scores["answer"]! < 0.5)
        #expect(["read_file", "list_dir"].contains(scores.max { $0.value < $1.value }!.key))

        var options = GenerationOptions()
        options.maxTokens = 40
        options.prefix = "<tool_call>\n{\"name\": \"read_file\", \"arguments\":"
        let (pieces, done) = try await collect(backend.complete(t, options: options))
        #expect(done.raw.hasPrefix(options.prefix!) && pieces.first == options.prefix)
        let call = ToolCallParser.parse(done.raw, tools: AgentPrompt.builtinTools).calls.first
        #expect(call?.call?.name == "read_file")
    }

    /// Scoring a different prompt in the second cache leaves the conversation's cache alone.
    @Test func separateScoringCacheKeepsTheConversationCache() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 8
        _ = try await collect(backend.complete(agentTranscript(), options: options))
        let before = backend.cachedTokenCount
        var other = Transcript(system: "You decide the next step.", tools: AgentPrompt.builtinTools)
        other.append(.user("Request: list docs"))
        _ = try await backend.scoreMoves(other, tools: ToolRegistry.builtinNames, separateCache: true)
        #expect(backend.cachedTokenCount == before)
        let (_, again) = try await collect(backend.complete(agentTranscript(), options: options))
        #expect(again.usage.reusedPromptTokens == again.usage.promptTokens - 1)
    }

    @Test func stoppingEarlyLeavesTheBackendUsable() async throws {
        let backend = try await Models.shared.backend()
        var options = GenerationOptions()
        options.maxTokens = 200
        var t = Transcript()
        t.append(.user("Count from 1 to 100, one number per line."))
        var seen = 0
        for try await event in backend.complete(t, options: options) {
            if case .text = event { seen += 1 }
            if seen == 3 { break }  // stop listening
        }
        // The next request waits for the stopped one, then runs normally.
        options.maxTokens = 10
        let (_, next) = try await collect(backend.complete(t, options: options))
        #expect(next.finish == .tokenLimit && next.usage.generatedTokens == 10)
        #expect(next.usage.reusedPromptTokens == next.usage.promptTokens - 1)
    }

    /// Ctrl-C during a long prefill: it stops between chunks (before any token),
    /// the cache keeps the chunks done so far, and the next request continues
    /// from them with the same reply a fresh backend gives.
    @Test func stoppingDuringPrefillKeepsTheCacheExact() async throws {
        let backend = try await Models.shared.backend()
        var t = Transcript()
        let filler = (1...700).map { "Line \($0): the quick brown fox jumps over the lazy dog." }.joined(separator: "\n")
        t.append(.user(filler + "\n\nHow many lines were there?"))
        let promptCount = try backend.promptTokens(for: t).count
        #expect(promptCount > 3 * 2048)  // several prefill chunks

        var options = GenerationOptions()
        options.maxTokens = 12
        let stopped = Task { () -> Int in
            var pieces = 0
            for try await event in backend.complete(t, options: options) { if case .text = event { pieces += 1 } }
            return pieces
        }
        try await Task.sleep(for: .milliseconds(50))
        stopped.cancel()
        #expect(try await stopped.value == 0)  // stopped before the first token
        let kept = backend.cachedTokenCount
        #expect(kept < promptCount - 1)

        let (_, next) = try await collect(backend.complete(t, options: options))
        #expect(next.usage.reusedPromptTokens == kept)  // picks up exactly where the stop left the cache
        let (_, fresh) = try await collect(try await Models.shared.backend().complete(t, options: options))
        #expect(next.raw == fresh.raw)
    }
}
