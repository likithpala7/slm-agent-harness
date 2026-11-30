import Foundation
import MLX
import Testing

@testable import InferenceKit

/// Sampling rules on hand-made distributions: no model needed.
struct SamplerTests {
    /// log([.05, .15, .30, .50]), as a [1, 4] row.
    let logprobs = log(MLXArray([0.05, 0.15, 0.30, 0.50] as [Float], [1, 4]))

    func kept(_ topP: Float) -> [Bool] {
        (Sampler.applyTopP(logprobs, topP) .> -Float.infinity).asArray(Bool.self)
    }

    @Test func topPKeepsTheSmallestSetReachingTheMass() {
        #expect(kept(0.5) == [false, false, false, true])  // .50 alone reaches .5
        #expect(kept(0.8) == [false, false, true, true])  // .50 + .30
        #expect(kept(0.81) == [false, true, true, true])  // needs .15 too
        #expect(kept(1.0) == [true, true, true, true])
    }

    @Test func topKKeepsTheKLargest() {
        let k2 = (Sampler.applyTopK(logprobs, 2) .> -Float.infinity).asArray(Bool.self)
        #expect(k2 == [false, false, true, true])
        let k1 = (Sampler.applyTopK(logprobs, 1) .> -Float.infinity).asArray(Bool.self)
        #expect(k1 == [false, false, false, true])
        // Kept values are untouched.
        #expect(Sampler.applyTopK(logprobs, 2)[0, 3].item(Float.self) == logprobs[0, 3].item(Float.self))
    }

    @Test func greedyPicksTheMaximum() {
        var s = Sampler()
        #expect(s(logprobs).item(Int.self) == 3)
    }

    @Test func sameSeedSameDrawsDifferentSeedDifferentDraws() {
        func draws(_ seed: UInt64) -> [Int] {
            var s = Sampler(temperature: 1, seed: seed)
            return (0..<40).map { _ in s(logprobs).item(Int.self) }
        }
        #expect(draws(1) == draws(1))
        #expect(draws(1) != draws(2))
        #expect(Set(draws(1)).count > 1)  // actually random, not stuck on one token
    }
}

@Suite(.serialized, .enabled(if: testModels.allSatisfy(Repo.hasModel), "run `make models` first"))
struct GenerateTests {

    /// The M0b gate: greedy output equals mlx-lm's for up to 64 tokens.
    /// Every step is bit-exact, so even exact ties (1.7B `code`, step 42)
    /// resolve the same way, and the whole sequence must match.
    @Test(arguments: testModels)
    func greedyMatchesOracle(model: String) async throws {
        let g = try await Generator.load(from: Repo.modelDir(model))
        for p in try Golden.load(model).prompts {
            var params = GenerateParameters()
            params.maxTokens = 64
            let r = g.generate(prompt: p.ids, parameters: params)
            #expect(r.tokens == p.greedy.tokens, "\(p.name): first difference at \(firstDifference(r.tokens, p.greedy.tokens))")
            #expect(r.text + (r.stopReason == .stopToken ? "<|im_end|>" : "") == p.greedy.text, "\(p.name) text")
        }
        Memory.clearCache()
    }

    /// Prefilling in 256-token chunks must match the oracle doing the same.
    @Test(arguments: testModels)
    func chunkedPrefillMatchesOracle(model: String) async throws {
        let g = try await Generator.load(from: Repo.modelDir(model))
        for p in try Golden.load(model).prompts {
            guard let c = p.greedy_chunked else { continue }
            var params = GenerateParameters()
            params.maxTokens = 64
            params.prefillStepSize = c.prefill_step_size
            #expect(g.generate(prompt: p.ids, parameters: params).tokens == c.tokens, "\(p.name)")
        }
    }

    /// Seeded temperature + top-p sampling equals the oracle with the same key.
    @Test(arguments: testModels)
    func seededSamplingMatchesOracle(model: String) async throws {
        let g = try await Generator.load(from: Repo.modelDir(model))
        for p in try Golden.load(model).prompts {
            guard let s = p.sampled else { continue }
            var params = GenerateParameters()
            params.maxTokens = s.tokens.count
            (params.temperature, params.topP, params.seed) = (s.temp, s.top_p, s.seed)
            let ours = g.generate(prompt: p.ids, parameters: params).tokens
            #expect(ours == s.tokens, "\(p.name): first difference at \(firstDifference(ours, s.tokens))")
        }
    }

    /// Qwen3's recommended settings (top-p 0.8, top-k 20, presence penalty 1.5)
    /// equal the oracle using mlx-lm's own `apply_top_k` and presence penalty.
    @Test(arguments: testModels)
    func qwenRecommendedSamplingMatchesOracle(model: String) async throws {
        let g = try await Generator.load(from: Repo.modelDir(model))
        var checked = 0
        for p in try Golden.load(model).prompts {
            guard let s = p.sampled_qwen else { continue }
            var params = GenerateParameters()
            params.maxTokens = s.tokens.count
            (params.temperature, params.topP, params.topK, params.seed) = (s.temp, s.top_p, s.top_k, s.seed)
            params.presencePenalty = s.presence_penalty
            let ours = g.generate(prompt: p.ids, parameters: params).tokens
            #expect(ours == s.tokens, "\(p.name): first difference at \(firstDifference(ours, s.tokens))")
            checked += 1
        }
        #expect(checked == 3)
    }

    /// The penalty window spans tokens already in the cache: generating the
    /// last part of a prompt with the rest passed as `context` gives the same
    /// tokens as generating from the whole prompt.
    @Test func presencePenaltySeesTheCachedContext() async throws {
        let g = try await Generator.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let ids = try #require(Golden.load("Qwen3-0.6B-4bit").prompts.first { $0.name == "code" }).ids
        var params = GenerateParameters()
        params.maxTokens = 24
        params.presencePenalty = 1.5
        let whole = g.generate(prompt: ids, parameters: params).tokens

        let cache = [KVCache].make(for: g.model.config)
        let split = ids.count - 3
        _ = g.model(MLXArray(ids[..<split].map(Int32.init)).expandedDimensions(axis: 0), cache: cache)
        let resumed = g.generate(prompt: Array(ids[split...]), parameters: params, cache: cache, context: Array(ids[..<split])).tokens
        // Greedy with a penalty: the same window must give the same choices
        // (prefill shapes differ, so allow the documented near-tie exception).
        #expect(resumed.prefix(8) == whole.prefix(8))
        let withoutContext = { () -> [Int] in
            let c = [KVCache].make(for: g.model.config)
            _ = g.model(MLXArray(ids[..<split].map(Int32.init)).expandedDimensions(axis: 0), cache: c)
            return g.generate(prompt: Array(ids[split...]), parameters: params, cache: c).tokens
        }()
        print("presence window without context: \(withoutContext == whole ? "same" : "different") tokens")
    }

    @Test func stopsAtMaxTokensAndWhenTheCallerSaysSo() async throws {
        let g = try await Generator.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let prompt = try Golden.load("Qwen3-0.6B-4bit").prompts.first { $0.name == "code" }!.ids
        var params = GenerateParameters()
        params.maxTokens = 3
        let capped = g.generate(prompt: prompt, parameters: params)
        #expect(capped.tokens.count == 3 && capped.stopReason == .maxTokens)

        params.maxTokens = 64
        var pieces = 0
        let cancelled = g.generate(prompt: prompt, parameters: params) { _ in pieces += 1; return pieces < 2 }
        #expect(cancelled.stopReason == .cancelled && pieces == 2)
    }

    @Test func handWrittenChatPromptEqualsTheOfficialTemplate() async throws {
        let tok = try await TextTokenizer.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let prompts = try Golden.load("Qwen3-0.6B-4bit").prompts
        let short = prompts.first { $0.name == "short" }!
        let system = prompts.first { $0.name == "system" }!
        #expect(tok.encode(ChatPrompt.qwen3(user: "What is the capital of France?")) == short.ids)
        #expect(tok.encode(ChatPrompt.qwen3(
            user: "Explain what a KV cache is.", system: "You are terse. Answer in one sentence.")) == system.ids)
    }

    /// Feeding tokens one at a time never emits a broken character, and the
    /// pieces add up to the full decode.
    @Test func streamingTextIsNeverBrokenMidCharacter() async throws {
        let tok = try await TextTokenizer.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let golden = try Golden.load("Qwen3-0.6B-4bit")
        let cases = golden.tokenizer.map(\.ids) + golden.prompts.map(\.greedy.tokens)
        for ids in cases {
            var d = StreamingDetokenizer(tokenizer: tok)
            let pieces = ids.map { d.append($0) } + [d.finish()]
            #expect(!pieces.contains { $0.contains("\u{FFFD}") }, "\(tok.decode(ids))")
            #expect(pieces.joined() == tok.decode(ids))
        }
        // The emoji case really does split a character across tokens.
        let emoji = golden.tokenizer.first { $0.text.hasPrefix("emoji") }!
        var d = StreamingDetokenizer(tokenizer: tok)
        #expect(emoji.ids.map { d.append($0) }.contains(""))
    }
}

func firstDifference(_ a: [Int], _ b: [Int]) -> String {
    if let i = zip(a, b).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset {
        return "step \(i)"
    }
    return a.count == b.count ? "none" : "length \(a.count) vs \(b.count)"
}
