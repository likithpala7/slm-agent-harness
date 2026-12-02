import Foundation
import MLX

public struct GenerateParameters: Sendable {
    public var maxTokens = 256
    public var temperature: Float = 0
    public var topP: Float = 1
    public var topK = 0
    /// Subtracted from the logit of every distinct token among the last
    /// `presenceContext` tokens (prompt included), before log-probs: mlx-lm's
    /// `make_presence_penalty`. Qwen suggests up to 1.5 against repetition.
    public var presencePenalty: Float = 0
    public var presenceContext = 20
    /// Token IDs that can't be sampled (their logits become -inf), e.g. the
    /// tool-call token during an answer-only turn.
    public var bannedTokens: [Int] = []
    public var seed: UInt64 = 0
    /// Prompt tokens per forward call during prefill. Bounds the peak memory of
    /// attention over a long prompt; mlx-lm's default.
    public var prefillStepSize = 2048

    public init() {}
}

public enum StopReason: String, Sendable {
    case stopToken, maxTokens, cancelled
}

public struct GenerationResult: Sendable {
    /// Every sampled token, including a final stop token if one ended the run.
    public var tokens: [Int] = []
    /// The text of `tokens`, without the stop token.
    public var text = ""
    public var stopReason = StopReason.maxTokens
    public var promptTokens = 0
    /// Start to first sampled token: prefill plus one forward step.
    public var timeToFirstToken: Duration = .zero
    /// First sampled token to last.
    public var decodeTime: Duration = .zero
    public var peakMemoryBytes = 0

    public var prefillTokensPerSecond: Double { Double(promptTokens) / timeToFirstToken.seconds }
    /// Tokens after the first, over the time they took.
    public var decodeTokensPerSecond: Double {
        tokens.count > 1 ? Double(tokens.count - 1) / decodeTime.seconds : 0
    }
}

extension Duration {
    var seconds: Double {
        let (s, atto) = components
        return Double(s) + Double(atto) * 1e-18
    }
}

/// The generate loop:
///
///     prefill:  prompt[0 ..< n-1] in chunks  -> cache only, logits discarded
///     step:     prompt[n-1]      -> logits -> sample t1
///     step:     t1               -> logits -> sample t2   ... until stop
///
/// The last prompt token goes through the same step as generated tokens, so
/// the first sampled token comes from the step path, exactly as in mlx-lm.
/// One `eval` per step: simple to follow. Overlapping steps (`asyncEval`) is
/// performance-track work, measured against this baseline.
public struct Generator: @unchecked Sendable {
    public let model: Qwen3Model
    public let tokenizer: TextTokenizer

    public init(model: Qwen3Model, tokenizer: TextTokenizer) {
        self.model = model
        self.tokenizer = tokenizer
    }

    public static func load(from directory: URL) async throws -> Generator {
        Generator(
            model: try Qwen3Model.load(from: directory),
            tokenizer: try await TextTokenizer.load(from: directory))
    }

    /// Generates a continuation of `prompt` (token IDs).
    ///
    /// `onText` receives each completed piece of text as it's produced; return
    /// false to stop early. `cache` is filled in place, so a caller can keep it
    /// for the next turn; by default a fresh one is used. `context`: tokens
    /// already in `cache` before `prompt`, needed only for the presence
    /// penalty's window (which spans the whole context, not just `prompt`).
    ///
    /// `stop` is checked between prefill chunks, so a long prompt can be
    /// stopped before the first token (`onText` only runs once tokens come).
    /// A stop during prefill returns `.cancelled` with no tokens; `cache` then
    /// holds the chunks done so far (its `offset` says how many).
    @discardableResult
    public func generate(
        prompt: [Int], parameters p: GenerateParameters = .init(),
        cache: [KVCache]? = nil, context: [Int] = [],
        stop: StopFlag? = nil,
        onText: (String) -> Bool = { _ in true }
    ) -> GenerationResult {
        precondition(!prompt.isEmpty, "empty prompt")
        let cache = cache ?? .make(for: model.config)
        var sampler = Sampler(temperature: p.temperature, topP: p.topP, topK: p.topK, seed: p.seed)
        var recent = Array((context + prompt).suffix(p.presenceContext))
        var detokenizer = StreamingDetokenizer(tokenizer: tokenizer)
        var result = GenerationResult(promptTokens: prompt.count)
        let clock = ContinuousClock()
        let start = clock.now
        GPU.resetPeakMemory()

        // Prefill all but the last prompt token, a chunk at a time.
        var rest = prompt[...]
        while rest.count > 1 {
            if stop?.isSet == true {
                result.stopReason = .cancelled
                result.peakMemoryBytes = Memory.peakMemory
                return result
            }
            let n = min(p.prefillStepSize, rest.count - 1)
            _ = model(Self.batch(rest.prefix(n)), cache: cache)
            eval(cache.flatMap(\.state))  // run it now; logits are unused
            Memory.clearCache()  // return the chunk's temporary buffers
            rest = rest.dropFirst(n)
        }

        var input = Self.batch(rest)  // the last prompt token
        while true {
            let penalty = p.presencePenalty == 0 ? nil : (tokens: recent, amount: p.presencePenalty)
            let token = step(input, cache: cache, sampler: &sampler, presencePenalty: penalty, banned: p.bannedTokens)
            if p.presencePenalty != 0 { recent = Array((recent + [token]).suffix(p.presenceContext)) }
            if result.tokens.isEmpty { result.timeToFirstToken = clock.now - start }
            result.tokens.append(token)

            if tokenizer.stopTokenIds.contains(token) {
                result.stopReason = .stopToken
                break
            }
            let piece = detokenizer.append(token)
            result.text += piece
            if !piece.isEmpty && !onText(piece) {
                result.stopReason = .cancelled
                break
            }
            if result.tokens.count >= p.maxTokens {
                result.stopReason = .maxTokens
                break
            }
            input = Self.batch([token][...])
        }
        let tail = detokenizer.finish()
        result.text += tail
        if !tail.isEmpty { _ = onText(tail) }

        result.decodeTime = clock.now - start - result.timeToFirstToken
        result.peakMemoryBytes = Memory.peakMemory
        return result
    }

    /// One forward call on `input` ([1, L]); samples from the last position.
    func step(
        _ input: MLXArray, cache: [KVCache], sampler: inout Sampler, presencePenalty: (tokens: [Int], amount: Float)? = nil,
        banned: [Int] = []
    ) -> Int {
        var logits = model(input, cache: cache)[0..., -1, 0...]  // [1, V]
        if !banned.isEmpty {
            logits[0..., MLXArray(banned.map(Int32.init))] = MLXArray(-Float.infinity).asType(logits.dtype)
        }
        if let (tokens, amount) = presencePenalty, !tokens.isEmpty {
            // Each distinct token once, like mlx-lm's `logits[:, tokens] -= penalty`
            // (a gather and a scatter: repeats get the same single subtraction).
            let idx = MLXArray(tokens.map(Int32.init))
            logits[0..., idx] = logits[0..., idx] - MLXArray(amount).asType(logits.dtype)
        }
        // Log-probabilities in bf16, as mlx-lm computes them. The rounding of
        // this subtraction can turn near-ties into exact ties, which decides
        // greedy picks, so it must match.
        let logprobs = logits - logSumExp(logits, keepDims: true)
        let token = sampler(logprobs)
        eval(token)
        return token.item(Int.self)
    }

    /// Feeds `tokens` into `cache` (after whatever it holds) and returns the
    /// log-probabilities of the next token, float32, shape [V]. No sampling:
    /// for scoring choices (decide-then-force scores answer vs. each tool).
    public func nextTokenLogProbs(after tokens: [Int], cache: [KVCache], prefillStepSize: Int = 2048) -> MLXArray {
        precondition(!tokens.isEmpty, "nothing to feed")
        var rest = tokens[...]
        while rest.count > 1 {
            let n = min(prefillStepSize, rest.count - 1)
            _ = model(Self.batch(rest.prefix(n)), cache: cache)
            eval(cache.flatMap(\.state))
            rest = rest.dropFirst(n)
        }
        let logits = model(Self.batch(rest), cache: cache)[0, -1].asType(.float32)
        let logprobs = logits - logSumExp(logits, keepDims: true)
        eval(logprobs)
        return logprobs
    }

    static func batch(_ ids: ArraySlice<Int>) -> MLXArray {
        MLXArray(ids.map(Int32.init)).expandedDimensions(axis: 0)
    }
}

extension KVCache {
    /// The arrays to evaluate after a prefill chunk.
    var state: [MLXArray] { stored }
}

/// Set from any thread to stop a generation (checked between prefill chunks;
/// during decoding, `onText` returning false does the same).
public final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    public init() {}
    public func set() { lock.withLock { value = true } }
    public var isSet: Bool { lock.withLock { value } }
}
