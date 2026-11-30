import MLX

/// Picks the next token from log-probabilities.
///
/// Matches mlx-lm's `make_sampler` (temperature, top-p, top-k) operation for
/// operation, so seeded runs reproduce the oracle's tokens exactly. One
/// difference by design: the random key belongs to the sampler, not to a
/// global RNG. Same seed, same tokens, no matter what else runs.
public struct Sampler {
    public let temperature: Float
    public let topP: Float
    public let topK: Int
    private var key: MLXArray

    /// `temperature` 0 means greedy. `topP` in (0, 1) enables nucleus
    /// filtering; `topK` > 0 keeps only the k most likely tokens.
    public init(temperature: Float = 0, topP: Float = 1, topK: Int = 0, seed: UInt64 = 0) {
        precondition(temperature >= 0, "temperature must be >= 0")
        precondition(topP > 0 && topP <= 1, "topP must be in (0, 1]")
        precondition(topK >= 0, "topK must be >= 0")
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.key = MLXRandom.key(seed)
    }

    public var isGreedy: Bool { temperature == 0 }

    /// `logprobs`: [1, V]. Returns [1] token IDs (lazy: nothing is computed yet).
    public mutating func callAsFunction(_ logprobs: MLXArray) -> MLXArray {
        // Greedy: the most likely token. On an exact tie, the lowest ID.
        if isGreedy { return argMax(logprobs, axis: -1) }

        // mlx-lm's order: top-p, then top-k.
        var filtered = logprobs
        if topP < 1 { filtered = Self.applyTopP(filtered, topP) }
        if topK > 0 && topK < logprobs.dim(-1) { filtered = Self.applyTopK(filtered, topK) }

        // A fresh subkey per token: the sequence of draws depends only on the seed.
        let (next, sub) = MLXRandom.split(key: key)
        key = next
        // Dividing log-probs by T before sampling: T < 1 sharpens, T > 1 flattens.
        return MLXRandom.categorical(filtered * (1 / temperature), key: sub)
    }

    /// Nucleus filtering: keep the smallest set of most-likely tokens whose
    /// probability adds up to at least `topP`, and set the rest to -inf.
    ///
    ///     sorted ascending:  p = [.05, .15, .30, .50]
    ///     mass strictly above each:  [.95, .80, .50, 0]
    ///     topP .8: drop while mass above >= .8 -> drop 2 -> keep {.30, .50}
    /// Keeps the `k` largest log-probs and sets the rest to -inf.
    /// `argPartition` puts the k smallest of `-logprobs` (the k largest
    /// log-probs) first, in no particular order; everything after them is masked.
    /// Same ops as mlx-lm's `apply_top_k`, so even ties at the k-th place break
    /// the same way.
    static func applyTopK(_ logprobs: MLXArray, _ k: Int) -> MLXArray {
        let rest = argPartition(-logprobs, kth: k - 1, axis: -1)[.ellipsis, k...]
        return putAlong(logprobs, rest, values: MLXArray(-Float.infinity).asType(logprobs.dtype), axis: -1)
    }

    static func applyTopP(_ logprobs: MLXArray, _ topP: Float) -> MLXArray {
        let sortedLogprobs = sorted(logprobs, axis: -1)
        let sortedProbs = exp(sortedLogprobs.asType(.float32))
        let massAbove = cumsum(sortedProbs, axis: -1, reverse: true, inclusive: false)
        let totalMass = massAbove[.ellipsis, ..<1] + sortedProbs[.ellipsis, ..<1]
        let numDropped = (massAbove .>= topP * totalMass).sum(axis: -1, keepDims: true)
        let threshold = takeAlong(sortedLogprobs, numDropped, axis: -1)
        return which(logprobs .< threshold, MLXArray(-Float.infinity), logprobs)
    }
}
