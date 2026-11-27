import MLX

/// Keys and values for one attention layer, kept between forward calls.
///
/// Without a cache, generating token n reprocesses all n-1 earlier tokens.
/// With it, each step computes K and V for the new tokens only and attends
/// over the stored ones: attention still reads everything, but the projections
/// and MLPs run once per token.
///
/// Storage is preallocated in blocks of `step` positions and grown by
/// concatenation, so most steps write into existing memory. The layout and
/// growth rule mirror mlx-lm's `KVCache` exactly: identical shapes reach the
/// attention kernel, so results stay bit-identical to the oracle.
///
///     keys:  [B, kvHeads, capacity, headDim]
///             ├── 0..<offset ──┤── unused ──┤
public final class KVCache {
    public static let step = 256

    /// Positions filled. The next token is written at this index, and it is
    /// also that token's RoPE position.
    public private(set) var offset = 0
    private var keys: MLXArray?
    private var values: MLXArray?

    public init() {}

    /// Positions allocated (filled or not).
    public var capacity: Int { keys?.dim(2) ?? 0 }

    /// Bytes allocated for K and V.
    public var byteCount: Int { (keys?.nbytes ?? 0) + (values?.nbytes ?? 0) }

    /// The stored buffers, e.g. to evaluate them after a prefill.
    var stored: [MLXArray] { [keys, values].compactMap { $0 } }

    /// Appends `newKeys` / `newValues` ([B, kvHeads, L, headDim]) and returns
    /// every position stored so far, including the new ones.
    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        let previous = offset
        let added = newKeys.dim(2)

        if keys == nil || previous + added > capacity {
            // Grow by enough whole blocks for the new tokens.
            let blocks = (Self.step + added - 1) / Self.step
            func block(like a: MLXArray) -> MLXArray {
                MLXArray.zeros([a.dim(0), a.dim(1), blocks * Self.step, a.dim(3)], dtype: a.dtype)
            }
            if var k = keys, var v = values {
                // Drop the unused tail before growing, so it isn't carried
                // into the bigger buffer. This only saves memory: positions
                // past `previous` are never read, because every read is the
                // view `..<offset` and every position in it is written first.
                if previous % Self.step != 0 {
                    k = k[.ellipsis, ..<previous, 0...]
                    v = v[.ellipsis, ..<previous, 0...]
                }
                keys = concatenated([k, block(like: newKeys)], axis: 2)
                values = concatenated([v, block(like: newValues)], axis: 2)
            } else {
                keys = block(like: newKeys)
                values = block(like: newValues)
            }
        }

        offset += added
        keys![.ellipsis, previous..<offset, 0...] = newKeys
        values![.ellipsis, previous..<offset, 0...] = newValues
        return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...])
    }

    /// Forgets the last `n` positions; returns how many were forgotten.
    ///
    /// Nothing is freed or zeroed: the offset moves back and the next update
    /// overwrites. This is what makes prefix reuse cheap (performance track
    /// item 1): keep the shared prefix, trim the rest, prefill only the delta.
    @discardableResult
    public func trim(_ n: Int) -> Int {
        let removed = min(max(n, 0), offset)
        offset -= removed
        return removed
    }
}

extension Array where Element == KVCache {
    /// One empty cache per layer.
    public static func make(for config: ModelConfig) -> [KVCache] {
        (0..<config.numHiddenLayers).map { _ in KVCache() }
    }

    /// Positions filled (equal across layers).
    public var offset: Int { first?.offset ?? 0 }

    public var byteCount: Int { map(\.byteCount).reduce(0, +) }

    @discardableResult
    public func trim(_ n: Int) -> Int { map { $0.trim(n) }.first ?? 0 }
}
