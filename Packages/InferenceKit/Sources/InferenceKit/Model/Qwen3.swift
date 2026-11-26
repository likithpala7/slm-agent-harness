import Foundation
import MLX

/// The Qwen3 forward pass, written as plain functions over the loaded weights.
///
///     tokens ─ embed ─┬─ block × N ─ norm ─ output projection ─ logits
///                     │
///     block:  h = x + attention(norm(x))
///             out = h + mlp(norm(h))
///
/// Shapes: B = batch, L = tokens in this call, H = hidden size, V = vocab.
/// No KV cache yet: every call reprocesses the whole sequence (unit 3 adds it).
public struct Qwen3Model: @unchecked Sendable {
    public let config: ModelConfig
    public let weights: ModelWeights

    public init(config: ModelConfig, weights: ModelWeights) {
        self.config = config
        self.weights = weights
    }

    public static func load(from directory: URL) throws -> Qwen3Model {
        let config = try ModelConfig.load(from: directory)
        return Qwen3Model(config: config, weights: try .load(from: directory, config: config))
    }

    /// `tokens`: [B, L] integer IDs. Returns logits [B, L, V], one row per position:
    /// row `i` scores every possible token to come after position `i`.
    public func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        var h = embed(tokens)  // [B, L, H]

        // Causal: position i may attend to positions 0...i only. A single new
        // token may attend to everything, so it needs no mask.
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = tokens.dim(1) > 1 ? .causal : .none
        for layer in weights.layers {
            h = h + attention(rmsNorm(h, layer.inputNorm), layer, mask)
            h = h + mlp(rmsNorm(h, layer.postAttentionNorm), layer)
        }
        h = rmsNorm(h, weights.finalNorm)

        // Tied embeddings: the same matrix maps IDs -> vectors on the way in
        // and vectors -> scores per ID on the way out.
        return linear(h, weights.embedTokens)  // [B, L, V]
    }

    // MARK: - Pieces

    /// Look up rows, then dequantize only those rows: [B, L] -> [B, L, H].
    func embed(_ tokens: MLXArray) -> MLXArray {
        let e = weights.embedTokens
        let q = config.quantization
        return dequantized(
            e.weight.take(tokens, axis: 0),
            scales: e.scales.take(tokens, axis: 0),
            biases: e.biases.take(tokens, axis: 0),
            groupSize: q.groupSize, bits: q.bits)
    }

    /// `x @ W.T` with `W` still packed: the kernel dequantizes as it multiplies,
    /// so the full bf16 matrix never exists in memory.
    func linear(_ x: MLXArray, _ w: QuantizedWeight) -> MLXArray {
        let q = config.quantization
        return quantizedMatmul(
            x, w.weight, scales: w.scales, biases: w.biases,
            transpose: true, groupSize: q.groupSize, bits: q.bits)
    }

    /// `x / rms(x) * weight` over the last axis.
    func rmsNorm(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: config.rmsNormEps)
    }

    func attention(
        _ x: MLXArray, _ l: LayerWeights, _ mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        let c = config

        // Project, then split the last axis into heads: [B, L, heads, headDim].
        var q = linear(x, l.qProj).reshaped([B, L, c.numAttentionHeads, c.headDim])
        var k = linear(x, l.kProj).reshaped([B, L, c.numKeyValueHeads, c.headDim])
        let v = linear(x, l.vProj).reshaped([B, L, c.numKeyValueHeads, c.headDim])

        // Qwen3 normalizes each head of q and k (new vs Qwen2; keeps logits stable).
        // Then heads move before positions: [B, heads, L, headDim].
        q = rmsNorm(q, l.qNorm).transposed(0, 2, 1, 3)
        k = rmsNorm(k, l.kNorm).transposed(0, 2, 1, 3)

        // Rotate q and k by an angle that grows with position, so q·k depends on
        // the distance between tokens. Offset 0: these are positions 0..<L.
        q = rope(q, offset: 0)
        k = rope(k, offset: 0)

        // softmax(q·kᵀ · scale + mask) · v. Each K/V head serves
        // `queriesPerKVHead` query heads (GQA); the kernel handles the sharing.
        let out = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v.transposed(0, 2, 1, 3),
            scale: attentionScale, mask: mask)

        // Back to [B, L, heads * headDim], then mix heads.
        return linear(out.transposed(0, 2, 1, 3).reshaped([B, L, -1]), l.oProj)
    }

    func rope(_ x: MLXArray, offset: Int) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: config.headDim, traditional: false,
            base: config.ropeTheta, scale: 1, offset: offset)
    }

    /// 1/sqrt(headDim), computed in Double and rounded once, as Python does.
    var attentionScale: Float { Float(1 / Double(config.headDim).squareRoot()) }

    /// SwiGLU: down(silu(gate(x)) * up(x)). `gate` decides how much of `up` passes.
    func mlp(_ x: MLXArray, _ l: LayerWeights) -> MLXArray {
        let gate = linear(x, l.gateProj)
        return linear(gate * sigmoid(gate) * linear(x, l.upProj), l.downProj)
    }
}
