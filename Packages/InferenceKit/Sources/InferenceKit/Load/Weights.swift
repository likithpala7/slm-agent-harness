import Foundation
import MLX

/// One affine-quantized matrix, as stored by mlx-lm.
///
/// A logical `[out, in]` bf16 matrix becomes:
/// - `weight`: `[out, in * bits / 32]` uint32, so 8 four-bit values per word
/// - `scales`, `biases`: `[out, in / groupSize]` bf16, one pair per group
///
/// Each value dequantizes as `scale * q + bias` for its group.
public struct QuantizedWeight: @unchecked Sendable {
    public let weight: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray
}

public struct LayerWeights: @unchecked Sendable {
    public let inputNorm: MLXArray  // [hidden]
    public let postAttentionNorm: MLXArray  // [hidden]
    public let qProj, kProj, vProj, oProj: QuantizedWeight
    public let qNorm, kNorm: MLXArray  // [headDim], applied per head
    public let gateProj, upProj, downProj: QuantizedWeight
}

/// Every tensor the Qwen3 forward pass reads, checked against the config.
public struct ModelWeights: @unchecked Sendable {
    /// Also the output projection, because embeddings are tied.
    public let embedTokens: QuantizedWeight
    public let layers: [LayerWeights]
    public let finalNorm: MLXArray

    /// Loads all `*.safetensors` files in `directory`.
    ///
    /// MLX loads lazily: this reads headers and maps the files, and the bytes
    /// reach memory on first use. Fails if any expected tensor is missing,
    /// any file tensor is left unused, or any shape disagrees with `config`.
    public static func load(from directory: URL, config: ModelConfig) throws -> ModelWeights {
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil
        ).filter { $0.pathExtension == "safetensors" }.sorted { $0.path < $1.path }

        var arrays: [String: MLXArray] = [:]
        for file in files {
            arrays.merge(try loadArrays(url: file)) { first, _ in first }
        }
        var reader = Reader(arrays: arrays, config: config)

        let h = config.hiddenSize
        let qOut = config.numAttentionHeads * config.headDim
        let kvOut = config.numKeyValueHeads * config.headDim
        let ffn = config.intermediateSize

        let embed = try reader.quantized("model.embed_tokens", out: config.vocabSize, in: h)
        var layers: [LayerWeights] = []
        for i in 0..<config.numHiddenLayers {
            let p = "model.layers.\(i)"
            layers.append(LayerWeights(
                inputNorm: try reader.dense("\(p).input_layernorm.weight", [h]),
                postAttentionNorm: try reader.dense("\(p).post_attention_layernorm.weight", [h]),
                qProj: try reader.quantized("\(p).self_attn.q_proj", out: qOut, in: h),
                kProj: try reader.quantized("\(p).self_attn.k_proj", out: kvOut, in: h),
                vProj: try reader.quantized("\(p).self_attn.v_proj", out: kvOut, in: h),
                oProj: try reader.quantized("\(p).self_attn.o_proj", out: h, in: qOut),
                qNorm: try reader.dense("\(p).self_attn.q_norm.weight", [config.headDim]),
                kNorm: try reader.dense("\(p).self_attn.k_norm.weight", [config.headDim]),
                gateProj: try reader.quantized("\(p).mlp.gate_proj", out: ffn, in: h),
                upProj: try reader.quantized("\(p).mlp.up_proj", out: ffn, in: h),
                downProj: try reader.quantized("\(p).mlp.down_proj", out: h, in: ffn)))
        }
        let norm = try reader.dense("model.norm.weight", [h])
        try reader.finish()
        return ModelWeights(embedTokens: embed, layers: layers, finalNorm: norm)
    }

    /// Bytes the weights occupy once read: the number to compare with free memory.
    public var byteCount: Int {
        func q(_ w: QuantizedWeight) -> Int { w.weight.nbytes + w.scales.nbytes + w.biases.nbytes }
        var total = q(embedTokens) + finalNorm.nbytes
        for l in layers {
            total += [l.qProj, l.kProj, l.vProj, l.oProj, l.gateProj, l.upProj, l.downProj]
                .map(q).reduce(0, +)
            total += l.inputNorm.nbytes + l.postAttentionNorm.nbytes + l.qNorm.nbytes + l.kNorm.nbytes
        }
        return total
    }
}

/// Takes tensors out of the loaded dictionary one by one, checking each shape,
/// so that whatever is left at the end is a weight we didn't expect.
private struct Reader {
    var arrays: [String: MLXArray]
    let config: ModelConfig
    var missing: [String] = []

    mutating func take(_ name: String, _ shape: [Int]) throws -> MLXArray {
        guard let a = arrays.removeValue(forKey: name) else {
            missing.append(name)
            return MLXArray(0)  // placeholder; finish() reports every missing name
        }
        guard a.shape == shape else {
            throw LoadError.wrongShape(name: name, expected: shape, actual: a.shape)
        }
        return a
    }

    mutating func dense(_ name: String, _ shape: [Int]) throws -> MLXArray {
        try take(name, shape)
    }

    mutating func quantized(_ prefix: String, out: Int, in inDim: Int) throws -> QuantizedWeight {
        let q = config.quantization
        let packedWidth = inDim * q.bits / 32
        let groups = inDim / q.groupSize
        return QuantizedWeight(
            weight: try take("\(prefix).weight", [out, packedWidth]),
            scales: try take("\(prefix).scales", [out, groups]),
            biases: try take("\(prefix).biases", [out, groups]))
    }

    func finish() throws {
        if !missing.isEmpty { throw LoadError.missingWeights(missing) }
        if !arrays.isEmpty { throw LoadError.unexpectedWeights(arrays.keys.sorted()) }
    }
}
