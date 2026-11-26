import Foundation

/// The fields of a Qwen3 `config.json` that the forward pass needs.
/// Unknown fields are ignored; a missing required field is a load error.
public struct ModelConfig: Codable, Sendable, Equatable {
    public struct Quantization: Codable, Sendable, Equatable {
        /// Weights are quantized in groups of this many values along the input dimension.
        public var groupSize: Int
        public var bits: Int

        enum CodingKeys: String, CodingKey {
            case groupSize = "group_size"
            case bits
        }
    }

    public var modelType: String
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var intermediateSize: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var vocabSize: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var tieWordEmbeddings: Bool
    public var maxPositionEmbeddings: Int
    public var quantization: Quantization

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
        case maxPositionEmbeddings = "max_position_embeddings"
        case quantization
    }

    /// Grouped-query attention: this many query heads share each key/value head.
    public var queriesPerKVHead: Int { numAttentionHeads / numKeyValueHeads }

    /// Bytes of bf16 K and V stored per token, across all layers.
    public var kvBytesPerToken: Int { numHiddenLayers * 2 * numKeyValueHeads * headDim * 2 }

    public static func load(from directory: URL) throws -> ModelConfig {
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        let config = try JSONDecoder().decode(ModelConfig.self, from: data)
        try config.validate()
        return config
    }

    /// Reject configs this implementation would silently get wrong.
    func validate() throws {
        func require(_ ok: Bool, _ message: String) throws {
            if !ok { throw LoadError.unsupportedConfig(message) }
        }
        try require(modelType == "qwen3", "model_type \(modelType); only qwen3 is implemented")
        try require(tieWordEmbeddings, "untied lm_head is not implemented")
        try require(numAttentionHeads % numKeyValueHeads == 0, "heads not divisible by KV heads")
        try require([2, 3, 4, 5, 6, 8].contains(quantization.bits), "\(quantization.bits)-bit")
        try require(hiddenSize % quantization.groupSize == 0, "hidden size vs group size")
    }
}

public enum LoadError: Error, CustomStringConvertible {
    case unsupportedConfig(String)
    case missingWeights([String])
    case unexpectedWeights([String])
    case wrongShape(name: String, expected: [Int], actual: [Int])
    case tokenizer(String)

    public var description: String {
        switch self {
        case .unsupportedConfig(let m): "unsupported config: \(m)"
        case .missingWeights(let k): "missing \(k.count) weights, e.g. \(k.prefix(3))"
        case .unexpectedWeights(let k): "\(k.count) unused weights, e.g. \(k.prefix(3))"
        case .wrongShape(let n, let e, let a): "\(n): expected shape \(e), got \(a)"
        case .tokenizer(let m): "tokenizer: \(m)"
        }
    }
}
