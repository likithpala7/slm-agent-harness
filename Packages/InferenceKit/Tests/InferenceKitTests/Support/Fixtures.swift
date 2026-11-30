import Foundation

/// Paths and golden data shared by the model tests.
///
/// Tests that need weights are skipped, not failed, when `models/` is absent:
/// run `make models` (and `make fixtures` after changing the oracle).
enum Repo {
    static let root = URL(filePath: #filePath)
        .deletingLastPathComponent()  // Support
        .deletingLastPathComponent()  // InferenceKitTests
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // InferenceKit
        .deletingLastPathComponent()  // Packages
        .deletingLastPathComponent()

    static func modelDir(_ name: String) -> URL { root.appending(path: "models/\(name)") }

    static func hasModel(_ name: String) -> Bool {
        FileManager.default.fileExists(atPath: modelDir(name).appending(path: "config.json").path)
    }
}

/// The models the golden tests run against, smallest first.
let testModels = ["Qwen3-0.6B-4bit", "Qwen3-1.7B-4bit"]

/// Mirrors the JSON written by `oracle/make_fixtures.py`.
struct Golden: Decodable {
    struct Meta: Decodable { let repo, revision, mlx: String }
    struct TokenizerCase: Decodable { let text: String; let ids: [Int] }
    struct TopK: Decodable { let ids: [Int]; let values: [Float] }
    struct Forward: Decodable {
        let first_position, last_position: TopK
        let last_mean, last_std: Float
        /// Prefill all but the last token, then the last token alone.
        let cached_last: TopK
        let cached_last_mean: Float
    }
    struct Greedy: Decodable { let tokens: [Int]; let top2_margins: [Float]; let text: String }
    struct Chunked: Decodable { let prefill_step_size: Int; let tokens: [Int] }
    struct Sampled: Decodable { let temp, top_p: Float; let seed: UInt64; let tokens: [Int] }
    struct SampledQwen: Decodable {
        let temp, top_p, presence_penalty: Float
        let top_k: Int
        let seed: UInt64
        let tokens: [Int]
    }
    struct Prompt: Decodable {
        let name: String
        let ids: [Int]
        let forward: Forward
        let greedy: Greedy
        let greedy_chunked: Chunked?
        let sampled: Sampled?
        /// Qwen3's recommended settings: top-p, top-k, presence penalty.
        let sampled_qwen: SampledQwen?
    }

    let meta: Meta
    let tokenizer: [TokenizerCase]
    let prompts: [Prompt]

    static func load(_ model: String) throws -> Golden {
        let url = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "Fixtures/\(model).json")
        return try JSONDecoder().decode(Golden.self, from: Data(contentsOf: url))
    }
}
