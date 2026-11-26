import Foundation
import Testing

@testable import InferenceKit

@Suite(.enabled(if: testModels.allSatisfy(Repo.hasModel), "run `make models` first"))
struct LoadingTests {

    @Test(arguments: testModels)
    func configParses(model: String) throws {
        let c = try ModelConfig.load(from: Repo.modelDir(model))
        #expect(c.modelType == "qwen3")
        #expect(c.quantization == .init(groupSize: 64, bits: 4))
        #expect(c.queriesPerKVHead == 2)  // 16/8 for 0.6B and 1.7B
    }

    @Test func kvCacheSizeMatchesThePlan() throws {
        let c = try ModelConfig.load(from: Repo.modelDir("Qwen3-1.7B-4bit"))
        #expect(c.kvBytesPerToken == 114_688)  // 28 layers * K,V * 8 heads * 128 * bf16
    }

    /// Every tensor in the file is used, every expected tensor is present,
    /// and every shape agrees with the config.
    @Test(arguments: testModels)
    func weightsMatchConfig(model: String) throws {
        let dir = Repo.modelDir(model)
        let c = try ModelConfig.load(from: dir)
        let w = try ModelWeights.load(from: dir, config: c)
        #expect(w.layers.count == c.numHiddenLayers)

        // Must agree with the size recorded in the safetensors index.
        let index = try JSONSerialization.jsonObject(
            with: Data(contentsOf: dir.appending(path: "model.safetensors.index.json"))) as! [String: Any]
        let total = (index["metadata"] as! [String: Any])["total_size"] as! Int
        #expect(w.byteCount == total)
    }

    @Test func extraTensorIsRejected() throws {
        // A config with one fewer layer leaves layer 27's tensors unused.
        var c = try ModelConfig.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        c.numHiddenLayers -= 1
        #expect(throws: LoadError.self) {
            try ModelWeights.load(from: Repo.modelDir("Qwen3-0.6B-4bit"), config: c)
        }
    }

    @Test(arguments: testModels)
    func tokenizerMatchesOracle(model: String) async throws {
        let tok = try await TextTokenizer.load(from: Repo.modelDir(model))
        let golden = try Golden.load(model)

        for c in golden.tokenizer {
            #expect(tok.encode(c.text) == c.ids, "encode \(c.text.debugDescription)")
            #expect(tok.decode(c.ids) == c.text, "decode \(c.text.debugDescription)")
        }
        // Rendered chat prompts contain special tokens; re-encoding the decoded
        // text must give back the exact IDs the oracle's template produced.
        for p in golden.prompts {
            #expect(tok.encode(tok.decode(p.ids)) == p.ids, "prompt \(p.name)")
        }
        #expect(tok.stopTokenIds == [151645, 151643])
    }
}
