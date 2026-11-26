import Foundation
import MLX
import Testing

@testable import InferenceKit

/// One full forward pass per golden prompt (no cache), compared with the
/// oracle's logits. Serialized so only one model is in memory at a time.
@Suite(.serialized, .enabled(if: testModels.allSatisfy(Repo.hasModel), "run `make models` first"))
struct ForwardTests {

    @Test(arguments: testModels)
    func logitsMatchOracle(model: String) throws {
        let m = try Qwen3Model.load(from: Repo.modelDir(model))
        let golden = try Golden.load(model)

        for p in golden.prompts {
            let logits = m(MLXArray(p.ids.map(Int32.init)).expandedDimensions(axis: 0))[0]
            let first = logits[0].asType(.float32)
            let last = logits[-1].asType(.float32)

            for (row, expected, label) in [
                (first, p.forward.first_position, "first"), (last, p.forward.last_position, "last"),
            ] {
                // The oracle's top-20 IDs, read from our logits.
                let ours = row.take(MLXArray(expected.ids.map(Int32.init))).asArray(Float.self)
                let maxDiff = zip(ours, expected.values).map { abs($0 - $1) }.max()!
                #expect(maxDiff <= Tolerance.logit, "\(p.name) \(label): max diff \(maxDiff)")
                #expect(row.argMax().item(Int.self) == expected.ids[0], "\(p.name) \(label): top-1")
            }

            // Whole-vector statistics catch errors outside the top 20.
            let mean = last.mean().item(Float.self)
            let std = sqrt(variance(last)).item(Float.self)
            #expect(abs(mean - p.forward.last_mean) <= 1e-3, "\(p.name) mean \(mean)")
            #expect(abs(std - p.forward.last_std) <= 1e-3, "\(p.name) std \(std)")
        }
        Memory.clearCache()
    }

    /// Rows of a batch are independent: running two prompts as a batch must
    /// predict the same as running each alone (equal lengths, no padding).
    ///
    /// Not bit-exact: MLX picks matmul kernels by shape, so a batch of 2 rounds
    /// differently from a batch of 1. The oracle shows the same 0.0625 here.
    @Test func batchRowsAreIndependent() throws {
        let m = try Qwen3Model.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let a: [Int32] = [9707, 11, 1879, 0]  // "Hello, world!"
        let b: [Int32] = [785, 6722, 315, 9625]
        let batched = m(MLXArray(a + b, [2, 4]))[1]
        let alone = m(MLXArray(b, [1, 4]))[0]
        let diff = abs(batched - alone).max().item(Float.self)
        #expect(diff <= Tolerance.acrossShapes, "batch diff \(diff)")
        #expect(batched.argMax(axis: -1).asArray(Int32.self) == alone.argMax(axis: -1).asArray(Int32.self))
    }
}

enum Tolerance {
    /// Same MLX core, same shader build flags and same op order as the oracle,
    /// so logits must be identical. Widen only with a measured reason.
    static let logit: Float = 0

    /// Same model, different input shape (e.g. batch 2 vs 1). Two bf16 steps
    /// at logit magnitudes of 16-32, where one step is 0.125.
    static let acrossShapes: Float = 0.25
}
