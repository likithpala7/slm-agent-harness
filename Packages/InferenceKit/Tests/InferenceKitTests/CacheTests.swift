import Foundation
import MLX
import Testing

@testable import InferenceKit

/// The cache on its own, with tiny arrays: no model needed.
struct KVCacheUnitTests {
    /// [1, 1, n, 2] keys whose values are their absolute positions.
    func positions(_ range: Range<Int>) -> MLXArray {
        MLXArray(range.flatMap { [Float($0), Float($0)] }, [1, 1, range.count, 2])
    }

    @Test func appendsAndReturnsEverythingSoFar() {
        let c = KVCache()
        _ = c.update(keys: positions(0..<3), values: positions(0..<3))
        let (k, _) = c.update(keys: positions(3..<5), values: positions(3..<5))
        #expect(c.offset == 5)
        #expect(k.shape == [1, 1, 5, 2])
        #expect(k[0, 0, 0..., 0].asArray(Float.self) == [0, 1, 2, 3, 4])
    }

    @Test func growsInWholeBlocks() {
        let c = KVCache()
        _ = c.update(keys: positions(0..<3), values: positions(0..<3))
        #expect(c.capacity == 256)
        // 3 + 300 > 256: allocate 2 more blocks. The 253 unused slots of the
        // first block are dropped first, as mlx-lm does: 3 + 512.
        _ = c.update(keys: positions(3..<303), values: positions(3..<303))
        #expect(c.capacity == 515)
        #expect(c.offset == 303)
    }

    @Test func trimForgetsTheEndAndNewTokensOverwrite() {
        let c = KVCache()
        _ = c.update(keys: positions(0..<5), values: positions(0..<5))
        #expect(c.trim(2) == 2)
        #expect(c.offset == 3)
        let (k, _) = c.update(keys: positions(100..<101), values: positions(100..<101))
        // Positions 3 and 4 are gone; the new token sits right after position 2.
        #expect(k[0, 0, 0..., 0].asArray(Float.self) == [0, 1, 2, 100])
        #expect(c.trim(1000) == 4)  // can't trim more than is stored
        #expect(c.offset == 0)
    }
}

/// The cache inside the model, against the oracle.
@Suite(.serialized, .enabled(if: testModels.allSatisfy(Repo.hasModel), "run `make models` first"))
struct CachedForwardTests {

    func ids(_ a: ArraySlice<Int>) -> MLXArray {
        MLXArray(a.map(Int32.init)).expandedDimensions(axis: 0)
    }

    /// Prefill all but the last token, then the last token alone: the first
    /// step of generation. Must equal the oracle doing the same, exactly.
    @Test(arguments: testModels)
    func cachedStepMatchesOracle(model: String) throws {
        let m = try Qwen3Model.load(from: Repo.modelDir(model))
        for p in try Golden.load(model).prompts {
            let cache = [KVCache].make(for: m.config)
            _ = m(ids(p.ids.dropLast()), cache: cache)
            let step = m(ids(p.ids.suffix(1)), cache: cache)[0, -1].asType(.float32)
            #expect(cache.offset == p.ids.count)

            let expected = p.forward.cached_last
            let ours = step.take(MLXArray(expected.ids.map(Int32.init))).asArray(Float.self)
            let maxDiff = zip(ours, expected.values).map { abs($0 - $1) }.max()!
            #expect(maxDiff <= Tolerance.logit, "\(p.name): max diff \(maxDiff)")
            #expect(abs(step.mean().item(Float.self) - p.forward.cached_last_mean) <= 1e-3, "\(p.name) mean")

            // Different shapes from the uncached pass, so values may differ
            // slightly (the oracle shows up to 0.625), but the prediction must not.
            #expect(step.argMax().item(Int.self) == p.forward.last_position.ids[0], "\(p.name): top-1")
        }
        Memory.clearCache()
    }

    /// Prefix reuse: keep a cached prefix, trim a continuation that turned out
    /// different, append the real one. Must equal never having fed the wrong
    /// tokens, exactly: stale keys must not leak through.
    ///
    /// Both paths prefill the prefix with the same call. Prefilling it with
    /// different chunk sizes (34 tokens vs 29) would store slightly different
    /// bf16 keys, since kernels round differently per shape, so that comparison
    /// can't be exact.
    @Test func trimmedContinuationEqualsFreshOne() throws {
        let m = try Qwen3Model.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        for p in try Golden.load("Qwen3-0.6B-4bit").prompts {
            let n = 5
            let prefix = p.ids.dropLast(n)
            let real = p.ids.suffix(n)
            let wrong = Array(real.reversed())  // same length, different tokens

            let reused = [KVCache].make(for: m.config)
            _ = m(ids(prefix), cache: reused)
            _ = m(ids(wrong[...]), cache: reused)
            #expect(reused.trim(n) == n)
            let a = m(ids(real), cache: reused)

            let fresh = [KVCache].make(for: m.config)
            _ = m(ids(prefix), cache: fresh)
            let b = m(ids(real), cache: fresh)

            let diff = abs(a - b).max().item(Float.self)
            #expect(diff == 0, "\(p.name): diff \(diff)")
            #expect(reused.offset == p.ids.count)
        }
    }

    /// After a big trim, shrinking releases storage and keeps what's left exactly.
    @Test func shrinkToFitReleasesStorageAndKeepsContents() throws {
        let m = try Qwen3Model.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let long = try Golden.load("Qwen3-0.6B-4bit").prompts.first { $0.name == "long" }!
        let cache = [KVCache].make(for: m.config)
        _ = m(ids(long.ids[...]), cache: cache)
        #expect(cache.capacity == 1024)
        cache.trim(long.ids.count - 200)
        let kept = cache[3].stored.map { $0[.ellipsis, ..<200, 0...] }
        cache.shrinkToFit()
        #expect(cache.capacity == 256 && cache.offset == 200)
        #expect(cache.byteCount == m.config.kvBytesPerToken * 256)
        let after = cache[3].stored.map { $0[.ellipsis, ..<200, 0...] }
        for (a, b) in zip(kept, after) { #expect(abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) == 0) }
        // And it still works: the next token goes on as before.
        let next = m(ids(long.ids[200...200]), cache: cache)
        #expect(next.dim(1) == 1 && cache.offset == 201)
    }

    /// Memory use is exactly what the config predicts per allocated position.
    @Test func cacheBytesMatchConfig() throws {
        let m = try Qwen3Model.load(from: Repo.modelDir("Qwen3-0.6B-4bit"))
        let long = try Golden.load("Qwen3-0.6B-4bit").prompts.first { $0.name == "long" }!
        let cache = [KVCache].make(for: m.config)
        _ = m(ids(long.ids[...]), cache: cache)
        #expect(cache[0].capacity == 1024)  // 908 tokens -> 4 blocks of 256
        #expect(cache.byteCount == m.config.kvBytesPerToken * 1024)
    }
}
