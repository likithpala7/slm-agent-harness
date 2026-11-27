# 03 — The KV cache: don't recompute the past

Code: `Packages/InferenceKit/Sources/InferenceKit/Cache/KVCache.swift`, plus about 10 changed lines in `Qwen3.swift`.

## Why
Generating token *n* without a cache means running the whole model over all *n* tokens again. But a token's
keys and values never change once computed: K and V at position 5 depend only on tokens 0…5. So store them.
Each new step then computes projections and MLPs for **one** token and attends over the stored keys.

| | Without cache | With cache |
|---|---|---|
| Work for step *n* | Whole model × *n* tokens | Whole model × 1 token + attention over *n* keys |
| Memory | None kept | 114,688 bytes per token (1.7B) |

## What changed in the model
```swift
let offset = cache?.offset ?? 0
q = rope(q, offset: offset)          // new tokens sit after the cached ones
k = rope(k, offset: offset)
if let cache { (k, values) = cache.update(keys: k, values: values) }
```
Three details:
1. **RoPE offset.** The new token's position is the number already cached. Forget the offset and every token
   thinks it's at position 0.
2. **Keys are cached after rotation.** A stored key's position never changes, so its rotation never changes.
3. **The mask.** For a multi-token chunk on top of a cache, "causal" means each new token sees the whole
   cached prefix plus earlier new tokens. MLX's causal mask is aligned to the *end* of the keys, so this works
   without building a mask array.

Only K and V are cached, not Q: a query is only needed while its own token is being processed.

## Storage
```
keys [B, kvHeads, capacity, headDim]     capacity grows in blocks of 256
      ├──── 0..<offset ────┤── unused ──┤
```
- **Writing** puts new keys into `[offset, offset + L)` and returns a view of `[0, offset + L)`.
- **Growing** concatenates whole blocks. It copies, which is why it's done in blocks of 256, not per token.
- **Trimming** only moves `offset` back. Nothing is freed; the next write overwrites. This is the basis of
  prefix reuse (performance item 1): keep the shared prefix, trim the rest, prefill only what's new.

The growth rule copies mlx-lm's, including an odd case: if the cache isn't on a block boundary when it grows,
the unused tail is dropped first (3 used + 300 new → capacity 515, not 768). It's copied because the
attention kernel must see identical shapes for results to stay bit-exact. `growsInWholeBlocks` pins it down.

## Two things the tests taught
1. **Cached and uncached logits differ, even in Python** (up to 0.625 on these prompts). One path runs a
   34-token matmul, the other a 33-token prefill then a 1-token step. Different shapes pick different kernels,
   and bf16 rounds differently. So:
   - exact equality is required only against the oracle doing *the same steps* (`cachedStepMatchesOracle`);
   - cached vs uncached must agree on the predicted token, not on every value.
2. **Prefill chunking changes the cache contents.** My first trim test compared "prefill 34, trim 5" with
   "prefill 29". It failed on one prompt by 0.70, because positions 0…28 were computed by a 34-row matmul in one
   case and a 29-row matmul in the other. The fixed test prefills the prefix identically in both paths, appends
   5 *wrong* tokens to one, trims them, and appends the real ones. That is bit-exact, which proves stale keys
   don't leak. Unit 4 copies mlx-lm's exact chunking for the same reason.

## Memory
`cacheBytesMatchConfig`: 908 tokens on the 0.6B allocate 4 blocks (1024 positions), and the bytes equal
`kvBytesPerToken × 1024` exactly. At 8K context the 1.7B needs 0.94 GB, close to its 0.98 GB of weights.
That's why the performance track has KV quantization and why the brief limits testing to 4–8K.

## Exercises
1. Change `rope(q, offset: offset)` to `rope(q, offset: 0)` (keys unchanged). Which tests fail, and does the
   model still produce plausible text? (Think about what relative positions it would compute.)
2. Comment out the `previous % Self.step != 0` block in `update`. Does any test catch it? Trace trim-then-grow
   (prefill 250, trim 10, add 20) and decide whether stale keys can ever be read. (An earlier version of this
   exercise and the code comment claimed the block prevents leaks. It doesn't: it only saves memory.)
3. With a 1.7B at 8K context, how large is the K/V block for *one* layer? Why does concatenation (copying)
   get more expensive as the context grows?
