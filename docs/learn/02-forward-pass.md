# 02 — The forward pass: token IDs to next-token scores

Code: `Packages/InferenceKit/Sources/InferenceKit/Model/Qwen3.swift` (about 150 lines, mostly comments).

## The whole model
```
tokens [B, L] ─ embed ─► h [B, L, H]
                         │  repeat 28×:
                         │    h = h + attention(rmsNorm(h))
                         │    h = h + mlp(rmsNorm(h))
                         ▼
                     rmsNorm ─ × embeddingᵀ ─► logits [B, L, V]
```
Row `i` of the logits scores every token in the vocabulary as the one following position `i`.
Generation only needs the last row, but the forward pass computes all of them.

**The residual stream.** `h` is never replaced, only added to. Each block reads a normalized copy and
writes back a correction. That is why a tiny early difference persists all the way to the output
(see "What went wrong" below).

## The pieces
| Function | What it does | Note |
|---|---|---|
| `embed` | Picks rows of the embedding matrix, dequantizes only those | Never builds the full bf16 table |
| `linear` | `x @ Wᵀ` on packed 4-bit weights | The kernel dequantizes as it goes |
| `rmsNorm` | `x / rms(x) * weight` | No mean subtraction, unlike LayerNorm |
| `attention` | Project to q, k, v; per-head norm; RoPE; causal attention; mix heads | Below |
| `mlp` | `down(silu(gate(x)) * up(x))` | SwiGLU: `gate` acts like a learned valve |

### Attention, step by step
1. Project: q has 16 heads, k and v have 8, all 128 wide. **GQA**: each K/V head serves 2 query heads,
   which halves the KV cache (unit 3).
2. Normalize each head of q and k (Qwen3-specific).
3. Move heads in front of positions: `[B, L, heads, D]` → `[B, heads, L, D]`. Heads are independent, so
   the kernel processes them as a batch.
4. **RoPE** rotates pairs of dimensions by `position × frequency`. Because both q and k are rotated,
   `q·k` depends only on the distance between two tokens. At position 0 the angle is 0, which turned out
   to matter.
5. `softmax(q·kᵀ / √128 + causal mask) · v`, in one fused kernel. Causal means position `i` sees only `0…i`.

## What went wrong, and how we found it
The first run matched the oracle exactly at position 0, then drifted by up to 0.875 in later positions.
Top-1 tokens still agreed. Both sides ran the same MLX source, so either my code was wrong or the compiled
shaders differed.

Position 0 was the clue: the only stages whose results there are exact regardless of precision are RoPE
(angle 0: cos = 1, sin = 0) and attention over one key. Then:
1. **Isolate.** Feed Python's exact inputs into each Swift stage. Only RoPE on queries differed: 1 bf16 step.
2. **Swap one variable.** Run the Swift code with Python's compiled shaders. Logits became exactly equal,
   so the code was right.
3. **Find the difference.** MLX compiles shaders with `-fno-fast-math`; Xcode's default didn't. Fixed with
   `MTL_FAST_MATH=NO` in the Makefile (`docs/decisions/0001-metal-fast-math.md`).

One bf16 step in a few elements of one layer became 0.8 at the output. Expect bf16 numerics to be this
sensitive; it is also why the tests demand exact equality instead of "close".

## Tests (`ForwardTests.swift`)
- `logitsMatchOracle`: all 5 prompts × 2 models; oracle's top-20 values at first and last position, plus
  mean and std of the full last row. **Tolerance: 0.**
- `batchRowsAreIndependent`: a 2-prompt batch predicts the same tokens as running alone. Not bit-exact:
  MLX picks different matmul kernels for different shapes, and the Python oracle shows the identical 0.0625.

## Exercises
1. In `attention`, swap the order: apply RoPE *before* the q/k norm. Predict which test checks catch it
   (position 0 or later?), then run `make test-inference`.
2. Set `traditional: true` in `rope`. Same question. What does "traditional" pair up differently?
3. Remove `MTL_FAST_MATH=NO` from the Makefile, rebuild and run the tests. Is the drift the same size as before?
   (Put it back afterwards.)
