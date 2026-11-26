# 0001 — Build MLX's shaders with fast math off

**Status:** accepted, 2026-11-26

## Problem
The Swift forward pass matched the Python oracle exactly at position 0, but later positions drifted by
0.125–0.875 in the logits. The top-1 token still agreed.

## Investigation
1. A stage-by-stage comparison of layer 0 gave each Swift stage Python's exact inputs. Every stage
   matched bit for bit except RoPE on queries, which was one bf16 step (0.00098) off in a few elements.
   28 layers compound that into the observed logit drift.
2. Both sides compile MLX v0.32.4, commit 36969c0, so the source was identical.
3. Swapping Python's compiled `mlx.metallib` into the Swift test bundle made all logits **exactly** equal.
   So the Swift code was right and the shader binaries differed.
4. MLX's CMake compiles shaders with `-fno-fast-math`. Xcode's default (`MTL_FAST_MATH`) does not, which
   changes how the `exp2` used for RoPE frequencies and the trig around it are compiled.
5. Rebuilding with `MTL_FAST_MATH=NO` gave exact equality using our own shaders.

## Decision
Every `xcodebuild` call in the Makefile passes `MTL_FAST_MATH=NO`. Forward-pass tests require exact equality
with the oracle (`Tolerance.logit = 0`).

## Consequences
- Our shaders now match upstream MLX's build, so speed measurements compare like with like.
- Exact tests are a strong regression check: any change to the math shows up immediately.
- Building in the Xcode app, or with plain `xcodebuild`, silently reintroduces the drift. Always use `make`.
- Different input shapes (batch 2 vs 1) still differ slightly, because MLX picks kernels by shape.
  The oracle shows the same values, so those tests use `Tolerance.acrossShapes`.
