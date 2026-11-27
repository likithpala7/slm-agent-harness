# 00 — Toolchain: how a Swift program runs on the GPU

## The idea
The spike (`Packages/InferenceKit/Sources/InferenceKit/ToolchainSpike.swift`) runs two tiny GPU jobs because
MLX gets shader code to the GPU in two ways, and both have to work.

| | `matmul()` | `customKernel()` |
|---|---|---|
| Metal source | MLX's own kernels | A string in our Swift file |
| Compiled | At build time, by Xcode's `metal` tool | At run time, by macOS |
| Ships as | `default.metallib` (4.5 MB here) | Nothing extra |
| CUDA analogy | `nvcc`-compiled kernels | NVRTC |

Only the first needs Xcode's Metal Toolchain, which is why the build stopped without it. The second matters
for the final performance-track item, custom kernels.

## Why `xcodebuild` and not `swift build`
mlx-swift's README says command-line SwiftPM can't build its Metal shaders. So anything linking MLX is built with
`xcodebuild`. AgentKit never links MLX, so it keeps the fast `swift test` path. That is the reason for two packages.

The Makefile sets `DEVELOPER_DIR` per command, so your global `xcode-select` doesn't change. It also limits
builds to 4 jobs, because parallel C++ compiles can push 8 GB into swap.

## Two things to notice in the code
1. **Laziness.** `MLX.matmul(...)` only records a graph node. `eval(c)` runs it. In the generate loop, where we
   call `eval` decides both speed and memory.
2. **Kernel bodies.** We write only the function body. MLX generates the signature from `inputNames` and
   `outputNames`. `grid` is the total number of threads; `threadGroup` is the block size.

## Run it
```
make spike            # expects "toolchain OK"
make test-inference   # 2 tests
make test-agent       # 1 test, no GPU
```

## Exercises
Predict first, then run.
1. Delete `eval(c)` in `matmul()`. Does the result change? Why? (Hint: what must `asArray` do?)
2. In `customKernel()`, change `grid` to `(2, 1, 1)`. What ends up in the last two elements, and can you rely on it?
3. Pass `verbose: true` to the kernel call and find the generated function signature. Where did `x`'s type come from?

## Pinned versions
Xcode 27.2 (27B52), Metal Toolchain 27B47, mlx-swift 0.33.0 (MLX 0.32.4). Oracle: mlx 0.32.4, mlx-lm 0.32.2.

Originally built on Xcode 26.6 (17F113) with Metal Toolchain 17F109. Xcode auto-updated to 27.2 on 2026-11-27;
every golden test still matched exactly after the update. An Xcode update needs the license accepted again
and a new Metal Toolchain download (see README).
