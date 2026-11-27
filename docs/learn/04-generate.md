# 04 — The generate loop: from a prompt to streamed text

Code: `Packages/InferenceKit/Sources/InferenceKit/Generate/` (`Generator`, `Sampler`, `StreamingDetokenizer`,
`ChatPrompt`) and `Apps/harness/Sources/harness/Harness.swift`.

## Try it
```
make build
./build/Build/Products/Release/harness generate "In two sentences, why is the sky blue?"
./build/Build/Products/Release/harness generate --temp 0.7 --top-p 0.9 --seed 3 "Write a haiku about a laptop."
./build/Build/Products/Release/harness generate --model models/Qwen3-0.6B-4bit --thinking "Is 91 prime?"
```
Text goes to stdout; speed and memory go to stderr. `--raw` skips the chat template.

## The loop
```
prefill:  prompt[0 ..< n-1], 2048 at a time   -> fills the cache; logits thrown away
step:     prompt[n-1]                          -> logits -> log-probs -> sample t1
step:     t1                                   -> logits -> log-probs -> sample t2
...       until <|im_end|>, max tokens, or the caller returns false
```
**Why hold back the last prompt token?** The first sampled token then comes from the same `step` code as all
the others, which is what mlx-lm does. Prefilling all `n` tokens would also work, but the first token's
logits would come from an `n`-row matmul instead of a 1-row one. Unit 3 showed that gives slightly different
bf16 values, and exact parity would be lost.

**Why chunk the prefill?** Attention over a long prompt builds an `L × L` score matrix per head. Chunks of 2048
bound that. Between chunks the loop evaluates the cache and calls `Memory.clearCache()` to return the
temporary buffers. The 908-token test prompt also runs with 256-token chunks and still matches the oracle.

**One `eval` per step.** The GPU waits while the CPU reads the token and builds the next step's graph. Overlapping
the two (`asyncEval`) is a performance-track item, measured against this simple version.

## Sampling (`Sampler.swift`)
Log-probs first: `logprobs = logits − logsumexp(logits)`, **in bf16, exactly like mlx-lm**. This matters for
greedy decoding: rounding in that subtraction can turn two nearly equal logits into an exact tie, and `argMax`
then picks the lower ID. The 1.7B `code` prompt has such a tie at step 42 and still matches.

- **Greedy** (`--temp 0`): the most likely token.
- **Temperature**: sample from `logprobs / T`. `T < 1` sharpens the distribution, `T > 1` flattens it.
- **Top-p** (`--top-p 0.9`): keep the smallest set of most-likely tokens whose probability reaches `p`, then sample.
  ```
  p sorted ascending:   .05  .15  .30  .50
  mass strictly above:  .95  .80  .50   0
  top-p .8 -> drop while mass above >= .8 -> drop 2 -> sample from {.30, .50}
  ```

**The random key belongs to the request.** mlx-lm uses a global RNG; ours keeps a key per `Sampler`, seeded by
`--seed` and split once per token. Same seed, same tokens, whatever else is running. That matters later, when
the harness serves more than one request. The oracle was given the same key scheme, and seeded sampling matches
it token for token.

## Streaming text (`StreamingDetokenizer.swift`)
Tokens are byte sequences. "🤖" is 4 UTF-8 bytes and can be split across two tokens, so decoding the first alone
gives U+FFFD (�). The detokenizer decodes everything since the last newline, waits while the text ends in U+FFFD,
and emits only the new **bytes**.

Why bytes and not Swift `Character`s? A `Character` can change after the fact. The flag 🇯🇵 is two scalars; with
only the first decoded, it's a different `Character`. Bytes, once emitted, never change.

Resetting at each newline keeps the work per token proportional to the current line, not the whole output.

## What the first runs showed (one run each, no warm-up)
| | 1.7B | 0.6B |
|---|---|---|
| Decode | 60–71 tok/s | 107 tok/s |
| Peak memory | ~960 MB | ~390 MB |
| First token, first run ever | 2.1 s | 2.2 s |
| First token, repeated run | 0.3–0.6 s | — |

The first token is slow on the first run because MLX loads lazily: the first forward call pages the weights
in from disk and compiles Metal kernels. That's not prefill speed. `harness bench` (M1.5) will do warm-up runs and
repeat runs, and record thermal state.

Compare decode with the bandwidth ceiling from the plan (~100 GB/s ÷ weight bytes): about 100 tok/s for the 1.7B
and about 285 for the 0.6B. The 1.7B gets 60–70% of its ceiling; the 0.6B only about 38%. Small models spend
proportionally more time on fixed per-step costs (launching kernels, CPU work between steps) than on reading
weights. That's exactly what `asyncEval` and `compile` target.

## A toolchain change along the way
The Command Line Tools' Swift 6.4.2 stopped finding the Swift Testing macro plug-in. AgentKit now runs
`swift test` with Xcode's toolchain (`make test-agent`), the same toolchain as everything else.

## Exercises
1. **The RoPE bug, for real.** In `Qwen3.swift`, change `rope(q, offset: offset)` to `rope(q, offset: 0)`, run
   `make build`, then `harness generate --max-tokens 80 "Explain what a KV cache is."`. Does it match your
   prediction from 03? Run `make test-inference` to see which tests fail. Put it back afterwards.
2. In `Generator.step`, sample from `logits` instead of `logprobs`. Which test fails, and on which prompt?
   (Hint: think about where an exact tie appeared.)
3. The 0.6B reaches about 38% of its bandwidth ceiling and the 1.7B about 65%. Make a list of the work done
   per decoded token that doesn't depend on model size. Which of it could overlap with the GPU?
