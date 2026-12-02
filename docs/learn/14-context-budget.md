# 14 — The context budget: bounded memory on 8 GB

Code: `Loop/ContextBudget.swift`, the "0." block at the top of each step in `AgentLoop.swift`,
`KVCache.shrinkToFit` (InferenceKit), the shrink after trimming in `LocalModelBackend.run`.
Decision: `docs/decisions/0004-context-budget.md`. Results: `experiments/2026-12-02-context-budget/`.

## Why not put the KV cache on disk
Every generated token reads the entire cache. From memory (~100 GB/s), 1 GB is ~10 ms. From the SSD (~2–3 GB/s)
it's ~0.3–0.5 s, per token. So the live cache stays in memory and the context stays short. (Disk is still useful for
caches nobody is reading right now: performance item 1's saved prefix, or an idle chat.)

## How it works
Before each model call:
```
estimate = rendered prompt characters / characters-per-token     (learned from the backend's real counts)
if estimate + reply's max tokens > budget:   compact to 70% of the budget
```
| Stage | What | Kept |
|---|---|---|
| A. elide | old tool results → `[Removed to save space: … starting "…". Call the tool again if you need it.]` | the 2 most recent results |
| B. collapse | oldest tool steps (call + results) → one note | user messages, answers |
| C. squeeze | still over the budget itself → stub recent results too | the very last result |
| D. give up | still over → `contextFull` | — |

In `harness chat` you'll see `⇣ context budget: shortened 3 old tool results (about 4600 → 2182 tokens)`.

Two details that came from tests:
- **Recent results are counted one by one**, not per message: four big files read in one turn are one message, and
  protecting "the last two messages" would have protected all four.
- **The repeat guard forgets earlier successful reads after a compaction.** Otherwise re-reading a removed file, which
  is exactly what the stub asks for, would be blocked as a repeat.

## Getting the memory back
`trim` only moves the cache's offset; the storage stays at its largest size (noted in unit 03). After a big trim the
local backend calls `shrinkToFit()`: the kept positions are copied into a smaller buffer and the old one is released
(`Memory.clearCache()`). Tested: about 2,800 positions of storage drop back to ≤1,024 when the conversation shrinks.

## What the measurement showed
The new eval task `long-reads` reads four ~3,500-character files with a 4,000-token budget, then asks for a fact from
the first. The budget compacted as designed (4,600 → 2,182 estimated tokens). The 1.7B then answered with a word from
the filler text instead of re-reading `notes1.txt`: 0/3. With no budget it passes 3/3.

So the budget protects memory, but when it removes something the current task still needs, this model guesses. At the
default 8K, none of the other eval tasks get near the limit.

## Exercises
1. Run `harness chat --workspace . --context-budget 3000` and read three docs in a row. Watch for the `⇣` lines, then
   use `/prompt` to see the stubs.
2. Stage A keeps the 2 most recent results. For `long-reads`, would keeping 4 help? What would it cost at 8K with 8,000-
   character results? (About 2,700 tokens each.)
3. Design a better stub: one that keeps the part of a result most likely to matter. How would you measure whether it's
   better than "call the tool again"?
