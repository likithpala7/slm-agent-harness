# Context budget (2026-12-02)

**Question:** does the context budget (decision 0004) keep runs within memory without hurting the tasks, and can the
1.7B recover what compaction removed?

**Setup:** `make eval`, 3 seeds, defaults (budget 8,192 tokens). New task `long-reads` (tune split): read four
~3,500-character files under a 4,000-token budget (task-level `--context-budget 4000`), then give a fact from the first.

| | result |
|---|---|
| the 9 earlier tasks, budget on (`budget.jsonl`) | identical to `2026-12-02-hold-writes-edit-file`, run for run (tune 8/12, check 12/15); no compaction triggered |
| long-reads, budget 4,000 (`budget-check.jsonl`, and in `budget.jsonl`) | **0/3** |
| long-reads, no budget (`budget-control.jsonl`) | **3/3** |

## What happened in long-reads
The model reads all four files in one turn. Before step 2 the prompt is ~4,600 estimated tokens plus 1,024 for the
reply, over 4,000. Compaction stubs three results (stage A, then C because the protected part alone didn't fit) and
keeps the last: ~2,182 estimated, 1,903 actual tokens. The stub for notes1.txt says "Call the tool again if you need
it". The model doesn't: it answers `The code word from notes1.txt is "fast"`, a word from the filler text.

## Conclusions
- The budget works as a memory guard: bounded prompt, the run continues, the KV cache's storage shrinks afterwards
  (`cacheMemoryComesBackAfterTheConversationShrinks`), and it changes nothing when not needed.
- When it removes something the *current* task still needs, the 1.7B guesses instead of re-reading. Ideas to measure on
  this task: keep more of each result (head and tail, or lines around likely-relevant words), protect results from
  the current turn before older ones, or replace a stub that's referenced later with the real result automatically.
- The estimator starts pessimistic (3 characters per token) and was ~15% high here (2,182 vs 1,903); it calibrates
  after the first call.
