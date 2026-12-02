# 0004 — A context budget that rewrites old tool results

**Status:** accepted (M2 item 1, brought forward).

## Context
On an 8 GB Mac the memory that grows during a run is the KV cache: about 115 KB per token on Qwen3-1.7B and 147 KB
on Qwen3-4B. Without a limit, one long `harness chat` session reached 17,690 tokens (about 2 GB of cache on the 1.7B).

Moving the cache to disk doesn't work for the part in use: attention reads the whole cache for every generated token,
and the SSD (roughly 2–3 GB/s) is about 40× slower than memory, so a 1 GB cache would cost 0.3–0.5 s per token. Disk
is right for caches that aren't being read (a saved system-prompt prefix, an idle conversation), not for the live one.

## Decision
- `AgentLoop.Config.contextBudget` (default 8,192 tokens, `--context-budget`, 0 = off): prompt plus the reply's
  `maxTokens`. Checked before every model call, with tokens estimated from the rendered prompt's length and
  calibrated against the backend's reported prompt sizes.
- Over budget, `ContextBudget` compacts down to 70% of it, so it doesn't run every step:
  A. old tool results become a one-line stub ("Call the tool again if you need it"), oldest first, keeping the 2 most recent results;
  B. the oldest tool steps are removed, with one note where they were;
  C. if it's still over the budget itself, recent results are stubbed too, except the very last;
  D. if it's *still* over, the run stops with `Outcome.contextFull`.
  User messages, assistant answers, the system prompt and the tools are never touched.
- Every compaction is an `AgentEvent.contextCompacted` in the trace.
- After compaction the repeat guard forgets earlier successful reads, so re-reading what was removed is allowed.
- The local backend shrinks the KV cache's storage after a large trim (`KVCache.shrinkToFit`), so the memory is
  actually released (before, the cache kept its high-water-mark size).

## Consequences
- **This breaks "history only grows"** (decision 0002) on purpose: compaction rewrites earlier messages, and the
  cache is rebuilt from the first changed message, which costs a prefill. Compacting to 70% makes this rare.
- **Memory is bounded:** at 8K, under 1 GB of cache on the 1.7B, 1.2 GB on the 4B.
- **Measured cost for the small model:** when compaction removes something the current task still needs, the 1.7B
  doesn't re-read it; it guesses (`experiments/2026-12-02-context-budget/`). With 8K and today's tasks this rarely
  triggers. Better compaction (keeping the relevant part of a result, or summarizing) is future work.
- No model-written summaries yet: a 1.7B's summary is another thing to get wrong. Mechanical stubs are predictable.
