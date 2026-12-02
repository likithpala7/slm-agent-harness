# Decide, then force (2026-12-03)

**Question:** step D of the scope plan. Does choosing the move by scoring (answer, or each tool) and then forcing it
help the 1.7B, compared with letting it write its calls freely? And does deciding from a short, fresh prompt help
more than deciding from the whole conversation?

**Setup:** `--tool-choice full|fresh` (see `docs/learn/16-decide-then-force.md`), the eval with phrasings, compared with
`2026-12-03-variants-baseline` (free).

| | tune | check |
|---|---|---|
| free (baseline) | 28/51 | 12/33 |
| **full** | 29/51 | 12/33 |
| fresh, first version | 7/51 | 3/33 |
| **fresh, fixed** (tune only) | 25/51 | not run |

Tune, per task (free / full / fresh v1 / fresh fixed): bump-version 3/3/0/3, fix-typo 3/3/0/3, insert-under-heading 0/0/0/0,
join-two-files 0/1/0/1, rename-in-file 1/2/0/0, count-files 3/3/1/2, docs-after-listing 3/3/0/2, find-definition 1/0/0/1,
learn-after-docs 3/3/1/3, long-reads 2/3/2/2, mentions-across-files 1/0/0/0, read-config-value 2/2/0/3, summarize-file
3/2/1/1, where-configured 0/1/0/1, changelog-from-git 0/0/0/0, docs-index 0/0/0/0, gate-todos 3/3/2/3.
Check (free / full / fresh v1): qa 8/7/3, edit 4/5/0, workflow 0/0/0.

## What happened
- **The mechanism works.** In full mode, fix-typo scores `edit_file 0.98`, and the forced call is correct; scores sum
  to 1; the forced prefix stays exact in history and the cache.
- **Full ≈ free.** Slightly better on edits (+2 tune, +1 check), slightly worse on Q&A (−1, −1). Scoring the whole
  conversation gives the same choices the model would make anyway; forcing only guarantees the structure, and the
  repair ladder and answer-only turn already handled most structural failures.
- **Fresh, first version, collapsed** because of how I framed it: its own instruction ending "What is the next
  step?" made the 1.7B *describe* the step as untagged JSON (`{"name": "edit_file", ...}`) instead of taking it. Calls
  are detected by their tag, so that scored as "answer", and the JSON became the answer. All edits 0.
- **Fresh, fixed** (the conversation's own system prompt; one user message with the request and a compact note of the
  steps done): 25/51 on tune, below free. Not run on check: there was no gain to confirm.
- **The scoring had to count spelled-out tags.** The 0.6B often starts a call with "<" "tool" "_call" ">\n" in ordinary
  tokens; counting only the control token made "answer" look likely when it wasn't.

## Conclusion
Decide-then-force doesn't improve the 1.7B's judgement on these tasks. It stays available (`--tool-choice`), off by
default. The case "fresh" was meant for, a choice made by copying a file name just listed (the chat session's read
vs. list confusion), doesn't reproduce in the eval's small workspaces, so this eval can't show whether fresh fixes it.
