# Eval set, repeat guard, search_files (2026-12-02)

**Question:** do two ideas from "Better Harnesses, Smaller Models" (arXiv 2607.08938) help Qwen3-1.7B:
an anti-loop hook (our repeat guard) and a task tool that replaces a multi-step sequence (`search_files`)?

**Setup:** the new eval set, `evals/tasks/` (9 tasks: 4 tune, 5 check), run with `make eval` (`evals/run.py`):
3 seeds each, default settings (thinking off, Qwen's sampling, official history), each task through
`harness chat` in a fresh workspace, graded by its checks. Results here are copies of `evals/results/*.jsonl`.

| task (split) | baseline | + repeat guard | + guard + search_files |
|---|---|---|---|
| docs-after-listing (tune) | 3/3 | 3/3 | 3/3 |
| find-definition (tune) | 0/3 | 0/3 | 0/3 |
| gate-todos (tune) | 0/3 | 0/3 | **3/3** |
| summarize-file (tune) | 2/3 | 2/3 | **0/3** |
| count-files (check) | 3/3 | 3/3 | 3/3 |
| fix-typo (check) | 0/3 | 0/3 | 0/3 |
| join-two-files (check) | 0/3 | 0/3 | 0/3 |
| learn-after-docs (check) | 3/3 | 3/3 | 3/3 |
| read-config-value (check) | 3/3 | 3/3 | 3/3 |
| **tune / check** | **5/12, 9/15** | **5/12, 9/15** | **6/12, 9/15** |

## What happened
- **Repeat guard: works mechanically, changes no outcome.** It blocked 33 identical calls across 6 runs, but the model
  ignores the explanation and keeps issuing the blocked call (gate-todos s0: the invented `src/clamp.swift`, 9 times).
  Blocking is necessary but not sufficient; the loop needs a stronger next step after repeated blocks.
- **search_files: the gate passes for the first time (3/3).** The model searches for "TODO" and copies the
  `path:line: text` output into `TODO.md`, so the step it failed at, combining lines from two files, became copying.
  The output isn't markdown bullets; the check doesn't require them.
- **But summarize-file regressed (2/3 → 0/3):** all 3 seeds now invent a `summarize_file` tool. Another `verb_file`
  tool in the list seems to invite inventing one. Adding a tool changes the prompt for every task.
- **find-definition never used search:** it listed `src` (the folder is `Sources`), got "does not exist", and gave up
  with "Let's check..." (the nudge matches "Let me", not "Let's").
- **The replayed chat failures pass:** the eval workspaces differ from the real session's files, and the model's
  choice there depends on exactly what it just listed.

## Caveats
3 seeds per task, and seeds often give identical runs (see `docs/testing.md`), so one task moving 3/3 is one
behaviour, not three samples. 9 tasks is a small set: the check split staying at 9/15 means no evidence of
generalization either way.
