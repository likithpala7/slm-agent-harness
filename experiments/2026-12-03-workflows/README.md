# Code-defined workflows (2026-12-03)

**Question:** step C of the scope plan (decision 0005). The open loop fails multi-step jobs. Do the same jobs succeed
when code owns the steps and the model only makes narrow decisions in fresh prompts?

**Setup:** `harness workflow <name>` (`AgentKit/Workflows/Workflows.swift`). The six workflow tasks, three tune and three
from the fresh check set (never looked at before this run), via `make eval MODE=workflow ARGS=...` with the runner's
`--workflows` flag, 3 seeds each:

| task | open loop (`2026-12-03-variants-baseline`) | `harness workflow` |
|---|---|---|
| gate-todos (tune) | 3/3 | 3/3 |
| docs-index (tune) | 0/3 | **3/3** |
| changelog-from-git (tune) | 0/3 | **3/3** |
| wf-todo-report (check) | 0/3 | **3/3** |
| wf-docs-index (check) | 0/3 | **3/3** |
| wf-changelog (check) | 0/3 | **3/3** |
| **tune / check** | **3/9, 0/9** | **9/9, 9/9** |

## What each workflow asks of the model
- **todo-report: nothing.** Code finds every TODO/FIXME with file and line and writes the report. Exact by construction.
- **docs-index: one sentence per file,** each file in its own fresh prompt (no tools, no history), max 60 tokens. The
  descriptions were accurate in every run, e.g. "This document outlines the rate limit of 100 requests per minute per
  API key."
- **changelog: one word per commit** (Added, Fixed or Changed), with a keyword fallback if the reply isn't one of the
  three. Code runs a fixed `git log` and writes the file. Every commit landed in the right section in every run.

## Why it works
The open loop asks the 1.7B to plan, keep track across many turns, combine results, and format a file, all at once.
Here each model call is one small, self-contained question. The failure modes seen all along (copying recent text,
losing track, inventing tools, wrong JSON) have nothing to act on: there's no history to copy from, no tools to call,
and no structure for the model to produce.

## Limits
- A workflow does one job. Each new kind of job is code to write.
- Writes still need approval (here, the eval's allowlist).
- Seeds vary only the model's sampling; with these narrow prompts the outputs were near-identical across seeds.
