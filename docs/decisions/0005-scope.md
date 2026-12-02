# 0005 — Scope: Q&A, precise edits, and code-defined workflows over a project folder

**Status:** accepted 2026-12-03.

## Context
The goal is a harness that makes a *small* local model (Qwen3-1.7B, 4-bit, on an 8 GB Mac) work as an agent. The
evals so far (`experiments/2026-12-02-*`) show what the 1.7B does reliably through the open agent loop:
- **Reliable:** one-hop lookups (read a named file, list a folder, count files), answering from one file, summarizing
  one file (with the answer-only turn), finding things with `search_files`, small exact edits with `edit_file`.
- **Unreliable:** combining information across several files, multi-step tasks with judgement between steps
  (join-two-files 0/3), long contexts, and anything where recent output invites copying.

"Better Harnesses, Smaller Models" (arXiv 2607.08938) found harness adaptation helps most on narrow, repetitive
workflows, and much less on varied ones.

## Decision
The harness is scoped to **an assistant for one project folder**, in three modes:
1. **Q&A (read-only):** questions about the folder's files, answered through the open agent loop with read, list and
   search. No writes, so no approvals and no risk.
2. **Precise edits:** single-file changes through the open loop, with `edit_file` (and `write_file` for new files),
   each approved.
3. **Workflows:** multi-step jobs the open loop can't do reliably, written as code. The harness holds the steps; the
   model makes narrow decisions, each in a short, fresh context.

Out of scope for now: open-ended "do anything" coding agents (multi-file changes, debugging, refactors). Shell
commands stay available as an approved tool, not a focus.

## Consequences
- The eval set is reorganized around the three modes, with tune/check splits in each.
- Tools can be offered per mode (Q&A needs no write tools); fewer tools also means a shorter prompt.
- A workflow runner (`harness workflow <name>`) joins `run` and `chat`.
- Decide-then-force tool choice and a tool classifier are worth building for Q&A and edits, where the moves are few and
  distinct.
- Fine-tuning and bigger models are not ruled out, but they're not the plan: the harness has to carry the work.
