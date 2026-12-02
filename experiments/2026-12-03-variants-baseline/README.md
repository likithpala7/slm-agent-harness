# Eval with phrasing variants and a fresh check set (2026-12-03)

**Why:** in `2026-12-03-tool-profiles`, seeds mostly repeated the same run, so each task was about one sample, and
every prompt change reshuffled tasks in both directions. The check tasks had also been looked at to explain failures.

**What changed**
- Every task has three **phrasings** (`variants`); each runs once by default (`EVAL_SEEDS=1`). Same number of runs per
  task as three seeds, far more independent.
- The eight check tasks that had been examined moved to **tune** (noted in each task's `about`).
- **11 new check tasks**, written without looking at any model output: Q&A `qa-readme-port`, `qa-which-test`,
  `qa-function-args`, `qa-dependencies`; edits `edit-constant`, `edit-greeting`, `edit-add-import`, `edit-new-file`;
  workflows `wf-todo-report`, `wf-docs-index`, `wf-changelog`.

**Baseline** (the current default: all tools, tool-aware prompt, no-op edit error), 28 tasks x 3 phrasings:

| mode | tune | check |
|---|---|---|
| qa | 18/27 | 8/12 |
| edit | 7/15 | 4/12 |
| workflow | 3/9 | 0/9 |
| **all** | **28/51** | **12/33** |

Per task (tune): count-files 3/3, docs-after-listing 3/3, find-definition 1/3, learn-after-docs 3/3, long-reads 2/3,
mentions-across-files 1/3, read-config-value 2/3, summarize-file 3/3, where-configured 0/3; bump-version 3/3, fix-typo 3/3,
insert-under-heading 0/3, join-two-files 0/3, rename-in-file 1/3; changelog-from-git 0/3, docs-index 0/3, gate-todos 3/3.
Per task (check): qa-dependencies 1/3, qa-function-args 3/3, qa-readme-port 1/3, qa-which-test 3/3; edit-add-import 0/3,
edit-constant 1/3, edit-greeting 3/3, edit-new-file 0/3; wf-changelog 0/3, wf-docs-index 0/3, wf-todo-report 0/3.

## Notes
- **Phrasings vary results within a task** (find-definition 1/3, long-reads 2/3, read-config-value 2/3), which seeds never
  showed: the eval now measures sensitivity to wording instead of hiding it.
- **The fresh check split is harder than the old one** (12/33): the old check tasks were partly chosen from things the
  model already did. This is the number later changes are judged on. Its traces have **not** been read.
- Workflows ran through the open loop here; `harness workflow` is measured next.
