# Scoped baseline: the eval reorganized by mode (2026-12-03)

**What:** step A of the scope plan (decision 0005). Every task now has a `mode` (qa, edit, workflow); seven tasks were
added (two Q&A, three edits, two workflows, one with a git history). Run with today's defaults, 3 seeds:
`make eval LABEL=scoped-baseline SEEDS=3`. Unchanged tasks reproduced their earlier results run for run.

| mode | tune | check |
|---|---|---|
| qa | 5/15 | 11/12 |
| edit | 1/6 | 6/9 |
| workflow | 3/6 | 0/3 |
| **all** | **9/27** | **17/24** |

Per task: qa tune: docs-after-listing 3/3, find-definition 0/3, long-reads 0/3, summarize-file 2/3, where-configured 0/3;
qa check: count-files 3/3, learn-after-docs 3/3, mentions-across-files 2/3, read-config-value 3/3. edit tune:
insert-under-heading 1/3, rename-in-file 0/3; edit check: bump-version 3/3, fix-typo 3/3, join-two-files 0/3.
workflow tune: docs-index 0/3, gate-todos 3/3; workflow check: changelog-from-git 0/3.

## New failures, and their harness-side causes
- **rename-in-file (0/3): a no-op edit counted as success.** `edit_file` with `old_text` equal to `new_text`
  ("a + b" -> "a + b") returns "already has exactly this content; nothing written" with status ok, and the model
  reports the rename done. A no-op edit should be an error that says so.
- **insert-under-heading (1/3): a path copied from the system prompt.** The model wrote
  `eval-ws/insert-under-heading/CHANGELOG.md`, part of the workspace folder's absolute path, which the system prompt
  shows. A whole-file `write_file` that would have replaced the changelog with one line was then denied.
- **where-configured (0/3):** guesses a file `log-level.conf`, then answers from nothing; one seed found the value but
  not the file name.
- **mentions-across-files (2/3):** one seed listed docs and then claimed storage.md mentions retries without reading it.
- **docs-index (0/3):** reads three of the four files, then lists them in text instead of writing docs/INDEX.md.
- **changelog-from-git (0/3), expected:** the open loop needs `git log`, and shell commands are denied in evals. The
  model searches README.md for "Added" instead. This is the case for code-defined workflows.
