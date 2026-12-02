# Tool profiles, a tool-aware system prompt, and a no-op edit error (2026-12-03)

**Question:** step B of the scope plan (decision 0005). Do per-mode tool sets help, and do the two fixes the scoped
baseline pointed to?
- **Tool-aware system prompt** (`AgentPrompt.system(tools:)`): built from the tools offered, so it never mentions a
  missing tool, and **without the workspace path** (the model copied it into a file path).
- **No-op edit error:** `edit_file` with `old_text == new_text` is an error, not "nothing written" (ok).
- **Profiles:** `--profile qa` (read, list, search), `edit` (adds edit_file, write_file), `full` (adds run_shell).

| task (mode, split) | scoped baseline | prompt + example path, all tools | + per-mode profiles | **new default** |
|---|---|---|---|---|
| docs-after-listing (qa, tune) | 3/3 | 3/3 | 3/3 | 3/3 |
| find-definition (qa, tune) | 0/3 | 0/3 | 0/3 | **3/3** |
| long-reads (qa, tune) | 0/3 | 1/3 | 0/3 | 1/3 |
| summarize-file (qa, tune) | 2/3 | 3/3 | 3/3 | 3/3 |
| where-configured (qa, tune) | 0/3 | 0/3 | 0/3 | 0/3 |
| count-files (qa, check) | 3/3 | 3/3 | 3/3 | 3/3 |
| learn-after-docs (qa, check) | 3/3 | 3/3 | 3/3 | 3/3 |
| mentions-across-files (qa, check) | 2/3 | 0/3 | 0/3 | 0/3 |
| read-config-value (qa, check) | 3/3 | 3/3 | 3/3 | 3/3 |
| insert-under-heading (edit, tune) | 1/3 | 2/3 | 0/3 | 0/3 |
| rename-in-file (edit, tune) | 0/3 | 0/3 | 1/3 | 0/3 |
| bump-version (edit, check) | 3/3 | 1/3 | 3/3 | 3/3 |
| fix-typo (edit, check) | 3/3 | 3/3 | 1/3 | 3/3 |
| join-two-files (edit, check) | 0/3 | 0/3 | 0/3 | 0/3 |
| docs-index (workflow, tune) | 0/3 | 0/3 | 0/3 | 0/3 |
| gate-todos (workflow, tune) | 3/3 | 3/3 | 0/3 | 3/3 |
| changelog-from-git (workflow, check) | 0/3 | 0/3 | 0/3 | 0/3 |
| **tune / check / total** | **9 / 17 / 26** | **12 / 13 / 25** | **7 / 13 / 20** | **13 / 15 / 28** |

"Prompt + example path" was the first version: the prompt said `Paths are relative to the workspace: write
"src/app.swift", not a full path.` The **new default** drops the example, keeps all six tools (`--profile full`), and
has the no-op edit error. It's now the harness default.

## What happened
- **The example path got copied:** bump-version wrote `src/package.json` (the `src/` from the example). Removing the
  example fixed it (back to 3/3).
- **Per-mode profiles measured worse.** Removing run_shell didn't remove a needed tool; it changed the prompt, and with
  it behaviour: gate-todos found the TODOs with search_files and then *answered* with them instead of writing TODO.md
  (0/3). Profiles stay available (`--profile`) but aren't the default.
- **find-definition 0/3 → 3/3** with the new default: the run that previously listed `src` (missing) now goes
  straight to the right files.
- **mentions-across-files 2/3 → 0/3:** the model now searches for "retries" while the files say "retried" / "retry";
  plain substring search finds nothing and it concludes no file mentions retries. A search that also tries the word's
  stem, or says "no exact matches; try a shorter word", would address this.

## Caveats, important for what comes next
- **Each task is about one sample.** Seeds mostly give identical runs, so 3/3 versus 0/3 is often one behaviour flipping.
  Every prompt change reshuffled several tasks in both directions. Small differences in these totals don't separate
  real effects from sensitivity. More independent samples are needed: several phrasings of each task, more tasks.
- **The check split has been looked at:** to explain bump-version and mentions-across-files, their traces were read,
  and the example path was removed because of what bump-version showed. The check tasks are no longer untouched; a
  fresh check set should be written before the next round of prompt work.
