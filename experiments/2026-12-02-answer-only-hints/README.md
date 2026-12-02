# Answer-only turns and error hints (2026-12-02)

**Question:** two harness-enforced follow-ups to `2026-12-02-eval-guard-search`, where the repeat guard blocked 33
calls and the model ignored every explanation. Do these help Qwen3-1.7B?
1. **Answer-only turn.** After two stuck steps (every call invalid, blocked as a repeat, or over the per-turn cap),
   the loop adds "Stop calling tools now... answer in plain text" and runs one turn with the `<tool_call>` token
   banned (logit -inf locally, `logit_bias` on the server), then takes its text as the answer.
2. **Error hints.** A missing path lists the closest existing folder inside the workspace
   (`"src" does not exist. "." contains: Sources/`). An unknown tool adds "If none of them fits, don't call a
   tool: answer the user in plain text."

**Setup:** `make eval`, 9 tasks x 3 seeds, defaults otherwise. "hints" ran with `--no-answer-only`.

| task (split) | guard + search (before) | + hints | + hints + answer-only |
|---|---|---|---|
| docs-after-listing (tune) | 3/3 | 3/3 | 3/3 |
| find-definition (tune) | 0/3 | 1/3 | 1/3 |
| gate-todos (tune) | 3/3 | 3/3 | 3/3 |
| summarize-file (tune) | 0/3 | 0/3 | **3/3** |
| count-files (check) | 3/3 | 3/3 | 3/3 |
| fix-typo (check) | 0/3 | 0/3 | 0/3 |
| join-two-files (check) | 0/3 | 0/3 | 0/3 |
| learn-after-docs (check) | 3/3 | 3/3 | 3/3 |
| read-config-value (check) | 3/3 | 3/3 | 3/3 |
| **tune / check** | **6/12, 9/15** | **7/12, 9/15** | **10/12, 9/15** |

## What happened
- **summarize-file 0/3 → 3/3, from the answer-only turn.** The model still invents `summarize_file` twice; then, with
  tool calls impossible, it writes three correct bullets every time. The unknown-tool hint alone didn't stop it inventing.
- **find-definition 0/3 → 1/3, from the path hint.** `"src" does not exist. "." contains: Sources/` led it to
  `Sources/App`; a second hint listed `Settings.swift` after a wrong guess. The other two seeds read files but answered wrongly.
- **The check split didn't move (9/15 throughout).** Its failures, fix-typo and join-two-files, are about writing the
  right content, which none of the changes from this round or the last addresses. So there's no evidence yet of generalizing. These
  are general mechanisms, not task-specific prompts, but "general" is a design claim until a check task improves.

## Limits found
- Banning the `<tool_call>` token doesn't stop a model that spells the tag out of ordinary tokens ("<", "tool",
  "_call", ">"). The 0.6B does that on the agent prompt. The loop takes such a reply as text and runs nothing.
- An answer-only turn produces an answer, not an action: a stuck gate run ends with text, not with TODO.md written.
