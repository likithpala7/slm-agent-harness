# Holding writes made before reads, and edit_file (2026-12-02)

**Question:** the two check-split failures left after `2026-12-02-answer-only-hints` are about content:
- **join-two-files:** read, read and write in one turn; the write had file names, not contents.
- **fix-typo:** rewriting the whole file to fix one word lost the heading's "#".

Two changes:
1. **Hold writes.** A `write_file` or `edit_file` in the same turn as earlier successful reads isn't run; the model is told
   the results are visible now and to write again (`holdWritesAfterReads`, `--no-hold-writes`).
2. **edit_file.** Replace one exact piece of text (`path`, `old_text`, `new_text`). It must match exactly once, and it goes
   through the same diff approval and checks as `write_file` (shared `FileChange`). An allowed write path covers both tools.

**Setup:** `make eval`, 9 tasks x 3 seeds. "hold" excluded edit_file (`--tools ...`); "hold-edit" is the new default.

| task (split) | hints + answer-only (before) | + hold writes | + hold writes + edit_file |
|---|---|---|---|
| docs-after-listing (tune) | 3/3 | 3/3 | 3/3 |
| find-definition (tune) | 1/3 | 1/3 | 0/3 |
| gate-todos (tune) | 3/3 | 3/3 | 3/3 |
| summarize-file (tune) | 3/3 | 3/3 | 2/3 |
| count-files (check) | 3/3 | 3/3 | 3/3 |
| fix-typo (check) | 0/3 | 0/3 | **3/3** |
| join-two-files (check) | 0/3 | 0/3 | 0/3 |
| learn-after-docs (check) | 3/3 | 3/3 | 3/3 |
| read-config-value (check) | 3/3 | 3/3 | 3/3 |
| **tune / check** | **10/12, 9/15** | **10/12, 9/15** | **8/12, 12/15** |

## What happened
- **edit_file: fix-typo 0/3 → 3/3, the first gain on the check split.** One call each time:
  `edit_file README.md "teh" -> "the"`. Nothing else in the file can be lost.
- **Hold writes: fires, changes nothing.** In join-two-files the write is held, and the next turn re-sends the *identical*
  write (`"greeting.txt\n\nfarewell.txt"`), with the file contents right above it. The model copies its own last call;
  the same recency copying seen in the chat sessions.
- **Tune regressions with edit_file in the prompt:** find-definition 1/3 → 0/3 (it was 1/3, so possibly noise) and
  summarize-file 3/3 → 2/3. The failed summarize answered with the text
  `{"name": "summarize_file", ...}`: an invented call written *without tags*. The parser takes untagged JSON as a
  call only if it names a real tool, so this one became the "answer", and the answer-only turn never triggered.
  Again: adding a tool changes behaviour on tasks that don't use it.

## Follow-ups this suggests
- Treat untagged JSON naming an *unknown* tool as an invalid call (so the stuck logic and answer-only turn apply),
  instead of as the answer.
- For held writes: block a retry identical to the held write, saying the content still lacks what was read.
