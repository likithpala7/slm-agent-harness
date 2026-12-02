# 13 — Writing the right content: held writes and edit_file

Code: `AgentLoop.swift` (`holdWritesAfterReads`, `heldWriteText`), `Tools/EditFile.swift`, `Tools/WriteFile.swift`
(`FileChange`, now shared). Results: `experiments/2026-12-02-hold-writes-edit-file/`.

## edit_file
```
edit_file  path: README.md   old_text: "teh"   new_text: "the"
```
- `old_text` must appear **exactly once**. Zero times: an error saying to copy the text from the file (and noting if it
  only differs in upper/lower case). More than once: include more surrounding text.
- It reuses `write_file`'s approval and safety checks through `FileChange`: a diff to approve, and a re-check that the
  path and the file are unchanged before writing.
- `--allow-write PATH` approves edits to that path too (`ToolRegistry.fileWriters`).

Why it helps a small model: to fix one word with `write_file`, the model has to copy the whole file back correctly. With
`edit_file` it writes only the change, so it can't damage the rest. fix-typo, a check task never used for tuning, went
0/3 → 3/3.

## Held writes
If a turn reads (successfully) and then calls `write_file` or `edit_file`, the write isn't run: its content was decided
before the reads' results existed. The model gets "Not run yet: … The results are above now. Call write_file again, using
what they contain." `--no-hold-writes` turns it off.

It fires as designed and didn't change the result: the 1.7B re-sends the identical write. The rule is still correct
(a write can't depend on reads it hasn't seen), but it isn't enough by itself.

## The recurring lesson
Every tool added so far changed behaviour on other tasks: search_files made summarize invent `summarize_file`; edit_file
coincided with that invented call coming back as untagged text. Measure the whole set after every change, and keep the
check split for judging.

## Exercises
1. Run `make eval LABEL=no-edit SEEDS=3 ARGS="--tools read_file,list_dir,search_files,write_file,run_shell"` and compare
   summarize-file with the default. Is the regression from edit_file, or noise?
2. In `ToolCallParser.untaggedCall`, untagged JSON only counts as a call if it names a real tool. Change it to also count
   unknown tools (as invalid calls). Which eval task should change, and how?
3. join-two-files still fails: the model re-sends its held write unchanged. Design the smallest harness change that would
   stop that, and say how you'd measure it.
