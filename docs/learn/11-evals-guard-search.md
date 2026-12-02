# 11 — An eval set, a repeat guard, and a search tool

Code: `evals/run.py`, `evals/tasks/*.json`; the guard in `AgentLoop.swift` (`blockRepeatedCalls`, `repeatReason`);
`Tools/SearchFiles.swift`. Results: `experiments/2026-12-02-eval-guard-search/`. Ideas from "Better Harnesses,
Smaller Models" (arXiv 2607.08938).

## The eval set
Each task is a JSON file: the files of a small workspace, the messages a user types, which writes are allowed, and
checks such as `answer_contains`, `file_contains`, `first_call` and `max_calls`. `evals/run.py` builds the workspace,
types the messages into `harness chat`, and grades the last message's run from the trace and the files afterwards.
```
make eval LABEL=mine SEEDS=3                       # all tasks
make eval LABEL=mine SPLIT=tune ARGS="--tools read_file,list_dir,write_file"
```
Tasks are split into **tune** (allowed to shape changes) and **check** (only for confirming them). The first prompt
experiment graded the same replies it tuned on, and picked a prompt that later broke multi-step runs.

## The repeat guard
Within one message's run, the loop remembers each call (tool name + arguments) and how it went. An identical call
isn't run again if it was a read (`isReadOnly` tools) and nothing has been written since, or if it was denied, or if
it failed. The model gets the reason instead ("Not run again: you already called read_file with exactly these
arguments…"). A successful write or command clears remembered reads and failures; denials stay. `--no-repeat-guard`
turns it off for comparisons.

Result: it blocks correctly and the model ignores it. That's still useful to know. The next step has to be stronger
than a message, e.g. a turn where a tool call isn't allowed.

## search_files
Plain-text search, case-insensitive by default, `path:line: text` per match, capped at 100. It skips hidden files,
symlinks (never followed), binaries and large files, so it can't leave the workspace or flood the context. It needs
no approval.

Result: the gate task passed 3/3 for the first time, because the search output was already close to the answer. But
another tool in the prompt changed other tasks: summarize-file now invents a `summarize_file` tool every time.

## Lessons
- **Shape tool output like the answer you want.** Copying is easy for a 1.7B; combining isn't.
- **Every tool is part of the prompt.** Adding one changes behaviour on tasks that never use it. Measure across the set.
- **A rule the model can ignore isn't a rule.** The guard's message was ignored 33 times; harness-enforced behaviour
  (not running the call) works, and the next step needs enforcement too.

## Exercises
1. Run `make eval LABEL=no-search SEEDS=3 ARGS="--tools read_file,list_dir,write_file,run_shell"`. Does summarize-file
   recover? What does that say about the cause of its regression?
2. Read `traces/eval-guard-search-gate-todos-s1.jsonl` with `make trace`. After writing TODO.md it calls `run_shell`
   twice. What is it trying to do, and what happens?
3. Add a task to `evals/tasks/` for something you'd ask the agent. Put it in the check split and run it.
