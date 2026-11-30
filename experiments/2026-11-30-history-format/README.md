# History format: append-only vs official re-rendering (2026-11-30)

**Question:** the M1 gate task failed in `harness run` (Qwen3-1.7B looped: list, read, read, repeat). Is our
append-only history (decision 0002: empty `<think>` blocks kept on earlier turns) the cause?

**Setup:** `run.py`. Python reference, the gate task with real tools on a fresh copy of the workspace each run,
thinking off, system prompt and tools from `AgentPrompt`. Greedy plus 5 seeds at temperature 0.7 / top-p 0.9.
Only `TODO.md` may be written, and shell is denied, as in the gate run.

## Result: 0/6 for both
```
append   greedy and all 5 seeds: list_dir read_file read_file, repeated until the 12-step limit
official greedy: reads, then write_file to src/todo.md copying whole files, cut off at the token cap (invalid)
official seed 0: wrote TODO.md listing file names (one invented: src/src.swift), no TODO text
official seed 4: wrote src/TODO.md with "TODO: add file name for each", then asked the user to confirm
others:          reads, then repeated invalid (cut-off) write_file calls
```
- **The history format isn't what makes the task fail.** The official format fails too, differently: it reaches
  `write_file` but writes the wrong file or the wrong content.
- **The simulation reproduces the harness exactly** (the same greedy loop, step for step), an independent check
  that `harness run` feeds the model what we intend.
- The append format loops even with sampling at 0.7/0.9, which the official one doesn't. That fits Qwen's warning
  about repetition, but 6 runs per arm can't separate format from luck. M1.5's eval decides decision 0002 with more
  tasks and seeds.

The task needs reading two files, extracting three lines, and writing them in a new format. With thinking off,
the 1.7B does each step but doesn't put them together. With thinking on (in `harness run`), it reasoned in circles
until the 1,024-token limit without making a call.
