# M1 gate re-run: sampling, presence penalty, history format (2026-11-30)

**Question:** with Qwen's recommended sampling (option 1 of the gate decision), does Qwen3-1.7B complete the gate
task? If not, what changes its behaviour?

**Setup:** `run.sh` runs `harness run` on a fresh copy of a small project (3 TODOs in `src/app.swift` and
`src/util.swift`). Only `TODO.md` may be written; shell is denied (no terminal). Thinking off, temperature 0.7,
top-p 0.8, top-k 20, 12 steps, 10 seeds per arm. `check.py` counts a run as a success only if `TODO.md` contains all
three TODO texts and both file names. Traces are in `traces/gate-rerun-*` (not committed).

## Round 1: "write them to TODO.md" (`results-ambiguous-task.jsonl`)
| history | presence penalty | success | reached write_file | note |
|---|---|---|---|---|
| as-generated | 0 | 0/10 | 0/10 | list, read, read, repeat; all 10 seeds identical |
| as-generated | 1.5 | 0/10 | 0/10 | identical to the above |
| official | 0 | 0/10 | 10/10 | wrote to `src/TODO.md` (denied) |
| official | 1.5 | 0/10 | 9/10 | same |

- Different seeds gave identical runs: at each tool-call step the top token has over 80% of the probability, so
  top-p 0.8 keeps just one. Sampling isn't broken (`harness generate` gives different prose per seed).
- 42 of 43 writes targeted `src/TODO.md`. That's a fair reading of the task, so the wording was fixed for round 2.

## Round 2: "write them to TODO.md in the workspace root" (`results.jsonl`)
| history | success | wrote TODO.md | partly right |
|---|---|---|---|
| as-generated | 0/10 | 0/10 | — |
| official | 0/10 | 6/10 | 2/10: both of app.swift's TODOs, exact text; util.swift and file names missing |

The other 4 official runs that wrote listed file names (one invented) instead of TODOs.

## Conclusions
- **History format is the lever** for looping: the agent default is now `official` (decision 0002, revised).
- **Sampling settings and presence penalty don't matter here** (both stay: Qwen recommends them, and they matter for
  prose).
- **The 1.7B still can't do this task correctly.** It now reaches the write step reliably, but extracting the lines
  from two files into a list is beyond it in this setup.
