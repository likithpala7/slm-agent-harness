# Evals

```
make eval LABEL=mine SEEDS=3                      # every task
make eval LABEL=mine MODE=edit SPLIT=check        # one mode, one split
make eval LABEL=mine ARGS="--tools read_file,list_dir,search_files"
make gate LABEL=x SEEDS=10                        # the M1 gate task alone (evals/gate/)
```
Results go to `evals/results/<label>.jsonl` (not committed; copy them into `experiments/` to keep them), traces to
`traces/eval-<label>-<task>-s<seed>.jsonl` (read with `make trace TRACE=...`). The summary reports passes per task,
then totals per **mode** and **split**.

## Modes and splits
- **mode** (decision 0005): `qa` (read-only questions), `edit` (precise changes), `workflow` (multi-step jobs; run
  through the open loop until `harness workflow` exists, then through it).
- **split**: `tune` tasks may shape harness changes; `check` tasks only confirm a change generalizes. Don't tune on check.

## A task (`evals/tasks/<id>.json`)
| field | meaning |
|---|---|
| `id`, `mode`, `split`, `about` | name, mode, split, and what it tests (and why) |
| `files` | the workspace: path → contents |
| `commits` | optional git history, oldest first: `{"message": ..., "files": {...}}` (after an initial commit of `files`) |
| `messages` | what the user types into `harness chat`, one per line |
| `allow_write` | paths whose writes/edits are approved; everything else needing approval is denied (no terminal) |
| `max_steps` | model turns per message |
| `args` | extra `harness chat` flags for this task (e.g. `["--context-budget", "4000"]`) |
| `workflow` | for workflow tasks: the `harness workflow` name that does this job |
| `checks` | all must pass; they grade the **last** message's run and the files afterwards |

## Checks
| type | passes if |
|---|---|
| `outcome` `is` | the run ended this way (`answered`, `stepLimit`, ...) |
| `answer_contains` `all` / `any` | the answer contains all / at least one of the strings (case-insensitive) |
| `answer_not_contains` `any` | the answer contains none of them |
| `called` `tool` | some call used this tool |
| `first_call` `tool`, `args` | the first call used this tool (and these arguments; paths normalized) |
| `max_calls` `n` | at most n calls, invalid ones included |
| `file_contains` `path`, `all` | the file exists and contains every string (case-sensitive) |
| `file_not_contains` `path`, `any` | the file exists and contains none of them |
| `file_contains_any_each` `path`, `groups` | for every group of words, the file contains at least one (case-insensitive) |
| `file_order` `path`, `first`, `then` | `first` appears before `then` in the file |

## Writing a good task
- Unambiguous wording: "write TODO.md" was read as `src/TODO.md` 42 times in 43.
- Check the result, not the method, unless the method is the point (`first_call` in the listing tasks).
- New tasks you didn't tune anything on belong in `check`.
