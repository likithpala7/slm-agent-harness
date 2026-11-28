# System prompt and tool descriptions (2026-11-28)

**Question:** in the first sampling run, the 0.6B often said it couldn't run commands, even with `run_shell`
offered. Does a system prompt that explains the tools, plus clearer tool descriptions, fix that?

**Setup:** `run.py`. Python reference (mlx-lm 0.32.2), thinking off, temperature 0.7, top-p 0.9, 5 seeds,
max 200 tokens, first reply only, graded for being the *right* call. 10 tasks: the original 6, plus 4 hold-outs
(`*`) written before any results were seen. Every reply is in `results.jsonl`.

| Variant | System prompt | Tools | Prompt tokens |
|---|---|---|---|
| A | none | the 3 test tools from `oracle/make_chat_fixtures.py` | ~330 |
| B | the agent prompt | same 3 | ~515 |
| C | the agent prompt | the 4 real built-ins, rewritten descriptions | ~695 |

## Results: correct first calls out of 5
```
                    Qwen3-1.7B        Qwen3-0.6B
task                A    B    C       A    B    C
notes               5    5    5       4    1    2
src_hidden          5    5    5       5    4    5
make_test           5    5    5       0    0    0
count_lines         0    0    0       0    0    0
readme_docs         5    5    5       5    0    0
hello_py            2    0    4       1    0    0
git_installed *     0    5    5       0    0    0
build_size *        0    0    0       0    0    0
find_main *         0    0    0       0    0    0
fix_typo *          1    5    5       0    0    0
first 6         22/30 20/30 24/30  15/30  5/30  7/30
hold-out        1/20 10/20 10/20   0/20  0/20  0/20
no call at all     19     0     0     33    23    24
```
What the incorrect replies were (all 50 per cell):

| | correct | `list_dir` first | other wrong call | text, no call |
|---|---|---|---|---|
| 1.7B A | 23 | 5 | 3 | 19 |
| 1.7B C | **34** | 15 | 1 | **0** |
| 0.6B A | 15 | 0 | 3 | 32 |
| 0.6B C | 7 | 13 | 7 | 23 |

## What it means
- **For the 1.7B, the prompt works.** Replies with no call went from 19 to 0. Hold-out tasks went from 1/20 to
  10/20: it now uses the shell for "is git installed?" and reads README.md before editing it. C's `write_file`
  also fixed `hello_py` (4/5). **Adopted: variant C** is now `AgentPrompt` in AgentKit, checked against
  `variant-c.json` by `AgentPromptTests`.
- **Most of the 1.7B's remaining "failures" aren't failures.** For `count_lines`, `build_size` and `find_main`, every
  reply was `list_dir` on the right folder (`Sources`, `build`, `src`). That's a reasonable first step for an agent
  that gets more steps. First-reply grading can't tell exploring from flailing; multi-step task success (M1.5)
  can. Whether it then reaches `wc`/`du`/`grep` or reads files one by one is the real question.
- **For the 0.6B, the prompt makes things worse** (15/30 → 7/30 on the first six). It calls tools more often, but
  starts with `list_dir "."` even when told the exact file name, and in 7 of 50 replies it just repeated the question
  back. The prompt doubles the input it has to follow (330 → 695 tokens). It still never used the shell. **The
  0.6B isn't a viable agent model here**: it stays for fast tests only.

## Caveats
- One run, 5 seeds, first reply only, and graders are simple pattern checks (see `TASKS` in `run.py`). Differences of
  one or two replies are noise.
- The hold-outs are no longer unseen: I've now read the results, so tuning the prompt against them would overfit.
  The next prompt change should be judged on M1.5's frozen eval instead.
- No real workspace: tools weren't executed, so this says nothing about how a run continues after the first call.
