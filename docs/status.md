# Where the harness stands (after M1 and cancellation)

A review point. It covers what exists, how well it works, what changed from the plan, what we learned, and the choices
for what comes next.

## In one paragraph
A from-scratch Swift harness that runs Qwen3-1.7B (4-bit) on the Air's GPU through our own MLX model code, and uses it
as an assistant for one project folder (decision 0005). It answers questions about the folder and makes small,
precise edits through an open agent loop. Multi-step jobs are written as code ("workflows"), and in them the model only
makes narrow decisions. Every write and shell command asks first. No agent framework is used anywhere.

## How well each mode works
1.7B model, Qwen's recommended sampling, 3 phrasings per task. *Tune* tasks are the ones we've looked at while making
changes. *Check* tasks were written blind and are only examined once, after which they move to tune.

| Mode | How it runs | Tune | Check | Verdict |
|---|---|---|---|---|
| Q&A | open loop | 18/27 | 8/12 | mostly works |
| Edits | open loop | 7/15 | 4/12 | weakest |
| Workflows | `harness workflow` | 9/9 | 9/9 | reliable |
| (same workflow tasks, open loop) | open loop | 3/9 | 0/9 | why workflows exist |

Speed and memory (`docs/learn/04-generate.md`): decoding runs at 60–71 tok/s against a ~100 tok/s bandwidth ceiling.
Peak memory is about 960 MB with the model loaded. The first token takes 0.3–0.6 s once the model is warm.

## What's built
About 6,200 lines of source and 3,400 lines of tests, in three packages and one app:

| Part | What it does | Walkthroughs |
|---|---|---|
| **InferenceKit** (MLX) | Loading, the Qwen3 forward pass written by hand, our own KV cache (trim, shrink), sampler (temperature, top-p, top-k, presence penalty, banned tokens), generate loop | 00–04 |
| **AgentKit** (no MLX) | JSON, transcript and Qwen3 renderer, tool-call parser and repair ladder, six tools with a workspace fence and approvals, agent loop and its guards, context budget, decide-then-force, workflows, cancellation | 05–17 |
| **LocalBackend** | Connects the two: keeps exact reply token IDs, reuses the KV cache across turns, scores moves | 09, 16 |
| **Apps/harness** | `chat`, `run`, `workflow`, `generate`, `spike` | — |
| **evals/** | 28 tasks × 3 phrasings, temporary workspaces, programmatic checks, JSONL results, `trace.py` | 11, `testing.md` |

Tests: `make test-agent` (135 tests, no GPU), `make test-inference` (golden tests against the Python oracle), and
`make test-backend`.

## What moved the numbers, and what didn't
Each row is a recorded experiment in `experiments/`.

| Change | Effect | Kept? |
|---|---|---|
| Tool-aware system prompt | replies with no call went from 19 to 0; hold-out first calls 1/20 → 10/20 | yes |
| Official history format (vs append-only) | append-only looped on every seed; official doesn't | yes (default) |
| Qwen's sampling instead of greedy | greedy sent all 10 seeds down the same loop | yes |
| Repeat guard + `search_files` | gate-todos 0/3 → 3/3 | yes |
| Answer-only turn when stuck, error hints | summarize-file 0/3 → 3/3 | yes |
| Hold writes made after reads, `edit_file` | edits stopped writing from stale guesses | yes |
| Context budget (compaction) | memory stays bounded, but long-reads 3/3 → 0/3: the model doesn't re-read what was removed | yes, budget 8192 |
| Tool profiles (fewer tools per mode) | gate-todos fell to 0/3 | no (default `full`) |
| Workflows | 3/18 → 18/18 on the same jobs | yes |
| Decide-then-force | full ties free; fresh is worse | off by default |

**The pattern:** changes that take structure off the model's hands worked. These were code-defined steps, error
messages that say what to do next, and a forced answer when the model is stuck. Changes that try to steer *which*
tool the model picks didn't (profiles, decide-then-force). A 1.7B can reliably fill in a step. It is unreliable at
planning a sequence of steps.

## Where it fails today
- **Edits on the check split (4/12).** edit-add-import and edit-new-file are 0/3, and insert-under-heading and
  join-two-files are 0/3 on tune.
- **Locating things.** where-configured is 0/3. mentions-across-files is 1/3 because a plain-text search for "retries"
  misses "retry".
- **Recovering after compaction.** long-reads fails once old results are removed.
- **Choices that flip with wording.** In chat, the same question works or doesn't depending on phrasing and
  recent context. The scores are close to 100% confident either way, so the model isn't uncertain; it's copying.

## What changed from the plan
- **Scope narrowed** (0005): open-ended coding is out, and folder Q&A, edits and workflows are in.
- **Brought forward from M2:** the context budget. Also added beyond the plan: workflows, decide-then-force,
  `harness chat`.
- **Not done yet from M1.5:** `harness bench`. The speed figures above are one-off measurements without thermal
  control. The eval became 28 tasks × 3 phrasings rather than 20 tasks × 3 seeds, because seeds alone gave
  near-identical runs at top-p 0.8.
- **Done from M2:** Ctrl-C cancellation at every point of a run (`docs/learn/17`). It also found and fixed a bug
  where every shell command started with SIGTERM blocked.
- **Not started:** the rest of M2 (Foundation Models, cloud backend, router), M3 (sandbox,
  MCP), M4, M5, and the performance track. No 4B reference run.

## Suggested study order
1. `docs/learn/06` → `07` → `10`: how a turn becomes a prompt, how calls are parsed and repaired, how the loop runs.
2. `docs/learn/15` and `docs/decisions/0005-scope.md`: why workflows, and what the harness is for.
3. One experiment end to end. `experiments/2026-12-03-workflows/` is short and clear.
4. Try it: `harness chat --workspace .` and `harness workflow docs-index --workspace . --folder docs/learn`.

## Choices for next
1. **Edits:** read the failing edit traces on tune and fix what they show.
2. **More workflows:** for example a deterministic `replace` or `insert-under-heading`, so that common edits stop
   depending on the open loop.
3. **Search that matches word stems,** for the "retries" vs "retry" miss.
4. **The sandbox for `run_shell`** (M3): Seatbelt, no network, writes only inside the workspace.
5. **`harness bench`** (M1.5).
6. **Performance track:** prefix caching to disk, `compile`, an 8-bit KV cache.
