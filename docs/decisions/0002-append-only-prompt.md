# 0002 — Append-only prompts instead of re-rendering the official template

**Status:** revised 2026-11-30. The agent loop now defaults to the official history format; see "Revision" at
the end. The append-only format remains available (`--history as-generated`).

## Context
Each agent step sends the model the whole conversation so far. If the prompt for step n+1 starts with the
exact tokens of step n's prompt plus what the model generated, the KV cache from step n can be kept and only
the new part (tool results, mostly) needs prefill. That's performance item 1, and in an agent loop it's the
difference between re-reading ~1–4K tokens every step and reading a few hundred.

The official Qwen3 chat template re-renders history in a way that breaks this in two places:

1. **Thinking off.** The generation prompt pre-fills an empty `<think>\n\n</think>\n\n`. Once that turn is in
   history, the template drops the block on every assistant turn except the last one. So at every tool step,
   the previous assistant turn changes, and everything after it must be prefilled again.
2. **New user message.** Reasoning of all assistant turns before it is dropped.

Confirmed with transformers 5.24 (`oracle/make_chat_fixtures.py`, cases `tool_loop_no_thinking` and
`second_question_thinking`).

## Decision
`Qwen3Renderer` renders each message once, the same way no matter what follows it. History shows the model
exactly what it saw and wrote. Everything else matches the official template byte for byte, checked by
golden tests. The two differences are tested too: undoing them gives the official text exactly.

## Consequences
- Prefix reuse works on every step. (The local backend still keeps token IDs, because re-encoding text isn't
  guaranteed to give the generated IDs back.)
- History differs slightly from the training format: empty think blocks stay in tool loops (thinking off), and
  old reasoning stays after a new question (thinking on). The second also costs context. In single-task agent
  runs there's one user message, so it doesn't arise.
- **To measure in M1.5:** run the eval with both renderings (add an `official` mode that re-renders). Keep
  append-only unless task success drops beyond seed noise.
- Dropping old reasoning on purpose belongs in M2's context budget, as a traced compaction step.

## Revision (2026-11-30): measured, and the official format wins for the agent
The M1 gate runs measured exactly the trade-off above (`experiments/2026-11-30-gate-rerun/`, Qwen3-1.7B, thinking
off, Qwen's recommended sampling, 10 seeds per arm):

| | reached `write_file` | prompt tokens reused |
|---|---|---|
| as-generated (this decision) | 0 of 20 (round 1), 0 of 10 (round 2): list, read, read, repeat | 90% |
| official | 19 of 20 (round 1), 10 of 10 (round 2) | 88–89% |

The condition for keeping append-only ("unless task success drops beyond seed noise") is not met: with the empty
think blocks in history, the 1.7B loops every time.

**The cost was overstated above.** The official rule changes only the *latest* assistant turn at each step: the turns
before it were already rendered without the block on the previous step. So each step re-processes the last reply and
its tool results, not "everything after page 3". Measured: 1–2 points of cache reuse.

`HistoryFormat.official` reproduces the template's text exactly (tested on the fixtures where the formats differ),
and the local backend still reuses the model's own token IDs for each reply.
