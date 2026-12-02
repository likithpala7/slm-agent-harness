# 16 — Decide, then force: choosing the tool for the model

Code: `Loop/ToolChoice.swift` (`ToolChoice`, `DecisionPrompt`), the decision block at the top of each step in
`AgentLoop.swift`, `MoveScoringBackend` and `GenerationOptions.prefix` (`ModelBackend.swift`), `scoreMoves` in
`LocalModelBackend.swift`, `Generator.nextTokenLogProbs`. Results: `experiments/2026-12-03-decide-then-force/`.

## Try it
```
./build/Build/Products/Release/harness chat --workspace . --tool-choice fresh
```
Before each model turn you'll see the scores, e.g. `⚖ list_dir 92% · read_file 6% · answer 2%`.

## Step 1: score every move
At the point where the model would start its reply, the local backend measures:
- **P(call)**: the probability that a tool call starts here, either the `<tool_call>` control token or the tag spelled
  out in ordinary tokens (`<` `tool` `_call` `>\n`). The 0.6B often spells it out; counting only the control token made
  "answer" look likely when it wasn't. **P(answer) = 1 − P(call).**
- **Which tool**: feed `<tool_call>\n{"name": "` and read the probability of each tool name's tokens. Every built-in
  name is two tokens with a distinct first token (`read`, `list`, `search`, `edit`, `write`, `run`), checked against the
  tokenizer. Each tool gets P(call) × its share.

All of it runs on the KV cache: the prompt is computed once, then a few one-token steps that are trimmed away again.
Afterwards the cache holds exactly the prompt, ready for the forced generation.

## Step 2: force the winner
- **A tool wins:** `GenerationOptions.prefix` = `<tool_call>\n{"name": "list_dir", "arguments":`. The harness writes that;
  the model continues with ` {"path": "docs"}}\n</tool_call>`. `Completion.raw` includes the prefix, and the local
  backend keeps the prefix's token IDs in its reply record, so history and the cache stay exact.
- **Answer wins:** `<tool_call>` is banned for the turn, and whatever comes back is the answer (nothing in it runs).

## Full or fresh
- `--tool-choice full` scores the whole conversation, the same prompt the model would generate from. It fixes format
  (no invented tools, no broken structure), but the choice is still the model's, made with all the recent text it tends
  to copy from.
- `--tool-choice fresh` scores a short prompt built for the decision (`DecisionPrompt.fresh`): the conversation's own
  system prompt and tools, and one user message with the latest request and a note of the steps done so far (only the
  start of the two most recent results). It gets its
  own KV cache in the backend, so the conversation's cache isn't evicted at every step. The arguments are still written
  in the full conversation, where the details are.

## Limits
- Local backend only: `mlx_lm.server` doesn't return the probabilities this needs (`--tool-choice` refuses `--server`).
- One forced tool per turn (the model may still add calls after it, and they run).
- The model's judgement is still the model's. Fresh only removes what it might copy from.

## What the measurement showed
| | tune | check |
|---|---|---|
| free | 28/51 | 12/33 |
| full | 29/51 | 12/33 |
| fresh, first version | 7/51 | 3/33 |
| fresh, fixed | 25/51 | (not run) |

- Full ties free: the forced choices are the ones the model would have made, and the structure it guarantees was
  mostly already handled by the repair ladder and the answer-only turn.
- The first fresh prompt ended "What is the next step?". The model answered by *describing* a call as untagged JSON,
  which counts as "answer" (calls are detected by their tag), so nothing ran. A question invites a description; an
  ordinary request invites an action. The fixed version is an ordinary agent turn.
- So it stays an option (`--tool-choice`), off by default. Lesson: forcing the format doesn't make the choice better.

## Exercises
1. Run `harness chat --tool-choice full` and ask the "what files are in docs" questions from your earlier session. Do
   the `⚖` scores explain the choices you saw back then?
2. Why is P(answer) computed as 1 − P(call) rather than from the probability of some "answer" token? What does the
   spelled-out tag (`<` `tool` `_call`) teach about measuring a model's intent from one token?
3. Fresh v1 failed because of one line of wording. Write an eval task that would catch that kind of framing failure
   directly.
