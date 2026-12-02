# 12 — Enforce, don't ask: answer-only turns and error hints

Code: `AgentLoop.swift` (`answerOnlyWhenStuck`, `stuckThisStep`), `GenerationOptions.forbidToolCalls`,
`Generator` (`bannedTokens`), `Workspace.nearbyHint`, the unknown-tool message in `ToolCallParser`.
Results: `experiments/2026-12-02-answer-only-hints/`.

## The answer-only turn
A step is **stuck** when every call in it was invalid, blocked as a repeat, or over the per-turn cap. The first stuck
step's errors are the re-prompt. After the second in a row, the loop:
1. appends a user message: "Stop calling tools now: the last calls could not help. Answer the user directly…"
2. runs one turn with `forbidToolCalls`: the `<tool_call>` token's logit is set to -inf (`Generator.bannedTokens`;
   on mlx_lm.server, `logit_bias {"151657": -10000}`)
3. takes whatever text comes back as the answer and ends the run.

If the run gets stuck on its last step, the answer-only turn may run one step past `--max-steps`. `--no-answer-only`
restores the old behaviour (stop with no answer), for comparisons.

**Why it works when the repeat guard's message didn't:** the message is a suggestion the model can ignore. A banned
token is not. Lesson 3 from unit 11: a rule the model can ignore isn't a rule.

**Its limit:** a model can still spell the tag out of ordinary tokens. The 0.6B does. Then the "answer" is a written-out
call, and nothing runs.

## Error hints
- **Missing path:** `"src" does not exist. "." contains: Sources/`. The closest existing folder is listed (up to 20
  entries, hidden ones skipped), and **only if it's inside the workspace**: an outside path gets no listing.
- **Unknown tool:** "If none of them fits, don't call a tool: answer the user in plain text."

The path hint is what found the answer in find-definition: the model went from `src` to `Sources` to `Sources/App`
to `Settings.swift`, each step taken from a hint.

## Exercises
1. In `traces/eval-hints-answer-only-summarize-file-s0.jsonl` (`make trace TRACE=...`), find the answer-only turn. What
   did the model try twice before it, and what does the forced answer contain?
2. Make the threshold 1 instead of 2 (`allowedConsecutiveInvalidSteps`). What would you expect for summarize-file and
   for gate-todos? Run `make eval SPLIT=tune` to check.
3. The check split's failures (fix-typo, join-two-files) are about content, not loops. Read one trace each. Which
   harness change would you try, and how would you know it worked?
