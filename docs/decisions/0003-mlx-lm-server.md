# 0003 — Using mlx_lm.server: /v1/completions, with its tool parser off

**Status:** accepted. Applies to mlx-lm 0.32.2 (pinned in `oracle/requirements.txt`).

## Context
The plan chose `/v1/completions` over `/v1/chat/completions` with `tools`, because the chat endpoint parses tool
calls on the server and silently drops malformed ones. The harness renders its own prompt and parses raw text
itself, so every call, valid or not, reaches the repair ladder.

Testing against a real server (M1 unit 5) found that 0.32.2 goes further:

1. **Tool calls are cut out of `/v1/completions` too.** If the model's chat template contains `<tool_call>`, the
   server loads a tool parser. Its output state machine (`make_text_state_machine` in `mlx_lm/generate.py`) moves
   tool-call text into a separate list. For `text_completion` responses that list is never sent. Result:
   `finish_reason: "tool_calls"`, `text: ""`. The model wrote 24 tokens, and none came back.
2. **`<think>` blocks are cut out too.** Thinking support is detected from the vocabulary (`<think>` exists), with no
   switch to turn it off.
3. **The prompt is tokenized with control-token matching on**, and the endpoint takes only text, not token IDs.

## Decision
- `make serve` starts the server with `--chat-template '{% for m in messages %}{{ m.content }}{% endfor %}'`. The
  harness never uses the server's template, and without `<tool_call>` in it no tool parser is loaded
  (`_infer_tool_parser` in `tokenizer_utils.py`). Verified: the live test gets the raw call back.
- `CompletionsServerBackend` fails loudly if a response still says `finish_reason: "tool_calls"`, instead of
  returning an empty turn the loop would take as a final answer.
- It refuses transcripts with thinking on (thinking off is the default anyway, see unit 07's sampling).
- Control-token strings inside content get a zero-width space after the first character before sending.

## Consequences
- The server backend works for the default setup, but depends on server internals. `LiveServerTests`
  (`HARNESS_SERVER=… make test-agent`) is the check to rerun after upgrading mlx-lm.
- The local backend has none of these limits. It's the reference; the server backend is for comparison and for
  running a model in a separate process.
- The server re-encodes our text, so a reply the model wrote with ordinary tokens (it does write `<tool_call>` that
  way sometimes) comes back as the control token. Its prefix cache stops matching from there. The local backend
  keeps the model's own IDs and doesn't have this problem.
