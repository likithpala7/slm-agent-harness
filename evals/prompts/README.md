# Prompts to edit and try by hand

Exactly what `harness run` sends the model (official history format, thinking off), as plain text you can edit.
Run one with:
```
./build/Build/Products/Release/harness generate --raw --file evals/prompts/gate-after-reads.txt \
    --temp 0.7 --top-p 0.8 --top-k 20 --seed 0
```
`--raw` sends the text as written (control tokens like `<|im_start|>` are real tokens). `--file` keeps the file
byte for byte; don't use `"$(cat file)"`, which drops the trailing newlines the prompt ends with. Change `--seed` to
sample again, or use `--temp 0` for greedy.

| File | What it is |
|---|---|
| `agent-step1.txt` | The agent's first step: system prompt, the four tools, one user message. Edit the user message. |
| `system-default.txt` | The built-in system prompt for the default `--profile full`, for `harness chat --system-file` / `harness run --system-file`. Copy it, edit it, pass the copy. |
| `gate-after-reads.txt` | The gate task after the model listed `src` and read both files: the step where it goes wrong. Today it re-reads `util.swift` and invents a third file instead of writing `TODO.md`. |

## The format
```
<|im_start|>system
...system prompt...
# Tools ... <tools>{json schema per line}</tools> ...<|im_end|>
<|im_start|>user
...the task...<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "read_file", "arguments": {"path": "src/app.swift"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
...what the tool returned...
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

```
The empty `<think>` block at the end tells the model to answer without reasoning (thinking off). Delete it to let it
think. Earlier assistant turns have no think block (that's the official format, which `harness run` uses).

## Ideas to try
- **Reword the task.** Does "with the file name for each" confuse it? Try "Each bullet: the file name, then the TODO text."
- **Edit the system prompt.** Add a line like "After reading the files you need, write the result; don't read them again."
- **Continue the conversation by hand.** Paste the model's reply as a new assistant turn, then a `<tool_response>`
  with what the tool would return, and run again: you are the agent loop.
- **Give it the answer format.** End the user message with an example bullet.
- **Compare models:** add `--model models/Qwen3-0.6B-4bit`.

When an edit helps, check that it holds across seeds, then make it a real change and measure it with `make gate`.
The files were rendered with the official chat template from `experiments/2026-11-28-system-prompt/variant-c.json`;
if the system prompt or tools change, they need regenerating.
