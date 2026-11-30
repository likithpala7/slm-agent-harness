# 09 — Backends: the model behind the loop

Code: `Packages/AgentKit/Sources/AgentKit/Backends/` (`ModelBackend`, `CompletionsServerBackend`) and
`Packages/LocalBackend/` (new package: `LocalModelBackend`). Tests: `BackendTests.swift` (`make test-agent`),
`LocalModelBackendTests.swift` (`make test-backend`). Decision: `docs/decisions/0003-mlx-lm-server.md`.

## The contract
```swift
protocol ModelBackend {
    func complete(_ transcript: Transcript, options: GenerationOptions) -> AsyncThrowingStream<BackendEvent, Error>
}
// events: .text("piece") ... then .done(Completion(raw:, finish:, usage:))
```
- **Raw text, always.** The backend never looks for tool calls. `ToolCallParser` does, on the raw text, so a broken
  call is visible no matter which engine produced it.
- **`finish`** is `endOfTurn`, `tokenLimit` (feed to `parse(hitTokenLimit:)`, unit 07) or `cancelled`.
- **`usage.reusedPromptTokens`** says how much of the prompt was already in the cache.
- **Stopping:** stop iterating the stream and generation stops.

The package layout keeps the layers honest: AgentKit has no MLX, InferenceKit has no agent concepts, and
**LocalBackend** is the only package that links both.

## The local backend: reusing the cache across agent steps
```
step 1 prompt:  [system + tools + user + gen prompt]                         → prefill all, generate reply
step 2 prompt:  [system + tools + user + gen prompt][reply][tool results + gen prompt]
                 └────────────── already in the cache ────────┘└── only this is new ──┘
```
For each request: encode the transcript, take the longest common prefix with the tokens in the cache, `trim` the
cache back to it (unit 03), and prefill only the rest. The test `nextAgentStepReusesTheWholeCache` checks that
step 2 reuses **every** token of step 1's prompt and reply: under 40 new tokens out of ~750.

This works because of decision 0002 (append-only rendering). With the official template, the earlier turn would
change at every step, and the reuse would stop there.

### Keeping the model's own token IDs
Encoding the reply's *text* again isn't safe. The test found a real case: the 0.6B wrote `<tool_call>` as four
ordinary tokens (`<`, `tool`, `_call`, `>`), but encoding that text gives the single control token. The re-encoded
prompt was 5 tokens shorter and **didn't match what the model wrote**, so the cache match ended there.

So the backend remembers every reply's exact IDs, keyed by its raw text, and uses them when that reply comes back
in the transcript. `repliesComeBackAsTheirOwnTokenIDs` checks it.

### Exact? Within bf16
Same tokens, filled into the cache two ways (one token at a time vs. one prefill), give logits up to **0.375** apart
here, with the same top token. That's unit 03's shape effect (Python's mlx shows up to 0.625). So a reused run can
differ from a fresh run in a near-tie. That's accepted and tested with a tolerance
(`incrementalCacheMatchesOnePrefillWithinTolerance`).

### Encoding, end to end
The backend encodes part by part (header, each message, generation prompt), with control tokens by ID and all
text through `encodeLiteral`. `promptTokensMatchTheOfficialTemplate` closes the loop from unit 06: for all 8
fixture conversations, the IDs equal the official chat template's, token for token.

### Threads
All model work runs on one serial queue: one request at a time, and MLX never touched from two threads.

## The mlx_lm.server backend: what the plan got wrong
The plan said: use `/v1/completions` with our own prompt, so malformed calls stay visible. Running it against the
real server showed that in mlx-lm 0.32.2, **the server cuts tool calls out of `/v1/completions` responses too**:
```
{"finish_reason": "tool_calls", "text": ""}      ← the model wrote a 24-token call; none of it came back
```
Its output state machine moves `<tool_call>…</tool_call>` and `<think>…</think>` into separate fields that
text completions never send. The fix (decision 0003):
- `make serve` replaces the server's chat template (which the harness never uses) with one that doesn't mention
  `<tool_call>`, so no tool parser is loaded. After that the live test gets the raw call back.
- If a response still says `tool_calls`, the backend throws. An empty turn would look like a final answer.
- Thinking mode is refused: `<think>` stripping can't be turned off.
- The server tokenizes our prompt text with control-token matching on, so control-token strings in file contents
  get a zero-width space after the first character before sending.

Run the live test yourself:
```
make serve MODEL=models/Qwen3-0.6B-4bit          # in one terminal
HARNESS_SERVER=http://127.0.0.1:8080 make test-agent
```

## Exercises
1. In `LocalModelBackend.run`, remove `reuse = min(reuse, prompt.count - 1)`. Which test fails, and what goes wrong
   when the whole prompt is already cached?
2. Start the server with plain `make serve` but remove the `--chat-template` line. Run the live test and read the
   failure. Then look at the server's log: where did the tool call go?
3. Change `encode` to skip the `generated` lookup (always re-encode the text). Which test fails? Using
   `usage.reusedPromptTokens`, work out how many tokens step 2 has to prefill now, and why.
