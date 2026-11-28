# 07 — Reading tool calls, and repairing them

Code: `Packages/AgentKit/Sources/AgentKit/ToolCalls/` (`ToolCallParser`, `JSONRepair`, `ArgumentValidator`).
Tests: `ToolCallParserTests.swift` (`make test-agent`).

## The job
The model replies with plain text. Somewhere in it there may be one or more calls:
```
<think>
Two files.
</think>

Reading both.
<tool_call>
{"name": "read_file", "arguments": {"path": "a"}}
</tool_call>
```
`ToolCallParser.parse(raw, tools:)` takes that apart into reasoning, visible content and a list of
`CallAttempt`s. Each attempt is either a usable `ToolCall` or a `ToolCallError` whose message is written for the
model. The raw text is kept as is: it goes into history unchanged (unit 06).

## The repair ladder
Every call climbs the same rungs, and the result records which ones it needed:

| Rung | What | Recorded as |
|---|---|---|
| 1 | Strict JSON parse (unit 05) | nothing: the call was valid as written |
| 2 | Mechanical fixes, then strict parse again | one `Repair` per fix that changed the text |
| 3 | Shape: `{"name": string, "arguments": object}` | `argumentsAsString`, `missingArguments` |
| 4 | Known tool; arguments match its schema | `coercedArguments`, or an error |
| 5 | One re-prompt with the error (the loop, M1 unit 6) | — |

**Strict first.** Fixes only run when the strict parse fails, so a valid call always reports zero repairs. That
keeps M1.5's numbers honest: "valid as written" and "valid after help" are counted separately.

**The fixes** (`JSONRepair.swift`), in this order:
- `codeFence`: strip a ```` ```json ```` wrapper.
- `controlCharacters`: raw newlines and tabs inside strings become `\n`, `\t`. Common in shell scripts and file
  contents.
- `pythonLiterals`: `True`/`False`/`None` outside strings.
- `extraClosers`: `{...}}}`, with extra closing brackets after a complete value.
- `unclosedBrackets`: close an open string, then open brackets, innermost first.
- `trailingCommas`: last, because closing `{"a": 1,` creates the trailing comma.

Each fix tracks whether it's inside a string, so `"echo '{a, }]' True,}"` as a value is never touched. Fixes
that would *guess* are left out on purpose: single quotes (is `'` a quote or an apostrophe?) and unquoted keys.
For those the model gets the parse error and writes the call again.

If the fixes don't produce valid JSON, the error reported is the one in **what the model wrote**, not in our
half-repaired version, and no repairs are recorded.

**Untagged calls.** Sometimes the whole answer is just the JSON, with no tags. It's taken as a call only if it
names one of our tools. Then it counts even with bad arguments, so the model gets feedback instead of the run
ending with JSON as its "answer".

## Argument checking (`ArgumentValidator.swift`)
A small subset of JSON Schema: `type`, `properties`, `required`, `items`, `enum`, `minimum`, `maximum`,
`additionalProperties`. Errors name the exact argument:
```
Invalid arguments for read_file: unknown argument 'file' (known: path); missing required argument 'path'
Invalid arguments for write_files: missing required argument 'files[0].text'
```
**Stricter than JSON Schema:** unknown arguments are errors unless `additionalProperties` is `true`. A model that
writes `file` instead of `path` should hear about it, not have the tool run without the argument.

**One coercion:** `"30"` for an integer, `"true"` for a boolean, `30.0` for an integer. Only exact matches
(`"ten"` stays an error), and it's recorded as a repair.

## What real outputs showed
Before committing, I sampled both models with the three test tools: 6 tasks × 3 seeds × thinking on/off,
temperature 0.7, one-turn prompts. That's 72 outputs from the Python reference, parsed with this code:

| | valid call | answered without a call | ran out of tokens while thinking |
|---|---|---|---|
| 0.6B, thinking off | 11/18 | 7 | 0 |
| 0.6B, thinking on | 7/18 | 5 | 6 |
| 1.7B, thinking off | **18/18** | 0 | 0 |
| 1.7B, thinking on | 12/18 | 0 | 6 |

- **No malformed JSON at all** in fresh one-turn prompts. Repairs should matter more deep into long contexts, and
  M1.5 measures that instead of assuming it.
- **The 0.6B often refuses** ("I don't have access to files") with the tools right there. That's a model limit,
  not a parsing problem.
- **Thinking costs tokens.** A third of thinking runs used all 400 tokens before reaching a call. With a 4–8K
  context, thinking off is the better default.
- **The one repaired call taught us a rule.** The 1.7B was cut off by the token limit at
  `{"command": "make test",`, just before writing the 2-minute timeout it was asked for. `unclosedBrackets` made
  it a valid call, **without the timeout**. Closing brackets can't know what was cut off, so with
  `hitTokenLimit: true`, a call still open at the end is rejected (`truncated`) instead of completed. Brackets are
  still closed when the model ended its own turn mid-call; it chose to stop there.

## Exercises
1. Move `trailingCommas` before `unclosedBrackets` in `ToolCallParser.fixes`. Which test fails, and with what
   input?
2. Why is `"echo '{a, }]' True,}"` safe from every fix? Find the part of each fix that makes it safe. Then write a
   string value that a fix would damage if it ignored backslash escapes. (Hint: `\"` inside a string.)
3. `ToolCallError.feedback` is what the model reads after a bad call. Rewrite it for the 0.6B, which tends to
   apologise instead of retrying. What would you measure in M1.5 to know whether your version is better?
