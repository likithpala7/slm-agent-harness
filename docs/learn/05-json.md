# 05 — JSON we own: ordered, literal, strict

Code: `Packages/AgentKit/Sources/AgentKit/JSON/` (`JSONValue`, `JSONParser`, `JSONPrinter`). Tests:
`Packages/AgentKit/Tests/AgentKitTests/JSONTests.swift` (`make test-agent`).

## Why not Foundation's JSON
The agent loop handles JSON in three places: tool schemas in the system prompt, tool calls the model writes, and
the arguments we print back into history. Two of those end up in the prompt, so their exact bytes matter.

The Qwen3 chat template prints JSON with Python's `json.dumps(x, ensure_ascii=False)`:
```
{"type": "function", "function": {"name": "read_file", ...}}
       ^ space after ':'      ^ space after ','     keys in the order given
```
`JSONEncoder` writes no spaces and doesn't promise any key order. `JSONSerialization` parses into an
`NSDictionary`, which has no order. Either one would change the prompt and its tokens. So `JSONValue` keeps:
- **Objects as ordered member lists.** Duplicate keys are kept too, and lookup returns the last one, as Python does.
- **Numbers as their literal text.** `1.50` prints back as `1.50`. Converting to `Double` would print `1.5`, and
  big integers would lose precision.

Dictionary literals in Swift keep source order, so a schema written in code prints in the order written:
```swift
let schema: JSONValue = ["type": "object", "properties": ["path": ["type": "string"]], "required": ["path"]]
```

## The printer
It matches `json.dumps(…, ensure_ascii=False)`. Only `"`, `\` and characters below U+0020 are escaped.
`\n \r \t \b \f` get short escapes; other control characters get lowercase `\u00XX`. Everything else, including
é, 日本, 🤖 and even DEL, is written as is. (Python's *default*, `ensure_ascii=True`, would write `é`. The template
overrides it.)

## The parser: strict on purpose
Plain RFC 8259: no comments, no trailing commas, no single quotes, no raw newlines in strings, nothing after the
value. Small models break every one of those rules. We still don't accept them here, because fixing them is
a separate, *counted* step (the repair ladder, unit 3). If the parser quietly accepted `{'a': 1,}`, we could
never measure how often the model gets it right on its own.

Errors are written to be shown to the model:
```
expected a key in double quotes (trailing comma?) at line 1, column 9
raw newline inside a string (write it as \n) at line 1, column 9
```
Lines and columns count characters, not bytes, so they point at what the model actually wrote.

How it works: recursive descent over UTF-8 bytes. Every character with meaning in JSON is ASCII, so bytes are
enough. String contents are copied through and decoded once. Nesting is capped at 128 levels, so hostile input
can't overflow the stack.

## Exercises
1. In `JSONPrinter.swift`, change `", "` to `","`. Which tests fail now? Which will fail in the next unit, and why
   would the model care?
2. Why must `"🤖"` be handled as a *pair*? Try parsing `"\ud83e"` alone in Python (`json.loads`). What does
   Python give back, and why can't a Swift `String` hold it?
3. `JSONValue.parse("1") != JSONValue.parse("1.0")`. Find a case where this matters to the agent, and one where it
   would be wrong. (Hint: schema validation of an `integer` argument.)
