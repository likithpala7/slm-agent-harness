/// A mechanical fix applied to a tool call before it could be used. Each one
/// is counted (M1.5's repair rate), and a repaired `run_shell` or `write_file`
/// call is always shown to the user before it runs.
public enum Repair: String, Sendable, CaseIterable, Codable {
    /// `<tool_call>` with no `</tool_call>` (stopped early, or forgot it).
    case unclosedTag = "unclosed_tag"
    /// `{...}</tool_call>` with no `<tool_call>` before it. Seen from the 1.7B
    /// after a few tool rounds: it skipped the opening tag and its newline.
    case missingOpenTag = "missing_open_tag"
    /// A bare JSON call with no `<tool_call>` tags at all.
    case untaggedCall = "untagged_call"
    case codeFence = "code_fence"
    case controlCharacters = "control_characters"
    case pythonLiterals = "python_literals"
    case extraClosers = "extra_closers"
    case unclosedBrackets = "unclosed_brackets"
    case trailingCommas = "trailing_commas"
    /// `"arguments": "{\"path\": \"a\"}"`: the object written as a string.
    case argumentsAsString = "arguments_as_string"
    case missingArguments = "missing_arguments"
    /// `"10"` for an integer, `"true"` for a boolean, `10.0` for an integer.
    case coercedArguments = "coerced_arguments"
}

/// Why a call couldn't be used, worded for the model: this text is what it
/// sees in the tool result, so it can write the call again.
public struct ToolCallError: Error, Equatable, Sendable, Codable {
    public enum Kind: String, Sendable, Codable {
        case malformedJSON = "malformed_json"
        case badShape = "bad_shape"
        case unknownTool = "unknown_tool"
        case invalidArguments = "invalid_arguments"
        /// The output hit the token limit inside this call.
        case truncated
    }
    public let kind: Kind
    public let message: String

    /// The tool result the model gets instead of running the call.
    public var feedback: String {
        "Error: the tool call was not run. \(message).\n"
            + "Write it again in this form: <tool_call>\n{\"name\": \"<tool name>\", \"arguments\": {...}}\n</tool_call>"
    }
}

/// One `<tool_call>` block (or untagged call) and what became of it.
public struct CallAttempt: Equatable, Sendable {
    /// What the model wrote inside the tags.
    public let text: String
    /// Fixes applied, in order. Empty for a call that was valid as written.
    public let repairs: [Repair]
    public let result: Result<ToolCall, ToolCallError>

    public var call: ToolCall? { try? result.get() }
    public var error: ToolCallError? {
        if case .failure(let e) = result { e } else { nil }
    }
}

/// An assistant turn, taken apart.
public struct ParsedOutput: Equatable, Sendable {
    /// Exactly what the model generated (kept in history as is).
    public let raw: String
    /// The `<think>` text, or nil if there was no think block.
    public let reasoning: String?
    /// False if the output stopped inside `<think>` (e.g. at max tokens).
    public let reasoningFinished: Bool
    /// The visible text outside think and tool-call blocks, trimmed.
    public let content: String
    public let calls: [CallAttempt]

    /// For the transcript: the raw text, plus the fields for anything that
    /// reads turns structurally (other backends, the trace, the UI).
    public var turn: AssistantTurn {
        AssistantTurn(reasoning: reasoning, content: content, toolCalls: calls.compactMap(\.call), raw: raw)
    }
}

/// Finds tool calls in model output and runs the repair ladder on each:
///
///     1. strict parse                          valid as written -> no repairs
///     2. mechanical fixes, then strict parse   each fix recorded
///     3. shape: {"name": string, "arguments": object}
///     4. known tool, arguments match its schema
///     5. (the loop, unit 6) one re-prompt with `ToolCallError.feedback`
///
/// Rungs 1–4 are deterministic, so the same output always gives the same result.
public enum ToolCallParser {
    /// `hitTokenLimit`: generation stopped at max tokens, not because the model
    /// ended its turn. A call still open at that point is rejected, never
    /// completed: closing the brackets would make it valid, but without the
    /// arguments the model hadn't written yet. (Seen in practice: a 1.7B was cut
    /// off at `{"command": "make test",` just before the timeout it was told to set.)
    public static func parse(_ raw: String, tools: [ToolSchema], hitTokenLimit: Bool = false) -> ParsedOutput {
        // 1. Reasoning. With thinking on, output starts with "<think>". With it
        // off, the empty block was in the prompt and the output has none.
        var rest = raw[...]
        var reasoning: String?
        var reasoningFinished = true
        if let close = rest.firstRange(of: "</think>") {
            var inside = rest[..<close.lowerBound].drop { $0.isWhitespace }
            if inside.hasPrefix("<think>") { inside = inside.dropFirst("<think>".count) }
            reasoning = Qwen3Renderer.trim(String(inside), leading: true, trailing: true)
            rest = rest[close.upperBound...]
        } else if rest.drop(while: { $0.isWhitespace }).hasPrefix("<think>") {
            let inside = rest.drop { $0.isWhitespace }.dropFirst("<think>".count)
            reasoning = Qwen3Renderer.trim(String(inside), leading: true, trailing: true)
            reasoningFinished = false
            rest = ""
        }

        // 2. Tool-call blocks; everything else is content.
        var content = ""
        var calls: [CallAttempt] = []
        while true {
            let open = rest.firstRange(of: "<tool_call>")
            // A closing tag before any opening one: the model began the JSON
            // without "<tool_call>". Only taken if what precedes it is JSON-like.
            if let close = rest.firstRange(of: "</tool_call>"), open == nil || close.lowerBound < open!.lowerBound {
                let before = rest[..<close.lowerBound]
                if let brace = before.firstIndex(of: "{"), before[..<brace].allSatisfy(\.isWhitespace) || content.isEmpty {
                    content += before[..<brace]
                    calls.append(parseCall(String(before[brace...]), tools: tools, initialRepairs: [.missingOpenTag]))
                    rest = rest[close.upperBound...]
                    continue
                }
            }
            guard let open else { break }
            content += rest[..<open.lowerBound]
            let after = rest[open.upperBound...]
            if let close = after.firstRange(of: "</tool_call>") {
                calls.append(parseCall(String(after[..<close.lowerBound]), tools: tools))
                rest = after[close.upperBound...]
            } else {
                calls.append(parseCall(String(after), tools: tools, initialRepairs: [.unclosedTag]))
                rest = ""
            }
        }
        content += rest
        content = content.trimmingWhitespace

        // 3. No tags, but the whole answer is a call to one of our tools.
        var lastCallRunsToTheEnd = calls.last?.repairs.contains(.unclosedTag) ?? false
        if calls.isEmpty, !tools.isEmpty, let untagged = untaggedCall(content, tools: tools) {
            calls = [untagged]
            content = ""
            lastCallRunsToTheEnd = true
        }

        if hitTokenLimit, lastCallRunsToTheEnd, let last = calls.popLast() {
            let error = ToolCallError(
                kind: .truncated,
                message: "The output reached the token limit in the middle of this call, so it is incomplete")
            calls.append(CallAttempt(text: last.text, repairs: [], result: .failure(error)))
        }

        return ParsedOutput(raw: raw, reasoning: reasoning, reasoningFinished: reasoningFinished, content: content, calls: calls)
    }

    /// The order matters: fences first (they wrap everything), closers last
    /// (they need the rest fixed first), and trailing commas after closing,
    /// since `{"a": 1,` only gets its comma problem once the `}` is added.
    static let fixes: [(Repair, @Sendable (String) -> String?)] = [
        (.codeFence, JSONRepair.stripCodeFence),
        (.controlCharacters, JSONRepair.escapeControlCharacters),
        (.pythonLiterals, JSONRepair.replacePythonLiterals),
        (.extraClosers, JSONRepair.dropExtraClosers),
        (.unclosedBrackets, JSONRepair.closeUnclosed),
        (.trailingCommas, JSONRepair.removeTrailingCommas),
    ]

    static func parseCall(_ text: String, tools: [ToolSchema], initialRepairs: [Repair] = []) -> CallAttempt {
        var repairs = initialRepairs
        func fail(_ kind: ToolCallError.Kind, _ message: String) -> CallAttempt {
            CallAttempt(text: text, repairs: repairs, result: .failure(ToolCallError(kind: kind, message: message)))
        }

        // Rungs 1–2: JSON. The newlines around it inside the tags are the
        // template's layout, not part of the JSON; trimming them also keeps them
        // out of a string that was cut off.
        let body = text.trimmingWhitespace
        let json: JSONValue
        do {
            json = try JSONValue.parse(body)
        } catch let strictError {
            var fixed = body
            var applied: [Repair] = []
            for (repair, fix) in fixes {
                if let f = fix(fixed) {
                    fixed = f
                    applied.append(repair)
                }
            }
            guard !applied.isEmpty, let j = try? JSONValue.parse(fixed) else {
                // Report the error in what the model wrote, not in our attempt.
                return fail(.malformedJSON, "Its JSON is invalid: \(strictError.description)")
            }
            repairs += applied
            json = j
        }

        // Rung 3: shape.
        guard case .object = json, let name = json["name"]?.stringValue else {
            return fail(.badShape, "Expected a JSON object with a \"name\" string and an \"arguments\" object")
        }
        var arguments: JSONValue = [:]
        if let given = json["arguments"] {
            arguments = given
        } else {
            repairs.append(.missingArguments)
        }
        if case .string(let s) = arguments, let inner = try? JSONValue.parse(s), case .object = inner {
            arguments = inner
            repairs.append(.argumentsAsString)
        }
        guard case .object = arguments else {
            return fail(.badShape, "\"arguments\" must be a JSON object")
        }

        // Rung 4: known tool, valid arguments.
        guard let tool = tools.first(where: { $0.name == name }) else {
            let available = tools.map(\.name).joined(separator: ", ")
            return fail(
                .unknownTool,
                "There is no tool named \"\(name)\". Available tools: \(available). "
                    + "If none of them fits, don't call a tool: answer the user in plain text")
        }
        let checked = ArgumentValidator.validate(arguments, against: tool.parameters)
        if checked.coerced { repairs.append(.coercedArguments) }
        guard checked.errors.isEmpty else {
            return fail(.invalidArguments, "Invalid arguments for \(name): " + checked.errors.joined(separator: "; "))
        }
        return CallAttempt(text: text, repairs: repairs, result: .success(ToolCall(name: name, arguments: checked.arguments)))
    }

    /// Small models sometimes answer with just the JSON, maybe in a code fence.
    /// Only taken as a call if it names one of our tools; then even invalid
    /// arguments count, so the model gets feedback instead of the run ending
    /// with JSON as its "answer".
    static func untaggedCall(_ content: String, tools: [ToolSchema]) -> CallAttempt? {
        let candidate = JSONRepair.stripCodeFence(content) ?? content
        guard candidate.trimmingWhitespace.hasPrefix("{") else { return nil }
        let attempt = parseCall(content, tools: tools, initialRepairs: [.untaggedCall])
        switch attempt.error?.kind {
        case nil, .invalidArguments?: return attempt
        default: return nil
        }
    }
}
