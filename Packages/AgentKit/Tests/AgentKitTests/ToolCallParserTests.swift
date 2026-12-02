import Testing

@testable import AgentKit

let testTools: [ToolSchema] = [
    ToolSchema(
        name: "read_file", description: "Read a file.",
        parameters: ["type": "object", "properties": ["path": ["type": "string"]], "required": ["path"]]),
    ToolSchema(
        name: "run_shell", description: "Run a command.",
        parameters: [
            "type": "object",
            "properties": [
                "command": ["type": "string"],
                "timeout": ["type": "integer", "minimum": 1, "maximum": 600],
                "mode": ["type": "string", "enum": ["fast", "safe"]],
            ],
            "required": ["command"],
        ]),
    ToolSchema(
        name: "write_files", description: "Write several files.",
        parameters: [
            "type": "object",
            "properties": [
                "files": [
                    "type": "array",
                    "items": [
                        "type": "object", "properties": ["path": ["type": "string"], "text": ["type": "string"]],
                        "required": ["path", "text"],
                    ],
                ],
                "overwrite": ["type": "boolean"],
            ],
            "required": ["files"],
        ]),
]

struct ToolCallParserTests {
    func parse(_ raw: String) -> ParsedOutput { ToolCallParser.parse(raw, tools: testTools) }

    func onlyCall(_ raw: String) throws -> CallAttempt {
        let out = parse(raw)
        try #require(out.calls.count == 1, "\(out.calls.count) calls in \(raw.debugDescription)")
        return out.calls[0]
    }

    // MARK: - Taking the turn apart

    @Test func validCallNeedsNoRepairs() throws {
        let out = parse("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"notes.txt\"}}\n</tool_call>")
        #expect(out.content == "" && out.reasoning == nil)
        #expect(out.calls == [
            CallAttempt(
                text: "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"notes.txt\"}}\n", repairs: [],
                result: .success(ToolCall(name: "read_file", arguments: ["path": "notes.txt"])))
        ])
    }

    @Test func splitsReasoningContentAndSeveralCalls() {
        let raw = """
            <think>
            Two files.
            </think>

            Reading both.
            <tool_call>
            {"name": "read_file", "arguments": {"path": "a"}}
            </tool_call>
            <tool_call>
            {"name": "read_file", "arguments": {"path": "b"}}
            </tool_call>
            """
        let out = parse(raw)
        #expect(out.reasoning == "Two files." && out.reasoningFinished)
        #expect(out.content == "Reading both.")
        #expect(out.calls.map { $0.call?.arguments["path"] } == ["a", "b"])
        #expect(out.turn.raw == raw)
        #expect(out.turn.toolCalls.count == 2)
    }

    @Test func plainAnswerHasNoCalls() {
        let out = parse("The file says: buy milk.")
        #expect(out.calls.isEmpty && out.content == "The file says: buy milk.")
    }

    @Test func outputStoppedInsideThinking() {
        let out = parse("<think>\nLet me think about")
        #expect(out.reasoning == "Let me think about" && !out.reasoningFinished)
        #expect(out.content == "" && out.calls.isEmpty)
    }

    // MARK: - Repairs: one per mistake, recorded

    @Test(arguments: [
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}", [Repair]()),
        ("```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n```", [.codeFence]),
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\",},}", [.trailingCommas]),
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}}", [.extraClosers]),
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\"}", [.extraClosers]),  // real 1.7B output
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"", [.unclosedBrackets]),
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a", [.unclosedBrackets]),
        ("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\",", [.unclosedBrackets, .trailingCommas]),
        ("{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}", [.argumentsAsString]),
    ])
    func repairsJSON(body: String, repairs: [Repair]) throws {
        let c = try onlyCall("<tool_call>\n\(body)\n</tool_call>")
        #expect(c.repairs == repairs)
        #expect(c.call == ToolCall(name: "read_file", arguments: ["path": "a"]))
    }

    @Test func escapesRawNewlinesInStrings() throws {
        let c = try onlyCall("<tool_call>\n{\"name\": \"run_shell\", \"arguments\": {\"command\": \"cd src\nmake\t-j4\"}}\n</tool_call>")
        #expect(c.repairs == [.controlCharacters])
        #expect(c.call?.arguments["command"] == "cd src\nmake\t-j4")
    }

    @Test func replacesPythonLiteralsOutsideStringsOnly() throws {
        let c = try onlyCall(
            "<tool_call>{\"name\": \"write_files\", \"arguments\": {\"files\": [{\"path\": \"True\", \"text\": \"None\"}], \"overwrite\": True}}</tool_call>")
        #expect(c.repairs == [.pythonLiterals])
        #expect(c.call?.arguments["overwrite"] == true)
        #expect(c.call?.arguments["files"]?.arrayValue?.first?["path"] == "True")
    }

    @Test func unclosedTagIsRecorded() throws {
        let c = try onlyCall("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n")
        #expect(c.repairs == [.unclosedTag])
        #expect(c.call != nil)
    }

    /// Real 1.7B output (gate run, step 4): the opening tag and its newline are missing.
    @Test func missingOpeningTagIsRepaired() throws {
        let c = try onlyCall("{\"name\": \"read_file\", \"arguments\": {\"path\": \"src\"}}\n</tool_call>")
        #expect(c.repairs == [.missingOpenTag])
        #expect(c.call == ToolCall(name: "read_file", arguments: ["path": "src"]))
        // Followed by a normal call: both found.
        let out = parse("{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>\n"
            + "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"b\"}}\n</tool_call>")
        #expect(out.calls.map { $0.call?.arguments["path"] } == ["a", "b"])
        #expect(out.calls.map(\.repairs) == [[.missingOpenTag], []])
        // Prose that merely mentions the tag is not a call.
        #expect(parse("Calls end with </tool_call> in this format.").calls.isEmpty)
    }

    @Test func untaggedCallIsTaken() {
        for raw in ["{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}",
                    "```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n```"] {
            let out = parse(raw)
            #expect(out.calls.first?.repairs.first == .untaggedCall)
            #expect(out.calls.first?.call == ToolCall(name: "read_file", arguments: ["path": "a"]))
            #expect(out.content == "")
        }
        // JSON that isn't a call to one of our tools is just an answer.
        let answer = parse("{\"result\": 4}")
        #expect(answer.calls.isEmpty && answer.content == "{\"result\": 4}")
    }

    @Test func coercesUnambiguousStrings() throws {
        let c = try onlyCall("<tool_call>{\"name\": \"run_shell\", \"arguments\": {\"command\": \"ls\", \"timeout\": \"30\"}}</tool_call>")
        #expect(c.repairs == [.coercedArguments])
        #expect(c.call?.arguments["timeout"] == 30)
        let d = try onlyCall("<tool_call>{\"name\": \"run_shell\", \"arguments\": {\"command\": \"ls\", \"timeout\": 30.0}}</tool_call>")
        #expect(d.call?.arguments["timeout"] == 30)
    }

    @Test func stringContentThatLooksBrokenIsLeftAlone() throws {
        // Commas, braces and Python words inside a string are not mistakes.
        let c = try onlyCall("<tool_call>{\"name\": \"run_shell\", \"arguments\": {\"command\": \"echo '{a, }]' True,}\"}}</tool_call>")
        #expect(c.repairs.isEmpty)
        #expect(c.call?.arguments["command"] == "echo '{a, }]' True,}")
    }

    // MARK: - Failures: worded for the model

    @Test(arguments: [
        ("{'name': 'read_file', 'arguments': {'path': 'a'}}", ToolCallError.Kind.malformedJSON,
         "Its JSON is invalid: expected a key in double quotes at line 1, column 2"),
        ("[\"read_file\", {\"path\": \"a\"}]", .badShape,
         "Expected a JSON object with a \"name\" string and an \"arguments\" object"),
        ("{\"name\": \"read_file\", \"arguments\": [\"a\"]}", .badShape, "\"arguments\" must be a JSON object"),
        ("{\"name\": \"cat\", \"arguments\": {\"path\": \"a\"}}", .unknownTool,
         "There is no tool named \"cat\". Available tools: read_file, run_shell, write_files. If none of them fits, don't call a tool: answer the user in plain text"),
        ("{\"name\": \"read_file\", \"arguments\": {\"file\": \"a\"}}", .invalidArguments,
         "Invalid arguments for read_file: unknown argument 'file' (known: path); missing required argument 'path'"),
        ("{\"name\": \"run_shell\", \"arguments\": {\"command\": \"ls\", \"timeout\": 0, \"mode\": \"slow\"}}", .invalidArguments,
         "Invalid arguments for run_shell: argument 'timeout': must be at least 1, got 0; argument 'mode': must be one of \"fast\", \"safe\", got \"slow\""),
        ("{\"name\": \"run_shell\", \"arguments\": {\"command\": [\"ls\"], \"timeout\": \"ten\"}}", .invalidArguments,
         "Invalid arguments for run_shell: argument 'command': expected a string, got an array; argument 'timeout': expected an integer, got the string \"ten\""),
        ("{\"name\": \"write_files\", \"arguments\": {\"files\": [{\"path\": \"a\"}]}}", .invalidArguments,
         "Invalid arguments for write_files: missing required argument 'files[0].text'"),
    ])
    func rejectsWithFeedback(body: String, kind: ToolCallError.Kind, message: String) throws {
        let c = try onlyCall("<tool_call>\(body)</tool_call>")
        #expect(c.error?.kind == kind)
        #expect(c.error?.message == message)
        #expect(c.error?.feedback.hasPrefix("Error: the tool call was not run. \(message).") == true)
    }

    @Test func fixesThatDontHelpAreNotReported() throws {
        // A trailing comma fix applies, but the single quotes still break it:
        // the call fails, with the error in what the model wrote.
        let c = try onlyCall("<tool_call>{'name': 'read_file', 'arguments': {'path': 'a',}}</tool_call>")
        #expect(c.error?.kind == .malformedJSON && c.repairs.isEmpty)
    }

    /// A real 1.7B output (thinking on, max 400 tokens), cut off mid-call.
    /// Closing it would give a valid call without the timeout it was asked for.
    @Test func callCutOffByTheTokenLimitIsRejected() throws {
        let raw = "<think>\nSo 120 is correct.\n</think>\n\n<tool_call>\n{\"name\": \"run_shell\", \"arguments\": {\"command\": \"make test\","
        let completed = try #require(parse(raw).calls.first)
        #expect(completed.call == ToolCall(name: "run_shell", arguments: ["command": "make test"]))
        #expect(completed.repairs == [.unclosedTag, .unclosedBrackets, .trailingCommas])

        let cut = try #require(ToolCallParser.parse(raw, tools: testTools, hitTokenLimit: true).calls.first)
        #expect(cut.error?.kind == .truncated && cut.call == nil)

        // A call closed before the limit is complete, so it stands.
        let closed = "<tool_call>\n{\"name\": \"run_shell\", \"arguments\": {\"command\": \"make test\"}}\n</tool_call>\nMore te"
        #expect(ToolCallParser.parse(closed, tools: testTools, hitTokenLimit: true).calls.first?.call != nil)
    }

    @Test func untaggedCallWithBadArgumentsStillGetsFeedback() {
        let out = parse("{\"name\": \"read_file\", \"arguments\": {}}")
        #expect(out.calls.first?.error?.kind == .invalidArguments)
        #expect(out.calls.first?.repairs == [.untaggedCall])
    }
}
