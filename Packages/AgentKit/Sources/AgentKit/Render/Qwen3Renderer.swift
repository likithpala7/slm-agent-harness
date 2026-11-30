/// Renders a `Transcript` into the Qwen3 chat format.
///
/// Matches the official chat template (`tokenizer_config.json`, checked by
/// golden tests) with one rule of our own: **every message renders the same way
/// no matter what comes after it.** Rendering is a plain concatenation:
///
///     header + message 1 + message 2 + ... + generation prompt
///
/// so the prompt only ever grows at the end. The official template breaks that
/// in two places, both on purpose:
///
/// 1. Thinking off: the generation prompt contains an empty `<think>` block,
///    but once that turn is in history, the template drops the block (except on
///    the last assistant turn). The model's previous prompt is no longer a
///    prefix of the next one, so the KV cache can't be reused.
/// 2. After a new user message, the template drops the reasoning of all
///    earlier assistant turns.
///
/// We keep what the model actually saw. The cost: history differs slightly
/// from what the model saw in training. Whether that hurts is measured in M1.5,
/// not assumed. See `docs/decisions/0002-append-only-prompt.md`.
public enum Qwen3Renderer {
    /// Every added token in the Qwen3 vocabulary (`tokenizer.json`). Strings in
    /// template text or model output that equal one of these are control tokens.
    public static let controlTokens: [String] = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
        "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>",
        "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>",
    ]

    /// The whole prompt. With `generationPrompt`, it ends where the model
    /// should start writing an assistant turn.
    public static func render(_ t: Transcript, generationPrompt: Bool = true) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        header(t, into: &b)
        for (i, m) in t.messages.enumerated() {
            message(m, thinking: t.thinking, dropEmptyThink: dropsEmptyThink(t, at: i), into: &b)
        }
        if generationPrompt { Self.generationPrompt(thinking: t.thinking, into: &b) }
        return b.pieces
    }

    // MARK: - Parts

    static func header(_ t: Transcript, into b: inout PromptBuilder) {
        if !t.tools.isEmpty {
            b.special("<|im_start|>")
            b.text("system\n")
            if let system = t.system { b.text(system + "\n\n") }
            b.template(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
            // Schemas are data: an MCP server's tool description could contain
            // anything, so it goes in as plain text.
            for tool in t.tools { b.text("\n" + tool.json.jsonText) }
            b.template(
                "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                    + "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                    + "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
        } else if let system = t.system {
            b.special("<|im_start|>")
            b.text("system\n" + system)
            b.special("<|im_end|>")
            b.text("\n")
        }
    }

    /// With `HistoryFormat.official` and thinking off, an assistant turn that
    /// isn't the last message is rendered without the empty think block.
    public static func dropsEmptyThink(_ t: Transcript, at index: Int) -> Bool {
        t.history == .official && !t.thinking && index < t.messages.count - 1
    }

    static func message(_ m: Message, thinking: Bool, dropEmptyThink: Bool = false, into b: inout PromptBuilder) {
        switch m {
        case .user(let content):
            b.special("<|im_start|>")
            b.text("user\n" + content)
            b.special("<|im_end|>")
            b.text("\n")

        case .toolResults(let results):
            b.special("<|im_start|>")
            b.text("user")
            for r in results {
                b.text("\n")
                b.special("<tool_response>")
                b.text("\n" + r + "\n")
                b.special("</tool_response>")
            }
            b.special("<|im_end|>")
            b.text("\n")

        case .assistant(let turn):
            if let raw = turn.raw {
                // Exactly what followed the generation prompt. Control tokens in
                // it (`<tool_call>`, `</think>`) were generated as such.
                generationPrompt(thinking: thinking || dropEmptyThink, into: &b)
                b.template(raw)
            } else {
                assistantFields(turn, dropEmptyThink: dropEmptyThink, into: &b)
            }
            b.special("<|im_end|>")
            b.text("\n")
        }
    }

    /// An assistant turn built from its fields, in the template's own format.
    /// Thinking off means `reasoning` is nil, and the empty block below is then
    /// the same text the generation prompt contained.
    static func assistantFields(_ turn: AssistantTurn, dropEmptyThink: Bool = false, into b: inout PromptBuilder) {
        b.special("<|im_start|>")
        b.text("assistant\n")
        if dropEmptyThink && (turn.reasoning ?? "").isEmpty {
            b.text(trim(turn.content, leading: true, trailing: false))
        } else {
            b.special("<think>")
            b.text("\n" + trim(turn.reasoning ?? "", leading: true, trailing: true) + "\n")
            b.special("</think>")
            b.text("\n\n" + trim(turn.content, leading: true, trailing: false))
        }
        for (i, call) in turn.toolCalls.enumerated() {
            if i > 0 || !turn.content.isEmpty { b.text("\n") }
            b.special("<tool_call>")
            // The name is printed raw, not as a JSON string: that's the template.
            b.text("\n{\"name\": \"" + call.name + "\", \"arguments\": " + call.arguments.jsonText + "}\n")
            b.special("</tool_call>")
        }
    }

    /// Where the model starts writing. Thinking off pre-fills an empty think
    /// block, so the model answers directly.
    static func generationPrompt(thinking: Bool, into b: inout PromptBuilder) {
        b.special("<|im_start|>")
        b.text("assistant\n")
        if !thinking {
            b.special("<think>")
            b.text("\n\n")
            b.special("</think>")
            b.text("\n\n")
        }
    }

    /// Python's `strip("\n")` / `lstrip("\n")`: only U+000A, not other
    /// whitespace. Works on scalars, because Swift treats "\r\n" as a single
    /// Character, while Python would strip its "\n" and keep the "\r".
    static func trim(_ s: String, leading: Bool, trailing: Bool) -> String {
        var sub = s.unicodeScalars[...]
        if leading { sub = sub.drop { $0 == "\n" } }
        if trailing { while sub.last == "\n" { sub = sub.dropLast() } }
        return String(String.UnicodeScalarView(sub))
    }
}
