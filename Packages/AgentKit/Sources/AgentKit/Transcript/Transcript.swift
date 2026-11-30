/// A tool the model may call, as shown to it in the system prompt.
public struct ToolSchema: Equatable, Sendable {
    public var name: String
    public var description: String
    /// A JSON Schema object for the arguments, printed in the order written.
    public var parameters: JSONValue

    public init(name: String, description: String, parameters: JSONValue) {
        self.name = name
        self.description = description
        self.parameters = parameters
    }

    /// The OpenAI-style wrapper the Qwen3 template prints, key order included.
    public var json: JSONValue {
        ["type": "function", "function": ["name": .string(name), "description": .string(description), "parameters": parameters]]
    }
}

/// One call the model asked for.
public struct ToolCall: Equatable, Sendable {
    public var name: String
    /// A JSON object.
    public var arguments: JSONValue

    public init(name: String, arguments: JSONValue) {
        self.name = name
        self.arguments = arguments
    }
}

/// One assistant turn: optional reasoning, visible text, and tool calls.
public struct AssistantTurn: Equatable, Sendable {
    /// The text inside `<think>…</think>`. nil when thinking is off.
    public var reasoning: String?
    public var content: String
    public var toolCalls: [ToolCall]
    /// Exactly what the model generated after the generation prompt, when known
    /// (without the final `<|im_end|>`). If set, it's rendered instead of the
    /// fields above, so history shows the model its own output unchanged:
    /// whitespace, key order, and any mistakes the repair step fixed.
    public var raw: String?

    public init(reasoning: String? = nil, content: String = "", toolCalls: [ToolCall] = [], raw: String? = nil) {
        self.reasoning = reasoning
        self.content = content
        self.toolCalls = toolCalls
        self.raw = raw
    }
}

/// How earlier assistant turns appear in the prompt (decision 0002).
public enum HistoryFormat: String, Sendable, Codable, CaseIterable {
    /// Exactly as the model saw and wrote them: with thinking off, each keeps
    /// the empty `<think>` block its generation prompt had. Strictly append-only.
    case asGenerated = "as-generated"
    /// The official chat template's rule: with thinking off, the empty block
    /// is dropped from every assistant turn except the last message. Each step
    /// then re-processes the latest reply and its results (the reply's block
    /// changed), but everything before it is still reused.
    case official
}

public enum Message: Equatable, Sendable {
    case user(String)
    case assistant(AssistantTurn)
    /// The results of every call in the previous assistant turn, in call order.
    /// One message, so the turn is rendered once and never reopened.
    case toolResults([String])
}

/// A conversation that only grows.
///
/// The system prompt, tools and thinking mode are fixed for its lifetime: they
/// sit at the start of the prompt, so changing them would change every token
/// after them. Messages can only be appended. Because each message renders the
/// same way no matter what follows (see `Qwen3Renderer`), the prompt for step
/// n+1 always starts with the exact prompt for step n, and a KV cache built for
/// step n stays valid.
public struct Transcript: Equatable, Sendable {
    public let system: String?
    public let tools: [ToolSchema]
    /// Whether the model reasons in a `<think>` block before answering.
    public let thinking: Bool
    public let history: HistoryFormat
    public private(set) var messages: [Message] = []

    public init(system: String? = nil, tools: [ToolSchema] = [], thinking: Bool = false, history: HistoryFormat = .asGenerated) {
        self.system = system
        self.tools = tools
        self.thinking = thinking
        self.history = history
    }

    public mutating func append(_ message: Message) {
        messages.append(message)
    }
}
