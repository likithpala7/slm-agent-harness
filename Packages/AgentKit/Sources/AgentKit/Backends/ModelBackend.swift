/// Something that continues a transcript with one assistant turn.
///
/// Every backend returns the **raw text** the model generated. Tool calls are
/// found by `ToolCallParser`, never by the backend, so a malformed call is
/// always visible, counted and repairable, whichever engine produced it.
public protocol ModelBackend: Sendable {
    /// For traces and logs, e.g. "local Qwen3-1.7B-4bit".
    var name: String { get }

    /// Streams the reply as text pieces, then one `.done` with the full result.
    /// Stop iterating (or cancel the task) to stop generation early.
    func complete(_ transcript: Transcript, options: GenerationOptions) -> AsyncThrowingStream<BackendEvent, Error>
}

public struct GenerationOptions: Sendable, Equatable, Codable {
    public var maxTokens = 1024
    /// 0 is greedy.
    public var temperature: Float = 0
    public var topP: Float = 1
    public var seed: UInt64 = 0
    public init() {}
}

public enum BackendEvent: Sendable, Equatable {
    case text(String)
    case done(Completion)
}

public struct Completion: Sendable, Equatable, Codable {
    public enum Finish: String, Sendable, Codable {
        /// The model ended its turn (`<|im_end|>`).
        case endOfTurn = "end_of_turn"
        /// Stopped at `maxTokens`: a tool call still open is incomplete
        /// (`ToolCallParser.parse(hitTokenLimit:)`).
        case tokenLimit = "token_limit"
        case cancelled
    }
    /// Exactly what was generated after the generation prompt, without the
    /// final `<|im_end|>`. Goes into history unchanged (`AssistantTurn.raw`).
    public var raw: String
    public var finish: Finish
    public var usage: Usage

    public init(raw: String, finish: Finish, usage: Usage) {
        self.raw = raw
        self.finish = finish
        self.usage = usage
    }
}

public struct Usage: Sendable, Equatable, Codable {
    /// The whole prompt, in tokens.
    public var promptTokens: Int
    /// Leading prompt tokens whose KV cache was kept from the previous call,
    /// so they weren't computed again. The append-only transcript (decision
    /// 0002) is what makes this large.
    public var reusedPromptTokens: Int
    public var generatedTokens: Int
    /// Request start to first token: the prefill of the non-reused part, plus one step.
    public var timeToFirstToken: Double
    public var decodeTokensPerSecond: Double

    public init(promptTokens: Int, reusedPromptTokens: Int, generatedTokens: Int, timeToFirstToken: Double, decodeTokensPerSecond: Double) {
        self.promptTokens = promptTokens
        self.reusedPromptTokens = reusedPromptTokens
        self.generatedTokens = generatedTokens
        self.timeToFirstToken = timeToFirstToken
        self.decodeTokensPerSecond = decodeTokensPerSecond
    }
}

public struct BackendError: Error, Equatable, Sendable, CustomStringConvertible {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

extension Qwen3Renderer {
    /// The header (system prompt and tools) as pieces.
    public static func headerPieces(_ t: Transcript) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        header(t, into: &b)
        return b.pieces
    }

    /// One message as pieces. `render` is exactly header + every message +
    /// generation prompt, and each part starts with a control token, so parts
    /// can be encoded separately and concatenated: the result equals encoding
    /// the whole prompt at once.
    public static func pieces(for message: Message, thinking: Bool) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        Self.message(message, thinking: thinking, into: &b)
        return b.pieces
    }

    public static func generationPromptPieces(thinking: Bool) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        generationPrompt(thinking: thinking, into: &b)
        return b.pieces
    }
}
