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
    /// 0 is off.
    public var topK = 0
    /// Subtracted from the logits of tokens seen in the last 20; 0 is off.
    public var presencePenalty: Float = 0
    public var seed: UInt64 = 0
    /// Make the `<tool_call>` token impossible for this turn, so the model has
    /// to answer in text (the loop's answer-only turn).
    public var forbidToolCalls = false
    /// Text the reply starts with, written by the harness, not the model; the
    /// model continues from it. `Completion.raw` includes it. Decide-then-force
    /// uses it to fix the tool: `<tool_call>\n{"name": "read_file", "arguments":`.
    public var prefix: String?
    /// Greedy: deterministic, for tests. Agents should use `qwen3(thinking:)`.
    public init() {}

    /// Qwen's recommended settings, from the Qwen3 model card: thinking off,
    /// temperature 0.7, top-p 0.8, top-k 20; thinking on, 0.6 / 0.95 / 20.
    /// The card warns against greedy decoding ("endless repetitions"), which
    /// is how the M1 gate run failed. Presence penalty stays 0 here: the card
    /// suggests it only against repetition, and it also pushes down the JSON
    /// punctuation every tool call repeats. Measure before turning it on.
    public static func qwen3(thinking: Bool) -> GenerationOptions {
        var o = GenerationOptions()
        (o.temperature, o.topP, o.topK) = thinking ? (0.6, 0.95, 20) : (0.7, 0.8, 20)
        return o
    }
}

/// A backend that can score the model's possible next moves: answer in text, or
/// call one of the tools (decide-then-force). Local only: it needs the model's
/// probabilities at chosen points, which mlx_lm.server doesn't expose.
public protocol MoveScoringBackend: ModelBackend {
    /// Probabilities that sum to 1, keyed by "answer" and each tool name.
    /// `separateCache`: use a second KV cache, so scoring a different prompt
    /// (the fresh decision prompt) doesn't evict the conversation's cache.
    func scoreMoves(_ transcript: Transcript, tools: [String], separateCache: Bool) async throws -> [String: Double]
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
    public static func pieces(for message: Message, thinking: Bool, dropEmptyThink: Bool = false) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        Self.message(message, thinking: thinking, dropEmptyThink: dropEmptyThink, into: &b)
        return b.pieces
    }

    /// Text the model generates (or a prefix written for it), as pieces: control
    /// tokens in it, like `<tool_call>`, are real control tokens.
    public static func generatedPieces(_ text: String) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        b.template(text)
        return b.pieces
    }

    public static func generationPromptPieces(thinking: Bool) -> [PromptPiece] {
        var b = PromptBuilder(specials: controlTokens)
        generationPrompt(thinking: thinking, into: &b)
        return b.pieces
    }
}
