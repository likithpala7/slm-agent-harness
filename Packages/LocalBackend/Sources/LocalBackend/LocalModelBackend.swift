import AgentKit
import Foundation
import InferenceKit
import MLX

/// The in-process backend: our own Qwen3 (InferenceKit), with the KV cache
/// kept between calls.
///
/// ## Reusing the cache
/// The cache holds the keys and values of `cachedTokens`. For each request:
///
///     prompt   = encode(transcript)
///     reuse    = longest common prefix of cachedTokens and prompt
///     cache.trim(back to reuse)          (unit 03's trim)
///     prefill  prompt[reuse...]          only the new part
///
/// In an agent loop the next prompt is the last one plus the model's reply
/// plus tool results (decision 0002), so only the tool results are new.
///
/// ## Keeping the model's own token IDs
/// Re-encoding text isn't guaranteed to give the same IDs back: the model may
/// have written "hel" + "lo" where the tokenizer would choose "hello". So the
/// IDs of every reply are kept (`generated`, keyed by its raw text), and when
/// that reply comes back in the transcript, those exact IDs are used. The
/// prompt then matches the cache token for token.
///
/// ## Threads
/// All model work runs on one serial queue: one request at a time, and MLX
/// never touched from two threads at once.
public final class LocalModelBackend: ModelBackend, @unchecked Sendable {
    public let name: String
    let generator: Generator
    private let queue = DispatchQueue(label: "LocalModelBackend")

    // Only touched on `queue`.
    private var cache: [KVCache]
    private var cachedTokens: [Int] = []
    private var generated: [String: [Int]] = [:]

    private let imEnd: Int
    private let specialIds: [String: Int]

    public init(generator: Generator, name: String) throws {
        self.generator = generator
        self.name = name
        cache = .make(for: generator.model.config)
        let tok = generator.tokenizer
        var ids: [String: Int] = [:]
        for t in Qwen3Renderer.controlTokens {
            guard let id = tok.id(of: t) else { throw BackendError("control token \(t) is not in the vocabulary") }
            ids[t] = id
        }
        specialIds = ids
        imEnd = ids["<|im_end|>"]!
    }

    public static func load(from directory: URL) async throws -> LocalModelBackend {
        try LocalModelBackend(generator: try await Generator.load(from: directory), name: "local \(directory.lastPathComponent)")
    }

    public func complete(_ transcript: Transcript, options: GenerationOptions) -> AsyncThrowingStream<BackendEvent, Error> {
        AsyncThrowingStream { continuation in
            let stop = StopFlag()
            continuation.onTermination = { _ in stop.set() }
            queue.async { [self] in
                do {
                    let completion = try run(transcript, options: options, stop: stop) { continuation.yield(.text($0)) }
                    continuation.yield(.done(completion))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// The prompt's token IDs, as `complete` would compute them.
    public func promptTokens(for transcript: Transcript, generationPrompt: Bool = true) throws -> [Int] {
        try queue.sync { try encode(transcript, generationPrompt: generationPrompt) }
    }

    /// Positions allocated in the cache now (memory follows this, not the tokens used).
    public var cacheCapacity: Int { queue.sync { cache.capacity } }

    /// Tokens whose keys and values are in the cache now.
    public var cachedTokenCount: Int { queue.sync { cachedTokens.count } }

    /// The exact IDs generated for a reply, if this backend produced it.
    func replyTokens(for raw: String) -> [Int]? { queue.sync { generated[raw] } }

    // MARK: - On the queue

    private func run(_ t: Transcript, options: GenerationOptions, stop: StopFlag, onText: (String) -> Void) throws -> Completion {
        let prompt = try encode(t, generationPrompt: true)

        // At least one prompt token must go through the model: its logits give
        // the first reply token.
        var reuse = zip(cachedTokens, prompt).prefix { $0 == $1 }.count
        reuse = min(reuse, prompt.count - 1)
        cache.trim(cache.offset - reuse)
        // A big trim (the context budget removed old messages, or a new
        // conversation): give the memory back instead of keeping the old size.
        if cache.capacity - reuse >= 4 * KVCache.step {
            cache.shrinkToFit()
            Memory.clearCache()
        }

        var p = GenerateParameters()
        p.maxTokens = options.maxTokens
        p.temperature = options.temperature
        p.topP = options.topP
        p.topK = options.topK
        p.presencePenalty = options.presencePenalty
        if options.forbidToolCalls { p.bannedTokens = [specialIds["<tool_call>"]!] }
        p.seed = options.seed
        let result = generator.generate(
            prompt: Array(prompt[reuse...]), parameters: p, cache: cache, context: Array(prompt[..<reuse])
        ) { piece in
            onText(piece)
            return !stop.isSet
        }

        // Every sampled token except the last went back through the model, so
        // the cache now covers the prompt plus all but the last reply token.
        cachedTokens = prompt + result.tokens.dropLast()
        precondition(cachedTokens.count == cache.offset, "cache and token list out of step")

        var reply = result.tokens
        if result.stopReason == .stopToken { reply.removeLast() }
        let raw = generator.tokenizer.decode(reply)
        generated[raw] = reply

        let finish: Completion.Finish =
            switch result.stopReason {
            case .stopToken: .endOfTurn
            case .maxTokens: .tokenLimit
            case .cancelled: .cancelled
            }
        return Completion(
            raw: raw, finish: finish,
            usage: Usage(
                promptTokens: prompt.count, reusedPromptTokens: reuse, generatedTokens: reply.count,
                timeToFirstToken: result.timeToFirstToken.seconds, decodeTokensPerSecond: result.decodeTokensPerSecond))
    }

    /// Header, each message, generation prompt: encoded part by part (each part
    /// starts with a control token, so this equals encoding the whole prompt).
    /// A reply this backend generated is replaced by its exact token IDs.
    private func encode(_ t: Transcript, generationPrompt: Bool) throws -> [Int] {
        var ids = try encode(Qwen3Renderer.headerPieces(t))
        for (i, m) in t.messages.enumerated() {
            let drop = Qwen3Renderer.dropsEmptyThink(t, at: i)
            if case .assistant(let turn) = m, let raw = turn.raw, let reply = generated[raw] {
                // Without the empty think block, the header is the thinking-on one.
                ids += try encode(Qwen3Renderer.generationPromptPieces(thinking: t.thinking || drop))
                ids += reply
                ids += [imEnd] + generator.tokenizer.encode("\n")
            } else {
                ids += try encode(Qwen3Renderer.pieces(for: m, thinking: t.thinking, dropEmptyThink: drop))
            }
        }
        if generationPrompt { ids += try encode(Qwen3Renderer.generationPromptPieces(thinking: t.thinking)) }
        return ids
    }

    /// Control tokens by ID; all other text with `encodeLiteral`, so text read
    /// from files can never become a control token.
    private func encode(_ pieces: [PromptPiece]) throws -> [Int] {
        var ids: [Int] = []
        for piece in pieces {
            switch piece {
            case .special(let s):
                guard let id = specialIds[s] else { throw BackendError("unknown control token \(s)") }
                ids.append(id)
            case .text(let s):
                ids += generator.tokenizer.encodeLiteral(s)
            }
        }
        return ids
    }
}

/// Set from any thread when the consumer stops listening.
final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.withLock { value = true } }
    var isSet: Bool { lock.withLock { value } }
}

extension Duration {
    var seconds: Double {
        let (s, atto) = components
        return Double(s) + Double(atto) * 1e-18
    }
}
