import Foundation

/// A model served by `mlx_lm.server`, over its `/v1/completions` endpoint.
///
/// Why `/v1/completions` and not `/v1/chat/completions` with `tools`? The chat
/// endpoint parses tool calls on the server and silently drops malformed ones
/// (it logs a warning and carries on), so the repair ladder would never see
/// them. Here we send our own rendered prompt as text and get raw text back,
/// exactly like the in-process backend.
///
/// **One security difference from the local backend.** The server encodes the
/// prompt with control-token matching on (`tokenizer.encode(prompt)`), and the
/// endpoint accepts only text, not token IDs. So a file containing
/// `<|im_end|>` would become a real control token. Before sending, every
/// control-token string inside `.text` pieces gets a zero-width space after its
/// first character: `<\u{200B}|im_end|>`. It no longer matches; the model sees
/// almost the same characters. (The local backend has a cleaner fix,
/// `encodeLiteral`, because it controls tokenization.)
///
/// **Two server behaviours to work around** (mlx-lm 0.32.2, decision 0003):
/// - If the model's chat template mentions `<tool_call>`, the server loads a
///   tool parser and cuts tool calls out of *every* response, `/v1/completions`
///   included (`finish_reason: "tool_calls"`, `text: ""`). `make serve` starts
///   it with a replacement template so no parser is loaded. If a response still
///   says `tool_calls`, this backend fails loudly rather than return an empty turn.
/// - `<think>` blocks are always cut out (detected from the vocabulary, with no
///   switch), so this backend refuses transcripts with thinking on.
public struct CompletionsServerBackend: ModelBackend {
    public let baseURL: URL
    public let session: URLSession
    public var name: String { "mlx_lm.server \(baseURL.absoluteString)" }

    public init(baseURL: URL, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.session = session
    }

    public func complete(_ transcript: Transcript, options: GenerationOptions) -> AsyncThrowingStream<BackendEvent, Error> {
        let request: URLRequest
        do {
            request = try makeRequest(transcript, options: options)
        } catch {
            return AsyncThrowingStream { $0.finish(throwing: error) }
        }
        let session = self.session
        let baseURL = self.baseURL
        let prefix = options.prefix ?? ""
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    if !prefix.isEmpty { continuation.yield(.text(prefix)) }
                    var completion = try await Self.stream(request, session: session, baseURL: baseURL) {
                        continuation.yield(.text($0))
                    }
                    completion.raw = prefix + completion.raw
                    continuation.yield(.done(completion))
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            // The consumer stopped listening: drop the connection. mlx_lm.server
            // notices the closed socket and stops generating.
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// `<tool_call>` in the Qwen3 vocabulary. This backend has no tokenizer, and
    /// it renders Qwen3's format only, so the ID is fixed here (and checked
    /// against the tokenizer in LocalBackend's tests).
    public static let toolCallTokenID = 151657

    func makeRequest(_ transcript: Transcript, options: GenerationOptions) throws -> URLRequest {
        if transcript.thinking {
            throw BackendError("thinking mode isn't supported with mlx_lm.server: it removes <think> blocks from the output. Use the local backend")
        }
        // A prefix is text the reply starts with: written by the harness, so
        // its control tokens are real (not neutralized like content).
        let prompt = Self.promptText(Qwen3Renderer.render(transcript)) + (options.prefix ?? "")
        let body: JSONValue = [
            "prompt": .string(prompt),
            "max_tokens": .number(String(options.maxTokens)),
            "temperature": .number(String(options.temperature)),
            "top_p": .number(String(options.topP)),
            "top_k": .number(String(options.topK)),
            "presence_penalty": .number(String(options.presencePenalty)),
            "seed": .number(String(options.seed)),
            "stream": true,
            "stream_options": ["include_usage": true],
        ]
        var payload = body
        if options.forbidToolCalls, case .object(var members) = payload {
            members.append((key: "logit_bias", value: [String(Self.toolCallTokenID): -10000]))
            payload = .object(members)
        }
        var request = URLRequest(url: baseURL.appending(path: "v1/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data(payload.jsonText.utf8)
        return request
    }

    /// The prompt as text, with control-token strings inside `.text` pieces
    /// broken up so the server's tokenizer can't match them.
    static func promptText(_ pieces: [PromptPiece]) -> String {
        pieces.map { piece in
            switch piece {
            case .special(let s): return s
            case .text(let s): return neutralized(s)
            }
        }.joined()
    }

    static func neutralized(_ text: String) -> String {
        var out = ""
        var rest = text[...]
        while let hit = Qwen3Renderer.controlTokens.compactMap({ rest.firstRange(of: $0)?.lowerBound }).min() {
            let afterFirst = rest.index(after: hit)
            out += rest[..<afterFirst] + "\u{200B}"
            rest = rest[afterFirst...]
        }
        return out + rest
    }

    /// Reads the server-sent events: `data: {json}` lines, `: keepalive`
    /// comments during prefill, a usage chunk, then `data: [DONE]`.
    static func stream(
        _ request: URLRequest, session: URLSession, baseURL: URL, onText: (String) -> Void
    ) async throws -> Completion {
        let start = ContinuousClock.now
        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await session.bytes(for: request)
        } catch let error as URLError where error.code != .cancelled {
            throw BackendError("can't reach mlx_lm.server at \(baseURL.absoluteString): \(error.localizedDescription) (is it running? `make serve`)")
        }
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            var body = ""
            for try await line in bytes.lines { body += line }
            throw BackendError("mlx_lm.server returned HTTP \(http.statusCode): \(body.prefix(500))")
        }

        var raw = ""
        var finish = Completion.Finish.cancelled
        var firstToken: Duration?
        var usage: JSONValue?
        for try await line in bytes.lines {
            guard line.hasPrefix("data: ") else { continue }  // blank lines, ": keepalive"
            let payload = line.dropFirst(6)
            if payload == "[DONE]" { break }
            let event: JSONValue
            do {
                event = try JSONValue.parse(String(payload))
            } catch {
                throw BackendError("mlx_lm.server sent an event that isn't JSON: \(error)")
            }
            if let u = event["usage"], u != .null { usage = u }
            guard let choice = event["choices"]?.arrayValue?.first else { continue }
            if let text = choice["text"]?.stringValue, !text.isEmpty {
                if firstToken == nil { firstToken = ContinuousClock.now - start }
                raw += text
                onText(text)
            }
            switch choice["finish_reason"]?.stringValue {
            case "stop": finish = .endOfTurn
            case "length": finish = .tokenLimit
            case "tool_calls":
                throw BackendError(
                    "mlx_lm.server removed a tool call from the output (its tool parser is on). Start it with `make serve`, which turns it off")
            default: break
            }
        }
        if raw.hasSuffix("<|im_end|>") { raw.removeLast("<|im_end|>".count) }

        let generated = usage?["completion_tokens"]?.intValue ?? 0
        let total = (ContinuousClock.now - start).seconds
        let ttft = firstToken?.seconds ?? total
        return Completion(
            raw: raw, finish: finish,
            usage: Usage(
                promptTokens: usage?["prompt_tokens"]?.intValue ?? 0,
                reusedPromptTokens: usage?["prompt_tokens_details"]?["cached_tokens"]?.intValue ?? 0,
                generatedTokens: generated,
                timeToFirstToken: ttft,
                decodeTokensPerSecond: generated > 1 && total > ttft ? Double(generated - 1) / (total - ttft) : 0))
    }
}

extension Duration {
    var seconds: Double {
        let (s, atto) = components
        return Double(s) + Double(atto) * 1e-18
    }
}
