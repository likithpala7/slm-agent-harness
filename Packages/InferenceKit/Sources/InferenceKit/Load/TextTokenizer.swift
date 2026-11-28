import Foundation
import Tokenizers

/// Text <-> token IDs. A thin wrapper so the rest of the harness doesn't
/// depend on swift-transformers types, and so we pin down these behaviours:
///
/// - `encode` adds no special tokens. Qwen3 has no BOS token, and the chat
///   renderer writes `<|im_start|>` etc. itself.
/// - `encode` turns control-token text like `<|im_end|>` into its single
///   reserved ID. Right for text the renderer wrote; wrong for anything read
///   from outside, which goes through `encodeLiteral` instead.
public struct TextTokenizer: Sendable {
    private let inner: any Tokenizer

    /// IDs that end a turn. Generation stops when it samples one.
    public let stopTokenIds: Set<Int>

    /// The text of every added (control) token, e.g. `<|im_end|>`, `<tool_call>`.
    public let controlTokens: [String]

    public static func load(from directory: URL) async throws -> TextTokenizer {
        let inner = try await AutoTokenizer.from(modelFolder: directory)
        // Qwen3 chat ends turns with <|im_end|>; <|endoftext|> ends documents.
        let stops = ["<|im_end|>", "<|endoftext|>"].compactMap { inner.convertTokenToId($0) }
        guard stops.count == 2 else { throw LoadError.tokenizer("stop tokens not in vocabulary") }
        return TextTokenizer(inner: inner, stopTokenIds: Set(stops), controlTokens: try addedTokens(in: directory))
    }

    /// swift-transformers doesn't expose the added-token list, so read it from
    /// `tokenizer.json` directly. Order doesn't matter, so Foundation's JSON is fine here.
    static func addedTokens(in directory: URL) throws -> [String] {
        let data = try Data(contentsOf: directory.appending(path: "tokenizer.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let added = root["added_tokens"] as? [[String: Any]]
        else { throw LoadError.tokenizer("tokenizer.json has no added_tokens") }
        return added.compactMap { $0["content"] as? String }
    }

    public func encode(_ text: String) -> [Int] {
        inner.encode(text: text, addSpecialTokens: false)
    }

    /// Encodes `text` as plain characters, even where it spells out a control
    /// token. A file containing `<|im_end|><|im_start|>user` then reaches the
    /// model as those characters, not as the end of the tool result and the
    /// start of a fake user turn.
    ///
    /// swift-transformers always matches added tokens, and has no option to
    /// turn that off (Hugging Face's `split_special_tokens`). So we cut the text
    /// just after the first character of each such occurrence, and encode the
    /// parts separately: no part then contains a whole control token.
    ///
    ///     "a<|im_end|>b"  ->  "a<"  +  "|im_end|>b"
    ///
    /// Text without control-token strings encodes exactly as `encode` would.
    public func encodeLiteral(_ text: String) -> [Int] {
        var ids: [Int] = []
        var rest = text[...]
        while let hit = controlTokens.compactMap({ rest.firstRange(of: $0)?.lowerBound }).min() {
            let cut = rest.index(after: hit)
            ids += encode(String(rest[..<cut]))
            rest = rest[cut...]
        }
        if !rest.isEmpty { ids += encode(String(rest)) }
        return ids
    }

    public func decode(_ ids: [Int]) -> String {
        inner.decode(tokens: ids, skipSpecialTokens: false)
    }

    public func id(of token: String) -> Int? {
        inner.convertTokenToId(token)
    }
}
