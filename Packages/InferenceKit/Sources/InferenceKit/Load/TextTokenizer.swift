import Foundation
import Tokenizers

/// Text <-> token IDs. A thin wrapper so the rest of the harness doesn't
/// depend on swift-transformers types, and so we pin down two behaviours:
///
/// - `encode` adds no special tokens. Qwen3 has no BOS token, and the chat
///   renderer (M1) writes `<|im_start|>` etc. into the text itself.
/// - Special-token text like `<|im_end|>` encodes to its single reserved ID,
///   not to the characters `<`, `|`, ... This matters: the model must see the
///   same IDs it was trained on.
public struct TextTokenizer: Sendable {
    private let inner: any Tokenizer

    /// IDs that end a turn. Generation stops when it samples one.
    public let stopTokenIds: Set<Int>

    public static func load(from directory: URL) async throws -> TextTokenizer {
        let inner = try await AutoTokenizer.from(modelFolder: directory)
        // Qwen3 chat ends turns with <|im_end|>; <|endoftext|> ends documents.
        let stops = ["<|im_end|>", "<|endoftext|>"].compactMap { inner.convertTokenToId($0) }
        guard stops.count == 2 else { throw LoadError.tokenizer("stop tokens not in vocabulary") }
        return TextTokenizer(inner: inner, stopTokenIds: Set(stops))
    }

    public func encode(_ text: String) -> [Int] {
        inner.encode(text: text, addSpecialTokens: false)
    }

    public func decode(_ ids: [Int]) -> String {
        inner.decode(tokens: ids, skipSpecialTokens: false)
    }

    public func id(of token: String) -> Int? {
        inner.convertTokenToId(token)
    }
}
