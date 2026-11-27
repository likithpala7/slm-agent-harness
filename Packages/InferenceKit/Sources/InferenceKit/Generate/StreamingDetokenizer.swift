/// Turns a stream of token IDs into a stream of text pieces.
///
/// Tokens are byte sequences, not characters: "🤖" is 4 UTF-8 bytes and may be
/// split across two tokens. Decoding the first one alone gives U+FFFD (the
/// replacement character). So: decode everything since the last newline, hold
/// back while the text ends in U+FFFD, and emit only the new bytes.
///
/// Offsets are counted in UTF-8 bytes, not Swift `Character`s. A Character can
/// change after the fact: the flag "🇯🇵" is two scalars, and the first one alone
/// is a different Character. Bytes once emitted never change.
public struct StreamingDetokenizer {
    private let tokenizer: TextTokenizer
    private var segment: [Int] = []  // tokens since the last newline
    private var emitted = 0  // UTF-8 bytes of `segment`'s text already returned

    public init(tokenizer: TextTokenizer) {
        self.tokenizer = tokenizer
    }

    /// Adds one token; returns the newly completed text (possibly empty).
    public mutating func append(_ token: Int) -> String {
        segment.append(token)
        let text = tokenizer.decode(segment)
        if text.hasSuffix("\u{FFFD}") { return "" }  // mid-character: wait

        let bytes = Array(text.utf8)
        let piece = String(decoding: bytes[emitted...], as: UTF8.self)
        emitted = bytes.count
        // Start a new segment after a newline, so each step decodes one line,
        // not the whole output (decoding cost would otherwise grow quadratically).
        if text.hasSuffix("\n") {
            segment.removeAll()
            emitted = 0
        }
        return piece
    }

    /// Text still held back at the end (an incomplete character), if any.
    public mutating func finish() -> String {
        guard !segment.isEmpty else { return "" }
        let bytes = Array(tokenizer.decode(segment).utf8)
        segment.removeAll()
        defer { emitted = 0 }
        return String(decoding: bytes[min(emitted, bytes.count)...], as: UTF8.self)
    }
}
