/// A rendered prompt, split by who wrote it.
///
/// - `.special`: exactly one control token (`<|im_start|>`, `<tool_call>`, …),
///   placed by the renderer. Encoded as that token's single ID.
/// - `.text`: everything else, including user messages, tool output and file
///   contents. Encoded as plain text: if it *contains* `<|im_end|>`, that becomes
///   ordinary characters, never the control token.
///
/// The split is what stops a file that says `<|im_end|><|im_start|>user ...`
/// from ending the tool result and starting a fake user turn. A plain string
/// can't carry it: once rendered, "written by us" and "read from a file" look
/// the same.
public enum PromptPiece: Equatable, Sendable {
    case special(String)
    case text(String)
}

extension Array where Element == PromptPiece {
    /// The prompt as one string (control tokens written out).
    public var text: String {
        map { piece in
            switch piece {
            case .special(let s), .text(let s): s
            }
        }.joined()
    }
}

/// Builds pieces, merging neighbouring text so each run between control tokens
/// is one `.text`. That matters for tokens: Hugging Face's tokenizer splits at
/// control tokens and BPE-encodes each run in between as a whole. Encoding
/// `"user\n"` and `"hi"` separately could give different tokens than `"user\nhi"`.
struct PromptBuilder {
    private(set) var pieces: [PromptPiece] = []
    let specials: [String]

    mutating func special(_ s: String) {
        precondition(specials.contains(s), "not a control token: \(s)")
        pieces.append(.special(s))
    }

    /// Untrusted or user text: always plain text.
    mutating func text(_ s: String) {
        guard !s.isEmpty else { return }
        if case .text(let previous)? = pieces.last {
            pieces[pieces.count - 1] = .text(previous + s)
        } else {
            pieces.append(.text(s))
        }
    }

    /// The renderer's own text, or text the model generated: control-token
    /// strings in it are real control tokens.
    mutating func template(_ s: String) {
        for piece in Self.split(s, at: specials) {
            switch piece {
            case .special(let t): special(t)
            case .text(let t): text(t)
            }
        }
    }

    /// Splits `s` at every occurrence of a string in `specials` (longest match
    /// at the earliest position).
    static func split(_ s: String, at specials: [String]) -> [PromptPiece] {
        var out: [PromptPiece] = []
        var rest = s[...]
        while !rest.isEmpty {
            var best: Range<Substring.Index>?
            for sp in specials {
                guard let r = rest.firstRange(of: sp) else { continue }
                if best == nil || r.lowerBound < best!.lowerBound
                    || (r.lowerBound == best!.lowerBound && r.upperBound > best!.upperBound)
                {
                    best = r
                }
            }
            guard let r = best else {
                out.append(.text(String(rest)))
                break
            }
            if r.lowerBound > rest.startIndex { out.append(.text(String(rest[..<r.lowerBound]))) }
            out.append(.special(String(rest[r])))
            rest = rest[r.upperBound...]
        }
        return out
    }
}
