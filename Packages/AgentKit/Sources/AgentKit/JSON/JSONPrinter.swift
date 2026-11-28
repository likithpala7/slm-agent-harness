extension JSONValue {
    /// The same text as Python's `json.dumps(value, ensure_ascii=False)`: separators
    /// `", "` and `": "`, keys in their original order, non-ASCII written as is.
    ///
    /// That is what the Qwen3 chat template's `tojson` filter produces
    /// (transformers 5.24, `chat_template_utils.py`), so tool schemas and
    /// arguments rendered with this match the official prompt byte for byte.
    ///
    ///     ["a": [1, true], "b": "é\n"]  ->  {"a": [1, true], "b": "é\n"}
    ///                                                            ^ escaped as \n
    public var jsonText: String {
        var out = ""
        write(to: &out)
        return out
    }

    private func write(to out: inout String) {
        switch self {
        case .null: out += "null"
        case .bool(let b): out += b ? "true" : "false"
        case .number(let n): out += n
        case .string(let s): Self.writeString(s, to: &out)
        case .array(let items):
            out += "["
            for (i, item) in items.enumerated() {
                if i > 0 { out += ", " }
                item.write(to: &out)
            }
            out += "]"
        case .object(let members):
            out += "{"
            for (i, m) in members.enumerated() {
                if i > 0 { out += ", " }
                Self.writeString(m.key, to: &out)
                out += ": "
                m.value.write(to: &out)
            }
            out += "}"
        }
    }

    /// Python's escaping with `ensure_ascii=False`: only `"`, `\` and control
    /// characters below U+0020 are escaped. Non-ASCII text (é, 日本, 🤖) is
    /// written as is.
    private static func writeString(_ s: String, to out: inout String) {
        out += "\""
        for scalar in s.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            case let c where c.value < 0x20:
                // Python writes these as lowercase \u00XX.
                let hex = String(c.value, radix: 16)
                out += "\\u" + String(repeating: "0", count: 4 - hex.count) + hex
            default: out.unicodeScalars.append(scalar)
            }
        }
        out += "\""
    }
}
