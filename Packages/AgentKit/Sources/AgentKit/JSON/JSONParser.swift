/// A strict JSON parse failure, with a message short enough to show the model
/// when it is asked to fix a tool call (the repair ladder's re-prompt).
public struct JSONParseError: Error, Equatable, CustomStringConvertible {
    public let message: String
    /// 1-based, counted in characters (not bytes) so it matches what the model wrote.
    public let line: Int
    public let column: Int

    public var description: String { "\(message) at line \(line), column \(column)" }
}

extension JSONValue {
    /// Parses RFC 8259 JSON strictly: no comments, no trailing commas, no
    /// single quotes, no raw control characters in strings, nothing after the
    /// value except whitespace.
    ///
    /// Strict on purpose. Fixing the usual small-model mistakes is a separate,
    /// traced step (the repair ladder), so we always know which calls were
    /// valid as written and which needed help.
    public static func parse(_ text: String) throws(JSONParseError) -> JSONValue {
        var p = Parser(bytes: Array(text.utf8))
        p.skipWhitespace()
        let value = try p.value(depth: 0)
        p.skipWhitespace()
        if p.i < p.bytes.count { throw p.error("unexpected text after the JSON value") }
        return value
    }
}

/// Recursive descent over UTF-8 bytes. Every structural character in JSON is
/// ASCII, so bytes are simpler and faster than `Character`s; string contents
/// are copied through as bytes and decoded once at the end.
private struct Parser {
    let bytes: [UInt8]
    var i = 0

    /// Deep enough for any real tool call; stops hostile input from
    /// overflowing the stack.
    static let maxDepth = 128

    init(bytes: [UInt8]) { self.bytes = bytes }

    var peek: UInt8? { i < bytes.count ? bytes[i] : nil }

    mutating func skipWhitespace() {
        // JSON whitespace is exactly these four.
        while let b = peek, b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D { i += 1 }
    }

    mutating func value(depth: Int) throws(JSONParseError) -> JSONValue {
        guard depth < Self.maxDepth else { throw error("nested too deeply") }
        guard let b = peek else { throw error("expected a value, found the end of the text") }
        switch b {
        case UInt8(ascii: "{"): return try object(depth: depth)
        case UInt8(ascii: "["): return try array(depth: depth)
        case UInt8(ascii: "\""): return .string(try string())
        case UInt8(ascii: "t"): try literal("true"); return .bool(true)
        case UInt8(ascii: "f"): try literal("false"); return .bool(false)
        case UInt8(ascii: "n"): try literal("null"); return .null
        case UInt8(ascii: "-"), UInt8(ascii: "0")...UInt8(ascii: "9"): return .number(try number())
        default: throw error("expected a value, found \(describe(b))")
        }
    }

    mutating func object(depth: Int) throws(JSONParseError) -> JSONValue {
        i += 1  // {
        var members: [(key: String, value: JSONValue)] = []
        skipWhitespace()
        if peek == UInt8(ascii: "}") { i += 1; return .object(members) }
        while true {
            skipWhitespace()
            guard peek == UInt8(ascii: "\"") else {
                throw error(members.isEmpty ? "expected a key in double quotes" : "expected a key in double quotes (trailing comma?)")
            }
            let key = try string()
            skipWhitespace()
            guard peek == UInt8(ascii: ":") else { throw error("expected ':' after the key \"\(key)\"") }
            i += 1
            skipWhitespace()
            members.append((key: key, value: try value(depth: depth + 1)))
            skipWhitespace()
            switch peek {
            case UInt8(ascii: ","): i += 1
            case UInt8(ascii: "}"): i += 1; return .object(members)
            case nil: throw error("unclosed object: expected ',' or '}'")
            case let b?: throw error("expected ',' or '}' after a member, found \(describe(b))")
            }
        }
    }

    mutating func array(depth: Int) throws(JSONParseError) -> JSONValue {
        i += 1  // [
        var items: [JSONValue] = []
        skipWhitespace()
        if peek == UInt8(ascii: "]") { i += 1; return .array(items) }
        while true {
            skipWhitespace()
            if peek == UInt8(ascii: "]") { throw error("expected a value (trailing comma?)") }
            items.append(try value(depth: depth + 1))
            skipWhitespace()
            switch peek {
            case UInt8(ascii: ","): i += 1
            case UInt8(ascii: "]"): i += 1; return .array(items)
            case nil: throw error("unclosed array: expected ',' or ']'")
            case let b?: throw error("expected ',' or ']' after an item, found \(describe(b))")
            }
        }
    }

    mutating func string() throws(JSONParseError) -> String {
        let start = i
        i += 1  // opening quote
        var out: [UInt8] = []
        while true {
            guard let b = peek else {
                i = start
                throw error("unclosed string")
            }
            switch b {
            case UInt8(ascii: "\""):
                i += 1
                // The input came from a Swift String, so the bytes between
                // quotes are valid UTF-8; escapes below only add valid scalars.
                return String(decoding: out, as: UTF8.self)
            case UInt8(ascii: "\\"):
                i += 1
                try escape(into: &out)
            case 0x00..<0x20:
                throw error(b == 0x0A ? "raw newline inside a string (write it as \\n)" : "raw control character inside a string")
            default:
                out.append(b)
                i += 1
            }
        }
    }

    mutating func escape(into out: inout [UInt8]) throws(JSONParseError) {
        guard let b = peek else { throw error("unfinished escape") }
        i += 1
        switch b {
        case UInt8(ascii: "\""), UInt8(ascii: "\\"), UInt8(ascii: "/"): out.append(b)
        case UInt8(ascii: "b"): out.append(0x08)
        case UInt8(ascii: "f"): out.append(0x0C)
        case UInt8(ascii: "n"): out.append(0x0A)
        case UInt8(ascii: "r"): out.append(0x0D)
        case UInt8(ascii: "t"): out.append(0x09)
        case UInt8(ascii: "u"):
            var code = try hex4()
            // Characters above U+FFFF are written as two escapes, a surrogate pair.
            if (0xD800..<0xDC00).contains(code) {
                guard peek == UInt8(ascii: "\\"), i + 1 < bytes.count, bytes[i + 1] == UInt8(ascii: "u") else {
                    throw error("unpaired surrogate escape")
                }
                i += 2
                let low = try hex4()
                guard (0xDC00..<0xE000).contains(low) else { throw error("unpaired surrogate escape") }
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
            } else if (0xDC00..<0xE000).contains(code) {
                throw error("unpaired surrogate escape")
            }
            out.append(contentsOf: String(Character(Unicode.Scalar(code)!)).utf8)
        default:
            i -= 1
            throw error("invalid escape \\\(describe(b, quoted: false))")
        }
    }

    mutating func hex4() throws(JSONParseError) -> UInt32 {
        guard i + 4 <= bytes.count, let v = UInt32(String(decoding: bytes[i..<i + 4], as: UTF8.self), radix: 16) else {
            throw error("expected 4 hex digits after \\u")
        }
        i += 4
        return v
    }

    /// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`, kept as text.
    mutating func number() throws(JSONParseError) -> String {
        let start = i
        func digits(_ p: inout Parser) -> Int {
            let s = p.i
            while let b = p.peek, (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(b) { p.i += 1 }
            return p.i - s
        }
        if peek == UInt8(ascii: "-") { i += 1 }
        if peek == UInt8(ascii: "0") {
            i += 1
            if let b = peek, (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(b) {
                throw error("numbers can't have leading zeros")
            }
        } else if digits(&self) == 0 {
            throw error("expected digits")
        }
        if peek == UInt8(ascii: ".") {
            i += 1
            if digits(&self) == 0 { throw error("expected digits after '.'") }
        }
        if peek == UInt8(ascii: "e") || peek == UInt8(ascii: "E") {
            i += 1
            if peek == UInt8(ascii: "+") || peek == UInt8(ascii: "-") { i += 1 }
            if digits(&self) == 0 { throw error("expected digits in the exponent") }
        }
        return String(decoding: bytes[start..<i], as: UTF8.self)
    }

    mutating func literal(_ word: StaticString) throws(JSONParseError) {
        let w = UnsafeBufferPointer(start: word.utf8Start, count: word.utf8CodeUnitCount)
        guard i + w.count <= bytes.count, bytes[i..<i + w.count].elementsEqual(w) else {
            throw error("expected \(word)")
        }
        i += w.count
    }

    func describe(_ b: UInt8, quoted: Bool = true) -> String {
        let c = b < 0x80 ? String(UnicodeScalar(b)) : "a non-ASCII character"
        return quoted && b < 0x80 ? "'\(c)'" : c
    }

    /// An error at the current position.
    func error(_ message: String) -> JSONParseError {
        // Line and column in characters, counted over the text before `i`.
        let before = String(decoding: bytes[..<min(i, bytes.count)], as: UTF8.self)
        var line = 1
        var column = 1
        for c in before {
            // "\r\n" is a single Character in Swift.
            if c == "\n" || c == "\r\n" { line += 1; column = 1 } else { column += 1 }
        }
        return JSONParseError(message: message, line: line, column: column)
    }
}
