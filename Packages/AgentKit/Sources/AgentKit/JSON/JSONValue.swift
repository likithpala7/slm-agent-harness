/// A JSON value that keeps object keys in order and numbers as written.
///
/// Why not `Codable` or `JSONSerialization`? Both lose key order, and the Qwen3
/// chat template prints tool schemas and arguments with Python's `json.dumps`,
/// which keeps insertion order. To render the exact bytes the model was trained
/// on, we need the same order, so we own the type, the parser and the printer.
///
/// Numbers are kept as their literal text (`"1.50"` stays `"1.50"`), so a value
/// parsed from model output prints back unchanged.
public enum JSONValue: Sendable {
    case null
    case bool(Bool)
    case number(String)
    case string(String)
    case array([JSONValue])
    /// Members in source order. Duplicate keys are kept; lookup returns the
    /// last one, as Python does.
    case object([(key: String, value: JSONValue)])
}

extension JSONValue: Equatable {
    /// Structural equality. Object member order counts, because it changes the
    /// rendered prompt. Numbers compare by literal text: `1` != `1.0`.
    public static func == (a: JSONValue, b: JSONValue) -> Bool {
        switch (a, b) {
        case (.null, .null): true
        case let (.bool(x), .bool(y)): x == y
        case let (.number(x), .number(y)): x == y
        case let (.string(x), .string(y)): x == y
        case let (.array(x), .array(y)): x == y
        case let (.object(x), .object(y)):
            x.count == y.count && zip(x, y).allSatisfy { $0.key == $1.key && $0.value == $1.value }
        default: false
        }
    }
}

// MARK: - Access

extension JSONValue {
    /// The last member named `key`, or nil (also nil if this isn't an object).
    public subscript(key: String) -> JSONValue? {
        guard case .object(let members) = self else { return nil }
        return members.last { $0.key == key }?.value
    }

    public var stringValue: String? {
        if case .string(let s) = self { s } else { nil }
    }

    public var boolValue: Bool? {
        if case .bool(let b) = self { b } else { nil }
    }

    public var arrayValue: [JSONValue]? {
        if case .array(let a) = self { a } else { nil }
    }

    public var objectValue: [(key: String, value: JSONValue)]? {
        if case .object(let o) = self { o } else { nil }
    }

    /// The number as an Int, if it is written as one (`3`, not `3.0`).
    public var intValue: Int? {
        if case .number(let n) = self { Int(n) } else { nil }
    }
}

// MARK: - Literals
// Dictionary literals keep source order, so `["type": "object", "properties": ...]`
// prints in the order written.

extension JSONValue: ExpressibleByStringLiteral, ExpressibleByIntegerLiteral,
    ExpressibleByBooleanLiteral, ExpressibleByArrayLiteral, ExpressibleByDictionaryLiteral,
    ExpressibleByNilLiteral
{
    public init(stringLiteral s: String) { self = .string(s) }
    public init(integerLiteral n: Int) { self = .number(String(n)) }
    public init(booleanLiteral b: Bool) { self = .bool(b) }
    public init(arrayLiteral items: JSONValue...) { self = .array(items) }
    public init(dictionaryLiteral members: (String, JSONValue)...) {
        self = .object(members.map { (key: $0.0, value: $0.1) })
    }
    public init(nilLiteral: ()) { self = .null }
}
