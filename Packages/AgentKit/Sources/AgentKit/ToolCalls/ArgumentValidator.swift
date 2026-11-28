/// Checks tool arguments against the tool's JSON Schema.
///
/// A small subset of JSON Schema, enough for tool parameters:
/// `type` (object, string, integer, number, boolean, array, null), `properties`,
/// `required`, `additionalProperties` (false by default, see below), `items`,
/// `enum`, `minimum`, `maximum`. Other keywords are ignored.
///
/// **Stricter than JSON Schema on purpose:** unknown arguments are errors
/// unless the schema sets `"additionalProperties": true`. Small models often
/// invent names (`file` instead of `path`), and silently dropping the argument
/// would run the tool with a default the model didn't ask for.
///
/// One repair happens here: a string holding a number or boolean for an
/// `integer`/`number`/`boolean` argument is converted (`"10"` -> `10`). It is
/// reported, so it's counted like the JSON fixes.
enum ArgumentValidator {
    struct Outcome {
        var arguments: JSONValue
        var errors: [String] = []
        var coerced = false
    }

    static func validate(_ arguments: JSONValue, against schema: JSONValue) -> Outcome {
        var outcome = Outcome(arguments: arguments)
        outcome.arguments = check(arguments, schema, path: "", &outcome)
        return outcome
    }

    /// Returns the (possibly coerced) value and records errors in `outcome`.
    private static func check(_ value: JSONValue, _ schema: JSONValue, path: String, _ outcome: inout Outcome) -> JSONValue {
        var value = value
        let name = path.isEmpty ? "arguments" : "argument '\(path)'"

        if let type = schema["type"]?.stringValue {
            if let coerced = coerce(value, to: type) {
                value = coerced
                outcome.coerced = true
            }
            guard matches(value, type) else {
                outcome.errors.append("\(name): expected \(article(type)) \(type), got \(describe(value))")
                return value
            }
        }

        if let allowed = schema["enum"]?.arrayValue, !allowed.contains(value) {
            outcome.errors.append("\(name): must be one of \(allowed.map(\.jsonText).joined(separator: ", ")), got \(value.jsonText)")
        }
        if case .number(let n) = value, let x = Double(n) {
            if let min = schema["minimum"].flatMap(numberValue), x < min {
                outcome.errors.append("\(name): must be at least \(schema["minimum"]!.jsonText), got \(n)")
            }
            if let max = schema["maximum"].flatMap(numberValue), x > max {
                outcome.errors.append("\(name): must be at most \(schema["maximum"]!.jsonText), got \(n)")
            }
        }

        switch value {
        case .object(let members):
            let properties = schema["properties"]?.objectValue ?? []
            let extraAllowed = schema["additionalProperties"]?.boolValue ?? false
            var checked: [(key: String, value: JSONValue)] = []
            for m in members {
                let sub = path.isEmpty ? m.key : "\(path).\(m.key)"
                if let propertySchema = properties.last(where: { $0.key == m.key })?.value {
                    checked.append((m.key, check(m.value, propertySchema, path: sub, &outcome)))
                } else {
                    if !extraAllowed && schema["properties"] != nil {
                        let known = properties.map(\.key).joined(separator: ", ")
                        outcome.errors.append("unknown argument '\(sub)'" + (known.isEmpty ? "" : " (known: \(known))"))
                    }
                    checked.append(m)
                }
            }
            for case .string(let key) in schema["required"]?.arrayValue ?? [] where value[key] == nil {
                outcome.errors.append("missing required argument '\(path.isEmpty ? key : "\(path).\(key)")'")
            }
            return .object(checked)
        case .array(let items):
            guard let itemSchema = schema["items"] else { return value }
            return .array(items.enumerated().map { i, item in check(item, itemSchema, path: "\(path)[\(i)]", &outcome) })
        default:
            return value
        }
    }

    private static func matches(_ v: JSONValue, _ type: String) -> Bool {
        switch (type, v) {
        case ("object", .object), ("array", .array), ("string", .string), ("boolean", .bool), ("null", .null): true
        case ("number", .number): true
        case ("integer", .number(let n)): Int(n) != nil
        default: false
        }
    }

    /// Unambiguous conversions only: the whole string must be the value.
    private static func coerce(_ v: JSONValue, to type: String) -> JSONValue? {
        switch (type, v) {
        case ("integer", .string(let s)): Int(s).map { .number(String($0)) }
        case ("number", .string(let s)):
            // Only strings that are valid JSON numbers, so the literal stays valid JSON.
            (try? JSONValue.parse(s)).flatMap { if case .number = $0 { $0 } else { nil } }
        case ("boolean", .string("true")): .bool(true)
        case ("boolean", .string("false")): .bool(false)
        // 10.0 for an integer: same number, written as one.
        case ("integer", .number(let n)) where Int(n) == nil:
            Double(n).flatMap { $0 == $0.rounded() && abs($0) < 1e15 ? .number(String(Int($0))) : nil }
        default: nil
        }
    }

    private static func numberValue(_ v: JSONValue) -> Double? {
        if case .number(let n) = v { Double(n) } else { nil }
    }

    private static func article(_ type: String) -> String {
        ["object", "array", "integer"].contains(type) ? "an" : "a"
    }

    private static func describe(_ v: JSONValue) -> String {
        switch v {
        case .null: "null"
        case .bool: "a boolean"
        case .number(let n): "the number \(n)"
        case .string(let s): "the string \(JSONValue.string(s).jsonText)"
        case .array: "an array"
        case .object: "an object"
        }
    }
}
