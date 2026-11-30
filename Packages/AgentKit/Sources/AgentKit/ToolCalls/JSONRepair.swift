/// Mechanical fixes for the JSON mistakes small models make, one per kind.
///
/// Each fix either changes the text in one well-defined way or returns nil
/// ("didn't apply"), so the caller can record exactly which fixes a call
/// needed. None of them guess at meaning: they only repair syntax where the
/// intent is unambiguous. Ambiguous cases (single quotes, unquoted keys) are
/// left for the model to fix after seeing the parse error.
///
/// All fixes track whether they are inside a string, so `"a, }"` as a value is
/// never touched.
enum JSONRepair {
    /// ```` ```json\n{...}\n``` ```` -> `{...}`
    static func stripCodeFence(_ s: String) -> String? {
        let t = s.trimmingWhitespace
        guard t.hasPrefix("```"), t.hasSuffix("```"), t.count >= 6 else { return nil }
        var inner = t.dropFirst(3).dropLast(3)
        // Optional language tag on the opening line.
        if let newline = inner.firstIndex(of: "\n"), inner[..<newline].allSatisfy({ $0.isLetter }) {
            inner = inner[inner.index(after: newline)...]
        }
        return String(inner)
    }

    /// Raw newlines, carriage returns and tabs inside strings -> `\n`, `\r`, `\t`.
    /// Common when the model writes a multi-line file or shell script.
    static func escapeControlCharacters(_ s: String) -> String? {
        let escapes: [Unicode.Scalar: String] = ["\n": "\\n", "\r": "\\r", "\t": "\\t"]
        var out = ""
        var changed = false
        scan(s) { scalar, inString in
            if inString, let escaped = escapes[scalar] {
                out += escaped
                changed = true
            } else {
                out.unicodeScalars.append(scalar)
            }
        }
        return changed ? out : nil
    }

    /// Python literals outside strings: `True`, `False`, `None` -> `true`, `false`, `null`.
    static func replacePythonLiterals(_ s: String) -> String? {
        let words: [String: String] = ["True": "true", "False": "false", "None": "null"]
        var out = ""
        var word = ""
        var changed = false
        func flush() {
            if let w = words[word] { out += w; changed = true } else { out += word }
            word = ""
        }
        scan(s) { scalar, inString in
            if !inString, Character(scalar).isLetter {
                word.unicodeScalars.append(scalar)
            } else {
                flush()
                out.unicodeScalars.append(scalar)
            }
        }
        flush()
        return changed ? out : nil
    }

    /// `[1, 2,]` and `{"a": 1,}` -> without the last comma.
    static func removeTrailingCommas(_ s: String) -> String? {
        let scalars = Array(s.unicodeScalars)
        var drop = Set<Int>()
        var i = 0
        var inString = false
        var escaped = false
        while i < scalars.count {
            let c = scalars[i]
            if inString {
                if escaped { escaped = false } else if c == "\\" { escaped = true } else if c == "\"" { inString = false }
            } else if c == "\"" {
                inString = true
            } else if c == "," {
                var j = i + 1
                while j < scalars.count, scalars[j].properties.isWhitespace { j += 1 }
                if j < scalars.count, scalars[j] == "}" || scalars[j] == "]" { drop.insert(i) }
            }
            i += 1
        }
        guard !drop.isEmpty else { return nil }
        var out = String.UnicodeScalarView()
        for (k, c) in scalars.enumerated() where !drop.contains(k) { out.append(c) }
        return String(out)
    }

    /// `{"a": {"b": 1}}}` -> `{"a": {"b": 1}}`. Only closing brackets and stray
    /// quotes after a complete value are dropped (`..."}}"}` was seen from the
    /// 1.7B); any other trailing text is left, and fails to parse.
    static func dropExtraClosers(_ s: String) -> String? {
        var depth = 0
        var end: String.UnicodeScalarView.Index?
        var index = s.unicodeScalars.startIndex
        var inString = false
        var escaped = false
        var started = false
        for c in s.unicodeScalars {
            if inString {
                if escaped { escaped = false } else if c == "\\" { escaped = true } else if c == "\"" { inString = false }
            } else if c == "\"" {
                inString = true
            } else if c == "{" || c == "[" {
                depth += 1
                started = true
            } else if c == "}" || c == "]" {
                depth -= 1
                if started && depth == 0 {
                    end = s.unicodeScalars.index(after: index)
                    break
                }
            }
            index = s.unicodeScalars.index(after: index)
        }
        guard let end else { return nil }
        let rest = s.unicodeScalars[end...]
        guard !rest.isEmpty,
            rest.allSatisfy({ $0 == "}" || $0 == "]" || $0 == "\"" || $0.properties.isWhitespace }),
            rest.contains(where: { $0 == "}" || $0 == "]" || $0 == "\"" })
        else { return nil }
        return String(String.UnicodeScalarView(s.unicodeScalars[..<end]))
    }

    /// Output that stops early: close an open string, then every open bracket,
    /// innermost first. `{"a": [1, {"b": "x` -> `{"a": [1, {"b": "x"}]}`
    static func closeUnclosed(_ s: String) -> String? {
        var stack: [Unicode.Scalar] = []
        var inString = false
        var escaped = false
        for c in s.unicodeScalars {
            if inString {
                if escaped { escaped = false } else if c == "\\" { escaped = true } else if c == "\"" { inString = false }
            } else if c == "\"" {
                inString = true
            } else if c == "{" {
                stack.append("}")
            } else if c == "[" {
                stack.append("]")
            } else if c == "}" || c == "]" {
                // A closer of the wrong kind isn't something we can fix by appending.
                guard stack.last == c else { return nil }
                stack.removeLast()
            }
        }
        guard inString || !stack.isEmpty else { return nil }
        var out = s
        if inString {
            if escaped { out.removeLast() }  // a dangling backslash can't be closed
            out += "\""
        }
        out.unicodeScalars.append(contentsOf: stack.reversed())
        return out
    }

    /// Calls `body` with each scalar and whether it is inside a string.
    /// Quotes themselves report the state *outside* the string.
    private static func scan(_ s: String, _ body: (Unicode.Scalar, Bool) -> Void) {
        var inString = false
        var escaped = false
        for c in s.unicodeScalars {
            if inString {
                if escaped {
                    escaped = false
                    body(c, true)
                } else if c == "\\" {
                    escaped = true
                    body(c, true)
                } else if c == "\"" {
                    inString = false
                    body(c, false)
                } else {
                    body(c, true)
                }
            } else {
                if c == "\"" { inString = true }
                body(c, false)
            }
        }
    }
}

extension StringProtocol {
    var trimmingWhitespace: String {
        String(drop { $0.isWhitespace }.reversed().drop { $0.isWhitespace }.reversed())
    }
}
