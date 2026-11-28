import Testing

@testable import AgentKit

struct JSONParseTests {
    @Test func parsesEveryKindOfValue() throws {
        let v = try JSONValue.parse(#" {"s": "a\"b\\c\ndé🤖", "n": [0, -1.5e+3, 12], "t": true, "f": false, "z": null, "o": {}} "#)
        #expect(v["s"] == .string("a\"b\\c\nd\u{e9}🤖"))
        #expect(v["n"] == [0, .number("-1.5e+3"), 12])
        #expect(v["t"] == true && v["f"] == false && v["z"] == .null)
        #expect(v["o"] == .object([]))
    }

    @Test func keepsKeyOrderAndDuplicates() throws {
        let v = try JSONValue.parse(#"{"b": 1, "a": 2, "b": 3}"#)
        #expect(v.objectValue!.map(\.key) == ["b", "a", "b"])
        #expect(v["b"] == 3)  // last one wins, as in Python
    }

    @Test func keepsNumbersAsWritten() throws {
        #expect(try JSONValue.parse("1.50") == .number("1.50"))
        #expect(try JSONValue.parse("1.50").jsonText == "1.50")
        #expect(try JSONValue.parse("1") != JSONValue.parse("1.0"))
    }

    /// The mistakes small models actually make, each rejected with a message
    /// that says what to fix and where.
    @Test(arguments: [
        (#"{"a": 1,}"#, "expected a key in double quotes (trailing comma?) at line 1, column 9"),
        (#"[1, 2,]"#, "expected a value (trailing comma?) at line 1, column 7"),
        (#"{'a': 1}"#, "expected a key in double quotes at line 1, column 2"),
        (#"{a: 1}"#, "expected a key in double quotes at line 1, column 2"),
        ("{\"a\": \"x\ny\"}", "raw newline inside a string (write it as \\n) at line 1, column 9"),
        (#"{"a": 1"#, "unclosed object: expected ',' or '}' at line 1, column 8"),
        (#"{"a": "b}"#, "unclosed string at line 1, column 7"),
        (#"{"a": 1} extra"#, "unexpected text after the JSON value at line 1, column 10"),
        (#"{"a": 01}"#, "numbers can't have leading zeros at line 1, column 8"),
        (#"{"a": True}"#, "expected a value, found 'T' at line 1, column 7"),
        (#"{"a" 1}"#, "expected ':' after the key \"a\" at line 1, column 6"),
        (#""\x""#, "invalid escape \\x at line 1, column 3"),
        (#""\ud800""#, "unpaired surrogate escape at line 1, column 8"),
        ("{\n  \"a\": 1\n  \"b\": 2\n}", "expected ',' or '}' after a member, found '\"' at line 3, column 3"),
        ("", "expected a value, found the end of the text at line 1, column 1"),
    ])
    func rejectsInvalidJSON(text: String, message: String) {
        #expect(throws: JSONParseError.self) { try JSONValue.parse(text) }
        do {
            _ = try JSONValue.parse(text)
        } catch {
            #expect(error.description == message)
        }
    }

    @Test func limitsNesting() {
        let deep = String(repeating: "[", count: 200) + String(repeating: "]", count: 200)
        #expect(throws: JSONParseError.self) { try JSONValue.parse(deep) }
        let ok = String(repeating: "[", count: 100) + String(repeating: "]", count: 100)
        #expect((try? JSONValue.parse(ok)) != nil)
    }
}

struct JSONPrintTests {
    /// Expected strings are `json.dumps(..., ensure_ascii=False)` output, checked by hand
    /// in the oracle venv. The chat-template fixtures check more of them.
    @Test func matchesPythonJSONDumps() {
        let v: JSONValue = ["b": [1, true, nil], "a": "é 日本 🤖", "c": [:], "d": []]
        #expect(v.jsonText == #"{"b": [1, true, null], "a": "é 日本 🤖", "c": {}, "d": []}"#)
    }

    @Test func escapesLikePython() {
        let v = JSONValue.string("q\" b\\ n\n r\r t\t \u{08}\u{0C} \u{01}\u{1F} / \u{7F}")
        #expect(v.jsonText == #""q\" b\\ n\n r\r t\t \b\f \u0001\u001f / \#u{7F}""#)
    }

    @Test func roundTrips() throws {
        let text = #"{"name": "read_file", "arguments": {"path": "a b/ü.txt", "lines": [1, 20], "x": -0.5e10}}"#
        #expect(try JSONValue.parse(text).jsonText == text)
    }
}
