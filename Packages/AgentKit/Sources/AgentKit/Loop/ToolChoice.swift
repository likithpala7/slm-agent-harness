/// How the loop picks the next move (`--tool-choice`).
///
/// - `free`: the model writes whatever it wants; calls are parsed from its text.
/// - `full` / `fresh` (decide-then-force): the backend scores every possible move
///   (answer, or each tool) and the loop forces the winner. A tool: the harness
///   writes `<tool_call>\n{"name": "<tool>", "arguments":` and the model only fills
///   in the arguments. Answer: tool calls are banned for that turn. Invented
///   tools and broken call structure become impossible.
///   `full` scores the whole conversation; `fresh` scores a short prompt built
///   for the decision (the request, plus one line per step so far), because the
///   1.7B's wrong choices came from copying recent text.
public enum ToolChoice: String, Sendable, Codable, CaseIterable {
    case free, full, fresh
}

/// One possible move and its probability.
public struct MoveScore: Sendable, Equatable, Codable {
    public var move: String
    public var probability: Double
    public init(move: String, probability: Double) {
        self.move = move
        self.probability = probability
    }
}

enum DecisionPrompt {
    /// The fresh prompt: an ordinary agent turn (the conversation's own system
    /// prompt and tools), with one user message holding the latest request and a
    /// compact note of the steps done since, no long tool output (only the start
    /// of the two most recent results).
    ///
    /// The first version used its own instruction and ended with "What is the
    /// next step?": the 1.7B then *described* the step as untagged JSON instead
    /// of taking it, which scored as "answer" (experiments/2026-12-03-decide-then-force).
    static func fresh(from t: Transcript) -> Transcript {
        let lastUser = t.messages.lastIndex { if case .user = $0 { true } else { false } } ?? 0
        var request = ""
        if case .user(let text) = t.messages[lastUser] { request = text }
        var steps: [(call: String, result: String)] = []
        var i = lastUser + 1
        while i < t.messages.count {
            if case .assistant(let turn) = t.messages[i], i + 1 < t.messages.count, case .toolResults(let results) = t.messages[i + 1] {
                let calls = ToolCallParser.parse(turn.raw ?? "", tools: t.tools).calls
                for (j, r) in results.enumerated() {
                    let c = j < calls.count ? calls[j] : nil
                    let label = c?.call.map { "\($0.name) \($0.arguments.jsonText)" } ?? "an invalid call"
                    steps.append((label, r))
                }
                i += 2
            } else {
                i += 1
            }
        }
        var body = request
        if !steps.isEmpty {
            body += "\n\n[Steps already done for this request:\n"
            for (k, s) in steps.enumerated() {
                let recent = k >= steps.count - 2
                let flat = s.result.replacingOccurrences(of: "\n", with: " | ")
                let limit = recent ? 400 : 100
                let shown = flat.count > limit ? String(flat.prefix(limit)) + "…" : flat
                body += "- \(s.call) → \(shown)\n"
            }
            body += "]"
        }
        var d = Transcript(system: t.system, tools: t.tools, thinking: false, history: t.history)
        d.append(.user(body))
        return d
    }

    /// What the forced reply starts with when a tool wins.
    static func toolPrefix(_ name: String) -> String {
        "<tool_call>\n{\"name\": \"\(name)\", \"arguments\":"
    }
}
