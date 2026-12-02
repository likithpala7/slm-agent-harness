import Foundation

/// Keeps the prompt within a token budget by compacting old tool results.
///
/// On an 8 GB Mac the KV cache is the memory that grows: about 115 KB per token
/// on Qwen3-1.7B, 147 KB on the 4B. Moving it to disk would make every token
/// read it back from the SSD (seconds per token), so the budget keeps the
/// context short instead. In an agent run most of the context is old tool
/// output: files read several steps ago.
///
/// Before each model call the loop estimates the prompt's size. If it plus room
/// for the reply exceeds the budget, compaction runs in stages until the prompt
/// is down to `target` (70% of the budget, so it doesn't run again next step):
///
///     A. elide:     old tool results -> a one-line stub ("call the tool again if you need it")
///     B. collapse:  the oldest tool steps (call + results) -> one note
///     C. squeeze:   still over the budget itself -> elide recent results too, except the very last
///     D. give up:   still over -> Outcome.contextFull
///
/// Protected, never touched: the system prompt and tools, every user message,
/// every assistant answer (a turn with no tool results after it), and the last
/// `keepRecentResults` individual tool results (counted one by one, so four big
/// files read in one turn can still be compacted).
///
/// Compaction rewrites earlier messages, the one exception to the transcript
/// only growing (decision 0004). The KV cache is then rebuilt from the changed
/// point, which costs a prefill; that's why it compacts down well below the budget.
public struct ContextBudget: Sendable, Equatable {
    /// Total tokens: prompt plus the reply's `maxTokens`.
    public var maxTokens: Int
    public var keepRecentResults = 2
    /// Compact down to this fraction of the budget.
    public var target = 0.7
    /// Results shorter than this aren't worth eliding.
    public var minElidedCharacters = 200

    public init(maxTokens: Int) { self.maxTokens = maxTokens }

    /// What a compaction did, for the trace.
    public struct Report: Sendable, Equatable, Codable {
        public var elidedResults = 0
        public var removedSteps = 0
        public var tokensBefore = 0
        public var tokensAfter = 0
    }

    /// Characters per token, learned from the backend's reported prompt sizes.
    /// Starts low (pessimistic: more tokens per character) until the first call.
    public struct Estimator: Sendable {
        public private(set) var charactersPerToken = 3.0
        public init() {}

        public func tokens(_ t: Transcript) -> Int {
            Int((Double(Qwen3Renderer.render(t).text.count) / charactersPerToken).rounded(.up))
        }

        public mutating func calibrate(characters: Int, tokens: Int) {
            guard tokens > 100 else { return }  // tiny prompts say little
            charactersPerToken = Double(characters) / Double(tokens)
        }
    }

    public enum Outcome: Equatable {
        case fits
        case compacted(Transcript, Report)
        /// Even with everything compactable removed, the prompt is this many tokens.
        case tooLarge(tokens: Int)
    }

    public static let collapseNote =
        "[Note from the harness: earlier tool steps were removed to save space. Their results are gone; "
        + "call the tools again if you need them.]"

    public func fit(_ t: Transcript, reply: Int, estimator: Estimator) -> Outcome {
        let before = estimator.tokens(t)
        guard before + reply > maxTokens else { return .fits }
        let goal = Int(Double(maxTokens) * target) - reply
        var report = Report(tokensBefore: before)
        var messages = t.messages

        func current() -> Transcript { t.replacing(messages: messages) }

        // A. Elide old tool results one at a time, oldest first, keeping the most recent ones.
        let all = messages.indices.flatMap { i -> [(message: Int, result: Int)] in
            guard case .toolResults(let results) = messages[i] else { return [] }
            return results.indices.map { (i, $0) }
        }
        for (i, j) in all.dropLast(keepRecentResults) {
            guard estimator.tokens(current()) > goal else { break }
            guard case .toolResults(var results) = messages[i] else { continue }
            let r = results[j]
            guard r.count >= minElidedCharacters, !r.hasPrefix("[Removed to save space") else { continue }
            results[j] = Self.stub(for: r)
            messages[i] = .toolResults(results)
            report.elidedResults += 1
        }

        // B. Collapse the oldest tool steps (an assistant turn and the results after it).
        while estimator.tokens(current()) > goal {
            let cut = protectedFrom(messages)
            guard let step = messages.indices.first(where: { i in
                i + 1 < cut && Self.isToolStep(messages, at: i)
            }) else { break }
            messages.removeSubrange(step...(step + 1))
            report.removedSteps += 1
            // One note per block of removed steps: reuse it if the previous message is one.
            if step > 0, case .user(let text) = messages[step - 1], text == Self.collapseNote { continue }
            messages.insert(.user(Self.collapseNote), at: step)
        }

        // C. Over the budget itself (not just the goal): two big recent results plus
        // the system prompt can fill 8K. Keep only the very last result whole.
        if estimator.tokens(current()) + reply > maxTokens {
            let remaining = messages.indices.flatMap { i -> [(message: Int, result: Int)] in
                guard case .toolResults(let results) = messages[i] else { return [] }
                return results.indices.map { (i, $0) }
            }
            for (i, j) in remaining.dropLast(1) {
                guard estimator.tokens(current()) + reply > maxTokens else { break }
                guard case .toolResults(var results) = messages[i] else { continue }
                let r = results[j]
                guard r.count >= minElidedCharacters, !r.hasPrefix("[Removed to save space") else { continue }
                results[j] = Self.stub(for: r)
                messages[i] = .toolResults(results)
                report.elidedResults += 1
            }
        }

        let compacted = current()
        report.tokensAfter = estimator.tokens(compacted)
        if report.tokensAfter + reply > maxTokens { return .tooLarge(tokens: report.tokensAfter) }
        return report.elidedResults + report.removedSteps == 0 ? .fits : .compacted(compacted, report)
    }

    /// Index from which whole steps are protected from removal: the assistant
    /// turn before the message holding the `keepRecentResults`-th last result.
    func protectedFrom(_ messages: [Message]) -> Int {
        var remaining = keepRecentResults
        for i in messages.indices.reversed() {
            guard case .toolResults(let results) = messages[i] else { continue }
            remaining -= results.count
            if remaining <= 0 { return max(0, i - 1) }
        }
        return 0
    }

    /// An assistant turn followed by its tool results.
    static func isToolStep(_ messages: [Message], at i: Int) -> Bool {
        guard case .assistant = messages[i], i + 1 < messages.count, case .toolResults = messages[i + 1] else { return false }
        return true
    }

    static func stub(for result: String) -> String {
        let firstLine = result.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? ""
        let start = firstLine.count > 80 ? String(firstLine.prefix(80)) + "…" : firstLine
        return "[Removed to save space: an earlier tool result of \(result.count) characters, starting \"\(start)\". "
            + "Call the tool again if you need it.]"
    }
}

/// The estimator, shared by every run of one loop, so `harness chat` keeps its
/// calibration from message to message.
final class ContextMeter: @unchecked Sendable {
    private let lock = NSLock()
    private var estimator = ContextBudget.Estimator()
    var current: ContextBudget.Estimator { lock.withLock { estimator } }
    func calibrate(characters: Int, tokens: Int) { lock.withLock { estimator.calibrate(characters: characters, tokens: tokens) } }
}

extension Transcript {
    /// The same conversation with different messages: used only by
    /// `ContextBudget`, the one place history is rewritten (decision 0004).
    func replacing(messages: [Message]) -> Transcript {
        var t = Transcript(system: system, tools: tools, thinking: thinking, history: history)
        for m in messages { t.append(m) }
        return t
    }
}
