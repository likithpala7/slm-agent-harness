import Foundation

/// Everything the loop does, as data. The CLI prints these, the trace writes
/// them as JSON lines, and later the daemon (M4) streams them and the UI (M5)
/// draws them. One event type for every consumer, so they all see the same run.
public enum AgentEvent: Sendable, Equatable, Codable {
    case runStarted(task: String, backend: String, workspace: String, tools: [String])
    /// `promptSHA256`: hash of the rendered prompt, to compare runs and spot prefix breaks.
    case stepStarted(step: Int, promptSHA256: String)
    /// A piece of model output as it streams. Not written to the trace (`modelFinished` has the whole text).
    case modelText(step: Int, text: String)
    case modelFinished(step: Int, completion: Completion)
    case callParsed(step: Int, call: CallRecord)
    case approvalRequested(step: Int, request: ApprovalRequest)
    case approvalDecided(step: Int, approved: Bool, by: String)
    case toolFinished(step: Int, tool: String, result: ToolResult)
    /// Decide-then-force: every move's probability, and the one forced.
    case decision(step: Int, scores: [MoveScore], choice: String, context: String)
    /// Old tool results were shortened or removed to fit the context budget.
    case contextCompacted(step: Int, report: ContextBudget.Report)
    /// The loop added a message of its own (`kind`: "nudge"), counted like a repair.
    case loopMessage(step: Int, kind: String, text: String)
    case runFinished(outcome: Outcome, stats: RunStats)

    /// Whether this event goes into the JSONL trace.
    public var isTraced: Bool {
        if case .modelText = self { false } else { true }
    }
}

/// A parsed call, flattened for the trace.
public struct CallRecord: Sendable, Equatable, Codable {
    public var text: String
    public var name: String?
    /// The arguments as the template prints them, if the call was usable.
    public var arguments: String?
    public var repairs: [Repair]
    public var error: ToolCallError?

    public init(_ a: CallAttempt) {
        text = a.text
        name = a.call?.name
        arguments = a.call?.arguments.jsonText
        repairs = a.repairs
        error = a.error
    }
}

public enum Outcome: Sendable, Equatable, Codable {
    /// The model answered without calling a tool.
    case answered(String)
    case stepLimit
    /// Calls were invalid or blocked twice in a row, and the answer-only turn
    /// was turned off (`answerOnlyWhenStuck`).
    case repeatedInvalidCalls
    /// The turn hit the token limit with no tool call (e.g. still thinking):
    /// not an answer.
    case outOfTokens
    case cancelled
    case backendError(String)
    /// The conversation doesn't fit the context budget even after compaction
    /// (e.g. one huge message). `tokens`: the estimated size after compacting.
    case contextFull(tokens: Int)
}

public struct RunStats: Sendable, Equatable, Codable {
    public var steps = 0
    public var calls = 0
    /// Calls valid as written (no repairs, no error).
    public var validAsWritten = 0
    public var repaired = 0
    public var invalid = 0
    public var denied = 0
    public var nudges = 0
    /// Identical calls the repeat guard didn't run.
    public var repeatsBlocked = 0
    /// Writes held because the same turn read first (see `holdWritesAfterReads`).
    public var writesHeld = 0
    /// Turns run with tool calls made impossible, after the run got stuck.
    public var answerOnlyTurns = 0
    /// Times the context budget compacted the conversation.
    public var compactions = 0
    /// Moves chosen by decide-then-force.
    public var decisions = 0
    public var promptTokens = 0
    public var reusedPromptTokens = 0
    public var generatedTokens = 0
    public var seconds = 0.0
    public init() {}
}

/// Writes traced events as JSON lines, one object per line, with a timestamp.
public final class TraceWriter: @unchecked Sendable {
    private let handle: FileHandle
    private let lock = NSLock()
    private let encoder: JSONEncoder
    public let url: URL

    public init(url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        self.url = url
        encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    }

    deinit { try? handle.close() }

    struct Line: Encodable {
        let time: String
        let event: AgentEvent
    }

    public func write(_ event: AgentEvent) {
        guard event.isTraced else { return }
        let line = Line(time: Date.now.ISO8601Format(.iso8601.time(includingFractionalSeconds: true)), event: event)
        guard let data = try? encoder.encode(line) else { return }
        lock.withLock {
            handle.write(data)
            handle.write(Data("\n".utf8))
        }
    }
}
