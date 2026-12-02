/// A tool's error, worded for the model (it becomes the tool result).
public struct ToolError: Error, Equatable, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
}

/// What a tool is about to do, prepared before anything happens.
///
/// Tools never act directly. They check their arguments, then return this:
/// a description for approval (if the action needs it) and the work itself.
/// `ToolRegistry` decides whether to ask, and only then calls `perform`.
/// The policy lives in one place, so no tool can forget to ask.
public struct PreparedAction: Sendable {
    /// nil: safe to run without asking (reading inside the workspace).
    public var approval: ApprovalRequest?
    public var perform: @Sendable () async throws(ToolError) -> String

    public init(approval: ApprovalRequest? = nil, perform: @escaping @Sendable () async throws(ToolError) -> String) {
        self.approval = approval
        self.perform = perform
    }
}

public protocol Tool: Sendable {
    var schema: ToolSchema { get }
    /// True if calling it never changes anything (the loop's repeat guard
    /// relies on this: the same read gives the same result until a write).
    var isReadOnly: Bool { get }
    /// Arguments have already been checked against `schema` by the parser.
    func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction
}

/// What the user is asked to approve.
public struct ApprovalRequest: Equatable, Sendable, Codable {
    public var tool: String
    /// What the action applies to, exactly: the command line for run_shell,
    /// the workspace-relative path for write_file. Allowlists match on this.
    public var subject: String
    /// One line, e.g. "Run a shell command" or "Write hello.py (new file)".
    public var title: String
    /// Exactly what will happen: the full command, or the diff.
    public var detail: String
    /// Non-empty if the call was mechanically repaired. The user then sees the
    /// repaired version, which is what will actually run.
    public var repairs: [Repair]

    public init(tool: String, subject: String, title: String, detail: String, repairs: [Repair] = []) {
        self.tool = tool
        self.subject = subject
        self.title = title
        self.detail = detail
        self.repairs = repairs
    }
}

/// Decides approval requests. The CLI asks on the terminal (unit 6), the UI
/// shows a dialog (M5), the eval uses a fixed allowlist (M1.5).
public protocol Approver: Sendable {
    func approve(_ request: ApprovalRequest) async -> Bool
}

/// The safe default: when nobody can be asked (no terminal), nothing that
/// needs approval runs.
public struct DenyAll: Approver {
    public init() {}
    public func approve(_ request: ApprovalRequest) async -> Bool { false }
}

/// The result of one call, as the model will see it.
public struct ToolResult: Equatable, Sendable, Codable {
    public enum Status: String, Sendable, Codable {
        case ok
        /// The tool ran into a problem, or the call was invalid.
        case error
        /// The user said no.
        case denied
    }
    public var status: Status
    public var content: String
}

/// The tools the agent has, and the one place where approval is enforced.
public struct ToolRegistry: Sendable {
    public let tools: [any Tool]
    public let workspace: Workspace
    public let approver: any Approver

    public init(tools: [any Tool], workspace: Workspace, approver: any Approver) {
        self.tools = tools
        self.workspace = workspace
        self.approver = approver
    }

    /// The built-in tools (`AgentPrompt` has their descriptions), in the order
    /// the model sees them. `only`: keep just these names (`--tools`); fewer
    /// tools means a shorter prompt and fewer ways to go wrong.
    public static func builtin(
        workspace: Workspace, approver: any Approver, limits: ToolLimits = .init(), only: [String]? = nil
    ) -> ToolRegistry {
        let all: [any Tool] = [
            ReadFile(limits: limits), ListDir(limits: limits), SearchFiles(limits: limits), EditFile(), WriteFile(),
            RunShell(limits: limits),
        ]
        let kept = only.map { names in all.filter { names.contains($0.schema.name) } } ?? all
        return ToolRegistry(tools: kept, workspace: workspace, approver: approver)
    }

    public static let builtinNames = ["read_file", "list_dir", "search_files", "edit_file", "write_file", "run_shell"]

    /// Tool sets for the scope's modes (decision 0005): `--profile`.
    public static let profiles: [String: [String]] = [
        "qa": ["read_file", "list_dir", "search_files"],
        "edit": ["read_file", "list_dir", "search_files", "edit_file", "write_file"],
        "full": builtinNames,
    ]

    /// Tools that change a file's contents; their content is typically based on
    /// what was read (the loop's hold rule, allowlists by path).
    public static let fileWriters: Set<String> = ["write_file", "edit_file"]

    public var schemas: [ToolSchema] { tools.map(\.schema) }

    public func isReadOnly(_ name: String) -> Bool {
        tools.first { $0.schema.name == name }?.isReadOnly ?? false
    }

    /// Runs one parsed call: invalid calls become their feedback, actions that
    /// need approval wait for it, everything else runs.
    public func execute(_ attempt: CallAttempt) async -> ToolResult {
        guard let call = attempt.call else {
            return ToolResult(status: .error, content: attempt.error!.feedback)
        }
        guard let tool = tools.first(where: { $0.schema.name == call.name }) else {
            return ToolResult(status: .error, content: "Error: there is no tool named \"\(call.name)\".")
        }
        do throws(ToolError) {
            var action = try tool.prepare(call.arguments, in: workspace)
            if var request = action.approval {
                request.repairs = attempt.repairs
                action.approval = request
                guard await approver.approve(request) else {
                    return ToolResult(
                        status: .denied, content: "The user denied this action. Don't retry it unchanged; ask them or try something else.")
                }
            }
            return ToolResult(status: .ok, content: try await action.perform())
        } catch {
            return ToolResult(status: .error, content: "Error: \(error.message)")
        }
    }
}

/// Size limits, so one tool result can't fill a 4–8K token context.
/// About 4 characters per token, so 8,000 characters is roughly 2K tokens.
public struct ToolLimits: Sendable {
    public var maxOutputCharacters = 8_000
    public var maxListEntries = 200
    public var defaultShellTimeout = 60
    public init() {}
}

extension String {
    /// Keeps the start and the end (errors are usually at the end of command
    /// output, file headers at the start) and says how much was cut.
    func truncatedMiddle(to limit: Int) -> String {
        guard count > limit else { return self }
        let half = limit / 2
        let cut = count - 2 * half
        return prefix(half) + "\n[... \(cut) characters cut ...]\n" + suffix(half)
    }
}
