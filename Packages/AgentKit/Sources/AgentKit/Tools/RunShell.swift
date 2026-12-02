import Foundation

/// `run_shell`: always asks first, showing the exact command.
///
/// Runs `/bin/zsh -f -c <command>` in the workspace root. `-f` skips the
/// user's startup files (`~/.zshrc`): no aliases or prompts that change what
/// a command does, and the same behaviour every run. PATH comes from the
/// harness's own environment, so tools on the user's PATH still work.
public struct RunShell: Tool {
    public var limits: ToolLimits
    public var schema: ToolSchema { AgentPrompt.runShell }
    public var isReadOnly: Bool { false }

    public init(limits: ToolLimits = .init()) { self.limits = limits }

    /// Environment changes that stop commands from waiting on a human:
    /// no pagers, no colour codes in the output the model reads.
    static let environmentOverrides = ["PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb", "NO_COLOR": "1"]

    public func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction {
        let command = arguments["command"]?.stringValue ?? ""
        guard !command.trimmingWhitespace.isEmpty else { throw ToolError("the command is empty") }
        let timeout = arguments["timeout"]?.intValue ?? limits.defaultShellTimeout
        let maxBytes = limits.maxOutputCharacters

        let request = ApprovalRequest(
            tool: schema.name, subject: command, title: "Run a shell command (timeout \(timeout) s)", detail: command)
        let root = workspace.root
        return PreparedAction(approval: request) { () throws(ToolError) -> String in
            let env = ProcessInfo.processInfo.environment.merging(Self.environmentOverrides) { $1 }
            let r = try await Subprocess.run(
                ["/bin/zsh", "-f", "-c", command], cwd: root, environment: env, timeout: .seconds(timeout),
                maxCaptureBytes: maxBytes)
            return Self.describe(r, timeout: timeout)
        }
    }

    static func describe(_ r: Subprocess.Result, timeout: Int) -> String {
        let status: String
        switch r.ending {
        case .exited(let code): status = "exit code \(code)"
        case .signaled(let s): status = "killed by signal \(s)"
        case .timedOut: status = "timed out after \(timeout) s; the command and everything it started were stopped"
        case .cancelled: status = "cancelled; the command and everything it started were stopped"
        }
        let output = r.output.isEmpty ? "(no output)" : r.output
        return status + "\n" + output
    }
}
