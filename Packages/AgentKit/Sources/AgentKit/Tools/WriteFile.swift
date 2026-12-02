import Foundation

/// `write_file`: always asks first, showing the diff (or the whole new file).
/// Writes atomically (temp file + rename), so a crash never leaves half a file.
public struct WriteFile: Tool {
    public var schema: ToolSchema { AgentPrompt.writeFile }
    public var isReadOnly: Bool { false }

    public init() {}

    public func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction {
        let given = arguments["path"]?.stringValue ?? ""
        let content = arguments["content"]?.stringValue ?? ""
        let path = try workspace.resolve(given, mustExist: false)

        var isDirectory = false
        let exists = Workspace.exists(path, isDirectory: &isDirectory)
        if isDirectory { throw ToolError("\"\(given)\" is a directory") }
        var old: String?
        if exists {
            guard let text = try? String(contentsOfFile: path, encoding: .utf8) else {
                throw ToolError("\"\(given)\" exists but isn't UTF-8 text; refusing to replace it")
            }
            old = text
        }
        return FileChange.prepare(tool: schema.name, given: given, path: path, old: old, new: content, in: workspace)
    }
}

/// Changing a file's contents, shared by `write_file` and `edit_file`: the
/// approval with a diff, and the checks before writing.
enum FileChange {
    /// Diffs above this are cut in the middle for the approval prompt; the
    /// write itself is never cut.
    static let maxDiffCharacters = 20_000

    /// `old`: the file's contents now, or nil if it doesn't exist yet.
    static func prepare(tool: String, given: String, path: String, old: String?, new content: String, in workspace: Workspace)
        -> PreparedAction
    {
        let relative = workspace.relative(path)
        if old == content { return PreparedAction { "\(relative) already has exactly this content; nothing written." } }
        let title = old == nil ? "Write \(relative) (new file)" : "Write \(relative) (changes an existing file)"
        let detail = LineDiff.unified(old: old ?? "", new: content, path: relative)
        let request = ApprovalRequest(
            tool: tool, subject: relative, title: title, detail: detail.truncatedMiddle(to: maxDiffCharacters))

        return PreparedAction(approval: request) { () throws(ToolError) -> String in
            // Approval can take minutes. Write only if the path and the file are
            // still what the user saw: otherwise they approved a different change.
            guard (try? workspace.resolve(given, mustExist: false)) == path else {
                throw ToolError("\"\(given)\" changed while waiting for approval (it now points elsewhere); nothing written")
            }
            let current = try? String(contentsOfFile: path, encoding: .utf8)
            var isDirectoryNow = false
            let existsNow = Workspace.exists(path, isDirectory: &isDirectoryNow)
            guard existsNow == (old != nil), current == old || !existsNow else {
                throw ToolError("\(relative) changed while waiting for approval; nothing written. Read it again first")
            }
            do {
                let url = URL(filePath: path)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try content.write(to: url, atomically: true, encoding: .utf8)
            } catch {
                throw ToolError("couldn't write \"\(given)\": \(error.localizedDescription)")
            }
            let lines = LineDiff.lines(content).count
            return "Wrote \(relative) (\(lines) line\(lines == 1 ? "" : "s"))."
        }
    }
}
