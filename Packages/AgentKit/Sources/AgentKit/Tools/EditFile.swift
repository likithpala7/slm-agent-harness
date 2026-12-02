import Foundation

/// `edit_file`: replaces one exact piece of text in an existing file. Asks
/// first, with the same diff and checks as `write_file` (`FileChange`).
///
/// Why: to fix one word, `write_file` makes the model copy the whole file back,
/// and a 1.7B drops or changes lines on the way (fix-typo in the eval lost the
/// "#" of a heading). With an edit, only the changed text is written; the rest
/// of the file can't be damaged.
///
/// `old_text` must appear exactly once, so an edit is never applied in the
/// wrong place. The errors say how to fix the call.
public struct EditFile: Tool {
    public var schema: ToolSchema { AgentPrompt.editFile }
    public var isReadOnly: Bool { false }

    public init() {}

    public func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction {
        let given = arguments["path"]?.stringValue ?? ""
        let oldText = arguments["old_text"]?.stringValue ?? ""
        let newText = arguments["new_text"]?.stringValue ?? ""
        guard !oldText.isEmpty else { throw ToolError("old_text is empty; give the exact text to replace (use write_file for a new file)") }
        // Seen in the eval: old_text == new_text, reported as "nothing written",
        // and the model then said the rename was done.
        guard oldText != newText else {
            throw ToolError("old_text and new_text are the same, so nothing would change. Put the changed text in new_text")
        }
        let path = try workspace.resolve(given)
        var isDirectory = false
        _ = Workspace.exists(path, isDirectory: &isDirectory)
        if isDirectory { throw ToolError("\"\(given)\" is a directory") }
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else {
            throw ToolError("\"\(given)\" isn't UTF-8 text")
        }

        let count = text.ranges(of: oldText).count
        guard count > 0 else {
            var message = "old_text was not found in \(workspace.relative(path)). It must match the file exactly, "
                + "including spaces and line breaks; read the file and copy the text from it"
            if text.lowercased().contains(oldText.lowercased()) { message += " (it appears with different upper/lower case)" }
            throw ToolError(message)
        }
        guard count == 1 else {
            throw ToolError(
                "old_text appears \(count) times in \(workspace.relative(path)); include more of the surrounding text so it appears exactly once")
        }
        let updated = text.replacingOccurrences(of: oldText, with: newText)
        return FileChange.prepare(tool: schema.name, given: given, path: path, old: text, new: updated, in: workspace)
    }
}
