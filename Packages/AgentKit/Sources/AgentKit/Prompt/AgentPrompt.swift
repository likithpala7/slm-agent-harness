/// The agent's system prompt and the schemas of the four built-in tools.
///
/// Both are copied verbatim from variant C of
/// `experiments/2026-11-28-system-prompt/`, the variant that measured best for
/// Qwen3-1.7B. Change them only with a new measurement: a word that seems
/// harmless can move a small model's behaviour a lot (the same prompt made the
/// 0.6B *worse*).
///
/// Unit 4 attaches the implementations; the schemas live here because they
/// are part of the prompt, and the prompt was what we measured.
public enum AgentPrompt {
    /// The system prompt the loop uses, built for the tools actually offered:
    /// it never mentions a tool the model doesn't have (a `--profile qa` prompt
    /// that talked about run_shell would invite calls to it).
    ///
    /// One change from variant C's wording (experiments/2026-12-03-tool-profiles):
    /// no workspace path. The model copied part of it into a file path
    /// (`eval-ws/insert-under-heading/CHANGELOG.md`). The prompt is now also the
    /// same in every folder, so runs no longer depend on where the folder is.
    /// (An example path, "src/app.swift", was tried and got copied too:
    /// `src/package.json`. So no examples.)
    public static func system(tools: [String]) -> String {
        let has = Set(tools)
        let look = ["read_file", "list_dir", "search_files"].filter(has.contains)
        let change = ["edit_file", "write_file"].filter(has.contains)
        var lines = [
            "You are a coding agent working on the user's Mac, inside their project folder (the workspace). "
                + "You can act, not just talk: the tools below really run, and their results come back to you.",
            "",
            "How to work:",
            "- If a tool can find the answer or do the task, call it right away. Don't say you will do something: do it with a tool call.",
        ]
        if has.contains("run_shell") {
            lines.append(
                "- run_shell runs any terminal command in the workspace. Use it for whatever has no tool of its own: running tests and builds, "
                    + "inspecting or searching files, git, and anything else a terminal can do.")
        }
        var use: [String] = []
        if !look.isEmpty { use.append("\(Self.list(look)) to look at files and folders") }
        if has.contains("edit_file") { use.append("edit_file to change part of a file") }
        if has.contains("write_file") { use.append("write_file to create a file or replace all of it") }
        if !use.isEmpty { lines.append("- Use " + Self.list(use) + ".") }
        if change.isEmpty && !has.contains("run_shell") { lines.append("- You can read files but not change them.") }
        lines.append("- Paths are relative to the workspace.")
        var approved: [String] = []
        if has.contains("run_shell") { approved.append("shell command") }
        if !change.isEmpty { approved.append("file change") }
        if !approved.isEmpty {
            lines.append("- The user approves each \(approved.joined(separator: " and ")) before it runs. That is expected: make the call anyway.")
        }
        lines.append("- When you have what you need, answer briefly.")
        return lines.joined(separator: "\n")
    }

    static func list(_ items: [String]) -> String {
        switch items.count {
        case 0: ""
        case 1: items[0]
        case 2: "\(items[0]) and \(items[1])"
        default: items.dropLast().joined(separator: ", ") + ", and " + items.last!
        }
    }

    /// Variant C exactly as measured on 2026-11-28 (kept as the record; the
    /// loop now uses `system(tools:)`).
    public static func system(workspace: String) -> String {
        """
        You are a coding agent working on the user's Mac, inside the workspace folder \(workspace). \
        You can act, not just talk: the tools below really run, and their results come back to you.

        How to work:
        - If a tool can find the answer or do the task, call it right away. Don't say you will do something: do it with a tool call.
        - run_shell runs any terminal command in the workspace. Use it for whatever has no tool of its own: running tests and builds, \
        inspecting or searching files, git, and anything else a terminal can do.
        - Use read_file and list_dir to look at files and folders, and write_file to create or change a file.
        - Paths are relative to the workspace.
        - The user approves each shell command and file write before it runs. That is expected: make the call anyway.
        - When you have what you need, answer briefly.
        """
    }

    public static let readFile = ToolSchema(
        name: "read_file", description: "Read a text file in the workspace and return its contents.",
        parameters: [
            "type": "object",
            "properties": ["path": ["type": "string", "description": "File path, relative to the workspace"]],
            "required": ["path"],
        ])

    public static let listDir = ToolSchema(
        name: "list_dir", description: "List the files and folders in a workspace directory.",
        parameters: [
            "type": "object",
            "properties": [
                "path": ["type": "string", "description": "Directory, relative to the workspace. Default: \".\""],
                "hidden": ["type": "boolean", "description": "Include hidden entries (names starting with .)"],
            ],
            "required": [],
        ])

    public static let writeFile = ToolSchema(
        name: "write_file",
        description: "Create a text file, or replace its contents. The user sees the change and approves it first.",
        parameters: [
            "type": "object",
            "properties": [
                "path": ["type": "string", "description": "File path, relative to the workspace"],
                "content": ["type": "string", "description": "The complete new contents"],
            ],
            "required": ["path", "content"],
        ])

    public static let runShell = ToolSchema(
        name: "run_shell",
        description: "Run a shell command (zsh) in the workspace and return its output. "
            + "Works for anything a terminal can do. The user approves each command first.",
        parameters: [
            "type": "object",
            "properties": [
                "command": ["type": "string", "description": "The command line to run"],
                "timeout": [
                    "type": "integer", "description": "Seconds before it is stopped. Default 60.", "minimum": 1,
                    "maximum": 600,
                ],
            ],
            "required": ["command"],
        ])

    /// In the order the model sees them. These four are the schemas variant C
    /// measured; `searchFiles` came later and is measured by the eval set.
    public static let builtinTools = [readFile, listDir, writeFile, runShell]

    public static let editFile = ToolSchema(
        name: "edit_file",
        description: "Replace one exact piece of text in a file with new text. For small changes, "
            + "use this instead of rewriting the whole file with write_file. The user sees the change and approves it first.",
        parameters: [
            "type": "object",
            "properties": [
                "path": ["type": "string", "description": "File path, relative to the workspace"],
                "old_text": [
                    "type": "string", "description": "The exact text to replace, copied from the file. It must appear exactly once",
                ],
                "new_text": ["type": "string", "description": "The text to put in its place"],
            ],
            "required": ["path", "old_text", "new_text"],
        ])

    public static let searchFiles = ToolSchema(
        name: "search_files",
        description: "Search the text files in a workspace folder for a word or phrase. "
            + "Returns each matching line as path:line: text.",
        parameters: [
            "type": "object",
            "properties": [
                "pattern": ["type": "string", "description": "The text to look for (plain text, not a regex)"],
                "path": ["type": "string", "description": "Folder or file to search, relative to the workspace. Default: \".\""],
                "case_sensitive": ["type": "boolean", "description": "Match upper and lower case exactly. Default: false"],
            ],
            "required": ["pattern"],
        ])
}
