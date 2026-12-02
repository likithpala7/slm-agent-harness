import Foundation

/// `search_files`: finds a word or phrase in the workspace's text files and
/// returns the matching lines as `path:line: text`. Runs without asking.
///
/// One call replaces a list -> read -> read -> ... sequence, which is where
/// small models lose track (the paper's "custom task tools" idea, arXiv
/// 2607.08938; our gate task is exactly that sequence).
///
/// Deliberately simple for a small model to use: plain text, not a regex, and
/// case-insensitive by default ("todo" finds "TODO"). Skips hidden files and
/// folders, symlinks (never followed, so it can't leave the workspace), files
/// over 1 MB, and files that aren't UTF-8 text.
public struct SearchFiles: Tool {
    public var limits: ToolLimits
    public var maxMatches = 100
    public var schema: ToolSchema { AgentPrompt.searchFiles }
    public var isReadOnly: Bool { true }

    public init(limits: ToolLimits = .init()) { self.limits = limits }

    static let maxFileBytes = 1_000_000
    static let maxLineCharacters = 200

    public func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction {
        let pattern = arguments["pattern"]?.stringValue ?? ""
        guard !pattern.isEmpty else { throw ToolError("the pattern is empty") }
        let given = arguments["path"]?.stringValue ?? "."
        let caseSensitive = arguments["case_sensitive"]?.boolValue ?? false
        let start = try workspace.resolve(given)
        let limit = limits.maxOutputCharacters
        let maxMatches = self.maxMatches

        return PreparedAction { () throws(ToolError) -> String in
            let files = Self.textFiles(under: start)
            let needle = caseSensitive ? pattern : pattern.lowercased()
            var lines: [String] = []
            var total = 0
            for file in files {
                guard let text = Self.readText(file) else { continue }
                let rel = workspace.relative(file)
                for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                    let hay = caseSensitive ? String(line) : line.lowercased()
                    guard hay.contains(needle) else { continue }
                    total += 1
                    if lines.count < maxMatches {
                        let shown = line.count > Self.maxLineCharacters ? line.prefix(Self.maxLineCharacters) + "…" : line
                        lines.append("\(rel):\(i + 1): \(shown.trimmingWhitespace)")
                    }
                }
            }
            guard total > 0 else {
                return "No matches for \"\(pattern)\" in \(workspace.relative(start)) (\(files.count) text file\(files.count == 1 ? "" : "s") searched)."
            }
            var out = lines.joined(separator: "\n")
            if total > lines.count { out += "\n[... \(total - lines.count) more matches; search a narrower folder or phrase]" }
            return out.truncatedMiddle(to: limit)
        }
    }

    /// Regular files under `start` (or `start` itself if it's a file), sorted.
    static func textFiles(under start: String) -> [String] {
        var isDirectory = false
        guard Workspace.exists(start, isDirectory: &isDirectory) else { return [] }
        if !isDirectory { return [start] }
        let url = URL(filePath: start)
        let keys: [URLResourceKey] = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
        guard let walk = FileManager.default.enumerator(at: url, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles])
        else { return [] }
        var files: [String] = []
        for case let f as URL in walk {
            guard let v = try? f.resourceValues(forKeys: Set(keys)) else { continue }
            if v.isSymbolicLink == true { continue }
            if v.isRegularFile == true, (v.fileSize ?? 0) <= maxFileBytes {
                files.append(f.path)
            }
        }
        return files.sorted()
    }

    static func readText(_ path: String) -> String? {
        guard let data = FileManager.default.contents(atPath: path), !data.contains(0) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
