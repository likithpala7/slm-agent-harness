import Foundation

/// `read_file`: runs without asking; reading inside the workspace changes nothing.
public struct ReadFile: Tool {
    public var limits: ToolLimits
    public var schema: ToolSchema { AgentPrompt.readFile }
    public var isReadOnly: Bool { true }

    public init(limits: ToolLimits = .init()) { self.limits = limits }

    public func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction {
        let given = arguments["path"]?.stringValue ?? ""
        let path = try workspace.resolve(given)
        let limit = limits.maxOutputCharacters
        return PreparedAction { () throws(ToolError) -> String in
            var isDirectory = false
            _ = Workspace.exists(path, isDirectory: &isDirectory)
            if isDirectory { throw ToolError("\"\(given)\" is a directory; use list_dir") }
            guard let handle = FileHandle(forReadingAtPath: path) else { throw ToolError("can't open \"\(given)\"") }
            defer { try? handle.close() }
            // Read a bounded amount: a 1 GB log shouldn't be loaded to show 8,000
            // characters. 4 bytes per character covers any UTF-8.
            let size = (try? handle.seekToEnd()).map(Int.init) ?? 0
            try? handle.seek(toOffset: 0)
            let budget = limit * 4
            var data = (try? handle.read(upToCount: budget)) ?? Data()
            var cutBytes = max(0, size - data.count)
            if cutBytes > 0 {
                // Don't end in the middle of a UTF-8 character.
                while let last = data.last, last & 0xC0 == 0x80 { data.removeLast(); cutBytes += 1 }
                if let last = data.last, last >= 0xC0 { data.removeLast(); cutBytes += 1 }
            }
            guard let text = String(data: data, encoding: .utf8) else {
                throw ToolError("\"\(given)\" is not a UTF-8 text file")
            }
            if text.isEmpty && cutBytes == 0 { return "(empty file)" }
            var out = text
            if out.count > limit {
                out = String(out.prefix(limit))
                return out + "\n[... file continues; showed the first \(limit) characters of about \(size) bytes]"
            }
            if cutBytes > 0 { out += "\n[... file continues; showed the first \(data.count) of \(size) bytes]" }
            return out
        }
    }
}

/// `list_dir`: runs without asking. Directories end in "/", symlinks in "@",
/// sorted, capped at `maxListEntries`.
public struct ListDir: Tool {
    public var limits: ToolLimits
    public var schema: ToolSchema { AgentPrompt.listDir }
    public var isReadOnly: Bool { true }

    public init(limits: ToolLimits = .init()) { self.limits = limits }

    public func prepare(_ arguments: JSONValue, in workspace: Workspace) throws(ToolError) -> PreparedAction {
        let given = arguments["path"]?.stringValue ?? "."
        let hidden = arguments["hidden"]?.boolValue ?? false
        let path = try workspace.resolve(given)
        let maxEntries = limits.maxListEntries
        return PreparedAction { () throws(ToolError) -> String in
            let names: [String]
            do {
                names = try FileManager.default.contentsOfDirectory(atPath: path)
            } catch {
                var isDirectory = false
                if Workspace.exists(path, isDirectory: &isDirectory), !isDirectory {
                    throw ToolError("\"\(given)\" is a file, not a directory; use read_file")
                }
                throw ToolError("can't list \"\(given)\"")
            }
            let shown = names.filter { hidden || !$0.hasPrefix(".") }.sorted()
            guard !shown.isEmpty else {
                return names.isEmpty ? "(empty directory)" : "(only hidden entries; pass \"hidden\": true to see them)"
            }
            var lines = shown.prefix(maxEntries).map { name -> String in
                var st = stat()
                guard lstat(path + "/" + name, &st) == 0 else { return name }
                switch st.st_mode & S_IFMT {
                case S_IFDIR: return name + "/"
                case S_IFLNK: return name + "@"
                default: return name
                }
            }
            if shown.count > maxEntries { lines.append("[... and \(shown.count - maxEntries) more]") }
            return lines.joined(separator: "\n")
        }
    }
}
