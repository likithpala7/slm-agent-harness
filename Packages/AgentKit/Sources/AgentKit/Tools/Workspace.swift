import Darwin
import Foundation

/// The folder the agent may touch, and the check every path goes through.
///
/// A path from the model is allowed only if, after following every symlink,
/// it is the workspace root or inside it. So all of these are refused:
///
///     ../secrets              climbs out
///     /etc/passwd             absolute, outside
///     link-to-etc/passwd      a symlink inside that points outside
///     ~/.ssh/id_ed25519       "~" is a shell feature, not a path; refused outright
///
/// Symlinks are resolved with `realpath(3)`, not Foundation's
/// `resolvingSymlinksInPath`, which strips a leading `/private` and would make
/// `/private/tmp/w` and `/tmp/w` compare differently.
///
/// Known gap: a check-then-use race. If something swaps a directory for a
/// symlink between this check and the read or write, the action can land
/// outside. Only the agent's own shell commands could do that, and they need
/// approval; M3's sandbox closes it at the OS level.
public struct Workspace: Sendable, Equatable {
    /// Absolute, symlink-free.
    public let root: String

    public init(root: String) throws(ToolError) {
        guard let real = Self.realpath(root) else { throw ToolError("workspace \(root) does not exist") }
        var isDirectory: Bool = false
        guard Self.exists(real, isDirectory: &isDirectory), isDirectory else {
            throw ToolError("workspace \(root) is not a directory")
        }
        self.root = real
    }

    /// The absolute, symlink-free path for `path`, or an error worded for the model.
    ///
    /// `mustExist: false` is for files about to be created: the longest
    /// existing ancestor is resolved and checked, and the missing rest may not
    /// contain `..`.
    public func resolve(_ path: String, mustExist: Bool = true) throws(ToolError) -> String {
        let path = path.isEmpty ? "." : path
        if path.hasPrefix("~") {
            throw ToolError("paths are relative to the workspace; \"~\" is not supported (got \"\(path)\")")
        }
        let candidate = path.hasPrefix("/") ? path : root + "/" + path

        if let real = Self.realpath(candidate) {
            try checkInside(real, given: path)
            return real
        }
        if mustExist { throw ToolError("\"\(path)\" does not exist" + nearbyHint(candidate)) }

        // Walk up to the deepest ancestor that exists.
        var missing: [Substring] = []
        var ancestor = Substring(candidate)
        while Self.realpath(String(ancestor)) == nil {
            guard let slash = ancestor.lastIndex(of: "/") else { throw ToolError("\"\(path)\" is not a valid path") }
            missing.insert(ancestor[ancestor.index(after: slash)...], at: 0)
            ancestor = ancestor[..<slash]
            if ancestor.isEmpty { ancestor = "/" }
        }
        if missing.contains("..") {
            throw ToolError("\"\(path)\" uses \"..\" in a part that doesn't exist yet; use a plain relative path")
        }
        let base = Self.realpath(String(ancestor))!
        // The first "missing" part may exist as a symlink whose target doesn't
        // (realpath fails on it too). Writing through it would follow the link
        // wherever it points, so refuse it.
        if let first = missing.first(where: { !$0.isEmpty && $0 != "." }) {
            var st = stat()
            if lstat(base + "/" + first, &st) == 0 {
                throw ToolError("\"\(path)\" goes through a broken symlink; it can't be used")
            }
        }
        try checkInside(base, given: path)
        let rest = missing.filter { !$0.isEmpty && $0 != "." }.joined(separator: "/")
        return rest.isEmpty ? base : (base == "/" ? "/" : base + "/") + rest
    }

    /// For a path that doesn't exist: what the closest folder that does exist
    /// contains, so the model can correct the path instead of giving up
    /// ("src" -> the root has "Sources/"). Only folders inside the workspace
    /// are ever listed.
    func nearbyHint(_ candidate: String) -> String {
        var dir = Substring(candidate)
        while true {
            guard let slash = dir.lastIndex(of: "/") else { return "" }
            dir = dir[..<slash]
            if dir.isEmpty { return "" }
            if let real = Self.realpath(String(dir)) {
                guard real == root || real.hasPrefix(root + "/"),
                    let names = try? FileManager.default.contentsOfDirectory(atPath: real)
                else { return "" }
                let shown = names.filter { !$0.hasPrefix(".") }.sorted()
                guard !shown.isEmpty else { return ". \"\(relative(real))\" is empty" }
                let entries = shown.prefix(20).map { name -> String in
                    var d = false
                    return Self.exists(real + "/" + name, isDirectory: &d) && d ? name + "/" : name
                }
                let more = shown.count > 20 ? ", … (\(shown.count - 20) more)" : ""
                return ". \"\(relative(real))\" contains: " + entries.joined(separator: ", ") + more
            }
        }
    }

    /// The path relative to the root, for messages ("." for the root itself).
    public func relative(_ absolute: String) -> String {
        if absolute == root { return "." }
        return absolute.hasPrefix(root + "/") ? String(absolute.dropFirst(root.count + 1)) : absolute
    }

    private func checkInside(_ real: String, given path: String) throws(ToolError) {
        guard real == root || real.hasPrefix(root + "/") else {
            throw ToolError("\"\(path)\" is outside the workspace; only paths inside it can be used")
        }
    }

    static func realpath(_ path: String) -> String? {
        guard let p = Darwin.realpath(path, nil) else { return nil }
        defer { free(p) }
        return String(cString: p)
    }

    static func exists(_ path: String, isDirectory: inout Bool) -> Bool {
        var st = stat()
        guard stat(path, &st) == 0 else { return false }
        isDirectory = (st.st_mode & S_IFMT) == S_IFDIR
        return true
    }
}
