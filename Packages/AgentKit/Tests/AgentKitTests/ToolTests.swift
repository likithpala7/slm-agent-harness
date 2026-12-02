import Darwin
import Foundation
import Testing

@testable import AgentKit

/// A fresh directory per test, removed afterwards. Created under the system
/// temp folder, which is itself behind a symlink (/var -> /private/var): a
/// good check that the workspace resolves paths properly.
final class TempWorkspace {
    let url: URL
    let workspace: Workspace

    init() throws {
        url = FileManager.default.temporaryDirectory.appending(path: "agentkit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        workspace = try Workspace(root: url.path)
    }

    deinit { try? FileManager.default.removeItem(at: url) }

    func write(_ path: String, _ text: String) throws {
        let f = url.appending(path: path)
        try FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
        try text.write(to: f, atomically: true, encoding: .utf8)
    }

    func read(_ path: String) -> String? { try? String(contentsOf: url.appending(path: path), encoding: .utf8) }

    func symlink(_ path: String, to target: String) throws {
        try FileManager.default.createSymbolicLink(atPath: url.appending(path: path).path, withDestinationPath: target)
    }
}

/// Answers yes or no, and remembers what it was asked.
actor RecordingApprover: Approver {
    let answer: Bool
    private(set) var requests: [ApprovalRequest] = []
    init(_ answer: Bool) { self.answer = answer }
    func approve(_ request: ApprovalRequest) async -> Bool {
        requests.append(request)
        return answer
    }
}

func attempt(_ name: String, _ arguments: JSONValue, repairs: [Repair] = []) -> CallAttempt {
    CallAttempt(text: "", repairs: repairs, result: .success(ToolCall(name: name, arguments: arguments)))
}

struct WorkspaceTests {
    @Test func resolvesInsideAndRefusesOutside() throws {
        let t = try TempWorkspace()
        try t.write("src/main.swift", "x")
        let ws = t.workspace
        #expect(try ws.resolve("src/main.swift") == ws.root + "/src/main.swift")
        #expect(try ws.resolve("./src/../src/main.swift") == ws.root + "/src/main.swift")
        #expect(try ws.resolve(".") == ws.root)
        #expect(try ws.resolve("") == ws.root)
        #expect(try ws.resolve(ws.root + "/src") == ws.root + "/src")

        for outside in ["..", "../x", "src/../../etc", "/etc/passwd", "/"] {
            #expect(throws: ToolError.self, "\(outside)") { try ws.resolve(outside) }
        }
        #expect(throws: ToolError("paths are relative to the workspace; \"~\" is not supported (got \"~/.ssh\")")) {
            try ws.resolve("~/.ssh")
        }
        #expect(throws: ToolError("\"nope.txt\" does not exist. \".\" contains: src/")) { try ws.resolve("nope.txt") }
    }

    @Test func followsSymlinksBeforeDeciding() throws {
        let t = try TempWorkspace()
        try t.write("real/a.txt", "a")
        try t.symlink("inside", to: "real")
        try t.symlink("outside", to: "/etc")
        try t.symlink("dangling", to: "/nonexistent-\(UUID().uuidString)/x")
        let ws = t.workspace
        #expect(try ws.resolve("inside/a.txt") == ws.root + "/real/a.txt")
        #expect(throws: ToolError("\"outside/hosts\" is outside the workspace; only paths inside it can be used")) {
            try ws.resolve("outside/hosts")
        }
        #expect(throws: ToolError.self) { try ws.resolve("outside/new.txt", mustExist: false) }
        #expect(throws: ToolError("\"dangling\" goes through a broken symlink; it can't be used")) {
            try ws.resolve("dangling", mustExist: false)
        }
    }

    /// A missing path says what the closest existing folder holds, so the model
    /// can correct itself ("src" when the folder is "Sources").
    @Test func missingPathSuggestsWhatExists() throws {
        let t = try TempWorkspace()
        try t.write("Sources/App/main.swift", "x")
        try t.write("README.md", "x")
        let ws = t.workspace
        #expect(throws: ToolError("\"src\" does not exist. \".\" contains: README.md, Sources/")) { try ws.resolve("src") }
        #expect(throws: ToolError("\"Sources/Lib/a.swift\" does not exist. \"Sources\" contains: App/")) {
            try ws.resolve("Sources/Lib/a.swift")
        }
        // Never lists anything outside the workspace: no hint at all there.
        #expect(throws: ToolError("\"/nonexistent-dir/x\" does not exist")) { try ws.resolve("/nonexistent-dir/x") }
    }

    @Test func newPathsMustStayInside() throws {
        let t = try TempWorkspace()
        let ws = t.workspace
        #expect(try ws.resolve("new/dir/f.txt", mustExist: false) == ws.root + "/new/dir/f.txt")
        #expect(throws: ToolError.self) { try ws.resolve("new/../../x", mustExist: false) }
        #expect(throws: ToolError.self) { try ws.resolve("/nonexistent-dir/x", mustExist: false) }
    }

    @Test func rootGivenThroughASymlinkIsTheSameWorkspace() throws {
        // /tmp is a symlink to /private/tmp on macOS.
        let dir = "/tmp/agentkit-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let a = try Workspace(root: dir)
        let b = try Workspace(root: "/private" + dir)
        #expect(a == b && a.root.hasPrefix("/private/tmp/"))
    }
}

struct ReadToolTests {
    func run(_ t: TempWorkspace, _ name: String, _ args: JSONValue, limits: ToolLimits = .init()) async -> ToolResult {
        await ToolRegistry.builtin(workspace: t.workspace, approver: DenyAll(), limits: limits).execute(attempt(name, args))
    }

    @Test func readsFilesWithoutAsking() async throws {
        let t = try TempWorkspace()
        try t.write("notes.txt", "buy milk\ncall Bob\n")
        try t.write("empty.txt", "")
        // DenyAll would refuse anything that asked: reads must not ask.
        #expect(await run(t, "read_file", ["path": "notes.txt"]) == ToolResult(status: .ok, content: "buy milk\ncall Bob\n"))
        #expect(await run(t, "read_file", ["path": "empty.txt"]).content == "(empty file)")
        #expect(await run(t, "read_file", ["path": "."]).content == "Error: \".\" is a directory; use list_dir")
        #expect(await run(t, "read_file", ["path": "../x"]).status == .error)
    }

    @Test func capsLongFilesAndRefusesBinary() async throws {
        let t = try TempWorkspace()
        try t.write("big.txt", String(repeating: "é123456789\n", count: 2000))  // 24,000 bytes
        var limits = ToolLimits()
        limits.maxOutputCharacters = 1000
        let r = await run(t, "read_file", ["path": "big.txt"], limits: limits)
        #expect(r.content.hasPrefix("é123456789\n"))
        #expect(r.content.hasSuffix("[... file continues; showed the first 1000 characters of about 24000 bytes]"))

        try Data([0xFF, 0xFE, 0x00, 0x01]).write(to: t.url.appending(path: "blob.bin"))
        #expect(await run(t, "read_file", ["path": "blob.bin"]).content == "Error: \"blob.bin\" is not a UTF-8 text file")
    }

    @Test func listsDirectories() async throws {
        let t = try TempWorkspace()
        try t.write("b.txt", "")
        try t.write("a/x.txt", "")
        try t.write(".env", "")
        try t.symlink("link", to: "b.txt")
        #expect(await run(t, "list_dir", [:]).content == "a/\nb.txt\nlink@")
        #expect(await run(t, "list_dir", ["path": ".", "hidden": true]).content == ".env\na/\nb.txt\nlink@")
        #expect(await run(t, "list_dir", ["path": "b.txt"]).content == "Error: \"b.txt\" is a file, not a directory; use read_file")

        var limits = ToolLimits()
        limits.maxListEntries = 2
        #expect(await run(t, "list_dir", [:], limits: limits).content == "a/\nb.txt\n[... and 1 more]")
    }
}

struct WriteFileTests {
    @Test func asksWithADiffThenWrites() async throws {
        let t = try TempWorkspace()
        try t.write("hello.py", "def main():\n    print(\"helo\")\n\nmain()\n")
        let approver = RecordingApprover(true)
        let tools = ToolRegistry.builtin(workspace: t.workspace, approver: approver)

        let r = await tools.execute(
            attempt("write_file", ["path": "hello.py", "content": "def main():\n    print(\"hello\")\n\nmain()\n"]))
        #expect(r == ToolResult(status: .ok, content: "Wrote hello.py (4 lines)."))
        #expect(t.read("hello.py")!.contains("hello"))

        let request = try #require(await approver.requests.first)
        #expect(request.title == "Write hello.py (changes an existing file)" && request.subject == "hello.py")
        // The blank line's context marker is a single space, as in `diff -u`.
        #expect(request.detail == "--- a/hello.py\n+++ b/hello.py\n@@ -1,4 +1,4 @@\n def main():\n"
            + "-    print(\"helo\")\n+    print(\"hello\")\n \n main()\n")
    }

    @Test func newFileInNewFolders() async throws {
        let t = try TempWorkspace()
        let approver = RecordingApprover(true)
        let r = await ToolRegistry.builtin(workspace: t.workspace, approver: approver)
            .execute(attempt("write_file", ["path": "a/b/c.txt", "content": "one\ntwo"]))
        #expect(r.content == "Wrote a/b/c.txt (2 lines).")
        #expect(t.read("a/b/c.txt") == "one\ntwo")
        #expect(await approver.requests.first?.title == "Write a/b/c.txt (new file)")
        #expect(await approver.requests.first?.detail == "--- a/a/b/c.txt\n+++ b/a/b/c.txt\n@@ -0,0 +1,2 @@\n+one\n+two\n")
    }

    @Test func deniedMeansNothingWritten() async throws {
        let t = try TempWorkspace()
        let r = await ToolRegistry.builtin(workspace: t.workspace, approver: RecordingApprover(false))
            .execute(attempt("write_file", ["path": "x.txt", "content": "x"]))
        #expect(r.status == .denied)
        #expect(t.read("x.txt") == nil)
    }

    @Test func refusedPathsNeverReachTheUser() async throws {
        let t = try TempWorkspace()
        try t.symlink("etc", to: "/etc")
        let approver = RecordingApprover(true)
        let tools = ToolRegistry.builtin(workspace: t.workspace, approver: approver)
        for path in ["../x.txt", "/tmp/x.txt", "etc/hosts", "~/x.txt"] {
            #expect(await tools.execute(attempt("write_file", ["path": .string(path), "content": "x"])).status == .error)
        }
        #expect(await approver.requests.isEmpty)
    }

    @Test func fileChangedWhileWaitingIsNotOverwritten() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "old\n")
        let action = try WriteFile().prepare(["path": "a.txt", "content": "new\n"], in: t.workspace)
        try t.write("a.txt", "edited by someone else\n")  // between approval prompt and "yes"
        await #expect(throws: ToolError("a.txt changed while waiting for approval; nothing written. Read it again first")) {
            _ = try await action.perform()
        }
        #expect(t.read("a.txt") == "edited by someone else\n")
    }

    @Test func sameContentNeedsNoApproval() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "same")
        let approver = RecordingApprover(false)
        let r = await ToolRegistry.builtin(workspace: t.workspace, approver: approver)
            .execute(attempt("write_file", ["path": "a.txt", "content": "same"]))
        #expect(r.content == "a.txt already has exactly this content; nothing written.")
        #expect(await approver.requests.isEmpty)
    }
}

struct RunShellTests {
    func shell(_ t: TempWorkspace, _ command: String, timeout: Int? = nil, approve: Bool = true, limits: ToolLimits = .init())
        async -> (ToolResult, [ApprovalRequest])
    {
        let approver = RecordingApprover(approve)
        var args: JSONValue = ["command": .string(command)]
        if let timeout, case .object(var m) = args {
            m.append((key: "timeout", value: .number(String(timeout))))
            args = .object(m)
        }
        let r = await ToolRegistry.builtin(workspace: t.workspace, approver: approver, limits: limits)
            .execute(attempt("run_shell", args))
        return (r, await approver.requests)
    }

    @Test func asksThenRunsInTheWorkspace() async throws {
        let t = try TempWorkspace()
        let (r, asked) = await shell(t, "pwd; echo err >&2; exit 3")
        #expect(r == ToolResult(status: .ok, content: "exit code 3\n\(t.workspace.root)\nerr\n"))
        #expect(asked == [ApprovalRequest(
            tool: "run_shell", subject: "pwd; echo err >&2; exit 3", title: "Run a shell command (timeout 60 s)",
            detail: "pwd; echo err >&2; exit 3")])
    }

    @Test func deniedMeansNotRun() async throws {
        let t = try TempWorkspace()
        let (r, _) = await shell(t, "touch ran.txt", approve: false)
        #expect(r.status == .denied)
        #expect(t.read("ran.txt") == nil)
    }

    @Test func stdinIsEmptyAndPagersAreOff() async throws {
        let t = try TempWorkspace()
        // `cat` with no file reads stdin: /dev/null ends it at once.
        let (r, _) = await shell(t, "cat; echo \"$PAGER $TERM\"", timeout: 5)
        #expect(r.content == "exit code 0\ncat dumb\n")
    }

    @Test func timeoutStopsTheWholeProcessGroup() async throws {
        let t = try TempWorkspace()
        let start = ContinuousClock.now
        let (r, _) = await shell(t, "sleep 30 & echo $! > child.pid; echo started; sleep 30", timeout: 1)
        #expect(ContinuousClock.now - start < .seconds(1) + Subprocess.gracePeriod)
        #expect(r.content == "timed out after 1 s; the command and everything it started were stopped\nstarted\n")
        let child = try #require(t.read("child.pid").flatMap { pid_t($0.trimmingWhitespace) })
        #expect(kill(child, 0) != 0, "background child \(child) still running")
    }

    static let background = "sleep 30 & echo $! > child.pid; echo started; sleep 30"

    @Test func cancellingStopsTheWholeProcessGroup() async throws {
        let t = try TempWorkspace()
        let tools = ToolRegistry.builtin(workspace: t.workspace, approver: AllowlistApprover(commands: [Self.background]))
        let call = attempt("run_shell", ["command": .string(Self.background)])
        let task = Task { await tools.execute(call) }
        try await Task.sleep(for: .milliseconds(500))
        task.cancel()
        let start = ContinuousClock.now
        let r = await task.value
        // SIGTERM is enough (the child doesn't inherit a blocked mask), so no
        // waiting out the grace period for SIGKILL.
        #expect(ContinuousClock.now - start < Subprocess.gracePeriod)
        #expect(r.content.hasPrefix("cancelled; the command and everything it started were stopped"))
        let child = try #require(t.read("child.pid").flatMap { pid_t($0.trimmingWhitespace) })
        #expect(kill(child, 0) != 0, "background child \(child) still running")
    }

    /// The polite stop arrives: SIGTERM ends the whole group at once and a
    /// command can clean up. (Commands used to start with SIGTERM blocked,
    /// inherited from a dispatch thread: the shell's own trap still ran, since
    /// installing a trap unblocks it, but its children ignored SIGTERM and
    /// lived until the SIGKILL after the grace period.)
    @Test func commandsGetSIGTERMAndCanCleanUp() async throws {
        let t = try TempWorkspace()
        let start = ContinuousClock.now
        let (r, _) = await shell(t, "trap 'echo cleaned up > cleanup.txt; exit 0' TERM; echo started; sleep 30 & wait", timeout: 1)
        #expect(ContinuousClock.now - start < .seconds(1) + Subprocess.gracePeriod)
        #expect(r.content.hasPrefix("timed out after 1 s"))
        #expect(t.read("cleanup.txt") == "cleaned up\n")
    }

    @Test func leftoverBackgroundProcessesAreStopped() async throws {
        let t = try TempWorkspace()
        let (r, _) = await shell(t, "sleep 30 & echo $! > child.pid", timeout: 10)
        #expect(r.content == "exit code 0\n(no output)")
        let child = try #require(t.read("child.pid").flatMap { pid_t($0.trimmingWhitespace) })
        #expect(kill(child, 0) != 0, "background child \(child) still running")
    }

    @Test func longOutputKeepsHeadAndTail() async throws {
        let t = try TempWorkspace()
        var limits = ToolLimits()
        limits.maxOutputCharacters = 100
        let (r, _) = await shell(t, "echo FIRST; yes x | head -n 5000; echo LAST", limits: limits)
        #expect(r.content.hasPrefix("exit code 0\nFIRST\n"))
        #expect(r.content.hasSuffix("LAST\n"))
        #expect(r.content.contains("bytes cut ...]"))
    }
}

struct RegistryTests {
    @Test func repairedCallsAreFlaggedToTheUser() async throws {
        let t = try TempWorkspace()
        let approver = RecordingApprover(false)
        _ = await ToolRegistry.builtin(workspace: t.workspace, approver: approver)
            .execute(attempt("run_shell", ["command": "ls"], repairs: [.unclosedBrackets]))
        #expect(await approver.requests.first?.repairs == [.unclosedBrackets])
    }

    @Test func invalidCallsReturnTheirFeedback() async throws {
        let t = try TempWorkspace()
        let bad = ToolCallParser.parse("<tool_call>{\"name\": \"cat\"}</tool_call>", tools: AgentPrompt.builtinTools).calls[0]
        let r = await ToolRegistry.builtin(workspace: t.workspace, approver: DenyAll()).execute(bad)
        #expect(r.status == .error && r.content == bad.error!.feedback)
    }

    @Test func registryOffersTheBuiltinsInOrder() throws {
        let t = try TempWorkspace()
        let all = ToolRegistry.builtin(workspace: t.workspace, approver: DenyAll())
        #expect(all.schemas.map(\.name) == ToolRegistry.builtinNames)
        #expect(all.schemas.filter { !["search_files", "edit_file"].contains($0.name) } == AgentPrompt.builtinTools)  // the measured four
        let some = ToolRegistry.builtin(workspace: t.workspace, approver: DenyAll(), only: ["read_file", "write_file"])
        #expect(some.schemas.map(\.name) == ["read_file", "write_file"])
        #expect(all.isReadOnly("search_files") && !all.isReadOnly("write_file"))
    }
}

struct EditFileTests {
    func edit(_ t: TempWorkspace, _ args: JSONValue, approve: Bool = true) async -> (ToolResult, [ApprovalRequest]) {
        let approver = RecordingApprover(approve)
        let r = await ToolRegistry.builtin(workspace: t.workspace, approver: approver).execute(attempt("edit_file", args))
        return (r, await approver.requests)
    }

    @Test func replacesOneExactPieceAfterApproval() async throws {
        let t = try TempWorkspace()
        try t.write("README.md", "# Fox facts\n\nThe quick brown fox jumps over teh lazy dog.\nFoxes live everywhere.\n")
        let (r, asked) = await edit(t, ["path": "README.md", "old_text": "teh", "new_text": "the"])
        #expect(r == ToolResult(status: .ok, content: "Wrote README.md (4 lines)."))
        #expect(t.read("README.md") == "# Fox facts\n\nThe quick brown fox jumps over the lazy dog.\nFoxes live everywhere.\n")
        #expect(asked.first?.tool == "edit_file" && asked.first?.subject == "README.md")
        #expect(asked.first?.detail.contains("-The quick brown fox jumps over teh lazy dog.\n+The quick brown fox jumps over the lazy dog.") == true)
    }

    /// From the scoped baseline: "a + b" -> "a + b" was reported as done.
    @Test func noOpEditIsAnError() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "a + b")
        let (r, asked) = await edit(t, ["path": "a.txt", "old_text": "a + b", "new_text": "a + b"])
        #expect(r.content == "Error: old_text and new_text are the same, so nothing would change. Put the changed text in new_text")
        #expect(asked.isEmpty)
    }

    @Test func refusesAmbiguousOrMissingText() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "one two one\nTwo\n")
        #expect(await edit(t, ["path": "a.txt", "old_text": "one", "new_text": "1"]).0.content
            == "Error: old_text appears 2 times in a.txt; include more of the surrounding text so it appears exactly once")
        #expect(await edit(t, ["path": "a.txt", "old_text": "three", "new_text": "3"]).0.content
            == "Error: old_text was not found in a.txt. It must match the file exactly, including spaces and line breaks; read the file and copy the text from it")
        #expect(await edit(t, ["path": "a.txt", "old_text": "ONE TWO", "new_text": "x"]).0.content.hasSuffix("(it appears with different upper/lower case)"))
        #expect(t.read("a.txt") == "one two one\nTwo\n")
    }

    @Test func deniedOrOutsideChangesNothing() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "abc")
        let (r, _) = await edit(t, ["path": "a.txt", "old_text": "b", "new_text": "B"], approve: false)
        #expect(r.status == .denied && t.read("a.txt") == "abc")
        let (outside, asked) = await edit(t, ["path": "../a.txt", "old_text": "b", "new_text": "B"])
        #expect(outside.status == .error && asked.isEmpty)
    }

    @Test func allowlistedPathsCoverEdits() async {
        let approver = AllowlistApprover(writes: ["README.md"])
        #expect(await approver.approve(ApprovalRequest(tool: "edit_file", subject: "README.md", title: "", detail: "")))
        #expect(!(await approver.approve(ApprovalRequest(tool: "edit_file", subject: "other.md", title: "", detail: ""))))
    }
}

struct SearchFilesTests {
    func search(_ t: TempWorkspace, _ args: JSONValue, limits: ToolLimits = .init()) async -> ToolResult {
        await ToolRegistry.builtin(workspace: t.workspace, approver: DenyAll(), limits: limits).execute(attempt("search_files", args))
    }

    @Test func findsMatchingLinesWithoutAsking() async throws {
        let t = try TempWorkspace()
        try t.write("src/app.swift", "import Foundation\n// TODO: port from config\nlet port = 8080\n")
        try t.write("src/util.swift", "func clamp() {\n    // todo: assert lo <= hi\n}\n")
        try t.write("README.md", "No tasks here.\n")
        let r = await search(t, ["pattern": "TODO"])
        #expect(r == ToolResult(status: .ok, content: "src/app.swift:2: // TODO: port from config\nsrc/util.swift:2: // todo: assert lo <= hi"))
        let exact = await search(t, ["pattern": "TODO", "case_sensitive": true])
        #expect(exact.content == "src/app.swift:2: // TODO: port from config")
        let inFile = await search(t, ["pattern": "port", "path": "src/app.swift"])
        // "import" contains "port" too: plain substring search, as documented.
        #expect(inFile.content == "src/app.swift:1: import Foundation\nsrc/app.swift:2: // TODO: port from config\nsrc/app.swift:3: let port = 8080")
    }

    @Test func saysSoWhenNothingMatches() async throws {
        let t = try TempWorkspace()
        try t.write("a.txt", "hello\n")
        #expect(await search(t, ["pattern": "xyz"]).content == "No matches for \"xyz\" in . (1 text file searched).")
    }

    @Test func skipsHiddenBinarySymlinkedAndOutside() async throws {
        let t = try TempWorkspace()
        try t.write(".git/config", "needle\n")
        try t.write("visible.txt", "needle\n")
        try Data([0x6E, 0x65, 0x65, 0x64, 0x6C, 0x65, 0x00]).write(to: t.url.appending(path: "blob.bin"))
        try t.symlink("link.txt", to: "/etc/hosts")
        try t.symlink("linkdir", to: "/etc")
        #expect(await search(t, ["pattern": "needle"]).content == "visible.txt:1: needle")
        #expect(await search(t, ["pattern": "localhost"]).content.hasPrefix("No matches"))
        #expect(await search(t, ["pattern": "x", "path": "../"]).status == .error)
    }

    @Test func capsTheNumberOfMatches() async throws {
        let t = try TempWorkspace()
        try t.write("many.txt", String(repeating: "match\n", count: 150))
        let r = await search(t, ["pattern": "match"])
        #expect(r.content.split(separator: "\n").count == 101)
        #expect(r.content.hasSuffix("[... 50 more matches; search a narrower folder or phrase]"))
    }
}

struct LineDiffTests {
    /// Same hunks as `/usr/bin/diff -U2` (headers aside).
    @Test(arguments: [
        ("a\nb\nc\nd\ne\nf\ng\nh\n", "a\nB\nc\nd\ne\nf\ng\nH\ni\n"),
        ("one\ntwo\nthree\n", "zero\none\ntwo\nthree\n"),
        ("x\ny\nz\n", "x\nz\n"),
        ("", "new\n"),
    ])
    func matchesSystemDiff(old: String, new: String) throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "diff-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try old.write(to: dir.appending(path: "old"), atomically: true, encoding: .utf8)
        try new.write(to: dir.appending(path: "new"), atomically: true, encoding: .utf8)
        let p = Process()
        p.executableURL = URL(filePath: "/usr/bin/diff")
        p.arguments = ["-U2", dir.appending(path: "old").path, dir.appending(path: "new").path]
        let out = Pipe()
        p.standardOutput = out
        try p.run()
        p.waitUntilExit()
        let system = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false).dropFirst(2).joined(separator: "\n")
        let ours = LineDiff.unified(old: old, new: new, path: "f")
            .split(separator: "\n", omittingEmptySubsequences: false).dropFirst(2).joined(separator: "\n")
        #expect(ours == system)
    }
}
