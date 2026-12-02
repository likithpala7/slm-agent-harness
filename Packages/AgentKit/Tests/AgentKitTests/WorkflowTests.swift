import Foundation
import Testing

@testable import AgentKit

struct WorkflowTests {
    func runner(_ t: TempWorkspace, _ backend: ScriptedBackend, writes: Set<String>) -> WorkflowRunner {
        WorkflowRunner(backend: backend, tools: .builtin(workspace: t.workspace, approver: AllowlistApprover(writes: writes)))
    }

    @Test func todoReportListsEveryCommentWithoutTheModel() async throws {
        let t = try TempWorkspace()
        try t.write("web/app.js", "// TODO: debounce the search box\nfunction search() {}\n")
        try t.write("server/main.go", "package main\n\n// FIXME: close the database on shutdown\n")
        try t.write("README.md", "Nothing to do.\n")
        let backend = ScriptedBackend()  // no replies: any model call would fail the run
        let log = EventLog()
        let outcome = await runner(t, backend, writes: ["TODO.md"]).run("todo-report", .init(output: "TODO.md")) { log.add($0) }
        #expect(outcome == .answered("Wrote TODO.md with 2 items."))
        #expect(t.read("TODO.md") == "# TODO\n\n- `server/main.go:3` FIXME: close the database on shutdown\n- `web/app.js:1` TODO: debounce the search box\n")
        #expect(backend.seen.isEmpty)
        guard case .runFinished(_, let stats) = log.all.last else { Issue.record("no runFinished"); return }
        #expect(stats.seconds > 0 && stats.calls == 1)
    }

    @Test func docsIndexAsksAboutEachFileInAFreshPrompt() async throws {
        let t = try TempWorkspace()
        try t.write("guide/setup.md", "# Setup\nInstall Python and run make venv.\n")
        try t.write("guide/deploy.md", "# Deploying\nDeploys go out every Tuesday.\n")
        let backend = ScriptedBackend("- Sentence: How deploys go out every Tuesday.", "\"Installing Python and setting up.\"\nExtra line.")
        let outcome = await runner(t, backend, writes: ["guide/INDEX.md"])
            .run("docs-index", .init(output: "guide/INDEX.md", folder: "guide")) { _ in }
        #expect(outcome == .answered("Wrote guide/INDEX.md describing 2 files."))
        #expect(t.read("guide/INDEX.md") == "# Index\n\n- [deploy.md](deploy.md): How deploys go out every Tuesday.\n"
            + "- [setup.md](setup.md): Installing Python and setting up.\n")
        // Each question saw only its own file: no tools, no history, one user message.
        for (seen, name) in zip(backend.seen, ["deploy.md", "setup.md"]) {
            #expect(seen.tools.isEmpty && seen.messages.count == 1)
            guard case .user(let text) = seen.messages[0] else { continue }
            #expect(text.contains(name) && !text.contains(name == "deploy.md" ? "setup.md" : "deploy.md"))
        }
        #expect(backend.seenOptions.allSatisfy { $0.maxTokens == 60 })
    }

    @Test func changelogSortsCommitsFromGit() async throws {
        let t = try TempWorkspace()
        try t.write("README.md", "# App\n")
        func git(_ args: String...) throws {
            let p = Process()
            p.executableURL = URL(filePath: "/usr/bin/git")
            p.arguments = ["-C", t.url.path, "-c", "user.name=t", "-c", "user.email=t@example.invalid"] + args
            try p.run()
            p.waitUntilExit()
        }
        try git("init", "-q")
        try git("add", "-A")
        try git("commit", "-q", "-m", "Initial commit")
        for (i, message) in ["Add tags to notes", "Fix notes disappearing after sync", "Change default sort to newest first"].enumerated() {
            try t.write("f\(i).txt", message)
            try git("add", "-A")
            try git("commit", "-q", "-m", message)
        }
        // The third reply isn't one of the three words: the keyword fallback decides ("Change..." -> Changed).
        let backend = ScriptedBackend("Added", "fixed.", "I think it's an update")
        let outcome = await runner(t, backend, writes: ["CHANGELOG.md"]).run("changelog", .init(output: "CHANGELOG.md")) { _ in }
        #expect(outcome == .answered("Wrote CHANGELOG.md from 3 commits."))
        #expect(t.read("CHANGELOG.md") == "# Changelog\n\n## Added\n\n- Add tags to notes\n\n## Fixed\n\n- Fix notes disappearing after sync\n"
            + "\n## Changed\n\n- Change default sort to newest first\n")
    }

    @Test func aDeniedWriteIsNotASuccess() async throws {
        let t = try TempWorkspace()
        try t.write("a.swift", "// TODO: x\n")
        let outcome = await runner(t, ScriptedBackend(), writes: []).run("todo-report", .init(output: "TODO.md")) { _ in }
        guard case .backendError(let message) = outcome else { Issue.record("expected an error, got \(outcome)"); return }
        #expect(message.hasPrefix("couldn't write TODO.md: The user denied this action"))
        #expect(t.read("TODO.md") == nil)
    }

    @Test func stoppedWorkflowWritesNothing() async throws {
        let t = try TempWorkspace()
        try t.write("guide/setup.md", "# Setup\n")
        try t.write("guide/deploy.md", "# Deploy\n")
        let backend = ScriptedBackend("About deploys.", "About setup.")
        backend.delay = .seconds(30)
        let r = WorkflowRunner(backend: backend, tools: .builtin(workspace: t.workspace, approver: AllowlistApprover(writes: ["guide/INDEX.md"])))
        let task = Task { await r.run("docs-index", .init(output: "guide/INDEX.md", folder: "guide")) { _ in } }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let start = ContinuousClock.now
        #expect(await task.value == .cancelled)
        #expect(ContinuousClock.now - start < .seconds(5))
        #expect(t.read("guide/INDEX.md") == nil && backend.seen.count == 1)  // the second file was never asked about
    }

    @Test func stopAtTheWorkflowsApprovalPromptWritesNothing() async throws {
        let t = try TempWorkspace()
        try t.write("a.swift", "// TODO: x\n")
        let r = WorkflowRunner(backend: ScriptedBackend(), tools: .builtin(workspace: t.workspace, approver: CancelsWhileAsking()))
        let outcome = await Task { await r.run("todo-report", .init(output: "TODO.md")) { _ in } }.value
        #expect(outcome == .cancelled && t.read("TODO.md") == nil)
    }

    @Test func unknownWorkflowSaysWhichExist() async throws {
        let t = try TempWorkspace()
        let outcome = await runner(t, ScriptedBackend(), writes: []).run("deploy", .init(output: "x")) { _ in }
        #expect(outcome == .backendError("no workflow named \"deploy\" (available: todo-report, docs-index, changelog)"))
    }

    @Test(arguments: [
        ("Covers installation.", "Covers installation."),
        ("- Installs Python.\nmore", "Installs Python."),
        ("Sentence: About backups.", "About backups."),
        ("\"Rate limits per key.\"", "Rate limits per key."),
        ("", "(no description)"),
    ])
    func firstSentenceCleansReplies(reply: String, expected: String) {
        #expect(WorkflowRunner.firstSentence(reply) == expected)
    }
}
