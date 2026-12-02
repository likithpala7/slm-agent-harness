import Foundation

/// Multi-step jobs written as code (decision 0005): the harness owns the steps,
/// and the model only makes narrow decisions, each in a short, fresh prompt with
/// no tools and no history. That is where a 1.7B is reliable; the open loop
/// fails these same jobs (docs-index and changelog-from-git: 0/3 in the eval).
///
/// Writes go through the normal tool path (`ToolRegistry.execute`), so they
/// still show a diff and need approval. Every step is an `AgentEvent`, so
/// traces, `harness chat`-style output and the eval work unchanged.
public struct WorkflowRunner: Sendable {
    public let backend: any ModelBackend
    public let tools: ToolRegistry
    public var options: GenerationOptions

    public init(backend: any ModelBackend, tools: ToolRegistry, options: GenerationOptions = .qwen3(thinking: false)) {
        self.backend = backend
        self.tools = tools
        self.options = options
    }

    public static let names = ["todo-report", "docs-index", "changelog"]

    public struct Arguments: Sendable {
        /// The file to write, relative to the workspace.
        public var output: String
        /// The folder to work on (docs-index), relative to the workspace.
        public var folder: String
        public init(output: String, folder: String = ".") {
            self.output = output
            self.folder = folder
        }
    }

    public func run(_ name: String, _ args: Arguments, onEvent: @escaping @Sendable (AgentEvent) -> Void) async -> Outcome {
        let start = ContinuousClock.now
        let context = Context(runner: self, onEvent: onEvent)
        onEvent(.runStarted(task: "workflow \(name)", backend: backend.name, workspace: tools.workspace.root, tools: []))
        let outcome: Outcome
        do throws(ToolError) {
            switch name {
            case "todo-report": outcome = .answered(try await todoReport(args, context))
            case "docs-index": outcome = .answered(try await docsIndex(args, context))
            case "changelog": outcome = .answered(try await changelog(args, context))
            default: throw ToolError("no workflow named \"\(name)\" (available: \(Self.names.joined(separator: ", ")))")
            }
        } catch {
            // A stop (Ctrl-C) surfaces as an error from whichever step noticed it.
            outcome = Task.isCancelled ? .cancelled : .backendError(error.message)
        }
        var stats = context.stats
        stats.seconds = (ContinuousClock.now - start).seconds
        onEvent(.runFinished(outcome: outcome, stats: stats))
        return outcome
    }

    // MARK: - todo-report

    /// Every TODO and FIXME comment, with its file and line. No model: finding
    /// and listing them needs no judgement, and code gets it exactly right.
    func todoReport(_ args: Arguments, _ c: Context) async throws(ToolError) -> String {
        let root = try tools.workspace.resolve(args.folder)
        let output = try tools.workspace.resolve(args.output, mustExist: false)
        c.step("find TODO and FIXME comments under \(tools.workspace.relative(root))")
        var items: [String] = []
        for file in SearchFiles.textFiles(under: root) where file != output {
            guard let text = SearchFiles.readText(file) else { continue }
            for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                guard let m = line.firstMatch(of: /\b(TODO|FIXME)\b[:\s]*(.*)/) else { continue }
                let note = String(m.output.2).trimmingWhitespace
                items.append("- `\(tools.workspace.relative(file)):\(i + 1)` \(m.output.1): \(note)")
            }
        }
        c.step("found \(items.count)")
        let body = "# TODO\n\n" + (items.isEmpty ? "No TODO or FIXME comments found.\n" : items.joined(separator: "\n") + "\n")
        try await c.write(args.output, body)
        return "Wrote \(args.output) with \(items.count) item\(items.count == 1 ? "" : "s")."
    }

    // MARK: - docs-index

    /// One line per markdown file in a folder. The model describes each file in
    /// its own fresh prompt: one small judgement at a time, nothing to mix up.
    func docsIndex(_ args: Arguments, _ c: Context) async throws(ToolError) -> String {
        let folder = try tools.workspace.resolve(args.folder)
        let output = try tools.workspace.resolve(args.output, mustExist: false)
        let files = SearchFiles.textFiles(under: folder).filter { $0.lowercased().hasSuffix(".md") && $0 != output }
        c.step("\(files.count) markdown files in \(tools.workspace.relative(folder))")
        var lines: [String] = []
        for file in files {
            let text = SearchFiles.readText(file) ?? ""
            let rel = tools.workspace.relative(file)
            let reply = try await c.ask(
                system: "You describe documents in one short sentence.",
                user: "File: \(rel)\n\n\(text.truncatedMiddle(to: 3000))\n\nIn one short sentence, say what this document covers. "
                    + "Reply with the sentence only.", maxTokens: 60)
            let sentence = Self.firstSentence(reply)
            c.step("\(rel): \(sentence)")
            let link = file.hasPrefix(folder + "/") ? String(file.dropFirst(folder.count + 1)) : rel
            lines.append("- [\(link)](\(link)): \(sentence)")
        }
        try await c.write(args.output, "# Index\n\n" + lines.joined(separator: "\n") + "\n")
        return "Wrote \(args.output) describing \(files.count) file\(files.count == 1 ? "" : "s")."
    }

    /// The first line of a reply, without bullets, quotes or a "Sentence:" label.
    static func firstSentence(_ reply: String) -> String {
        var s = reply.split(separator: "\n").first.map(String.init)?.trimmingWhitespace ?? ""
        s = s.replacing(/^[-*•]\s*/, with: "")
        if let colon = s.firstRange(of: ": "), s[..<colon.lowerBound].count < 20, !s[..<colon.lowerBound].contains(" ") {
            s = String(s[colon.upperBound...])
        }
        s = s.trimmingCharacters(in: CharacterSet(charactersIn: "\"'` "))
        return s.isEmpty ? "(no description)" : s
    }

    // MARK: - changelog

    /// Release notes from git history. Code reads the commits (a fixed,
    /// read-only `git log`, not a command the model chose); the model sorts
    /// each one into Added, Fixed or Changed, a three-way choice.
    func changelog(_ args: Arguments, _ c: Context) async throws(ToolError) -> String {
        let root = tools.workspace.root
        let since = try? await Self.git(["describe", "--tags", "--abbrev=0"], in: root).trimmingWhitespace
        let range = since.map { $0.isEmpty ? [] : ["\($0)..HEAD"] } ?? []
        let log = try await Self.git(["log", "--no-merges", "--reverse", "--pretty=format:%s"] + range, in: root)
        let subjects = log.split(separator: "\n").map(String.init).filter { !$0.isEmpty && $0 != "Initial commit" }
        c.step("\(subjects.count) commits" + (since.map { $0.isEmpty ? "" : " since \($0)" } ?? ""))

        var sections: [String: [String]] = ["Added": [], "Fixed": [], "Changed": []]
        for subject in subjects {
            let reply = try await c.ask(
                system: "You sort commit messages for release notes.",
                user: "Commit message: \(subject)\n\nIs this change Added (something new), Fixed (a bug fix), or Changed "
                    + "(a change to existing behaviour)? Reply with one word: Added, Fixed, or Changed.", maxTokens: 8)
            let section = Self.section(from: reply, subject: subject)
            c.step("\(section): \(subject)")
            sections[section, default: []].append(subject)
        }
        var body = "# Changelog\n"
        for name in ["Added", "Fixed", "Changed"] where !(sections[name] ?? []).isEmpty {
            body += "\n## \(name)\n\n" + sections[name]!.map { "- \($0)" }.joined(separator: "\n") + "\n"
        }
        try await c.write(args.output, body)
        return "Wrote \(args.output) from \(subjects.count) commit\(subjects.count == 1 ? "" : "s")."
    }

    /// The model's one-word answer, or a keyword guess if it didn't give one.
    static func section(from reply: String, subject: String) -> String {
        let word = reply.lowercased()
        for name in ["Added", "Fixed", "Changed"] where word.contains(name.lowercased()) { return name }
        let s = subject.lowercased()
        if s.hasPrefix("fix") || s.contains("bug") || s.contains("crash") { return "Fixed" }
        if s.hasPrefix("add") || s.hasPrefix("new") || s.hasPrefix("introduce") { return "Added" }
        return "Changed"
    }

    static func git(_ args: [String], in root: String) async throws(ToolError) -> String {
        let r = try await Subprocess.run(
            ["/usr/bin/git", "-C", root] + args, cwd: root, environment: ProcessInfo.processInfo.environment,
            timeout: .seconds(30), maxCaptureBytes: 200_000)
        guard case .exited(0) = r.ending else {
            throw ToolError("git \(args.first ?? "") failed: \(r.output.trimmingWhitespace.prefix(200))")
        }
        return r.output
    }

    // MARK: - Steps, model calls, writes

    final class Context: @unchecked Sendable {
        let runner: WorkflowRunner
        let onEvent: @Sendable (AgentEvent) -> Void
        private let lock = NSLock()
        private var step = 0
        private var _stats = RunStats()
        var stats: RunStats { lock.withLock { _stats } }

        init(runner: WorkflowRunner, onEvent: @escaping @Sendable (AgentEvent) -> Void) {
            self.runner = runner
            self.onEvent = onEvent
        }

        func step(_ text: String) {
            let n = lock.withLock { step += 1; return step }
            onEvent(.loopMessage(step: n, kind: "workflow", text: text))
        }

        func checkCancelled() throws(ToolError) {
            if Task.isCancelled { throw ToolError("stopped") }
        }

        /// One narrow question in a fresh prompt: no tools, no history.
        func ask(system: String, user: String, maxTokens: Int) async throws(ToolError) -> String {
            try checkCancelled()
            var t = Transcript(system: system, tools: [], thinking: false)
            t.append(.user(user))
            var o = runner.options
            o.maxTokens = maxTokens
            var raw = ""
            do {
                for try await event in runner.backend.complete(t, options: o) {
                    if case .done(let c) = event {
                        raw = c.raw
                        lock.withLock {
                            _stats.steps += 1
                            _stats.promptTokens += c.usage.promptTokens
                            _stats.reusedPromptTokens += c.usage.reusedPromptTokens
                            _stats.generatedTokens += c.usage.generatedTokens
                        }
                    }
                }
            } catch {
                throw ToolError("the model call failed: \(error)")
            }
            try checkCancelled()  // a reply cut off by the stop is not an answer
            return raw
        }

        /// Writes through the normal tool path: diff, approval, checks.
        func write(_ path: String, _ content: String) async throws(ToolError) {
            try checkCancelled()
            let call = CallAttempt(
                text: "", repairs: [],
                result: .success(ToolCall(name: "write_file", arguments: ["path": .string(path), "content": .string(content)])))
            let tools = ToolRegistry(
                tools: runner.tools.tools, workspace: runner.tools.workspace,
                approver: ReportingApprover(inner: runner.tools.approver, step: lock.withLock { step }, onEvent: onEvent))
            let result = await tools.execute(call)
            lock.withLock { _stats.calls += 1 }
            onEvent(.toolFinished(step: lock.withLock { step }, tool: "write_file", result: result))
            guard result.status == .ok else {
                lock.withLock { if result.status == .denied { _stats.denied += 1 } }
                throw ToolError("couldn't write \(path): \(result.content)")
            }
        }
    }
}
