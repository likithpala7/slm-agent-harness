import AgentKit
import ArgumentParser
import Foundation

struct Workflow: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run a multi-step job written as code, with the model making narrow decisions.",
        discussion: """
            todo-report   every TODO and FIXME comment, with file and line, into --output (no model needed)
            docs-index    one-line description of each markdown file in --folder, into --output
            changelog     git commits since the last tag, sorted into Added / Fixed / Changed, into --output

            The write asks you first (y/N), like any write; --allow-write approves it in advance.
            Ctrl-C stops the workflow before it writes anything (twice to quit at once).
            """)

    @Argument(help: "todo-report, docs-index or changelog.")
    var name: String

    @Option(help: "The file to write, relative to the workspace (default: TODO.md, <folder>/INDEX.md, CHANGELOG.md).")
    var output: String?

    @Option(help: "The folder to work on (docs-index: the docs folder; todo-report: where to search).")
    var folder = "."

    @OptionGroup var agent: AgentOptions

    func validate() throws {
        guard WorkflowRunner.names.contains(name) else {
            throw ValidationError("unknown workflow \"\(name)\"; available: \(WorkflowRunner.names.joined(separator: ", "))")
        }
    }

    func run() async throws {
        let out = Printer(chat: true)
        let built = try await agent.build(printer: out, traceName: "workflow-\(name)")
        let writer = built.trace
        let runner = WorkflowRunner(backend: built.loop.backend, tools: built.loop.tools, options: agent.generationOptions)
        let defaultOutput = ["todo-report": "TODO.md", "docs-index": (folder == "." ? "" : folder + "/") + "INDEX.md",
                             "changelog": "CHANGELOG.md"][name]!
        out.line("workflow \(name) · \(built.loop.backend.name) · trace \(displayPath(writer.url))")
        let args = WorkflowRunner.Arguments(output: output ?? defaultOutput, folder: folder)
        let name = self.name
        let task = Task {
            await runner.run(name, args) { event in
                writer.write(event)
                switch event {
                case .loopMessage(_, "workflow", let text): out.line("· \(text)")
                case .runFinished(_, let stats) where stats.steps == 0: break  // no model calls: nothing to summarize
                default: out.show(event)
                }
            }
        }
        let interrupts = cancelOnInterrupt(task, printer: out)
        let outcome = await task.value
        interrupts.cancel()
        switch outcome {
        case .answered(let text): FileHandle.standardOutput.write(Data((text + "\n").utf8))
        case .backendError(let message):
            out.line("workflow failed: \(message)")
            throw ExitCode.failure
        case .cancelled:
            out.line("workflow stopped; nothing was written")
            throw ExitCode(130)
        default: throw ExitCode.failure
        }
    }
}
