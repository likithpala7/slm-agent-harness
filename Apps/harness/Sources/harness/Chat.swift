import AgentKit
import ArgumentParser
import Darwin
import Foundation

struct Chat: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Talk to the agent: a conversation with the harness's tools, in the terminal.",
        discussion: """
            Each message runs the agent loop until the model answers, with the whole conversation so far \
            as context. It can read and list files in the workspace freely; writes and shell commands ask \
            you first (y/N). Type /help for commands. Ctrl-C stops the current reply; at the prompt it quits, \
            as do /quit and Ctrl-D. Every step goes to a JSONL trace (/trace shows where).
            """)

    @OptionGroup var agent: AgentOptions

    static let help = """
        commands:
          /prompt    print the exact prompt the model sees next (system prompt, tools, conversation)
          /history   list the conversation so far, one line per message
          /tools     the tools and their descriptions, as the model sees them
          /stats     totals for this conversation
          /trace     where this session's trace is written
          /reset     start a new conversation (same model, nothing reloaded)
          /quit      leave (also Ctrl-D)
        """

    func run() async throws {
        let out = Printer(chat: true)
        let built = try await agent.build(printer: out, traceName: "chat")
        let loop = built.loop
        let writer = built.trace
        let state = Session()

        out.line("""
            harness chat · \(loop.backend.name)
            workspace  \(loop.tools.workspace.root)
            sampling   \(agent.samplingSummary)
            tools      \(loop.tools.schemas.map(\.name).joined(separator: ", ")) (writes and shell commands ask first)
            type a message, or /help
            """)

        // Ctrl-C: stop the reply in progress, or quit if there is none.
        signal(SIGINT, SIG_IGN)
        let interrupts = DispatchSource.makeSignalSource(signal: SIGINT)
        interrupts.setEventHandler {
            if let reply = state.current {
                out.line("\n(stopping the reply)")
                reply.cancel()
            } else {
                out.line("")
                Darwin.exit(0)
            }
        }
        interrupts.resume()

        var transcript = loop.newTranscript()
        while true {
            guard let input = await Self.readLine(prompt: "\n› ") else { break }  // Ctrl-D
            let message = input.trimmingCharacters(in: .whitespacesAndNewlines)
            if message.isEmpty { continue }

            if message.hasPrefix("/") {
                switch message.split(separator: " ").first.map(String.init) {
                case "/quit", "/exit": return
                case "/help": out.line(Self.help)
                case "/reset":
                    transcript = loop.newTranscript()
                    state.reset()
                    out.line("(new conversation)")
                case "/prompt":
                    out.line(Qwen3Renderer.render(transcript).text)
                    out.line("(\(transcript.messages.count) messages; the model continues after the last line)")
                case "/history": out.line(Self.describe(transcript))
                case "/tools":
                    for t in loop.tools.schemas { out.line("\(t.name): \(t.description)\n  \(t.parameters.jsonText)") }
                case "/stats": out.line(state.summary)
                case "/trace": out.line(displayPath(writer.url))
                default: out.line("unknown command; /help lists them")
                }
                continue
            }

            let conversation = transcript
            let reply = Task {
                await loop.send(message, in: conversation) { event in
                    writer.write(event)
                    state.record(event)
                    out.show(event)
                }
            }
            state.current = reply
            let result = await reply.value
            state.current = nil
            transcript = result.transcript
            if result.outcome == .cancelled {
                // The loop keeps only complete steps (see AgentLoop.Result.transcript).
                out.line(transcript.messages.count == conversation.messages.count
                    ? "  (stopped before any tool ran: this message was dropped from the conversation)"
                    : "  (stopped: the tool results so far stay in the conversation; the cut-off reply was dropped)")
            }

            if state.lastPromptTokens > 6000 {
                out.line("  note: the conversation is \(state.lastPromptTokens) tokens. Long contexts are slower and use "
                    + "memory (about 112 KB of KV cache per token on the 1.7B); /reset starts fresh.")
            }
        }
    }

    /// One line per message, for /history.
    static func describe(_ t: Transcript) -> String {
        guard !t.messages.isEmpty else { return "(empty conversation)" }
        func short(_ s: String) -> String {
            let one = s.replacingOccurrences(of: "\n", with: " ⏎ ")
            return one.count > 110 ? String(one.prefix(110)) + "…" : one
        }
        return t.messages.enumerated().map { i, m in
            switch m {
            case .user(let text): "\(i + 1). you:   \(short(text))"
            case .assistant(let turn):
                "\(i + 1). model: \(short(turn.raw ?? turn.content))"
            case .toolResults(let results):
                "\(i + 1). tools: " + results.map { short($0) }.joined(separator: " | ")
            }
        }.joined(separator: "\n")
    }

    /// Reads a line from the terminal on a plain thread (a blocking read
    /// shouldn't sit on Swift's cooperative threads). nil at end of input.
    static func readLine(prompt: String) async -> String? {
        FileHandle.standardError.write(Data(prompt.utf8))
        return await withCheckedContinuation { done in
            Thread.detachNewThread { done.resume(returning: Swift.readLine(strippingNewline: true)) }
        }
    }
}

/// What the chat needs to remember between messages.
final class Session: @unchecked Sendable {
    private let lock = NSLock()
    private var _current: Task<AgentLoop.Result, Never>?
    private var turns = 0, steps = 0, calls = 0, generated = 0, reused = 0, prompt = 0
    private var _lastPromptTokens = 0

    var current: Task<AgentLoop.Result, Never>? {
        get { lock.withLock { _current } }
        set { lock.withLock { _current = newValue } }
    }
    var lastPromptTokens: Int { lock.withLock { _lastPromptTokens } }

    func record(_ event: AgentEvent) {
        lock.withLock {
            switch event {
            case .modelFinished(_, let c): _lastPromptTokens = c.usage.promptTokens
            case .runFinished(_, let s):
                turns += 1
                steps += s.steps
                calls += s.calls
                generated += s.generatedTokens
                reused += s.reusedPromptTokens
                prompt += s.promptTokens
            default: break
            }
        }
    }

    func reset() { lock.withLock { (turns, steps, calls, generated, reused, prompt, _lastPromptTokens) = (0, 0, 0, 0, 0, 0, 0) } }

    var summary: String {
        lock.withLock {
            let pct = prompt > 0 ? 100 * reused / prompt : 0
            return "messages \(turns), model turns \(steps), tool calls \(calls), tokens generated \(generated), "
                + "prompt tokens processed \(prompt) (\(pct)% from the cache), conversation now \(_lastPromptTokens) tokens"
        }
    }
}
