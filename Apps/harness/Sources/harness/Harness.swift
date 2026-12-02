import ArgumentParser
import Foundation
import InferenceKit

@main
struct Harness: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Local agent harness.",
        subcommands: [Chat.self, Run.self, Workflow.self, Generate.self, Spike.self])
}

struct Generate: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Generate text from a local model.",
        discussion: "Text streams to stdout; speed and memory go to stderr.")

    @Argument(help: "The prompt. Sent as one user chat turn unless --raw is given.")
    var prompt: String?

    @Option(help: "Read the prompt from this file, byte for byte (the shell's $(cat ...) drops trailing newlines).")
    var file: String?

    @Option(help: "Model directory.")
    var model = "models/Qwen3-1.7B-4bit"

    @Option(help: "Optional system message.")
    var system: String?

    @Option(name: .customLong("max-tokens"))
    var maxTokens = 256

    @Option(help: "0 is greedy.")
    var temp: Float = 0

    @Option(name: .customLong("top-p"))
    var topP: Float = 1

    @Option(name: .customLong("top-k"), help: "0 is off.")
    var topK = 0

    @Option(name: .customLong("presence-penalty"))
    var presencePenalty: Float = 0

    @Option var seed: UInt64 = 0

    @Flag(help: "Let the model reason in a <think> block before answering.")
    var thinking = false

    @Flag(help: "Continue the prompt text as-is, without the chat template.")
    var raw = false

    func validate() throws {
        guard (prompt == nil) != (file == nil) else { throw ValidationError("give a prompt or --file, not both") }
        guard temp >= 0 else { throw ValidationError("--temp must be >= 0") }
        guard topP > 0 && topP <= 1 else { throw ValidationError("--top-p must be in (0, 1]") }
        guard maxTokens > 0 else { throw ValidationError("--max-tokens must be > 0") }
    }

    func run() async throws {
        let dir = URL(filePath: model, relativeTo: URL.currentDirectory()).standardizedFileURL
        guard FileManager.default.fileExists(atPath: dir.appending(path: "config.json").path) else {
            throw ValidationError("no model at \(dir.path) (run `make models`, or pass --model)")
        }
        let loadStart = ContinuousClock.now
        let g = try await Generator.load(from: dir)
        let loadTime = ContinuousClock.now - loadStart

        let input: String
        if let file {
            do { input = try String(contentsOfFile: file, encoding: .utf8) } catch { throw ValidationError("can't read \(file)") }
        } else {
            input = prompt!
        }
        let text = raw ? input : ChatPrompt.qwen3(user: input, system: system, thinking: thinking)
        var params = GenerateParameters()
        params.maxTokens = maxTokens
        params.temperature = temp
        params.topP = topP
        params.topK = topK
        params.presencePenalty = presencePenalty
        params.seed = seed

        let stdout = FileHandle.standardOutput
        let r = g.generate(prompt: g.tokenizer.encode(text), parameters: params) { piece in
            stdout.write(Data(piece.utf8))
            return true
        }
        stdout.write(Data("\n".utf8))

        // One run, no warm-up: the first forward call also pages the weights in
        // from disk and compiles Metal kernels, so time to first token is mostly
        // one-time cost. `harness bench` (M1.5) measures speed properly.
        let stats = """
            ---
            model load      \(ms(loadTime)) ms (lazy: weights are read on first use)
            prompt          \(r.promptTokens) tokens, first token after \(ms(r.timeToFirstToken)) ms \
            (includes one-time warm-up)
            generated       \(r.tokens.count) tokens, \(String(format: "%.1f", r.decodeTokensPerSecond)) tok/s
            stop            \(r.stopReason.rawValue)
            peak memory     \(r.peakMemoryBytes / 1_048_576) MB

            """
        FileHandle.standardError.write(Data(stats.utf8))
    }

    func ms(_ d: Duration) -> Int {
        let (s, atto) = d.components
        return Int(Double(s) * 1000 + Double(atto) * 1e-15)
    }
}

struct Spike: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "M0a toolchain check.")

    func run() throws {
        let matmul = ToolchainSpike.matmul()
        let squared = ToolchainSpike.customKernel()
        print("matmul        \(matmul)  expected [19, 22, 43, 50]")
        print("metalKernel   \(squared)  expected [1, 4, 9, 16]")
        let ok = matmul == [19, 22, 43, 50] && squared == [1, 4, 9, 16]
        print(ok ? "toolchain OK" : "toolchain FAILED")
        if !ok { throw ExitCode.failure }
    }
}
