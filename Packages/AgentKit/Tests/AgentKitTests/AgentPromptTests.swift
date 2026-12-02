import Foundation
import Testing

@testable import AgentKit

/// `AgentPrompt` must be exactly what the experiment measured
/// (`experiments/2026-11-28-system-prompt/variant-c.json`). If you change the
/// prompt, rerun the experiment with the new text first.
struct AgentPromptTests {
    static let measured = URL(filePath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "experiments/2026-11-28-system-prompt/variant-c.json")

    @Test func isTheMeasuredVariant() throws {
        let v = try JSONValue.parse(String(contentsOf: Self.measured, encoding: .utf8))
        #expect(AgentPrompt.system(workspace: v["workspace"]!.stringValue!) == v["system"]!.stringValue!)
        #expect(AgentPrompt.builtinTools.map(\.json.jsonText) == v["tools_json"]!.arrayValue!.map { $0.stringValue! })
    }

    /// The editable copy `harness chat --system-file` starts from is the
    /// default (`--profile full`) prompt, exactly.
    @Test func editableDefaultIsTheEditProfilePrompt() throws {
        let file = Self.measured.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "evals/prompts/system-default.txt")
        let text = try String(contentsOf: file, encoding: .utf8).trimmingCharacters(in: .newlines)
        #expect(text == AgentPrompt.system(tools: ToolRegistry.profiles["full"]!))
    }

    /// Built for the tools offered: a Q&A prompt never mentions changing files or the shell.
    @Test func promptFollowsTheToolsOffered() {
        let qa = AgentPrompt.system(tools: ToolRegistry.profiles["qa"]!)
        #expect(qa.contains("read_file, list_dir, and search_files") && qa.contains("You can read files but not change them."))
        for absent in ["run_shell", "edit_file", "write_file", "approves"] { #expect(!qa.contains(absent), "\(absent)") }
        let full = AgentPrompt.system(tools: ToolRegistry.builtinNames)
        for name in ToolRegistry.builtinNames { #expect(full.contains(name), "\(name)") }
        #expect(full.contains("approves each shell command and file change"))
        // No workspace path anywhere: the model copied it into file paths.
        #expect(!full.contains("/Users") && !full.contains("/private") && !full.contains("~/"))
    }

    @Test func mentionsEveryBuiltinTool() {
        let text = AgentPrompt.system(workspace: "/tmp/w")
        for tool in AgentPrompt.builtinTools { #expect(text.contains(tool.name)) }
        #expect(text.contains("/tmp/w"))
    }
}
