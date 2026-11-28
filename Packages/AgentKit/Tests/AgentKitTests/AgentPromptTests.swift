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

    @Test func mentionsEveryBuiltinTool() {
        let text = AgentPrompt.system(workspace: "/tmp/w")
        for tool in AgentPrompt.builtinTools { #expect(text.contains(tool.name)) }
        #expect(text.contains("/tmp/w"))
    }
}
