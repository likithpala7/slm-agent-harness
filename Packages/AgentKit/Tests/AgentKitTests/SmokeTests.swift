import Testing

@testable import AgentKit

@Test func packageBuilds() {
    #expect(!AgentKit.version.isEmpty)
}
