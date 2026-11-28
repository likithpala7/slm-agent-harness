// swift-tools-version: 6.2
import PackageDescription

// Agent side of the harness. Must never depend on MLX, so it builds and tests
// with plain `swift test` (no Metal toolchain, no model).
let package = Package(
    name: "AgentKit",
    platforms: [.macOS(.v26)],
    products: [.library(name: "AgentKit", targets: ["AgentKit"])],
    targets: [
        .target(name: "AgentKit"),
        .testTarget(name: "AgentKitTests", dependencies: ["AgentKit"], exclude: ["Fixtures"]),  // read by path
    ]
)
