// swift-tools-version: 6.2
import PackageDescription

// The bridge: AgentKit's ModelBackend, implemented with InferenceKit's model.
// The only package that links both, so AgentKit stays free of MLX and
// InferenceKit stays free of agent concepts.
let package = Package(
    name: "LocalBackend",
    platforms: [.macOS(.v26)],
    products: [.library(name: "LocalBackend", targets: ["LocalBackend"])],
    dependencies: [
        .package(path: "../AgentKit"),
        .package(path: "../InferenceKit"),
    ],
    targets: [
        .target(name: "LocalBackend", dependencies: ["AgentKit", "InferenceKit"]),
        .testTarget(name: "LocalBackendTests", dependencies: ["LocalBackend"]),
    ]
)
