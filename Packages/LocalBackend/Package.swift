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
        // Same exact version as InferenceKit's; LocalBackend calls MLX's memory API directly.
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
    ],
    targets: [
        .target(
            name: "LocalBackend",
            dependencies: ["AgentKit", "InferenceKit", .product(name: "MLX", package: "mlx-swift")]),
        .testTarget(name: "LocalBackendTests", dependencies: ["LocalBackend"]),
    ]
)
