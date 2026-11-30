// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "harness",
    platforms: [.macOS(.v26)],
    dependencies: [
        .package(path: "../../Packages/AgentKit"),
        .package(path: "../../Packages/InferenceKit"),
        .package(path: "../../Packages/LocalBackend"),
        .package(url: "https://github.com/apple/swift-argument-parser", exact: "1.8.2"),
    ],
    targets: [
        .executableTarget(
            name: "harness",
            dependencies: [
                "AgentKit",
                "InferenceKit",
                "LocalBackend",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ])
    ]
)
