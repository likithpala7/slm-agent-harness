// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "harness",
    platforms: [.macOS(.v26)],
    dependencies: [
        .package(path: "../../Packages/InferenceKit")
    ],
    targets: [
        .executableTarget(name: "harness", dependencies: ["InferenceKit"])
    ]
)
