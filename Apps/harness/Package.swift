// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "harness",
    platforms: [.macOS(.v26)],
    dependencies: [
        .package(path: "../../Packages/InferenceKit"),
        .package(url: "https://github.com/apple/swift-argument-parser", exact: "1.8.2"),
    ],
    targets: [
        .executableTarget(
            name: "harness",
            dependencies: [
                "InferenceKit",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ])
    ]
)
