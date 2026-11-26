// swift-tools-version: 6.2
import PackageDescription

// Local inference path. Pinned exactly: golden tests compare against Python
// mlx 0.32.4, the MLX core that mlx-swift 0.33.0 wraps.
let package = Package(
    name: "InferenceKit",
    platforms: [.macOS(.v26)],
    products: [.library(name: "InferenceKit", targets: ["InferenceKit"])],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        // BPE tokenizer only. We don't use its model or generation code.
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        .target(
            name: "InferenceKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]),
        .testTarget(name: "InferenceKitTests", dependencies: ["InferenceKit"]),
    ]
)
