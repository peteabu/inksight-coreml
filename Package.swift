// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "InkSight",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [.library(name: "InkSight", targets: ["InkSight"])],
    targets: [
        .target(name: "InkSight"),
        // Mac test tool: traces PNG/JPEG word images and writes the strokes as JSON.
        .executableTarget(name: "inksight-cli", dependencies: ["InkSight"]),
    ]
)
