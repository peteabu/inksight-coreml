import CoreML
import ImageIO
import InkSight
import SwiftUI
import UIKit

/// Test host for the InkSight wrapper: traces every word image it finds and shows strokes, text,
/// time per word and memory. Model and words are looked up in Documents first (copy them in with
/// `xcrun simctl get_app_container booted <bundle id> data`), then in the app bundle:
///   Documents/model/  InkSightEncoder.mlpackage, InkSightDecoder.mlpackage, vocab.json
///   Documents/words/  *.png, one word each
/// Results are written to Documents/results.json.
@main
struct InkSightDemoApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct WordResult: Identifiable {
    let id: String
    let image: UIImage
    let trace: InkTrace
    let seconds: Double
}

@MainActor
final class Runner: ObservableObject {
    @Published var status = "Ready"
    @Published var results: [WordResult] = []
    @Published var memoryMB: Double = 0
    @Published var peakMB: Double = 0
    @Published var running = false

    let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    func folder(_ name: String) -> URL? {
        let doc = documents.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: doc.path) { return doc }
        return Bundle.main.url(forResource: name, withExtension: nil)
    }

    func run() {
        guard !running else { return }
        // -model <folder> picks another model folder in Documents (default "model").
        let args = ProcessInfo.processInfo.arguments
        let modelName = args.firstIndex(of: "-model").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } ?? "model"
        let resultsName = modelName == "model" ? "results.json" : "results-\(modelName).json"
        guard let modelDir = folder(modelName), let wordsDir = folder("words") else {
            status = "No model or words folder in Documents or the app bundle"; return
        }
        running = true
        results = []
        status = "Loading model…"
        let units: MLComputeUnits = .cpuAndNeuralEngine
        Task.detached(priority: .userInitiated) {
            do {
                let t0 = Date()
                let tracer = try InkSightTracer(modelDirectory: modelDir, computeUnits: units)
                let load = Date().timeIntervalSince(t0)
                await self.update(status: String(format: "Model loaded in %.1fs", load))
                let files = try FileManager.default.contentsOfDirectory(at: wordsDir, includingPropertiesForKeys: nil)
                    .filter { $0.pathExtension.lowercased() == "png" }
                    .sorted { $0.lastPathComponent < $1.lastPathComponent }
                var json: [[String: Any]] = []
                for (n, url) in files.enumerated() {
                    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { continue }
                    let t = Date()
                    let trace = try tracer.trace(cg)
                    let dt = Date().timeIntervalSince(t)
                    let name = url.deletingPathExtension().lastPathComponent
                    json.append(["name": name, "text": trace.text, "tokens": trace.tokenCount, "seconds": dt,
                                 "strokes": trace.strokes.map { $0.map { [Double($0.x), Double($0.y)] } }])
                    let result = WordResult(id: name, image: UIImage(cgImage: cg), trace: trace, seconds: dt)
                    await self.add(result, status: "Word \(n + 1) of \(files.count)")
                }
                let times = json.compactMap { $0["seconds"] as? Double }
                let summary: [String: Any] = [
                    "device": Self.deviceName, "model": modelName, "load_seconds": load, "words": json,
                    "mean_seconds": times.reduce(0, +) / Double(max(1, times.count)),
                    "max_seconds": times.max() ?? 0, "peak_memory_mb": await self.peakMB,
                ]
                let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted])
                try data.write(to: self.documents.appendingPathComponent(resultsName))
                await self.finish(String(format: "Done: %d words, mean %.2fs, slowest %.2fs, load %.1fs",
                                         times.count, summary["mean_seconds"] as! Double, times.max() ?? 0, load))
            } catch {
                await self.finish("Failed: \(error)")
            }
        }
    }

    func bench() {
        guard let modelDir = folder("model") else { status = "No model folder"; return }
        running = true
        let out = documents.appendingPathComponent("bench.json")
        Task.detached(priority: .userInitiated) {
            // Make sure compiled models exist (the tracer compiles them on first load).
            _ = try? InkSightTracer(modelDirectory: modelDir)
            await Bench.run(modelDir: modelDir, out: out) { msg in Task { @MainActor in self.status = msg } }
            await self.finish("Bench done: see bench.json")
        }
    }

    func update(status: String) { self.status = status; sampleMemory() }
    func add(_ r: WordResult, status: String) { results.append(r); self.status = status; sampleMemory() }
    func finish(_ s: String) { status = s; running = false; sampleMemory() }

    func sampleMemory() {
        memoryMB = Self.footprintMB()
        peakMB = max(peakMB, memoryMB)
    }

    nonisolated static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : 0
    }

    nonisolated static var deviceName: String {
        #if targetEnvironment(simulator)
        return "Simulator " + (ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] ?? "")
        #else
        var u = utsname(); uname(&u)
        return withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        #endif
    }
}

struct ContentView: View {
    @StateObject private var runner = Runner()

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text(runner.status).font(.headline)
                    Text(String(format: "Memory now %.0f MB · peak %.0f MB", runner.memoryMB, runner.peakMB))
                        .font(.subheadline).foregroundStyle(.secondary)
                    Text(Runner.deviceName).font(.caption).foregroundStyle(.secondary)
                    Button(runner.running ? "Running…" : "Run all words") { runner.run() }
                        .disabled(runner.running)
                }
                ForEach(runner.results) { r in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("\u{201C}\(r.trace.text)\u{201D}").font(.body.weight(.semibold))
                            Spacer()
                            Text(String(format: "%.2fs · %d strokes", r.seconds, r.trace.strokes.count))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        StrokeOverlay(result: r).frame(height: 90)
                    }
                }
            }
            .navigationTitle("InkSight test")
        }
        .onAppear {
            let args = ProcessInfo.processInfo.arguments
            if args.contains("-bench") { runner.bench() } else if args.contains("-autorun") { runner.run() }
        }
    }
}

/// The word photo, faded, with traced strokes drawn over it in the photo's own coordinates.
struct StrokeOverlay: View {
    let result: WordResult
    private let colors: [Color] = [.red, .blue, .green, .orange, .purple, .teal]

    var body: some View {
        GeometryReader { geo in
            let size = result.image.size
            let s = min(geo.size.width / size.width, geo.size.height / size.height)
            let w = size.width * s, h = size.height * s
            ZStack(alignment: .topLeading) {
                Image(uiImage: result.image).resizable().frame(width: w, height: h).opacity(0.35)
                Canvas { ctx, _ in
                    for (i, stroke) in result.trace.strokes.enumerated() {
                        var path = Path()
                        for (j, p) in stroke.enumerated() {
                            let q = CGPoint(x: p.x * s, y: p.y * s)
                            if j == 0 { path.move(to: q) } else { path.addLine(to: q) }
                        }
                        if stroke.count == 1, let p = stroke.first {
                            path.addEllipse(in: CGRect(x: p.x * s - 1.5, y: p.y * s - 1.5, width: 3, height: 3))
                        }
                        ctx.stroke(path, with: .color(colors[i % colors.count]), lineWidth: 2)
                    }
                }
                .frame(width: w, height: h)
            }
        }
    }
}
