import CoreML
import Foundation
import ImageIO
import InkSight

// usage: inksight-cli <model dir> <out dir> <image>...   (env INKSIGHT_MARGIN fixes the border; unset = automatic)
let args = CommandLine.arguments
guard args.count >= 4 else {
    print("usage: inksight-cli <model dir> <out dir> <image>..."); exit(1)
}
let modelDir = URL(fileURLWithPath: args[1])
let outDir = URL(fileURLWithPath: args[2])
let margin = Double(ProcessInfo.processInfo.environment["INKSIGHT_MARGIN"] ?? "").map { CGFloat($0) }
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

var t = Date()
let tracer = try InkSightTracer(modelDirectory: modelDir, computeUnits: .cpuAndNeuralEngine)
print(String(format: "load %.1fs", Date().timeIntervalSince(t)))

for path in args[3...] {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { print("cannot read \(path)"); continue }
    t = Date()
    let r = try tracer.trace(image, margin: margin)
    let dt = Date().timeIntervalSince(t)
    let name = url.deletingPathExtension().lastPathComponent
    print(String(format: "%-20@ %@  strokes %3d  tokens %4d  %.2fs%@", name as NSString, "\"\(r.text)\"",
                 r.strokes.count, r.tokenCount, dt, r.stoppedRepeating ? "  (cut repeat)" : ""))
    let json: [String: Any] = ["text": r.text, "tokens": r.tokenCount, "seconds": dt,
                               "width": image.width, "height": image.height,
                               "strokes": r.strokes.map { $0.map { [Double($0.x), Double($0.y)] } }]
    try JSONSerialization.data(withJSONObject: json).write(to: outDir.appendingPathComponent("\(name).json"))
}
var info = task_vm_info_data_t()
var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
_ = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) } }
print(String(format: "memory footprint %.0f MB", Double(info.phys_footprint) / 1e6))
