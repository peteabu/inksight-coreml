import CoreML
import Foundation

/// Speed diagnosis: where Core ML places each model's operations, and how fast the encoder and one
/// decoder step run on each compute-unit choice. Writes Documents/bench.json. Launch with -bench.
enum Bench {
    static func run(modelDir: URL, out: URL, log: @escaping (String) -> Void) async {
        var report: [String: Any] = ["device": Runner.deviceName]
        let enc = modelDir.appendingPathComponent("InkSightEncoder.mlmodelc")
        let dec = modelDir.appendingPathComponent("InkSightDecoder.mlmodelc")

        // 1. Placement of operations (cost-weighted share per device).
        for (name, url) in [("encoder", enc), ("decoder", dec)] {
            log("Placement: \(name)…")
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            do {
                let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
                report["placement_\(name)"] = placement(plan)
            } catch {
                report["placement_\(name)"] = "error: \(error)"
            }
        }

        // 2. Timing per compute-unit choice.
        let choices: [(String, MLComputeUnits)] = [("ane", .cpuAndNeuralEngine), ("all", .all),
                                                   ("gpu", .cpuAndGPU), ("cpu", .cpuOnly)]
        var timings: [String: Any] = [:]
        for (label, units) in choices {
            log("Timing \(label)…")
            do { timings[label] = try time(enc: enc, dec: dec, units: units) } catch { timings[label] = "error: \(error)" }
            report["timings"] = timings
            save(report, to: out)
        }
        save(report, to: out)
        log("Bench done")
    }

    static func placement(_ plan: MLComputePlan) -> [String: Any] {
        guard case let .program(program) = plan.modelStructure,
              let main = program.functions["main"] else { return ["error": "not an ML program"] }
        var weight: [String: Double] = [:]
        var count: [String: Int] = [:]
        var cpuOps: [String: Int] = [:]
        func visit(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                for b in op.blocks { visit(b) }
                guard let usage = plan.deviceUsage(for: op) else { continue }
                let d: String
                switch usage.preferred {
                case .neuralEngine: d = "ane"
                case .gpu: d = "gpu"
                case .cpu: d = "cpu"
                @unknown default: d = "other"
                }
                weight[d, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
                count[d, default: 0] += 1
                if d != "ane" { cpuOps[op.operatorName, default: 0] += 1 }
            }
        }
        visit(main.block)
        return ["cost_share": weight, "op_count": count, "non_ane_ops": cpuOps]
    }

    static func time(enc: URL, dec: URL, units: MLComputeUnits) throws -> [String: Any] {
        let config = MLModelConfiguration()
        config.computeUnits = units
        var t = Date()
        let encoder = try MLModel(contentsOf: enc, configuration: config)
        let decoder = try MLModel(contentsOf: dec, configuration: config)
        let load = Date().timeIntervalSince(t)

        let image = try MLMultiArray(shape: [1, 3, 224, 224], dataType: .float16)
        image.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in for i in 0..<p.count { p[i] = 1 } }
        let encIn = try MLDictionaryFeatureProvider(dictionary: ["image": image])
        _ = try encoder.prediction(from: encIn)     // warm-up
        t = Date()
        let encoded = try encoder.prediction(from: encIn)
        let encSeconds = Date().timeIntervalSince(t)
        let crossK = encoded.featureValue(for: "crossK")!.multiArrayValue!
        let crossV = encoded.featureValue(for: "crossV")!.multiArrayValue!

        let state = decoder.makeState()
        let token = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let pos = try MLMultiArray(shape: [1], dataType: .int32)
        let features = try MLDictionaryFeatureProvider(dictionary: ["token": token, "pos": pos,
                                                                    "crossK": crossK, "crossV": crossV])
        var steps: [Double] = []
        for step in 0..<160 {
            token[0] = 0
            pos[0] = NSNumber(value: Int32(step))
            let s = Date()
            _ = try decoder.prediction(from: features, using: state)
            steps.append(Date().timeIntervalSince(s))
        }
        let tail = Array(steps.dropFirst(10)).sorted()
        return ["load_s": load, "encoder_ms": encSeconds * 1000,
                "step_ms_median": tail[tail.count / 2] * 1000, "step_ms_p90": tail[tail.count * 9 / 10] * 1000,
                "first_step_ms": steps[0] * 1000]
    }

    static func save(_ report: [String: Any], to url: URL) {
        if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: url)
        }
    }
}
