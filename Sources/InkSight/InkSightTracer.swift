import CoreGraphics
import CoreML
import Foundation

/// The traced result for one word image.
public struct InkTrace: Sendable {
    /// What the model read, e.g. "minimum".
    public let text: String
    /// Pen strokes in the coordinates of the image that was passed in. Each stroke is one pen-down run.
    public let strokes: [[CGPoint]]
    /// Number of tokens the decoder produced (a rough cost measure).
    public let tokenCount: Int
    /// True when decoding was cut short because the model started repeating itself.
    public let stoppedRepeating: Bool
    /// True when the model ended the word itself (rather than running out of steps or looping).
    public let finished: Bool
}

public enum InkSightError: Error {
    case missingFile(String)
    case badImage
    case badOutput(String)
}

/// Turns a photo of one handwritten word into pen strokes with Google's InkSight-Small-p
/// (Apache 2.0), converted to Core ML. Needs iOS 18 / macOS 15 (stateful models).
///
/// The model folder holds `InkSightEncoder.mlmodelc` (or `.mlpackage`),
/// `InkSightDecoder.mlmodelc` (or `.mlpackage`) and `vocab.json`.
/// Not thread-safe: use one tracer per queue/actor.
public final class InkSightTracer {
    public static let side = 224

    private let encoder: MLModel
    private let decoder: MLModel
    private let ids: [Int]          // trimmed index -> original vocabulary id
    private let pieces: [String]    // trimmed index -> SentencePiece text
    private let trimmedIndex: [Int: Int]
    private let ink0: Int
    private let eos: Int
    private let maxLen: Int
    private let ane: ANETables?     // set when the decoder is the all-Neural-Engine kind

    /// Tables for the all-Neural-Engine decoder, which keeps no state: the tracer holds the
    /// self-attention cache, looks up token embeddings and builds the position bias itself.
    struct ANETables {
        let layers: Int, heads: Int, headDim: Int, dim: Int
        let embed: [Float16]        // [vocab, dim], already scaled
        let reltab: [Float16]       // [layers, heads, maxLen] bias by distance
    }

    public init(modelDirectory dir: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        encoder = try MLModel(contentsOf: try Self.compiled("InkSightEncoder", in: dir), configuration: config)
        decoder = try MLModel(contentsOf: try Self.compiled("InkSightDecoder", in: dir), configuration: config)

        let vocabURL = dir.appendingPathComponent("vocab.json")
        guard let data = try? Data(contentsOf: vocabURL) else { throw InkSightError.missingFile("vocab.json") }
        struct Vocab: Decodable {
            let ids: [Int]; let pieces: [String]; let ink0: Int; let eos: Int; let maxlen: Int
            let decoder: String?; let layers: Int?; let heads: Int?; let head_dim: Int?; let dim: Int?
        }
        let vocab = try JSONDecoder().decode(Vocab.self, from: data)
        ids = vocab.ids
        pieces = vocab.pieces
        ink0 = vocab.ink0
        eos = vocab.eos
        maxLen = vocab.maxlen
        trimmedIndex = Dictionary(uniqueKeysWithValues: vocab.ids.enumerated().map { ($1, $0) })
        if vocab.decoder == "ane", let l = vocab.layers, let h = vocab.heads, let hd = vocab.head_dim, let d = vocab.dim {
            func table(_ name: String, count: Int) throws -> [Float16] {
                guard let data = try? Data(contentsOf: dir.appendingPathComponent(name)),
                      data.count == count * 2 else { throw InkSightError.missingFile(name) }
                return data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
            }
            ane = ANETables(layers: l, heads: h, headDim: hd, dim: d,
                            embed: try table("embed.bin", count: vocab.ids.count * d),
                            reltab: try table("reltab.bin", count: l * h * vocab.maxlen))
        } else {
            ane = nil
        }
    }

    /// Uses `name.mlmodelc` when present; otherwise compiles `name.mlpackage` once and keeps
    /// the compiled copy beside it.
    static func compiled(_ name: String, in dir: URL) throws -> URL {
        let fm = FileManager.default
        let compiled = dir.appendingPathComponent("\(name).mlmodelc")
        if fm.fileExists(atPath: compiled.path) { return compiled }
        let package = dir.appendingPathComponent("\(name).mlpackage")
        guard fm.fileExists(atPath: package.path) else { throw InkSightError.missingFile(name) }
        let temp = try MLModel.compileModel(at: package)
        try? fm.removeItem(at: compiled)
        try fm.moveItem(at: temp, to: compiled)
        return compiled
    }

    // MARK: - Tracing

    /// Traces one word. Crop the image to a single word first; it is fitted inside a white
    /// 224×224 square, as the model was trained.
    ///
    /// `margin` nil (the default): trace as is, and only if that fails (the model loops, runs out of
    /// steps, or gives up almost at once, which happens on very tight crops) trace again with a 25% border and keep the
    /// better result. On 22 real photo crops a fixed border hurt more words than it helped.
    public func trace(_ image: CGImage, margin: CGFloat? = nil) throws -> InkTrace {
        if let margin { return try trace(image, fixedMargin: margin) }
        let first = try trace(image, fixedMargin: 0)
        guard !first.finished || first.tokenCount < Self.tooShort else { return first }
        let second = try trace(image, fixedMargin: 0.25)
        if second.finished != first.finished { return second.finished ? second : first }
        return second.tokenCount > first.tokenCount ? second : first
    }

    /// Fewer tokens than this (a couple of short strokes) means the model gave up.
    static let tooShort = 60
    /// Points in one stroke beyond which the word counts as a runaway. Across 262 finished real
    /// words the longest stroke was 278 points.
    static let longestStroke = 300

    private func trace(_ image: CGImage, fixedMargin margin: CGFloat) throws -> InkTrace {
        let (pixels, fit) = try Self.fitted(image, margin: margin)
        let input = try Self.imageArray(pixels)
        let encoded = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": input]))
        guard let crossK = encoded.featureValue(for: "crossK")?.multiArrayValue,
              let crossV = encoded.featureValue(for: "crossV")?.multiArrayValue else {
            throw InkSightError.badOutput("encoder")
        }

        let step = try ane.map { try aneStepper($0, crossK: crossK, crossV: crossV) }
            ?? statefulStepper(crossK: crossK, crossV: crossV)

        var out: [Int] = []          // original vocabulary ids, without BOS/EOS
        var current = 0              // BOS (pad) in the original vocabulary
        var repeating = false
        var finished = false
        var strokeTokens = 0         // tokens since the last stroke start
        for pos in 0..<maxLen {
            let logits = try step(pos, trimmedIndex[current] ?? 0)
            current = ids[Self.argmax(logits)]
            if current == eos { finished = true; break }
            out.append(current)
            if Self.isLooping(out) { repeating = true; break }
            // A runaway word scribbles one endless stroke; stop early instead of running to maxLen.
            strokeTokens = current == ink0 + 450 ? 0 : strokeTokens + 1
            if strokeTokens > 2 * Self.longestStroke { break }
        }
        if repeating { out = Self.trimLoop(out) }
        var lines = strokes(of: out)
        // The model often opens with a lone point at the crop's left edge, before any ink: a start
        // marker, not a dot. (Google's plotting hides it, since one point draws nothing.)
        if let first = lines.first, first.count == 1, first[0].x <= fit.dx + 3 { lines.removeFirst() }
        return InkTrace(text: text(of: out),
                        strokes: lines.map { $0.map(fit.toImage) },
                        tokenCount: out.count, stoppedRepeating: repeating, finished: finished)
    }

    // MARK: - Decoder steps

    /// One decoder step: (position, trimmed token index) -> logits over the trimmed vocabulary.
    typealias Stepper = (Int, Int) throws -> MLMultiArray

    /// Stateful decoder: the model keeps its own cache (fewer moving parts, but on iPhone the cache
    /// updates run on the CPU).
    private func statefulStepper(crossK: MLMultiArray, crossV: MLMultiArray) throws -> Stepper {
        let state = decoder.makeState()
        let token = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let pos = try MLMultiArray(shape: [1], dataType: .int32)
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "token": token, "pos": pos, "crossK": crossK, "crossV": crossV,
        ])
        return { [decoder] step, tok in
            token[0] = NSNumber(value: Int32(tok))
            pos[0] = NSNumber(value: Int32(step))
            let result = try decoder.prediction(from: features, using: state)
            guard let logits = result.featureValue(for: "logits")?.multiArrayValue else {
                throw InkSightError.badOutput("decoder")
            }
            return logits
        }
    }

    /// All-Neural-Engine decoder: the cache lives here. Keys are stored transposed ([L,H,HD,M]) so the
    /// model needs no transpose; values as [L,H,M,HD]. The bias holds the relative-position bias for
    /// the filled slots, -30000 for the rest, and the bias for the token itself in the last column.
    private func aneStepper(_ t: ANETables, crossK: MLMultiArray, crossV: MLMultiArray) throws -> Stepper {
        let (L, H, HD, D, M) = (t.layers, t.heads, t.headDim, t.dim, maxLen)
        func array(_ shape: [Int], fill: Float16 = 0) throws -> MLMultiArray {
            let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
            a.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in p.initialize(repeating: fill) }
            return a
        }
        let x = try array([1, 1, D])
        let kc = try array([L, H, HD, M])
        let vc = try array([L, H, M, HD])
        let bias = try array([L, H, 1, M + 1], fill: -30000)
        bias.withUnsafeMutableBufferPointer(ofType: Float16.self) { b, _ in
            for lh in 0..<(L * H) { b[lh * (M + 1) + M] = t.reltab[lh * M] }
        }
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "x": x, "kc": kc, "vc": vc, "bias": bias, "crossK": crossK, "crossV": crossV,
        ])
        return { [decoder] pos, tok in
            x.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in
                for i in 0..<D { p[i] = t.embed[tok * D + i] }
            }
            if pos > 0 {
                bias.withUnsafeMutableBufferPointer(ofType: Float16.self) { b, _ in
                    t.reltab.withUnsafeBufferPointer { r in
                        for lh in 0..<(L * H) {
                            let row = lh * (M + 1), rel = lh * M + pos
                            for j in 0..<pos { b[row + j] = r[rel - j] }
                        }
                    }
                }
            }
            let result = try decoder.prediction(from: features)
            guard let logits = result.featureValue(for: "logits")?.multiArrayValue,
                  let knew = result.featureValue(for: "knew")?.multiArrayValue,
                  let vnew = result.featureValue(for: "vnew")?.multiArrayValue else {
                throw InkSightError.badOutput("decoder")
            }
            // knew/vnew are [L,H,1,HD]; read through their strides (outputs need not be packed).
            let ks = knew.strides.map(\.intValue), vs = vnew.strides.map(\.intValue)
            knew.withUnsafeBufferPointer(ofType: Float16.self) { k in
                kc.withUnsafeMutableBufferPointer(ofType: Float16.self) { c, _ in
                    for l in 0..<L { for h in 0..<H { for d in 0..<HD {
                        c[((l * H + h) * HD + d) * M + pos] = k[l * ks[0] + h * ks[1] + d * ks[3]]
                    } } }
                }
            }
            vnew.withUnsafeBufferPointer(ofType: Float16.self) { v in
                vc.withUnsafeMutableBufferPointer(ofType: Float16.self) { c, _ in
                    for l in 0..<L { for h in 0..<H { for d in 0..<HD {
                        c[((l * H + h) * M + pos) * HD + d] = v[l * vs[0] + h * vs[1] + d * vs[3]]
                    } } }
                }
            }
            return logits
        }
    }

    // MARK: - Tokens

    private func text(of tokens: [Int]) -> String {
        var bytes: [UInt8] = []      // SentencePiece spells rare characters as UTF-8 byte pieces "<0xE9>"
        for t in tokens where t < ink0 || t >= ink0 + 451 {
            guard let i = trimmedIndex[t] else { continue }
            let p = pieces[i]
            if p.count == 6, p.hasPrefix("<0x"), p.hasSuffix(">"), let b = UInt8(p.dropFirst(3).prefix(2), radix: 16) {
                bytes.append(b)
            } else {
                bytes += Array(p.utf8)
            }
        }
        let s = String(decoding: bytes, as: UTF8.self)
        return s.replacingOccurrences(of: "<extra_id_0>", with: "")
            .replacingOccurrences(of: "\u{2581}", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    /// Ink tokens: x in 0..<225, y as 225 + y, 450 starts a new stroke. Points are on the 224 grid.
    private func strokes(of tokens: [Int]) -> [[CGPoint]] {
        let n = 225
        let ink = tokens.filter { $0 >= ink0 && $0 < ink0 + 2 * n + 1 }.map { $0 - ink0 }
        var all: [[CGPoint]] = []
        var cur: [CGPoint] = []
        var i = 0
        while i < ink.count {
            let t = ink[i]
            if t == 2 * n {
                if !cur.isEmpty { all.append(cur) }
                cur = []
                i += 1
            } else if i + 1 < ink.count, ink[i + 1] != 2 * n {
                let x = t, y = ink[i + 1] - n
                if (0..<n).contains(x), (0..<n).contains(y) { cur.append(CGPoint(x: x, y: y)) }
                i += 2
            } else {
                i += 1
            }
        }
        if !cur.isEmpty { all.append(cur) }
        return all
    }

    /// The model sometimes falls into a short cycle at the end of a word instead of stopping.
    static func isLooping(_ out: [Int], window: Int = 48) -> Bool {
        guard out.count >= 2 * window else { return false }
        let tail = Array(out.suffix(window))
        return (1...12).contains { p in Array(tail[p...]) == Array(tail[..<(window - p)]) }
    }

    /// Drops the repeated tail, keeping one copy of the cycle.
    static func trimLoop(_ out: [Int]) -> [Int] {
        var end = out.count
        for p in 1...12 {
            var e = out.count
            while e - 2 * p >= 0, Array(out[(e - p)..<e]) == Array(out[(e - 2 * p)..<(e - p)]) { e -= p }
            end = min(end, e)
        }
        return Array(out[..<end])
    }

    static func argmax(_ a: MLMultiArray) -> Int {
        let n = a.count
        var best = 0
        var bestValue = -Float.infinity
        switch a.dataType {
        case .float16:
            a.withUnsafeBufferPointer(ofType: Float16.self) { p in
                for i in 0..<n where Float(p[i]) > bestValue { bestValue = Float(p[i]); best = i }
            }
        default:
            a.withUnsafeBufferPointer(ofType: Float.self) { p in
                for i in 0..<n where p[i] > bestValue { bestValue = p[i]; best = i }
            }
        }
        return best
    }

    // MARK: - Image

    struct Fit {
        let scale: CGFloat, dx: CGFloat, dy: CGFloat, height: CGFloat
        /// From the 224 grid (origin top-left) back to the caller's image (origin top-left).
        func toImage(_ p: CGPoint) -> CGPoint { CGPoint(x: (p.x - dx) / scale, y: (p.y - dy) / scale) }
    }

    /// Fits the image inside a white 224×224 square (aspect kept, centred). Returns RGBA bytes.
    /// `margin` adds a border of that fraction of the width/height on each side, filled with the
    /// photo's own background colour (the median of its edge pixels). Tight crops trace much
    /// better with ~0.25: the model was trained on words with space around them.
    static func fitted(_ image: CGImage, margin: CGFloat = 0) throws -> ([UInt8], Fit) {
        let s = side
        let w = CGFloat(image.width), h = CGFloat(image.height)
        let bw = w * (1 + 2 * margin), bh = h * (1 + 2 * margin)
        let r = min(CGFloat(s) / bw, CGFloat(s) / bh)
        let nw = max(1, Int(w * r)), nh = max(1, Int(h * r))
        let dx = CGFloat((s - nw) / 2), dy = CGFloat((s - nh) / 2)
        let boxW = max(nw, Int(bw * r)), boxH = max(nh, Int(bh * r))
        let box = CGRect(x: (s - boxW) / 2, y: (s - boxH) / 2, width: boxW, height: boxH)
        var bytes = [UInt8](repeating: 255, count: s * s * 4)
        let ok = bytes.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: s, height: s, bitsPerComponent: 8,
                                      bytesPerRow: s * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: s, height: s))
            ctx.interpolationQuality = .high
            // CGContext's origin is bottom-left; the model's grid is top-left (the box is centred,
            // so only the image rect needs flipping).
            let rect = CGRect(x: dx, y: CGFloat(s) - dy - CGFloat(nh), width: CGFloat(nw), height: CGFloat(nh))
            ctx.draw(image, in: rect)
            if margin > 0 {
                let bg = edgeMedian(buf.bindMemory(to: UInt8.self), x0: Int(dx), y0: Int(dy), w: nw, h: nh)
                ctx.setFillColor(CGColor(red: bg[0], green: bg[1], blue: bg[2], alpha: 1))
                ctx.fill(box)
                ctx.draw(image, in: rect)
            }
            return true
        }
        guard ok else { throw InkSightError.badImage }
        return (bytes, Fit(scale: r, dx: dx, dy: dy, height: h))
    }

    /// Per-channel median of the pixels along the edge of the drawn image (rows are top-down in memory).
    static func edgeMedian(_ p: UnsafeMutableBufferPointer<UInt8>, x0: Int, y0: Int, w: Int, h: Int) -> [CGFloat] {
        var ch: [[UInt8]] = [[], [], []]
        func add(_ x: Int, _ y: Int) {
            let i = (y * side + x) * 4
            for c in 0..<3 { ch[c].append(p[i + c]) }
        }
        for x in x0..<(x0 + w) { add(x, y0); add(x, y0 + h - 1) }
        for y in y0..<(y0 + h) { add(x0, y); add(x0 + w - 1, y) }
        return ch.map { CGFloat($0.sorted()[$0.count / 2]) / 255 }
    }

    /// RGBA bytes -> [1,3,224,224] Float16 in [-1, 1].
    static func imageArray(_ rgba: [UInt8]) throws -> MLMultiArray {
        let s = side
        let a = try MLMultiArray(shape: [1, 3, NSNumber(value: s), NSNumber(value: s)], dataType: .float16)
        a.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in
            for c in 0..<3 {
                for i in 0..<(s * s) {
                    p[c * s * s + i] = Float16(Float(rgba[i * 4 + c]) / 127.5 - 1)
                }
            }
        }
        return a
    }
}
