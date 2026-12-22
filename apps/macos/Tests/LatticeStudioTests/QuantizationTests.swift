import XCTest
@testable import Lattice

final class QuantizationTests: XCTestCase {
    private let fm = FileManager.default

    private func source() throws -> URL {
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let input = root.appendingPathComponent("tiny model", isDirectory: true)
        try fm.createDirectory(at: input, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        try Data("{}".utf8).write(to: input.appendingPathComponent("config.json"))
        try Data([1, 2, 3]).write(to: input.appendingPathComponent("model.safetensors"))
        return input
    }

    private func write(_ config: QuantConfig, manifest: String) throws {
        for (name, text) in [("quantize_index.json", manifest), ("config.json", "{}"), ("w.q4", "q"), ("n.f32", "norm")] {
            try Data(text.utf8).write(to: config.staging.appendingPathComponent(name))
        }
    }

    private let tensors = """
        [{"name":"norm","file":"n.f32","shape":[2],"numel":2,"quantized":false},
         {"name":"projection","file":"w.q4","shape":[2,32],"numel":64,"quantized":true}]
        """
    private var recorded: String {
        """
        {"quarot_seed":18446744073709551615,"tensors":\(tensors),
         "promotion":{"state":"promoted","reason":"measured","ppl_gate":{
         "unrotated_ppl":8,"quarot_ppl":8.25,"delta":0.25,"delta_threshold":0.5}}}
        """
    }

    private func inspect(_ text: String, in dir: URL) throws -> Q4Quality {
        let index = dir.appendingPathComponent("quantize_index.json")
        let bytes = Data(text.utf8)
        try bytes.write(to: index)
        let quality = Q4Quality.read(in: dir)
        XCTAssertEqual(try Data(contentsOf: index), bytes)
        return quality
    }

    func testRecordedQuaRotUsesStrictThresholdAndReloadsTheSameFolder() throws {
        let dir = try source()
        let scores = Q4Quality.Comparison(unrotatedPpl: 8, quarotPpl: 8.25, delta: 0.25, deltaThreshold: 0.5)
        XCTAssertEqual(try inspect(recorded, in: dir), .measured(scores))
        XCTAssertTrue(scores.passed)
        XCTAssertTrue(scores.changeSummary.contains("+"))
        let tie = recorded.replacingOccurrences(of: "0.5", with: "0.25")
        XCTAssertEqual(try inspect(tie, in: dir), .unavailable)
        let rejected = tie.replacingOccurrences(of: "promoted", with: "rejected")
        guard case let .measured(limit) = try inspect(rejected, in: dir) else { return XCTFail("Missing result") }
        XCTAssertFalse(limit.passed)
        let lower = recorded.replacingOccurrences(of: "8.25", with: "7.75")
            .replacingOccurrences(of: "0.25", with: "-0.25").replacingOccurrences(of: "0.5", with: "-0.125")
        XCTAssertEqual(try inspect(lower, in: dir),
                       .measured(.init(unrotatedPpl: 8, quarotPpl: 7.75, delta: -0.25, deltaThreshold: -0.125)))
    }

    func testInspectDistinguishesPlainQ4UnmeasuredAndUnreadable() throws {
        let dir = try source()
        XCTAssertEqual(Q4Quality.read(in: dir), .unavailable)
        XCTAssertEqual(try inspect(tensors, in: dir), .plain)
        let base = #""quarot_seed":1,"tensors":\#(tensors)"#
        XCTAssertEqual(try inspect("{\(base)}", in: dir), .unmeasured)
        let state = #""promotion":{"state":"unpromoted","reason":"no comparison"}"#
        XCTAssertEqual(try inspect("{\(base),\(state)}", in: dir), .unmeasured)
        for text in ["[]", "{}", "{", #"[{"file":"w.q4"}]"#,
                     "{\(base),\(state.replacingOccurrences(of: "unpromoted", with: "promoted"))}"] {
            XCTAssertEqual(try inspect(text, in: dir), .unavailable)
        }
        let oversized = recorded + String(repeating: " ", count: 8 * 1024 * 1024)
        XCTAssertEqual(try inspect(oversized, in: dir), .unavailable)
    }

    func testInspectRefusesContradictoryOrMalformedRecords() throws {
        let dir = try source()
        for (field, replacement) in [
            ("promoted", "rejected"), ("promoted", "unpromoted"), ("promoted", "unknown"),
            ("0.25", "0.125"), ("0.25", "true"), ("0.5", #""0.5""#), ("0.5", "1e400"),
            ("18446744073709551615", "true"), ("measured", " "), ("w.q4", "w.f32"),
            ("quarot_ppl", "ignored"), ("ppl_gate", "missing"), ("delta_threshold", "deltaThreshold"),
            ("numel", "missing"), ("[2,32]", "[2,0]"), ("[2,32]", "[2,31]"), ("w.q4", "../w.q4")
        ] {
            let bad = recorded.replacingOccurrences(of: field, with: replacement)
            XCTAssertNotEqual(recorded, bad)
            XCTAssertEqual(try inspect(bad, in: dir), .unavailable, field)
        }
    }

    func testInspectDoesNotRoundDistinctScoresOrThresholdToATie() {
        let delta = 8.0.nextUp - 8
        let near = Q4Quality.Comparison(unrotatedPpl: 8, quarotPpl: 8.0.nextUp,
                                        delta: delta, deltaThreshold: delta.nextUp)
        XCTAssertNotEqual(near.scores.0, near.scores.1)
        XCTAssertTrue(near.changeSummary.contains(String(near.deltaThreshold)))
    }

    func testQuaRotEstimateIncludesDryRunsAndBothCatalogModels() {
        XCTAssertNil(QuantMethod.q4.peakMemoryNotice)
        XCTAssertEqual(QuantMethod.quarot.peakMemoryNotice, """
            Estimated peak memory for QuaRot, including dry runs, is about 13 GiB for qwen3.5-0.8b \
            and 29 GiB for qwen3.5-2b. This includes a 10% allowance. \
            Leave extra memory for your system and apps. A dry run still loads weights and checks the rotation.
            """)
    }

    func testDryRunAndRotationSeed() throws {
        let dir = try source()
        let plan = QuantConfig(modelDir: dir, method: .quarot, seed: UInt64.max, dryRun: true)
        XCTAssertEqual(plan.binary.crate, "lattice-serve")
        XCTAssertEqual(plan.outputDir.lastPathComponent, "tiny model-q4-quarot")
        XCTAssertEqual(plan.args, ["--model-dir", dir.path, "--output-dir", plan.outputDir.path,
                                   "--seed", String(UInt64.max), "--dry-run"])
        XCTAssertEqual(try plan.prepare(), 3)
        XCTAssertNil(try plan.finish(success: true))
        XCTAssertFalse(fm.fileExists(atPath: plan.outputDir.path))
        XCTAssertFalse(fm.fileExists(atPath: plan.staging.path))
    }

    func testPublishBothIndexFormatsAndMeasureOnlyIndexedFiles() throws {
        let input = try source()
        for method in [QuantMethod.q4, .quarot] {
            let config = QuantConfig(modelDir: input, method: method, seed: 7)
            XCTAssertEqual(config.binary.crate, "lattice-serve")
            XCTAssertEqual(try config.prepare(), 3)
            XCTAssertTrue(config.args.contains(config.staging.path))
            XCTAssertFalse(config.args.contains(config.outputDir.path))
            XCTAssertEqual(config.args.contains("--seed"), method == .quarot)
            try write(config, manifest: method == .q4 ? #"[{"file":"w.q4"}]"# :
                      #"{"quarot_seed":7,"tensors":[{"file":"w.q4"},{"file":"n.f32"}]}"#)
            XCTAssertEqual(try config.finish(success: true), method == .q4 ? 1 : 5)
            XCTAssertEqual(LatticeBridge.weightBytes(in: input), 3)
            XCTAssertThrowsError(try config.prepare())
            XCTAssertFalse(fm.fileExists(atPath: config.staging.path))
        }
    }

    func testRefuseRaceDanglingLinkAndIncompleteOutput() throws {
        let config = QuantConfig(modelDir: try source(), method: .q4)
        let dest = config.outputDir
        try fm.createSymbolicLink(atPath: dest.path, withDestinationPath: "missing")
        XCTAssertThrowsError(try config.prepare())
        try fm.removeItem(at: dest)
        for manifest in ["[]", #"[{"file":"missing.q4"}]"#, #"[{"file":"../bad.q4"}]"#, #"[{"file":"w.q4"},{"file":"w.q4"}]"#] {
            _ = try config.prepare()
            try write(config, manifest: manifest)
            XCTAssertThrowsError(try config.finish(success: true))
            XCTAssertFalse(fm.fileExists(atPath: dest.path))
        }
        _ = try config.prepare()
        try write(config, manifest: #"[{"file":"w.q4"}]"#)
        try fm.createDirectory(at: dest, withIntermediateDirectories: false)
        XCTAssertThrowsError(try config.finish(success: true))
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: dest.path), [])
        XCTAssertFalse(fm.fileExists(atPath: config.staging.path))
    }

    func testCancelOrWrongSeedDiscardsOnlyThisRun() throws {
        let config = QuantConfig(modelDir: try source(), method: .quarot, seed: 31)
        for success in [false, true] {
            _ = try config.prepare()
            try write(config, manifest: #"{"quarot_seed":30,"tensors":[{"file":"w.q4"}]}"#)
            if success { XCTAssertThrowsError(try config.finish(success: true)) }
            else { XCTAssertNil(try config.finish(success: false)) }
            XCTAssertEqual(LatticeBridge.weightBytes(in: config.modelDir), 3)
            XCTAssertFalse(fm.fileExists(atPath: config.staging.path))
            XCTAssertFalse(fm.fileExists(atPath: config.outputDir.path))
        }
    }

    @MainActor
    func testFailedPreparationLeavesExistingStagingAlone() async throws {
        for method in [QuantMethod.q4, .quarot] {
            let config = QuantConfig(modelDir: try source(), method: method)
            try fm.createDirectory(at: config.outputDir, withIntermediateDirectories: false)
            try fm.createDirectory(at: config.staging, withIntermediateDirectories: false)
            let marker = config.staging.appendingPathComponent("keep")
            let bytes = Data("unrelated".utf8)
            try bytes.write(to: marker)

            let store = AppStore(restoringSession: false)
            store.startQuantize(config)
            let run = try XCTUnwrap(store.lastQuant)
            let recorded = expectation(description: "Preparation failure recorded")
            run.onComplete = { _ in recorded.fulfill() }
            await fulfillment(of: [recorded], timeout: 5)

            XCTAssertNil(run.inputBytes)
            XCTAssertNotNil(run.failureReason)
            XCTAssertEqual(store.runs.map(\.status), [.failed])
            XCTAssertEqual(try fm.contentsOfDirectory(atPath: config.outputDir.path), [])
            XCTAssertEqual(try? Data(contentsOf: marker), bytes)
        }
    }

    @MainActor
    func testFailedOrCancelledConversionCleansPreparedStaging() async throws {
        for method in [QuantMethod.q4, .quarot] {
            for cancelled in [false, true] {
                let config = QuantConfig(modelDir: try source(), method: method, seed: 7)
                let store = AppStore(restoringSession: false)
                let run = LiveRun(kind: method == .q4 ? .quantizeQ4 : .quantizeQuaRot,
                                  modelName: config.modelDir.lastPathComponent)
                XCTAssertTrue(store.begin(run))
                run.quant = config
                run.inputBytes = try config.prepare()
                try write(config, manifest: method == .q4 ? #"[{"file":"w.q4"}]"# :
                          #"{"quarot_seed":7,"tensors":[{"file":"w.q4"}]}"#)
                run.cancelled = cancelled
                let recorded = expectation(description: "Conversion failure recorded")
                run.onComplete = { _ in recorded.fulfill() }
                store.finish(run, code: cancelled ? 0 : 1)
                await fulfillment(of: [recorded], timeout: 5)

                XCTAssertEqual(store.runs.map(\.status), [.failed])
                XCTAssertFalse(fm.fileExists(atPath: config.staging.path))
                XCTAssertFalse(fm.fileExists(atPath: config.outputDir.path))
            }
        }
    }

    func testShardsCountOnceAndMissingInputsStopBeforeStaging() throws {
        let dir = try source()
        let index = dir.appendingPathComponent("model.safetensors.index.json")
        try Data(#"{"weight_map":{"a":"model.safetensors","b":"model.safetensors","c":"part.safetensors"}}"#.utf8).write(to: index)
        let plan = QuantConfig(modelDir: dir, method: .q4)
        XCTAssertThrowsError(try plan.prepare())
        XCTAssertFalse(fm.fileExists(atPath: plan.staging.path))
        try Data([0]).write(to: dir.appendingPathComponent("part.safetensors"))
        XCTAssertEqual(LatticeBridge.weightBytes(in: dir), 4)
    }

    func testSummariesAreIsolatedAndRotationDryRunHasNoRatio() throws {
        let a = QuantAccumulator(), b = QuantAccumulator()
        func parse(_ line: String, _ job: QuantAccumulator) -> LatticeEvent? {
            LatticeEventParser.parse(line: line, quant: job)
        }
        _ = parse("Input bytes: 1.25 GB", a)
        _ = parse("Input size: 4.00 GB", b)
        _ = parse("Output bytes: 0.00 GB", a)
        _ = parse("Output size: 1.00 GB", b)
        _ = parse("Compression: N/A (dry run — no bytes written)", a)
        guard case .quantDone(let q4) = parse("Ratio: 4.00x (25.0%)", b),
              case .quantDone(let rot) = parse("Forward-equiv: max_abs=1.032e-12, mean_abs=0 (tol=1e-5, probes=[1])", a)
        else { return XCTFail("missing quantization summary") }
        XCTAssertEqual(q4.before_mb, 4096)
        XCTAssertEqual(q4.ratio, 4)
        XCTAssertEqual(rot.before_mb, 1280)
        XCTAssertNil(rot.ratio)
        XCTAssertEqual(rot.verdict, "PASS")
        XCTAssertEqual(rot.max_abs, 1.032e-12)
    }

    @MainActor
    func testPausedOrFinalizingJobCannotBeDisplaced() {
        let store = AppStore(restoringSession: false)
        let active = LiveRun(kind: .train, modelName: "first")
        active.status = .paused
        XCTAssertTrue(store.begin(active))
        store.startQuantize(QuantConfig(modelDir: fm.temporaryDirectory, method: .q4))
        XCTAssertNil(store.lastQuant)
        active.status = .running
        active.finalizing = true
        XCTAssertFalse(store.begin(LiveRun(kind: .chat, modelName: "other")))
        XCTAssertTrue(store.liveRun === active)
        active.status = .done
        XCTAssertTrue(store.begin(LiveRun(kind: .quantizeQ4, modelName: "second")))
    }
}
