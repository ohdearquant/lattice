import XCTest
@testable import Lattice

final class TrainingTests: XCTestCase {
    private let fm = FileManager.default

    private func fixture() throws -> (URL, URL, TrainConfig) {
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let input = root.appendingPathComponent("local Qwen", isDirectory: true)
        let data = root.appendingPathComponent("examples", isDirectory: true)
        for dir in [input, data] { try fm.createDirectory(at: dir, withIntermediateDirectories: true) }
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        let model = #"{"text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24}}"#
        try Data(model.utf8).write(to: input.appendingPathComponent("config.json"))
        try Data([1]).write(to: input.appendingPathComponent("model.safetensors"))
        try Data("{}".utf8).write(to: input.appendingPathComponent("tokenizer.json"))
        try Data(#"{"prompt":"P","completion":"C"}"#.utf8).write(to: data.appendingPathComponent("train.jsonl"))
        return (root, input, TrainConfig(dataDir: data))
    }

    private func writeAdapter(_ file: URL, rank: Int = 8, length: Int = 8) throws {
        let header = #"{"__metadata__":{"rank":"\#(rank)","alpha":"16"},"lora_A":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#
        var bytes = withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { Data($0) }
        bytes.append(contentsOf: header.utf8)
        bytes.append(Data(repeating: 0, count: length))
        try bytes.write(to: file)
    }

    func testDefaultArgumentsAndValidationOptIn() throws {
        let (root, model, initial) = try fixture()
        let data = try XCTUnwrap(initial.dataDir)
        let start = try initial.prepare(model: model, support: root)
        XCTAssertEqual(start.args, [
            "--model-dir", model.path, "--data-dir", data.path,
            "--first-layer", "19", "--steps", "25", "--lr", "0.001", "--rank", "8", "--alpha", "16.0",
            "--seq-len", "64", "--max-train", "3", "--max-valid", "0", "--log-every", "5",
            "--gdn-modules", "served", "--save", start.file.path
        ])
        var config = initial
        config.hasValidation = true
        config.scoreAll = false
        config.maxValid = "7"
        XCTAssertThrowsError(try config.prepare(model: model, support: root))
        try Data([1]).write(to: data.appendingPathComponent("valid.jsonl"))
        let next = try config.prepare(model: model, support: root)
        XCTAssertNotEqual(start.file, next.file)
        XCTAssertEqual(next.args.last, "--no-train-score")
        XCTAssertTrue(next.args.contains("7"))
        XCTAssertFalse(next.args.contains("--json"))
        XCTAssertFalse(next.file.path.hasPrefix(model.path + "/"))
    }

    func testInvalidCountsNeverCreateOutput() throws {
        let (root, model, initial) = try fixture()
        var config = initial
        for count in ["", "-1", "0", "100001", "3.5", "1e3"] {
            config.maxTrain = count
            XCTAssertThrowsError(try config.prepare(model: model, support: root))
        }
        config.maxTrain = "100000"
        config.hasValidation = true
        config.maxValid = "0"
        config.logEvery = "1001"
        XCTAssertThrowsError(try config.prepare(model: model, support: root))
        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("Adapters").path))
        config.logEvery = "1"
        XCTAssertNoThrow(try config.prepare(model: model, support: root))
    }

    func testRefuseMissingDataOtherModelsAndQuantizedCopies() throws {
        let (root, model, config) = try fixture()
        XCTAssertThrowsError(try TrainConfig(dataDir: root).prepare(model: model, support: root))
        let path = model.appendingPathComponent("config.json")
        for (type, layers) in [("qwen3_5", 23), ("qwen3_5", 32), ("bert", 24)] {
            let body = #"{"model_type":"\#(type)","num_hidden_layers":\#(layers)}"#
            try Data(body.utf8).write(to: path)
            XCTAssertThrowsError(try config.prepare(model: model, support: root))
        }
        try Data(#"{"model_type":"qwen3_5","num_hidden_layers":24}"#.utf8).write(to: path)
        XCTAssertEqual(LatticeBridge.inspectModelDir(model)?.canTrain, true)
        try Data([2]).write(to: model.appendingPathComponent("weight.q4"))
        XCTAssertEqual(LatticeBridge.inspectModelDir(model)?.canTrain, true)
        let mixedSupport = root.appendingPathComponent("mixed", isDirectory: true)
        XCTAssertNoThrow(try config.prepare(model: model, support: mixedSupport))
        try fm.removeItem(at: model.appendingPathComponent("model.safetensors"))
        XCTAssertNotEqual(LatticeBridge.inspectModelDir(model)?.canTrain, true)
        XCTAssertThrowsError(try config.prepare(model: model, support: root))
    }

    func testFailureCancellationAndMismatchNeverPublish() throws {
        let (root, model, config) = try fixture()
        for test in ["exit", "receipt", "absent", "truncated", "wrong rank", "link"] {
            let file = try config.prepare(model: model, support: root).file
            if test == "link" {
                try fm.createSymbolicLink(at: file, withDestinationURL: model.appendingPathComponent("model.safetensors"))
            } else if test != "absent" {
                try writeAdapter(file, rank: test == "wrong rank" ? 4 : 8, length: test == "truncated" ? 7 : 8)
            }
            if test == "exit" {
                XCTAssertNil(try config.finish(file, success: false, receipt: file.path))
            } else {
                XCTAssertThrowsError(try config.finish(file, success: true, receipt: test == "receipt" ? "other" : file.path))
            }
            XCTAssertFalse(fm.fileExists(atPath: file.deletingLastPathComponent().path))
            XCTAssertTrue(LatticeBridge.trainedAdapters(model: model.lastPathComponent, support: root).isEmpty)
        }
    }

    func testNeverReplaceAnExistingAdapter() throws {
        let (root, model, config) = try fixture()
        let file = try config.prepare(model: model, support: root).file
        try writeAdapter(file)
        let path = file.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(file.lastPathComponent)
        try Data([42]).write(to: path)
        XCTAssertThrowsError(try config.finish(file, success: true, receipt: file.path))
        XCTAssertEqual(try Data(contentsOf: path), Data([42]))
    }

    @MainActor
    func testReceiptOnlyPublishesAfterExitAndForExactBase() async throws {
        let (root, model, config) = try fixture()
        let file = try config.prepare(model: model, support: root).file
        try writeAdapter(file)
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: model.lastPathComponent)
        run.train = config
        run.trainFile = file
        XCTAssertTrue(store.begin(run))
        let receipt = "saved adapter (1 GQA slots, 2 GDN slots, rank 8) → \(file.path)"
        for line in ["step 0 train NLL: 2.0  held-out NLL: 1.6", "step 25 train NLL: 1.5  held-out NLL: 1.9", receipt] {
            store.consume(try XCTUnwrap(LatticeEventParser.parse(line: line)), into: run)
        }
        XCTAssertNil(run.savedAdapterPath)
        XCTAssertTrue(LatticeBridge.trainedAdapters(model: run.modelName, support: root).isEmpty)
        let recorded = expectation(description: "Adapter committed and history updated")
        run.onComplete = { _ in recorded.fulfill() }
        store.finish(run, code: 0)
        await fulfillment(of: [recorded], timeout: 5)
        let path = try XCTUnwrap(run.savedAdapterPath)
        XCTAssertEqual(run.status, .done)
        XCTAssertEqual(store.runs.first?.adapterPath, path)
        XCTAssertEqual(store.runs.first?.lastLoss, 1.5)
        XCTAssertEqual(run.baseNLL, 2)
        XCTAssertEqual(store.runs.first?.bestVal, 1.9)
        let saved = LatticeBridge.trainedAdapters(model: run.modelName, support: root)
        var other = try XCTUnwrap(LatticeBridge.inspectModelDir(model))
        let base = other
        other.name = "another"
        let mapped = LatticeBridge.associateAdapters(saved, into: [base, other])
        let found = try XCTUnwrap(mapped[0].adapters.first?.weightFile)
        XCTAssertEqual(found.lastPathComponent, file.lastPathComponent)
        let source = try fm.attributesOfItem(atPath: path)
        let discovered = try fm.attributesOfItem(atPath: found.path)
        for key in [FileAttributeKey.systemNumber, .systemFileNumber] {
            XCTAssertEqual(try XCTUnwrap(source[key] as? NSNumber), discovered[key] as? NSNumber)
        }
        XCTAssertEqual(mapped[0].adapters.first?.rank, 8)
        XCTAssertTrue(mapped[1].adapters.isEmpty)
    }

    @MainActor
    func testStopStillDiscardsAnAcknowledgedFileOnZeroExit() async throws {
        let (root, model, config) = try fixture()
        let file = try config.prepare(model: model, support: root).file
        try writeAdapter(file)
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: model.lastPathComponent)
        run.train = config
        run.trainFile = file
        run.adapterReceipt = file.path
        XCTAssertTrue(store.begin(run))
        store.stopJob()
        let recorded = expectation(description: "Cancelled")
        run.onComplete = { _ in recorded.fulfill() }
        store.finish(run, code: 0)
        await fulfillment(of: [recorded], timeout: 5)
        XCTAssertEqual(run.status, .failed)
        XCTAssertNil(store.runs.first?.adapterPath)
        XCTAssertTrue(LatticeBridge.trainedAdapters(model: run.modelName, support: root).isEmpty)
        XCTAssertFalse(fm.fileExists(atPath: file.path))
    }

    @MainActor
    func testSampleScoringPreservesMissingMeansAndLatestStep() throws {
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: "fixture")
        for line in ["step 0  (train scoring off)", "step 0  held-out NLL: 4.25  (train scoring off)",
                     "step  5  sample 1 NLL: 3.1", "step 10  sample 0 NLL: 1.5  held-out NLL: 3.4"] {
            let event = try XCTUnwrap(LatticeEventParser.parse(line: line))
            guard case .trainStep = event else { return XCTFail(line) }
            store.consume(event, into: run)
        }
        XCTAssertNil(run.baseNLL)
        XCTAssertNil(run.bestVal)
        XCTAssertEqual(run.points.map(\.step), [0, 5, 10])
        XCTAssertEqual(run.points.map(\.sample), [nil, 1, 0])
        XCTAssertEqual(run.points.map(\.loss), [nil, 3.1, 1.5])
        XCTAssertEqual(run.points.map(\.valLoss), [4.25, nil, 3.4])
        let missing = #"{"ev":"train_step","step":1}"#
        XCTAssertEqual(LatticeEventParser.parse(line: "@@lattice " + missing), .unknown(missing))
        for invalid in ["step 2 train NLL: 1.0bad", "step 1 train NLL: NaN", "step 2 sample 3 NLL: 2.1 held-out NLL: inf"] {
            XCTAssertEqual(LatticeEventParser.parse(line: invalid), .status(invalid))
        }
    }
}
