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

    private func writeAdapter(_ file: URL, rank: Int = 8, alpha: Int = 16, length: Int = 8) throws {
        let header = #"{"__metadata__":{"rank":"\#(rank)","alpha":"\#(alpha)"},"lora_A":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#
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
        let record = try XCTUnwrap(store.runs.first)
        XCTAssertEqual(record.trainingChange, LossChange(2, 1.5))
        XCTAssertEqual(record.heldOutChange, LossChange(1.6, 1.9))
        let archive = try JSONEncoder().encode(record)
        XCTAssertEqual(try JSONDecoder().decode(RunRecord.self, from: archive), record)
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
    private static func syntheticSampleChart() throws -> TrainTab {
        let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Fixtures/synthetic-sample-loss.txt")
        let lines = try String(contentsOf: file, encoding: .utf8)
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: "Synthetic · Qwen3.5 0.8B")
        var config = TrainConfig(hasValidation: true).microLoRA
        config.scoreAll = false
        run.train = config
        for line in lines.split(separator: "\n") {
            store.consume(try XCTUnwrap(LatticeEventParser.parse(line: String(line))), into: run)
        }
        store.liveRun = run
        store.lastTrain = run
        return TrainTab(store: store)
    }

    @MainActor
    func testSampleChartKeepsEachExampleSeparateFromTheHeldOutMean() throws {
        let tab = try Self.syntheticSampleChart()
        let points = try XCTUnwrap(tab.store.lastTrain).points
        let marks: [StripSeries.Mark?] = [
            nil, .dot(sample: 0, value: 4.375), .dot(sample: 1, value: 3.25),
            .dot(sample: 2, value: 5.375), .dot(sample: 0, value: 3.25), .dot(sample: 1, value: 2.875)
        ]
        XCTAssertEqual(points.map(\.step), [0, 1, 2, 3, 4, 5])
        XCTAssertEqual(points.map { StripSeries.loss.mark(for: $0) }, marks)
        XCTAssertEqual(points.map(\.valLoss), [5.125, 4.625, 4.5, 4.875, 5, 5.625])
        let selected = try XCTUnwrap(TrainTab.selection(4, in: points).point)
        XCTAssertEqual(selected.step, 4)
        XCTAssertEqual(selected.sample, 0)
        XCTAssertEqual(TrainTab.selection(nil, in: points).point?.sample, 1)
    }

    func testSampleIndexOnlyAffectsTrainingLoss() {
        let sample = TrainPoint(step: 1, loss: 4, sample: 0, valLoss: 3, gradNorm: 2)
        XCTAssertEqual(StripSeries.valLoss.mark(for: sample), .curve(3))
        XCTAssertEqual(StripSeries.gradNorm.mark(for: sample), .curve(2))
        for held in [nil, 3.0] as [Double?] {
            let mean = TrainPoint(step: 1, loss: 4, valLoss: held)
            XCTAssertEqual(StripSeries.loss.mark(for: mean), .curve(4))
        }
        XCTAssertEqual(StripSeries.loss.mark(for: TrainPoint(step: 1, loss: 4, sample: 0)), .dot(sample: 0, value: 4))
        XCTAssertNil(StripSeries.loss.mark(for: TrainPoint(step: 0, sample: 0)))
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

    func testDeskLabelsPreservesExistingFilesAndKeepsManualSelectionAvailable() throws {
        let (root, _, initial) = try fixture()
        let folder = root.appendingPathComponent("DeskLabels", isDirectory: true)
        let train = folder.appendingPathComponent("train.jsonl")
        let valid = folder.appendingPathComponent("valid.jsonl")
        let mine = Data("my data".utf8)
        XCTAssertNil(TrainConfig.examples(nil, support: nil))
        try fm.createDirectory(at: folder, withIntermediateDirectories: false)
        try mine.write(to: train)
        XCTAssertNil(TrainConfig.examples(nil, support: root))
        XCTAssertFalse(fm.fileExists(atPath: valid.path))
        try mine.write(to: valid)
        XCTAssertNil(TrainConfig.examples(nil, support: root))
        XCTAssertEqual(try Data(contentsOf: train), mine)
        XCTAssertEqual(try Data(contentsOf: valid), mine)
        let manual = try XCTUnwrap(TrainConfig.examples(initial.dataDir, support: nil))
        XCTAssertFalse(manual.sample || manual.validation)
        XCTAssertEqual(manual.folder, initial.dataDir)
    }

    func testSelectingExamplesOnlyChangesTheDataAndRechecksBothFiles() throws {
        let (root, model, _) = try fixture()
        let folder = root.appendingPathComponent("DeskLabels", isDirectory: true)
        var config = TrainConfig(steps: 15, rank: 4, maxValid: "0", scoreAll: false)
        let original = config
        config.useExamples(try XCTUnwrap(TrainConfig.examples(nil, support: root)))
        var expected = original
        expected.dataDir = folder
        expected.hasValidation = true
        expected.usingSample = true
        XCTAssertEqual(config, expected)
        XCTAssertEqual(config.microLoRA.dataDir, folder)
        XCTAssertTrue(config.microLoRA.usingSample && config.microLoRA.defaults.usingSample)
        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("Adapters").path))
        let launch = try config.prepare(model: model, support: root)
        XCTAssertTrue(launch.args.contains(folder.path))
        XCTAssertFalse(launch.file.path.hasPrefix(folder.path + "/"))
        let valid = folder.appendingPathComponent("valid.jsonl")
        let saved = try Data(contentsOf: valid)
        try (saved + Data([10])).write(to: valid)
        XCTAssertThrowsError(try config.prepare(model: model, support: root))
        XCTAssertNil(TrainConfig.examples(nil, support: root))
        XCTAssertEqual(try Data(contentsOf: valid), saved + Data([10]))
        try saved.write(to: valid)
        try fm.removeItem(at: folder.appendingPathComponent("train.jsonl"))
        XCTAssertThrowsError(try config.prepare(model: model, support: root))
        config.useExamples(nil)
        XCTAssertEqual(config, original)
    }

    func testDeskLabelsHasDistinctTrainingAndHeldOutPrompts() throws {
        let (root, _, _) = try fixture()
        let folder = try XCTUnwrap(TrainConfig.examples(nil, support: root)).folder
        XCTAssertEqual(TrainConfig.examples(nil, support: root)?.folder, folder)
        var prompts = Set<String>()
        for (file, count) in [("train.jsonl", 15), ("valid.jsonl", 6)] {
            let text = try String(contentsOf: folder.appendingPathComponent(file), encoding: .utf8)
            let lines = text.split(separator: "\n")
            XCTAssertEqual(lines.count, count)
            var labels: [String] = []
            for line in lines {
                let row = try JSONDecoder().decode([String: String].self, from: Data(line.utf8))
                XCTAssertEqual(row.count, 2)
                XCTAssertTrue(prompts.insert(try XCTUnwrap(row["prompt"])).inserted)
                labels.append(try XCTUnwrap(row["completion"]))
            }
            XCTAssertEqual(Set(labels.prefix(3)), [" X", " Q", " Z"])
            for label in [" X", " Q", " Z"] { XCTAssertEqual(labels.filter { $0 == label }.count, count / 3) }
        }
    }

    func testMicroPresetAndRestoreKeepTheFolderAndValidationChoice() throws {
        let (root, model, initial) = try fixture()
        let data = try XCTUnwrap(initial.dataDir)
        var custom = initial
        custom.lr = 0.005
        custom.seqLen = 512
        custom.maxValid = "0"
        custom.maxTrain = "41"
        custom.scoreAll = false
        let noValidation = custom.microLoRA
        XCTAssertEqual(noValidation.defaults, initial)
        XCTAssertEqual(noValidation.steps, 5)
        XCTAssertEqual(noValidation.rank, 2)
        XCTAssertTrue(noValidation.summary.contains("Micro-LoRA"))
        let first = try noValidation.prepare(model: model, support: root)
        let flag = try XCTUnwrap(first.args.firstIndex(of: "--max-valid"))
        XCTAssertEqual(first.args.dropFirst(flag + 1).first, "0")
        XCTAssertNil(try noValidation.finish(first.file, success: false, receipt: nil))
        try Data([1]).write(to: data.appendingPathComponent("valid.jsonl"))
        custom.hasValidation = true
        var preset = custom.microLoRA
        XCTAssertEqual(preset.defaults, TrainConfig(dataDir: data, hasValidation: true))
        let run = try preset.prepare(model: model, support: root)
        XCTAssertEqual(run.args, [
            "--model-dir", model.path, "--data-dir", data.path,
            "--first-layer", "22", "--steps", "5", "--lr", "0.001", "--rank", "2", "--alpha", "4.0",
            "--seq-len", "64", "--max-train", "3", "--max-valid", "3", "--log-every", "1",
            "--gdn-modules", "served", "--save", run.file.path
        ])
        try writeAdapter(run.file, rank: 2, alpha: 4)
        let path = try XCTUnwrap(preset.finish(run.file, success: true, receipt: run.file.path))
        var base = try XCTUnwrap(LatticeBridge.inspectModelDir(model))
        base.adapters = LatticeBridge.trainedAdapters(model: base.name, support: root.resolvingSymlinksInPath())
        let saved = try XCTUnwrap(base.savedAdapter(at: path))
        XCTAssertEqual(saved.rank, 2)
        XCTAssertEqual(saved.alpha, 4)
        preset.steps += 1
        XCTAssertFalse(preset.summary.contains("Micro-LoRA"))
        XCTAssertEqual(custom.steps, 25)
    }

    @MainActor
    func testCompareOnlyCompletedMeansFromThisRun() throws {
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: "local")
        run.train = TrainConfig(hasValidation: true).microLoRA
        func score(_ line: String) throws {
            store.consume(try XCTUnwrap(LatticeEventParser.parse(line: line)), into: run)
        }
        try score("step 0 train NLL: 4.125 held-out NLL: 5.125")
        try score("step 2 train NLL: 3 held-out NLL: 3.5")
        run.status = .done
        XCTAssertNil(run.trainingChange)
        XCTAssertNil(run.heldOutChange)
        run.status = .running
        try score("step 5 train NLL: 2.5 held-out NLL: 5.625")
        XCTAssertNil(run.trainingChange)
        run.status = .done
        store.consume(.trainDone(.init(base_nll: 9, final_nll: 8, best_val: 3.5)), into: run)
        XCTAssertEqual(run.baseNLL, 9)
        XCTAssertEqual(run.trainingChange?.delta, -1.625)
        XCTAssertEqual(run.heldOutChange?.delta, 0.5)
        run.status = .failed
        XCTAssertNil(run.trainingChange)
        XCTAssertNil(run.heldOutChange)
        run.status = .done
        run.train?.scoreAll = false
        XCTAssertNil(run.trainingChange)
        XCTAssertEqual(run.heldOutChange?.delta, 0.5)
        run.train?.scoreAll = true
        XCTAssertEqual(run.bestVal, 3.5)
        XCTAssertEqual(run.heldOutChange?.after, 5.625)
        try score("step 5 sample 0 NLL: 2.25 held-out NLL: 4.625")
        XCTAssertNil(run.trainingChange)
        XCTAssertEqual(run.heldOutChange?.delta, -0.5)
        run.cancelled = true
        XCTAssertNil(run.heldOutChange)
        run.cancelled = false
        try score("step 5 train NLL: 1")
        XCTAssertEqual(run.trainingChange, LossChange(4.125, 1))
        XCTAssertNil(run.heldOutChange)
        let next = LiveRun(kind: .train, modelName: run.modelName)
        next.train = run.train
        next.status = .done
        store.consume(try XCTUnwrap(LatticeEventParser.parse(line: "step 5 train NLL: 1 held-out NLL: 2")), into: next)
        store.consume(.trainDone(.init(base_nll: 9, final_nll: 1, best_val: 2)), into: next)
        XCTAssertNil(next.trainingChange)
        XCTAssertNil(next.heldOutChange)
        let sample = LiveRun(kind: .train, modelName: run.modelName)
        sample.train = run.train
        for line in ["step 0 sample 1 NLL: 1.5", "step 5 train NLL: 1.25"] {
            store.consume(try XCTUnwrap(LatticeEventParser.parse(line: line)), into: sample)
        }
        sample.status = .done
        XCTAssertNil(sample.trainingChange)
        XCTAssertNil(LossChange(.infinity, 1))
        XCTAssertNil(LossChange(2, .nan))
        XCTAssertNil(LossChange(-Double.greatestFiniteMagnitude, .greatestFiniteMagnitude))
    }

    @MainActor
    func testScrubFollowsLatestOnceTheSelectedStepLeavesTheChart() {
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: "fixture")
        var scrub: Int? = nil
        for step in 0...523 {
            store.consume(.trainStep(.init(step: step, loss: Double(step))), into: run)
            if step == 12 { scrub = 10 }
            let selection = TrainTab.selection(scrub, in: run.points)
            scrub = selection.scrub
            if step >= 521 {
                XCTAssertEqual(scrub, step == 521 ? 10 : nil)
                XCTAssertEqual(selection.point?.step, step == 521 ? 10 : step)
            }
        }
    }

    @MainActor
    func testLongRunRetainsBaselineBeyondChartWindowAndReadsLegacyRecords() throws {
        let legacy = #"{"id":"id","kind":"LoRA","model":"Qwen","status":"done","startedAt":0,"lastLoss":1.25,"bestVal":1.75}"#
        let record = try JSONDecoder().decode(RunRecord.self, from: Data(legacy.utf8))
        XCTAssertEqual(record.lastLoss, 1.25)
        XCTAssertNil(record.trainingChange)
        XCTAssertNil(record.heldOutChange)
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .train, modelName: "local")
        run.train = TrainConfig(hasValidation: true, steps: 1000, scoreAll: false)
        for i in 0...1000 {
            let event = LatticeEvent.trainStep(.init(step: i, loss: nil, val_loss: i == 0 ? 4.75 : 3.75))
            store.consume(event, into: run)
        }
        run.status = .done
        XCTAssertEqual(run.points.count, 512)
        XCTAssertNil(run.trainingChange)
        XCTAssertEqual(run.heldOutChange?.delta, -1)
    }

    private func historyDirectory() throws -> URL {
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: dir) }
        return dir
    }

    @MainActor
    func testMissingHistoryStartsEmptyAndReopensWithISODates() throws {
        let root = try historyDirectory()
        for folder in [root, root.appendingPathComponent("new")] {
            let store = AppStore(historyFolder: folder)
            XCTAssertTrue(store.runs.isEmpty && store.measuredPPL.isEmpty && store.historyNotices.isEmpty)
            let run = LiveRun(kind: .train, modelName: "new")
            run.startedAt = Date(timeIntervalSince1970: 0)
            store.finish(run, code: 0)
            store.measuredPPL["new"] = MeasuredPPL(modelID: "new", bf16: 1.5)
            store.persistPPLArchive()
            let json = try String(contentsOf: folder.appendingPathComponent("runs.json"), encoding: .utf8)
            XCTAssertTrue(json.contains("1970-01-01T00:00:00Z"))
            let restored = AppStore(historyFolder: folder)
            XCTAssertEqual(restored.runs, store.runs)
            XCTAssertEqual(restored.measuredPPL, store.measuredPPL)
            XCTAssertTrue(restored.historyNotices.isEmpty)
        }
    }

    @MainActor
    func testOneUnreadableRecordBlocksOnlyRunWritesUntilQuit() throws {
        let folder = try historyDirectory()
        let url = folder.appendingPathComponent("runs.json")
        let first = #"{"id":"a","kind":"LoRA","model":"old","status":"done","startedAt":"2026-01-01T12:00:00Z"}"#
        let data = Data("[\(first),{\"id\":\"incomplete\"}]".utf8)
        try data.write(to: url)
        let store = AppStore(historyFolder: folder)
        XCTAssertTrue(store.runs.isEmpty)
        XCTAssertEqual(store.historyNotices.count, 1)
        let notice = try XCTUnwrap(store.historyNotices.first)
        XCTAssertTrue(notice.contains("runs.json") && notice.contains("New run records") && notice.contains("quit"))
        for name in ["one", "two"] {
            store.finish(LiveRun(kind: .embed, modelName: name), code: 1)
            XCTAssertEqual(try Data(contentsOf: url), data)
        }
        XCTAssertEqual(store.runs.map(\.model), ["two", "one"])
        store.measuredPPL["one"] = MeasuredPPL(modelID: "one", quant: 1.75)
        store.persistPPLArchive()
        let reopened = AppStore(historyFolder: folder)
        XCTAssertEqual(reopened.measuredPPL, store.measuredPPL)
        XCTAssertEqual(reopened.historyNotices, [notice])
    }

    @MainActor
    func testBrokenPerplexityFileLeavesRunComparisonsWritable() throws {
        let folder = try historyDirectory()
        let bad = folder.appendingPathComponent("ppl.json")
        let original = Data("invalid".utf8)
        try original.write(to: bad)
        let records = #"[{"id":"a","kind":"LoRA","model":"old","status":"done","startedAt":"2026-01-01T12:00:00Z","trainingChange":{"before":2,"after":1}}]"#
        try Data(records.utf8).write(to: folder.appendingPathComponent("runs.json"))
        let store = AppStore(historyFolder: folder)
        XCTAssertEqual(store.historyNotices.count, 1)
        XCTAssertTrue(try XCTUnwrap(store.historyNotices.first).contains("New perplexity measurements"))
        store.measuredPPL["old"] = MeasuredPPL(modelID: "old")
        store.persistPPLArchive()
        store.finish(LiveRun(kind: .train, modelName: "next"), code: 0)
        let reopened = AppStore(historyFolder: folder)
        XCTAssertEqual(reopened.runs.map(\.model), ["next", "old"])
        XCTAssertEqual(reopened.runs.last?.trainingChange?.delta, -1)
        XCTAssertEqual(try Data(contentsOf: bad), original)
    }

    @MainActor
    func testUnreadableHistoryPathsStayInPlace() throws {
        let folder = try historyDirectory()
        let link = folder.appendingPathComponent("runs.json")
        let directory = folder.appendingPathComponent("ppl.json")
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "missing")
        try fm.createDirectory(at: directory, withIntermediateDirectories: false)
        let store = AppStore(historyFolder: folder)
        XCTAssertEqual(store.historyNotices.count, 2)
        store.finish(LiveRun(kind: .train, modelName: "local"), code: 0)
        store.persistPPLArchive()
        XCTAssertEqual(try fm.destinationOfSymbolicLink(atPath: link.path), "missing")
        XCTAssertTrue(try fm.contentsOfDirectory(atPath: directory.path).isEmpty)
        XCTAssertEqual(AppStore(historyFolder: nil).historyNotices.count, 2)
    }

    @MainActor
    func testWriteAndEncodingFailuresKeepNewHistoryInMemory() throws {
        let folder = try historyDirectory()
        let preview = AppStore(historyFolder: folder, saveSession: false)
        preview.finish(LiveRun(kind: .train, modelName: "preview"), code: 0)
        preview.persistPPLArchive()
        XCTAssertTrue(try fm.contentsOfDirectory(atPath: folder.path).isEmpty)
        XCTAssertTrue(preview.historyNotices.isEmpty)

        let store = AppStore(historyFolder: folder)
        try fm.createDirectory(at: folder.appendingPathComponent("runs.json"), withIntermediateDirectories: false)
        store.finish(LiveRun(kind: .train, modelName: "local"), code: 0)
        XCTAssertEqual(store.runs.first?.status, .done)
        XCTAssertTrue(try XCTUnwrap(store.historyNotices.first).contains("save runs.json"))
        store.measuredPPL["local"] = MeasuredPPL(modelID: "local", quant: .nan)
        store.persistPPLArchive()
        XCTAssertEqual(store.historyNotices.count, 2)
        XCTAssertFalse(fm.fileExists(atPath: folder.appendingPathComponent("ppl.json").path))
    }
}
