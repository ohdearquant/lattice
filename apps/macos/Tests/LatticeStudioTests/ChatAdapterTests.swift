import XCTest
@testable import Lattice

@MainActor final class ChatAdapterTests: XCTestCase {
    private func fixture() throws -> (AppStore, ModelInfo, AdapterInfo, URL) {
        let fm = FileManager.default
        let base = "qwen3.5-0.8b"
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let directory = root.appendingPathComponent("Adapters").appendingPathComponent(base)
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        let file = directory.appendingPathComponent("Harbor notes.safetensors")
        try Data([1]).write(to: file)
        let adapter = try XCTUnwrap(LatticeBridge.trainedAdapters(model: base, support: root).first)
        let model = ModelInfo(name: base, path: root.appendingPathComponent(base), format: .bf16, dtype: "BF16",
                              sizeBytes: 10, fileCount: 3, hasTokenizer: true, adapters: [adapter], canTrain: true)
        let store = AppStore(restoringSession: false)
        store.models = [model]
        return (store, model, adapter, file)
    }

    func testBaseIsDefaultAndRetryKeepsExactChoiceAndBudget() throws {
        let (store, model, adapter, file) = try fixture()
        let base = store.chatConfig(for: model)
        XCTAssertEqual(base.weightsLabel, "Base")
        XCTAssertEqual(base.modelArgs, ["--model-dir", model.path.path])
        XCTAssertFalse(base.args.contains("--lora"))
        store.chatAdapter = adapter
        var cpu = store.chatConfig(for: model)
        cpu.reasoningBudget = 17
        cpu.prompt = "Next"
        var turn = ChatTurn(prompt: cpu.prompt)
        turn.retryConfig = cpu
        XCTAssertNil(cpu.adapterError(in: store.models))
        XCTAssertEqual(model.savedAdapter(at: file.path), adapter)
        XCTAssertNil(model.savedAdapter(at: model.path.appendingPathComponent(file.lastPathComponent).path))
        XCTAssertEqual(cpu.modelArgs, base.modelArgs + ["--lora", try XCTUnwrap(adapter.weightFile).path])
        XCTAssertTrue(cpu.args.starts(with: cpu.modelArgs))
        store.chatUseGPU = true
        var metal = store.chatConfig(for: model)
        XCTAssertEqual(metal.modelArgs, cpu.modelArgs)
        metal.tokenizerDir = model.path.appendingPathComponent("separate")
        XCTAssertNotEqual(metal.modelArgs, cpu.modelArgs)
        store.chatAdapter = nil
        XCTAssertNotEqual(store.chatConfig(for: model).modelArgs, cpu.modelArgs)
        XCTAssertEqual(turn.retryConfig?.args, cpu.args)
        XCTAssertEqual(turn.retryConfig?.weightsLabel, "LoRA · Harbor notes")
        XCTAssertEqual(turn.retryConfig?.reasoningBudget, 17)
    }

    func testWrongBaseAndUndeclaredPackagesCannotStart() throws {
        let (store, model, adapter, file) = try fixture()
        var other = model
        other.name = "qwen3.5-2b"
        other.path = model.path.deletingLastPathComponent().appendingPathComponent(other.name)
        store.models.append(other)
        store.chatAdapter = adapter
        XCTAssertTrue(other.chatAdapters.isEmpty)
        var unknown = adapter
        unknown.baseModel = nil
        other.adapters = [unknown]
        XCTAssertTrue(other.chatAdapters.isEmpty)
        let config = store.chatConfig(for: other)
        XCTAssertTrue(store.runGenerate(config).failureReason?.contains(file.lastPathComponent) == true)
        store.chatUseGPU = true
        store.warmChatSession(store.chatConfig(for: other))
        XCTAssertTrue(store.chatLoadError?.contains(file.lastPathComponent) == true)
        XCTAssertEqual(store.runChatGPU(store.chatConfig(for: other)).status, .failed)
        XCTAssertFalse(store.isChatModelLoading)
        XCTAssertTrue(store.runs.isEmpty)
    }

    func testPackageBaseIsCheckedAgainBeforeLaunch() throws {
        let (store, original, _, file) = try fixture()
        let dir = file.deletingLastPathComponent()
        let config = dir.appendingPathComponent("adapter_config.json")
        try Data(#"{"base_model_name_or_path":"Qwen/Qwen3.5-0.8B"}"#.utf8).write(to: config)
        let weights = dir.appendingPathComponent("adapter_model.safetensors")
        try Data([1]).write(to: weights)
        let packages = LatticeBridge.discoverAdapterPackages(in: dir.deletingLastPathComponent())
        store.models = LatticeBridge.associateAdapters(packages, into: [original])
        store.chatAdapter = try XCTUnwrap(packages.first)
        let snapshot = store.chatConfig(for: store.models[0])
        XCTAssertNil(snapshot.adapterError(in: store.models))
        try Data(#"{"model":"qwen3.5-2b"}"#.utf8).write(to: config)
        XCTAssertTrue(snapshot.adapterError(in: store.models)?.contains(weights.lastPathComponent) == true)
        try Data(#"{"model":"qwen3.5-2b","base_model_name_or_path":"qwen3.5-0.8b"}"#.utf8).write(to: config)
        XCTAssertNil(LatticeBridge.readMlxAdapterConfig(dir: dir)?.baseModel)
    }

    func testRemovedAdapterRefusesSendAndRetryByFilename() throws {
        let (store, model, adapter, file) = try fixture()
        store.chatAdapter = adapter
        let snapshot = store.chatConfig(for: model)
        try FileManager.default.removeItem(at: file)
        let reason = try XCTUnwrap(snapshot.adapterError(in: store.models))
        XCTAssertTrue(reason.contains(file.lastPathComponent))
        store.chatAdapter = nil
        XCTAssertEqual(store.runGenerate(snapshot).failureReason, reason)
        store.models[0].adapters = []
        XCTAssertTrue(store.runChatGPU(snapshot).failureReason?.contains(file.lastPathComponent) == true)
    }

    func testRetiredSessionCannotDeliverReadyTokensCompletionOrExitToReplacement() throws {
        let (store, model, adapter, _) = try fixture()
        let old = RunHandle(), next = RunHandle()
        store.chatUseGPU = true
        store.installChatSession(old, for: store.chatConfig(for: model), turn: nil)
        XCTAssertTrue(store.matchesChatSession(store.chatConfig(for: model)))
        store.chatAdapter = adapter
        XCTAssertFalse(store.matchesChatSession(store.chatConfig(for: model)))
        let turn = LiveRun(kind: .chat, modelName: model.name)
        XCTAssertTrue(store.begin(turn))
        store.installChatSession(next, for: store.chatConfig(for: model), turn: turn)
        var target = store.chatConfig(for: model)
        target.prompt = "A different prompt can reuse the session."
        XCTAssertTrue(store.matchesChatSession(target))
        target.tokenizerDir = model.path.appendingPathComponent("different")
        XCTAssertFalse(store.matchesChatSession(target))
        target.tokenizerDir = nil
        target.modelDir = model.path.appendingPathComponent("different")
        XCTAssertFalse(store.matchesChatSession(target))
        old.onEvent?(.ready)
        old.onEvent?(.genToken(.init(token: "stale", done: true)))
        old.onExit?(9)
        XCTAssertTrue(store.isChatModelLoading)
        XCTAssertEqual(turn.status, .running)
        XCTAssertEqual(turn.genText, "")
        next.onEvent?(.ready)
        XCTAssertFalse(store.isChatModelLoading)
        next.onEvent?(.genToken(.init(token: "current", done: true)))
        XCTAssertEqual(turn.genText, "current")
        XCTAssertEqual(turn.status, .done)
        XCTAssertEqual(store.runs.count, 1)
        let cpu = LiveRun(kind: .chat, modelName: model.name)
        XCTAssertTrue(store.begin(cpu))
        next.onEvent?(.genToken(.init(token: "stale", done: true)))
        next.onExit?(1)
        XCTAssertEqual(cpu.status, .running)
        XCTAssertEqual(cpu.genText, "")
    }

    func testExitBeforeDoneCannotClaimSuccess() throws {
        let (store, model, _, _) = try fixture()
        let handle = RunHandle()
        let turn = LiveRun(kind: .chat, modelName: model.name)
        XCTAssertTrue(store.begin(turn))
        store.installChatSession(handle, for: store.chatConfig(for: model), turn: turn)
        handle.onExit?(0)
        XCTAssertEqual(turn.status, .failed)
        XCTAssertFalse(store.isChatModelLoading)
    }
}
