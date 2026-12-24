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

    func testQuantizedFolderKeepsItsParentAndOnlyLosesOneConversionSuffix() throws {
        let (_, model, _, _) = try fixture()
        let root = model.path.deletingLastPathComponent()
        var copy = model
        copy.format = .quarot
        for (folder, base) in [("Lab-Q4-quarot", "Lab"), ("Lab-QuaRot-Q4", "Lab"), ("lab-quarot", "lab"),
                               ("lab-q4-run-Q4", "lab-q4-run"), ("a-QuaRot-b-q4-quarot", "a-QuaRot-b"),
                               ("base-q4-q4", "base-q4")] {
            copy.path = root.appendingPathComponent(folder)
            XCTAssertEqual(copy.originalDirectory?.path, root.appendingPathComponent(base).path, folder)
        }
        for folder in ["lab", "lab-q4-run", "-q4", "-quarot-q4", ".-q4", "..-q4"] {
            copy.path = root.appendingPathComponent(folder)
            XCTAssertNil(copy.originalDirectory, folder)
        }
    }

    func testQuantizedChatAndServeArgumentsAndSamplingPrecedence() throws {
        let (store, model, _, _) = try fixture()
        let serve = ServeController()
        let fm = FileManager.default
        var copy = model
        copy.path = model.path.deletingLastPathComponent().appendingPathComponent(model.name + "-Q4")
        copy.format = .q4
        copy.hasTokenizer = false
        let chat = ["--model-dir", copy.path.path]
        let daemon = ["--model", copy.path.path, "--host", "127.0.0.1", "--port", "11435"]
        let flag = ["--tokenizer-dir", model.path.path]
        let tokenEnv = ["LATTICE_TOKENIZER_DIR": "/test/my tokenizer"]
        store.chatUseGPU = true
        XCTAssertEqual(store.chatConfig(for: copy, environment: [:]).modelArgs, chat)
        XCTAssertEqual(serve.arguments(for: copy, environment: tokenEnv), daemon)
        XCTAssertNil(copy.generationSettings)
        try fm.createDirectory(at: model.path, withIntermediateDirectories: true)
        try fm.createDirectory(at: copy.path, withIntermediateDirectories: true)
        let tokenizer = model.path.appendingPathComponent("tokenizer.json")
        try fm.createDirectory(at: tokenizer, withIntermediateDirectories: false)
        XCTAssertEqual(serve.arguments(for: copy, environment: [:]), daemon)
        try fm.removeItem(at: tokenizer)
        try Data("{}".utf8).write(to: tokenizer)
        let name = "generation_config.json"
        try Data(#"{"top_k":20}"#.utf8).write(to: model.path.appendingPathComponent(name))
        XCTAssertEqual(copy.generationSettings?["top_k"] as? Int, 20)
        for env: [String: String] in [[:], ["LATTICE_TOKENIZER_DIR": ""]] {
            XCTAssertEqual(store.chatConfig(for: copy, environment: env).modelArgs, chat + flag)
            XCTAssertEqual(serve.arguments(for: copy, environment: env), daemon + flag)
        }
        XCTAssertEqual(store.chatConfig(for: copy, environment: tokenEnv).modelArgs, chat)
        XCTAssertEqual(serve.arguments(for: copy, environment: tokenEnv), daemon + flag)
        store.chatUseGPU = false
        XCTAssertEqual(store.chatConfig(for: copy, environment: [:]).modelArgs, chat)
        store.chatUseGPU = true
        copy.format = .bf16
        XCTAssertEqual(store.chatConfig(for: copy, environment: [:]).modelArgs, chat)
        XCTAssertEqual(serve.arguments(for: copy, environment: [:]), daemon)
        XCTAssertNil(copy.generationSettings)
        copy.format = .q4
        try fm.copyItem(at: tokenizer, to: copy.path.appendingPathComponent("tokenizer.json"))
        copy.hasTokenizer = true
        XCTAssertEqual(store.chatConfig(for: copy, environment: [:]).modelArgs, chat)
        XCTAssertEqual(serve.arguments(for: copy, environment: tokenEnv), daemon)
        let local = copy.path.appendingPathComponent(name)
        try Data(#"{"top_k":7}"#.utf8).write(to: local)
        XCTAssertEqual(copy.generationSettings?["top_k"] as? Int, 7)
        try Data("bad".utf8).write(to: local)
        XCTAssertNil(copy.generationSettings)
    }

    func testMetalTargetAndTurnKeepTheSelectedCopy() throws {
        let (store, base, _, _) = try fixture()
        let screen = ChatScreen(store: store)
        var copy = base
        copy.name += "-q4-quarot"
        copy.path = base.path.deletingLastPathComponent().appendingPathComponent(copy.name)
        copy.format = .quarot
        var plain = base
        plain.name += "-q4"
        plain.path = base.path.deletingLastPathComponent().appendingPathComponent(plain.name)
        plain.format = .q4
        var encoder = base
        encoder.name = "encoder"
        encoder.path = base.path.deletingLastPathComponent().appendingPathComponent(encoder.name)
        encoder.isEmbedding = true
        store.models = [base, plain, copy, encoder]
        let cpu = base.chatTurn(prompt: "Hi", config: store.chatConfig(for: base), thinking: false)
        XCTAssertEqual(cpu.inferenceLabel, "CPU bf16")
        screen.applyDefaults()
        let run = LiveRun(kind: .chat, modelName: base.name)
        XCTAssertTrue(store.begin(run))
        run.chatExample = (store.chatConfig(for: base).modelArgs, "base command")
        run.status = .done
        XCTAssertEqual(store.chatCommand, "base command")

        for target in [plain, copy] {
            store.selectSidebarModel(target)
            for gpu in [false, true, false] {
                store.chatUseGPU = gpu
                screen.applyDefaults()
                store.models.reverse()
                screen.applyDefaults()
                XCTAssertEqual(store.chatSelectedModelName, target.name)
                XCTAssertEqual(screen.pickerNames.filter { $0 == target.name }.count, 1)
                XCTAssertFalse(screen.pickerNames.contains(encoder.name))
                if gpu {
                    XCTAssertNil(screen.metalChoice)
                    XCTAssertEqual(screen.pickerNames, screen.chatModels.map(\.name))
                    XCTAssertEqual(screen.selectedModel?.path, target.path)
                } else {
                    XCTAssertEqual(screen.chatModels.map(\.name), [base.name])
                    XCTAssertEqual(screen.pickerNames, [base.name, target.name])
                    XCTAssertNil(screen.selectedModel)
                    XCTAssertNil(store.chatCommand)
                    XCTAssertEqual(screen.metalChoice?.path, target.path)
                }
            }
            store.models.removeAll { $0.id == target.id }
            screen.applyDefaults()
            XCTAssertEqual(store.chatSelectedModelName, base.name)
            XCTAssertNil(screen.metalChoice)
            XCTAssertEqual(screen.pickerNames, [base.name])
            store.models = [base, plain, copy, encoder]
        }
        store.chatUseGPU = true
        screen.applyDefaults()
        XCTAssertEqual(screen.chatModels.map(\.name), [base.name, plain.name, copy.name])
        for (model, label) in [(copy, "GPU Metal Q4 rotated"), (plain, "GPU Metal q4"), (base, "GPU Metal bf16")] {
            store.selectSidebarModel(model)
            screen.applyDefaults()
            let visible = try XCTUnwrap(screen.selectedModel)
            let turn = visible.chatTurn(prompt: "Hi", config: store.chatConfig(for: visible), thinking: true)
            XCTAssertEqual(turn.modelName, store.chatSelectedModelName)
            XCTAssertEqual(turn.retryConfig?.modelDir, model.path)
            XCTAssertEqual(turn.inferenceLabel, label)
            XCTAssertTrue(turn.prefilledOpenThink)
        }
        for name in ["missing", encoder.name] {
            store.chatSelectedModelName = name
            XCTAssertNil(screen.selectedModel)
        }
    }

    func testOnlyQ4CopyHasAGPUChoiceUntilRemoved() throws {
        let (store, base, _, _) = try fixture()
        var copy = base
        copy.format = .q4
        copy.name += "-q4"
        copy.path = base.path.deletingLastPathComponent().appendingPathComponent(copy.name)
        let screen = ChatScreen(store: store)
        store.models = [copy]
        screen.applyDefaults()
        XCTAssertEqual(store.chatSelectedModelName, copy.name)
        XCTAssertEqual(screen.pickerNames, [copy.name])
        XCTAssertEqual(screen.metalChoice?.path, copy.path)
        XCTAssertNil(screen.selectedModel)
        store.selectSidebarModel(copy)
        store.models = []
        screen.applyDefaults()
        XCTAssertTrue(store.chatSelectedModelName.isEmpty)
        XCTAssertNil(screen.metalChoice)
        XCTAssertTrue(screen.pickerNames.isEmpty)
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

    func testLinkedWeightsAreCheckedAtDiscoveryAndLaunch() throws {
        let (store, model, adapter, _) = try fixture()
        let file = try XCTUnwrap(adapter.weightFile)
        let fm = FileManager.default
        let dir = file.deletingLastPathComponent()
        let target = dir.appendingPathComponent("weights")
        try fm.moveItem(at: file, to: target)
        try fm.createSymbolicLink(at: file, withDestinationURL: target)
        let linked = try XCTUnwrap(LatticeBridge.discoverAdapters(in: dir).first)
        XCTAssertEqual(linked.weightFile?.path, file.path)
        XCTAssertEqual(linked.sizeBytes, 1)
        XCTAssertEqual(AdapterInfo.resolveWeightFile(at: file), file)
        store.chatAdapter = adapter
        let snapshot = store.chatConfig(for: model)
        XCTAssertNil(snapshot.adapterError(in: store.models))
        XCTAssertEqual(snapshot.modelArgs.suffix(2), ["--lora", file.path])

        try Data().write(to: target)
        XCTAssertNotNil(snapshot.adapterError(in: store.models))
        try fm.removeItem(at: target)
        XCTAssertNotNil(snapshot.adapterError(in: store.models))

        let pipe = Pipe()
        let reader = pipe.fileHandleForReading
        defer { try? reader.close() }
        let prefix = Data(repeating: 0, count: 8)
        try pipe.fileHandleForWriting.write(contentsOf: prefix)
        try pipe.fileHandleForWriting.close()
        let input = URL(fileURLWithPath: "/dev/fd/\(reader.fileDescriptor)")
        try fm.createSymbolicLink(at: target, withDestinationURL: input)
        XCTAssertNotNil(snapshot.adapterError(in: store.models))
        XCTAssertNil(AdapterInfo.resolveWeightFile(at: file))
        XCTAssertTrue(LatticeBridge.discoverAdapters(in: dir).isEmpty)
        XCTAssertEqual(try reader.readToEnd(), prefix)
    }

    func testEmptyWeightsAreSkippedAtDiscovery() throws {
        let (_, _, _, file) = try fixture()
        let dir = file.deletingLastPathComponent()
        let first = dir.appendingPathComponent("adapters.safetensors")
        let next = dir.appendingPathComponent("adapter.safetensors")
        try Data().write(to: first)
        let link = dir.appendingPathComponent("link.safetensors")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: first)
        try Data().write(to: file)
        XCTAssertTrue(LatticeBridge.discoverAdapters(in: dir).isEmpty)
        XCTAssertNil(AdapterInfo.resolveWeightFile(at: file))
        try Data([1]).write(to: next)
        XCTAssertEqual(AdapterInfo.resolveWeightFile(at: dir), next)
    }

    func testPackageSkipsNonFilesInPriorityOrder() throws {
        let (_, _, _, file) = try fixture()
        let fm = FileManager.default
        let dir = file.deletingLastPathComponent()
        func add(_ name: String) throws {
            try fm.createSymbolicLink(at: dir.appendingPathComponent(name), withDestinationURL: file)
        }
        func chosen() -> String? { AdapterInfo.resolveWeightFile(at: dir)?.lastPathComponent }
        try fm.createDirectory(at: dir.appendingPathComponent("11_adapters.safetensors"), withIntermediateDirectories: false)
        try add("10_adapters.safetensors")
        try add("010_adapters.safetensors")
        try add("9_adapters.safetensors")
        XCTAssertEqual(chosen(), "10_adapters.safetensors")
        try add("adapter_model.safetensors")
        XCTAssertEqual(chosen(), "adapter_model.safetensors")
        try add("adapter.safetensors")
        let first = dir.appendingPathComponent("adapters.safetensors")
        try fm.createDirectory(at: first, withIntermediateDirectories: false)
        XCTAssertEqual(chosen(), "adapter.safetensors")
        try fm.removeItem(at: first)
        try add("adapters.safetensors")
        XCTAssertEqual(chosen(), "adapters.safetensors")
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
        old.onEvent?(try XCTUnwrap(LatticeEventParser.parse(line: #"@@lattice {"ev":"error","msg":"missing \"prompt\" field"}"#)))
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

    func testRejectedChatTurnFinishesOnceAndKeepsTheSession() throws {
        let (store, model, adapter, _) = try fixture()
        store.chatUseGPU = true
        store.chatAdapter = adapter
        var config = store.chatConfig(for: model, environment: [:])
        let handle = RunHandle()
        try handle.start(LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        defer { handle.closeInput() }

        let first = LiveRun(kind: .chat, modelName: model.name)
        var completions: [RunStatus] = []
        first.onComplete = { completions.append($0.status) }
        XCTAssertTrue(store.begin(first))
        store.installChatSession(handle, for: config, turn: first)
        handle.onEvent?(.ready)
        let reason = "generation failed: Inference error: prompt (8 tokens) plus effective decode cap " +
            "(4096 tokens; max_new_tokens=4096) exceeds model context window (4096)"
        let error = try XCTUnwrap(LatticeEventParser.parse(line: #"@@lattice {"ev":"error","msg":"\#(reason)"}"#))
        handle.onEvent?(.status(reason))
        handle.onEvent?(try XCTUnwrap(LatticeEventParser.parse(line: #"@@lattice {"ev":"note","msg":"error"}"#)))
        XCTAssertEqual(first.status, .running)
        handle.onEvent?(error)
        XCTAssertEqual(first.failureReason, reason)
        XCTAssertEqual(first.status, .failed)
        XCTAssertEqual(store.jobsRunning, 0)

        let token = try XCTUnwrap(LatticeEventParser.parse(line: #"@@lattice {"ev":"gen_token","token":"OK","done":false}"#))
        let done = try XCTUnwrap(LatticeEventParser.parse(line: #"@@lattice {"ev":"gen_token","token":"","done":true}"#))
        handle.onEvent?(token)
        handle.onEvent?(done)
        handle.onEvent?(error)
        XCTAssertEqual(first.genText, "")
        XCTAssertEqual(completions, [.failed])
        XCTAssertEqual(store.runs.count, 1)
        guard store.loadedForChat(model), store.matchesChatSession(config) else {
            return XCTFail("The same model and adapter should still be ready")
        }
        config.prompt = "Hi"
        let next = store.runChatGPU(config)
        handle.onEvent?(token)
        handle.onEvent?(done)
        XCTAssertEqual(next.genText, "OK")
        XCTAssertEqual(next.status, .done)
        XCTAssertNil(next.failureReason)
        XCTAssertEqual(store.jobsRunning, 0)
        XCTAssertEqual(store.runs.count, 2)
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

    private func chatHandle() throws -> RunHandle {
        let h = RunHandle()
        try h.start(LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        return h
    }

    func testUnloadIdleChatPreservesTrainingAndConversation() throws {
        let (store, model, adapter, _) = try fixture()
        let h = try chatHandle()
        defer { h.closeInput() }
        store.chatUseGPU = true
        store.chatAdapter = adapter
        store.installChatSession(h, for: store.chatConfig(for: model, environment: [:]), turn: nil)
        XCTAssertNil(store.unloadChatAction)
        h.onEvent?(.ready)

        store.chatUseGPU = false
        let previous = ChatTurn(prompt: "Earlier", responseText: "Answer", status: .done)
        store.chatTurns = [previous]
        let training = LiveRun(kind: .train, modelName: model.name)
        XCTAssertTrue(store.begin(training))
        let unload = try XCTUnwrap(store.unloadChatAction)
        unload()
        XCTAssertTrue(h.stopped)
        XCTAssertNil(store.unloadChatAction)
        h.onExit?(15)
        XCTAssertNil(store.chatWarmModelName)
        XCTAssertNil(store.chatLoadError)
        XCTAssertTrue(store.liveRun === training)
        XCTAssertFalse(training.cancelled)
        XCTAssertEqual(training.status, .running)
        XCTAssertEqual(store.chatTurns.map(\.id), [previous.id])
        XCTAssertEqual(store.chatTurns.first?.responseText, "Answer")
        XCTAssertEqual(store.chatAdapter, adapter)
    }

    func testUnloadRechecksSessionAndTurnAtClick() throws {
        let (store, model, _, _) = try fixture()
        let old = try chatHandle()
        defer { old.closeInput() }
        let current = try chatHandle()
        defer { current.closeInput() }
        store.chatUseGPU = true
        let config = store.chatConfig(for: model, environment: [:])
        store.installChatSession(old, for: config, turn: nil)
        old.onEvent?(.ready)
        let stale = try XCTUnwrap(store.unloadChatAction)
        store.installChatSession(current, for: config, turn: nil)
        current.onEvent?(.ready)
        stale()
        XCTAssertFalse(old.stopped)
        XCTAssertFalse(current.stopped)

        let unload = try XCTUnwrap(store.unloadChatAction)
        let turn = LiveRun(kind: .chat, modelName: model.name)
        XCTAssertTrue(store.begin(turn))
        store.installChatSession(current, for: config, turn: turn)
        current.onEvent?(.ready)
        XCTAssertNil(store.unloadChatAction)
        unload()
        XCTAssertFalse(current.stopped)
        XCTAssertEqual(turn.status, .running)
        current.onEvent?(.genToken(.init(token: "", done: true)))
        XCTAssertNotNil(store.unloadChatAction)
    }

    func testLaunchFooterOnlyTracksReadyMatchingMetalWeights() throws {
        let (store, model, adapter, _) = try fixture()
        store.chatSelectedModelName = model.name
        store.chatUseGPU = true
        let handle = RunHandle()
        try handle.start(LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []), recordLaunch: true)
        store.installChatSession(handle, for: store.chatConfig(for: model), turn: nil)
        XCTAssertNil(store.chatCommand)
        handle.onEvent?(.ready)
        XCTAssertEqual(store.chatCommand, "/bin/cat")
        store.chatAdapter = adapter
        XCTAssertNil(store.chatCommand)
        store.chatAdapter = nil
        XCTAssertEqual(store.chatCommand, "/bin/cat")
        handle.stop()
        XCTAssertNil(store.chatCommand)
    }

    func testCommandPreservesLaunchAndRedactsPromptBeforeQuoting() throws {
        var spec = LaunchSpec(executable: URL(fileURLWithPath: "/tmp/O'Neil/bin/cargo"),
                              arguments: ["run", "--bin", "generate_lora", "--", "--model-dir", "/tmp/Blue $x; *",
                                          "--prompt", "private\nconversation", "--max-tokens", "8", "--json"],
                              cwd: URL(fileURLWithPath: "/tmp/Blue sky"))
        XCTAssertNil(spec.command())
        let command = try XCTUnwrap(spec.command(samplePrompt: true))
        XCTAssertEqual(command, #"(cd -- '/tmp/Blue sky' && '/tmp/O'\''Neil/bin/cargo' run --bin generate_lora -- --model-dir '/tmp/Blue $x; *' --prompt 'Hello, Lattice!' --max-tokens 8 --json)"#)
        spec.arguments = ["--json", "--serve", "--tokenizer-dir", "/tmp/x", "--lora", "/tmp/one two.safetensors"]
        XCTAssertTrue(try XCTUnwrap(spec.command()).hasSuffix("--json --serve --tokenizer-dir /tmp/x --lora '/tmp/one two.safetensors')"))
        spec.cwd = nil
        spec.arguments = ["--model-dir", "=foo", "--lora", "/a/$(sample) & [].safetensors"]
        XCTAssertTrue(try XCTUnwrap(spec.command()).hasSuffix("--model-dir '=foo' --lora '/a/$(sample) & [].safetensors'"))
        for args in [["--prompt"], ["--prompt=private"], ["--prompt", "--prompt"], ["--model-dir", "a\nb"],
                     ["--model-dir", "a\u{202E}b"]] {
            spec.arguments = args
            XCTAssertNil(spec.command())
            XCTAssertNil(spec.command(samplePrompt: true))
        }
    }

    func testOneShotExampleRequiresSuccessfulMatchingModelAndWeights() throws {
        let (store, model, adapter, _) = try fixture()
        store.chatSelectedModelName = model.name
        let run = LiveRun(kind: .chat, modelName: model.name)
        XCTAssertTrue(store.begin(run))
        var config = store.chatConfig(for: model)
        config.prompt = "private text with --prompt and 'quotes'"
        let launch = LaunchSpec(executable: URL(fileURLWithPath: "/bin/generate_lora"), arguments: config.args)
        let example = try XCTUnwrap(launch.command(samplePrompt: true))
        XCTAssertTrue(example.contains("--prompt 'Hello, Lattice!'"))
        XCTAssertFalse(example.contains("private"))
        XCTAssertTrue(launch.arguments.contains(config.prompt))
        run.chatExample = (config.modelArgs, example)
        XCTAssertNil(store.chatCommand)
        run.status = .done
        XCTAssertEqual(store.chatCommand, example)
        store.chatAdapter = adapter
        XCTAssertNil(store.chatCommand)
        store.chatAdapter = nil
        store.chatSelectedModelName = "other"
        XCTAssertNil(store.chatCommand)
        store.chatSelectedModelName = model.name
        store.chatUseGPU = true
        XCTAssertNil(store.chatCommand)
        store.chatUseGPU = false
        run.cancelled = true
        XCTAssertNil(store.chatCommand)
    }
}
