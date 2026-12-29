import XCTest
@testable import Lattice

final class ModelLibraryTests: XCTestCase {
    func testEveryCatalogDownloadHasAUniqueIDAndExpectedConfigRequirements() {
        XCTAssertEqual(curatedCatalog.filter(\.requiresConfig).map(\.id).sorted(), [
            "embeddinggemma-2", "multilingual-e5-base", "qwen3-embedding-0.6b",
            "qwen3-embedding-4b", "qwen3.5-0.8b", "qwen3.5-2b"
        ])
        XCTAssertEqual(curatedCatalog.count, 12)
        XCTAssertEqual(Set(curatedCatalog.map(\.id)).count, 12)
    }

    @MainActor
    func testLibraryOrderAndOfflineSwitch() {
        XCTAssertEqual(curatedCatalog.prefix(2).map(\.id), ["qwen3.5-0.8b", "qwen3.5-2b"])
        XCTAssertTrue(curatedCatalog.dropFirst(2).allSatisfy(\.isEmbedding))
        let sizes = curatedCatalog.dropFirst(2).map(\.megabytes)
        XCTAssertEqual(sizes, sizes.sorted())
        XCTAssertFalse(GetModelsSheet.offlineMode(nil))
        for value in ["", "  0", " No ", "FALSE", "Off\n"] {
            XCTAssertFalse(GetModelsSheet.offlineMode(value))
        }
        XCTAssertTrue(GetModelsSheet.offlineMode("1"))
        XCTAssertTrue(GetModelsSheet.offlineMode("enabled"))
    }

    func testPartialEngineDownloadDoesNotLookInstalled() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        for entry in curatedCatalog {
            let id = entry.id
            let dir = root.appendingPathComponent(id)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let wordPiece = id.hasPrefix("bge-") || id == "all-minilm-l6-v2"
            let weights: [String: String] = switch id {
            case "qwen3-embedding-4b": ["a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"]
            case "qwen3.5-0.8b", "qwen3.5-2b": ["a": "model.safetensors-00001-of-00001.safetensors"]
            default: ["a": "model.safetensors"]
            }
            let model = dir.appendingPathComponent(try XCTUnwrap(weights["a"]))
            if model.lastPathComponent != "model.safetensors" {
                let index = try JSONSerialization.data(withJSONObject: ["weight_map": weights])
                try index.write(to: dir.appendingPathComponent("model.safetensors.index.json"))
            }
            for file in weights.values { try Data([1]).write(to: dir.appendingPathComponent(file)) }
            let config = dir.appendingPathComponent("config.json")
            try Data(#"{"torch_dtype":"float32"}"#.utf8).write(to: config)
            try Data("{}".utf8).write(to: dir.appendingPathComponent(wordPiece ? "tokenizer.json" : "vocab.txt"))
            XCTAssertNil(LatticeBridge.inspectModelDir(dir), id)
            let tokenizer = dir.appendingPathComponent(wordPiece ? "vocab.txt" : "tokenizer.json")
            try Data("{}".utf8).write(to: tokenizer)
            let installed = try XCTUnwrap(LatticeBridge.inspectModelDir(dir), id)
            XCTAssertTrue(installed.hasTokenizer, id)
            XCTAssertEqual(installed.dtype, "F32", id)
            XCTAssertEqual(installed.canEmbedText, entry.isEmbedding, id)
            XCTAssertEqual(installed.libraryTask, entry.libraryTask, id)
            let backing = root.appendingPathComponent("regular")
            let missing = root.appendingPathComponent("missing")
            let partial = dir.appendingPathComponent("partial.q4")
            for (marker, required) in [(tokenizer, true), (config, entry.requiresConfig)] {
                try fm.moveItem(at: marker, to: backing)
                try fm.createDirectory(at: marker, withIntermediateDirectories: false)
                XCTAssertEqual(LatticeBridge.inspectModelDir(dir) == nil, required, marker.path)
                if required {
                    try Data([1]).write(to: partial)
                    XCTAssertNil(LatticeBridge.inspectModelDir(dir), marker.path)
                    try fm.removeItem(at: partial)
                }
                try fm.removeItem(at: marker)
                for target in [root, missing, backing] {
                    try fm.createSymbolicLink(at: marker, withDestinationURL: target)
                    let linked = LatticeBridge.inspectModelDir(dir)
                    if target == backing {
                        XCTAssertTrue(try XCTUnwrap(linked).hasTokenizer, marker.path)
                        XCTAssertEqual(linked?.dtype, "F32", marker.path)
                    } else {
                        XCTAssertEqual(linked == nil, required, marker.path)
                    }
                    try fm.removeItem(at: marker)
                }
                try fm.moveItem(at: backing, to: marker)
            }
            try fm.removeItem(at: config)
            XCTAssertEqual(LatticeBridge.inspectModelDir(dir) == nil, entry.requiresConfig, id)
            try Data("{}".utf8).write(to: config)
            try Data([1]).write(to: partial)
            let mixed = try XCTUnwrap(LatticeBridge.inspectModelDir(dir), id)
            XCTAssertEqual(mixed.format, entry.isEmbedding ? .embedding : .bf16, id)
            XCTAssertEqual(mixed.canEmbedText, entry.isEmbedding, id)
            try Data().write(to: model)
            XCTAssertNil(LatticeBridge.inspectModelDir(dir), id)
            try fm.removeItem(at: partial)
            try fm.removeItem(at: model)
            XCTAssertNil(LatticeBridge.inspectModelDir(dir), id)
        }
    }

    func testQ4NeedsARegularFileAndFollowsLinks() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let dir = root.appendingPathComponent("demo-q4-quarot")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let layer = dir.appendingPathComponent("layer.q4")
        let missing = root.appendingPathComponent("missing")
        let file = dir.appendingPathComponent("other.bin")
        try Data([1]).write(to: file)
        XCTAssertNil(LatticeBridge.inspectModelDir(dir))
        try fm.createDirectory(at: layer, withIntermediateDirectories: false)
        XCTAssertNil(LatticeBridge.inspectModelDir(dir))
        try fm.removeItem(at: layer)
        for target in [missing, root] {
            try fm.createSymbolicLink(at: layer, withDestinationURL: target)
            XCTAssertNil(LatticeBridge.inspectModelDir(dir))
            try fm.removeItem(at: layer)
        }

        try fm.createSymbolicLink(at: layer, withDestinationURL: file)
        XCTAssertEqual(LatticeBridge.inspectModelDir(dir)?.format, .quarot)
        for name in ["model.safetensors", "model.safetensors.index.json"] {
            let marker = dir.appendingPathComponent(name)
            try fm.createSymbolicLink(at: marker, withDestinationURL: missing)
            XCTAssertEqual(LatticeBridge.inspectModelDir(dir)?.format, .quarot, name)
            try fm.removeItem(at: marker)
        }
    }

    private func inspect(_ name: String, _ config: String?, tokenizer: String = "tokenizer.json") throws -> ModelInfo {
        try XCTUnwrap(scan(name, config, tokenizer: tokenizer), name)
    }

    private func scan(_ name: String, _ config: String?, tokenizer: String) throws -> ModelInfo? {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let dir = root.appendingPathComponent(name)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        for file in ["model.safetensors", tokenizer] {
            try Data([1]).write(to: dir.appendingPathComponent(file))
        }
        if let config { try Data(config.utf8).write(to: dir.appendingPathComponent("config.json")) }
        return LatticeBridge.inspectModelDir(dir)
    }

    private let qwen3 = #"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}"#

    @MainActor
    func testSearchByActionUsesTheCatalogAndCurrentFilter() {
        let chat = curatedCatalog.filter { !$0.isEmbedding }.map(\.id)
        let text = curatedCatalog.filter(\.isEmbedding).map(\.id)
        let bert = curatedCatalog.filter { $0.purpose == .bert }.map(\.id)
        for query in ["Train", "Trai", "LoRA", "Micro-LoRA", "Quan", "QUANTIZE", "  compare\nIMAGES", "image comparison", "image", "Serve host", "Chat Serve"] {
            XCTAssertEqual(GetModelsSheet.search(query, in: []).catalog.map(\.id), chat, query)
        }
        for query in ["Serve encoder", "Embeddings serve", "Serve Embed"] {
            XCTAssertEqual(GetModelsSheet.search(query, in: []).catalog.map(\.id), bert, query)
        }
        XCTAssertEqual(GetModelsSheet.search("Serve", in: []).catalog.map(\.id), chat + bert)
        XCTAssertEqual(GetModelsSheet.search("Embed", in: [], filter: .embed).catalog.map(\.id), text)
        XCTAssertEqual(GetModelsSheet.search("Inspect", in: []).catalog.map(\.id), curatedCatalog.map(\.id))
        XCTAssertEqual(GetModelsSheet.search("embed MiniLM L6", in: []).catalog.map(\.id), ["all-minilm-l6-v2"])
        XCTAssertTrue(GetModelsSheet.search("train", in: [], filter: .embed).catalog.isEmpty)
        XCTAssertTrue(GetModelsSheet.search("serve images", in: []).catalog.isEmpty)
        XCTAssertTrue(GetModelsSheet.search("Train impossible", in: []).catalog.isEmpty)
        XCTAssertTrue(GetModelsSheet.search("", in: [], filter: .local).catalog.isEmpty)
    }

    @MainActor
    func testLibrarySetupUsesLocalCapabilitiesAndNeverStartsAJob() throws {
        let config = #"{"model_type":"qwen3_5","num_hidden_layers":24}"#
        let base = try inspect("renamed", config)
        let other = try inspect("qwen3.5-2b", config.replacingOccurrences(of: "24", with: "32"))
        let encoder = try inspect("lora-quantize", #"{"model_type":"bert"}"#)
        let store = AppStore(restoringSession: false)
        store.models = [base, other, encoder]
        store.selectSidebarModel(other)
        store.training.rank = 16
        let saved = store.training
        for word in ["Train", "Training", "LoRA", "Micro-LoRA", "micro lora", "microLoRA"] {
            let rows = GetModelsSheet.search(word, in: store.models).local
            XCTAssertEqual(rows.map(\.id), word == "LoRA" ? [base.id, encoder.id] : [base.id], word)
            if word == "LoRA" { XCTAssertNil(rows.last?.setup) }
            let match = try XCTUnwrap(rows.first)
            XCTAssertEqual(match.setup, .train, word)
            match.open(in: store, on: match.setup)
            XCTAssertEqual(store.selection, .train)
            XCTAssertEqual(store.targetModel, base)
            XCTAssertEqual(store.chatSelectedModelName, other.name)
            XCTAssertEqual(store.training, saved)
            XCTAssertNil(store.liveRun)
        }
        for query in ["quantize 2b", "quantization 2b"] {
            let match = try XCTUnwrap(GetModelsSheet.search(query, in: store.models).local.first)
            XCTAssertEqual(match.setup, .quantize)
            match.open(in: store, on: match.setup)
            XCTAssertEqual(store.selection, .quantize)
            XCTAssertEqual(store.targetModel, other)
            XCTAssertNil(store.liveRun)
        }
        for query in ["renamed", "train quantize", "Trai"] {
            let match = try XCTUnwrap(GetModelsSheet.search(query, in: [base]).local.first)
            XCTAssertNil(match.setup)
            match.open(in: store, on: match.setup)
            XCTAssertEqual(store.selection, .chat)
            XCTAssertEqual(store.chatSelectedModelName, base.name)
        }
        let row = try XCTUnwrap(GetModelsSheet.search("renamed", in: [base]).local.first)
        for screen in [Screen.train, .quantize] {
            row.open(in: store, on: screen)
            XCTAssertEqual(store.selection, screen)
            XCTAssertNil(store.liveRun)
        }
    }

    @MainActor
    func testLocalNameMatchDoesNotOpenUnsupportedSetup() throws {
        let model = try inspect("demo-serve-train-quantize", #"{"model_type":"inkling2_loop"}"#)
        let store = AppStore(restoringSession: false)
        store.models = [model]
        for query in ["SERVE", "demo train", "Quantize"] {
            let row = try XCTUnwrap(GetModelsSheet.search(query, in: [model], filter: .local).local.first)
            XCTAssertNil(row.setup, query)
            row.open(in: store, on: row.setup)
            XCTAssertEqual(store.selection, .inspect)
            XCTAssertNil(store.liveRun)
        }
        XCTAssertTrue(GetModelsSheet.search("serve other", in: [model]).local.isEmpty)
        XCTAssertTrue(GetModelsSheet.search("serve", in: [model], filter: .chat).local.isEmpty)
    }

    @MainActor
    func testLibraryKeepsTrainingStatusAndCompletedHistory() throws {
        let config = #"{"model_type":"qwen3_5","num_hidden_layers":24}"#
        let first = try inspect("first", config)
        let next = try inspect("next", config)
        let store = AppStore(restoringSession: false)
        store.models = [first, next]
        store.selectSidebarModel(first)
        let run = LiveRun(kind: .train, modelName: first.name)
        run.train = store.training
        XCTAssertTrue(store.begin(run))
        store.lastTrain = run
        let match = try XCTUnwrap(GetModelsSheet.search("lora next", in: store.models).local.first)
        let tab = TrainTab(store: store)
        for status in [RunStatus.running, .paused] {
            run.status = status
            match.open(in: store, on: match.setup)
            XCTAssertEqual(store.selection, .train)
            XCTAssertEqual(store.targetModel, first)
            XCTAssertTrue(tab.displayedRun === run)
            XCTAssertTrue(store.liveRun === run)
            XCTAssertEqual(run.status, status)
        }
        store.finish(run, code: 0)
        match.open(in: store, on: match.setup)
        XCTAssertEqual(store.targetModel, next)
        XCTAssertNil(tab.displayedRun)
        XCTAssertTrue(store.lastTrain === run)
        XCTAssertEqual(store.runs.map(\.model), [first.name])
        store.selectSidebarModel(first)
        XCTAssertTrue(tab.displayedRun === run)
    }

    @MainActor
    func testRepositoryQueryKeepsTheOpenRowAfterDownload() throws {
        for entry in curatedCatalog {
            let name = entry.id
            let tokenizer = name == "all-minilm-l6-v2" || name.hasPrefix("bge-") ? "vocab.txt" : "tokenizer.json"
            let model = try inspect(name, "{}", tokenizer: tokenizer)
            let query = entry.repo.uppercased()
            XCTAssertEqual(GetModelsSheet.search(query, in: []).catalog.map(\.id), [name])
            let installed = GetModelsSheet.search(query, in: [model])
            XCTAssertTrue(installed.catalog.isEmpty, name)
            XCTAssertEqual(installed.local.map(\.model.id), [model.id])
            XCTAssertEqual(installed.local.first?.entry?.source, entry.source)
            XCTAssertEqual(GetModelsSheet.search(query, in: [model], filter: .local).local.count, 1)
        }
    }

    @MainActor
    func testLocalTaskSearchUsesDetectedActionsDespiteNamesAndDescriptions() throws {
        let base = try inspect("multilingual-e5-small", #"""
        {"model_type":"qwen3_5","num_hidden_layers":24,"vision_config":{"patch_size":16,"spatial_merge_size":2},
         "image_token_id":1,"vision_start_token_id":2,"vision_end_token_id":3}
        """#)
        var copy = try inspect("train-quantize-images", nil)
        copy.format = .q4
        let encoder = try inspect("all-minilm-l6-v2", nil, tokenizer: "vocab.txt")
        let other = try inspect("qwen3.5-2b", #"{"model_type":"qwen3_5","num_hidden_layers":32}"#)
        let models = [encoder, other, copy, base]
        let tasks: [ModelInfo.LibraryTask] = models.map(\.libraryTask)
        XCTAssertEqual(tasks, [.embed, .chat, .chat, .chat])
        for query in ["train", "compare images", "image", "images"] {
            let result = GetModelsSheet.search(query, in: models)
            let expected = query == "compare images" ? [base.id] : [copy.id, base.id]
            XCTAssertEqual(result.local.map(\.id), expected, query)
            XCTAssertTrue(result.local.allSatisfy { $0.entry == nil })
            XCTAssertNil(result.local.first { $0.id == copy.id }?.setup)
        }
        let wrong = GetModelsSheet.search("intfloat/multilingual-e5-small", in: models)
        XCTAssertTrue(wrong.local.isEmpty && wrong.catalog.isEmpty)
        XCTAssertEqual(GetModelsSheet.search("serve encoder", in: models).local.map(\.model.id), [encoder.id])
        XCTAssertEqual(GetModelsSheet.search("serve host", in: models).local.count, 3)
        let quantize = GetModelsSheet.search("quantize", in: models).local
        XCTAssertEqual(quantize.map(\.id), [copy.id, other.id, base.id])
        XCTAssertEqual(quantize.map(\.setup), [nil, .quantize, .quantize])
        XCTAssertEqual(GetModelsSheet.search("Q4", in: [copy]).local.first?.id, copy.id)
        XCTAssertEqual(GetModelsSheet.search("train-quantize", in: models).local.first?.id, copy.id)
        XCTAssertTrue(GetModelsSheet.search("Q4", in: [copy], filter: .embed).local.isEmpty)
        XCTAssertEqual(GetModelsSheet.search("Q4", in: []).catalog.map(\.id), ["qwen3.5-0.8b", "qwen3.5-2b"])
        XCTAssertEqual(GetModelsSheet.search("4-bit", in: [copy]).local.first?.id, copy.id)
        let local = GetModelsSheet.search(" \n", in: models, filter: .local)
        XCTAssertEqual(local.local.map(\.id), [copy.id, other.id, base.id, encoder.id])
        XCTAssertTrue(local.catalog.isEmpty)

        let renamed = try inspect("qwen3.5-2b", #"{"model_type":"bert"}"#)
        XCTAssertEqual(renamed.libraryTask, .embed)
        XCTAssertFalse(renamed.canEmbedText)
        let row = try XCTUnwrap(GetModelsSheet.search("2b", in: [renamed], filter: .embed).local.first)
        XCTAssertNil(row.entry)
        for query in ["chat", "train", "embed", "embedding", "serve", "Qwen/Qwen3.5-2B"] {
            let result = GetModelsSheet.search(query, in: [renamed])
            XCTAssertTrue(result.local.isEmpty, query)
            XCTAssertFalse(result.catalog.contains { $0.id == renamed.name }, query)
        }
    }

    func testPagesShowCatalogTitlesOnlyForTheDetectedTask() throws {
        let vision = #"""
        {"model_type":"qwen3_5","vision_config":{"patch_size":16,"spatial_merge_size":2},
         "image_token_id":1,"vision_start_token_id":2,"vision_end_token_id":3}
        """#
        let name = "Multilingual-E5-Small"
        let local = try inspect(name, vision)
        XCTAssertEqual(local.imageEncoder, .qwen(32))
        XCTAssertEqual(local.title, name)
        XCTAssertFalse(local.canEmbedText)
        XCTAssertEqual(try inspect("Qwen3.5-0.8B", vision).title, "Qwen3.5 · 0.8B")

        let encoder = try inspect(name, nil)
        XCTAssertEqual(encoder.title, "Multilingual E5 Small")
        XCTAssertTrue(encoder.canServeEmbeddings)
        let renamed = try inspect("Qwen3.5-2B", #"{"model_type":"bert"}"#)
        XCTAssertEqual(renamed.title, renamed.name)
        XCTAssertEqual(renamed.detail, "Embedding model")
        XCTAssertFalse(renamed.canEmbedText)
    }

    func testSavedCopiesAreNamedAfterTheirModel() {
        func saved(_ name: String, _ format: ModelFormat) -> ModelInfo {
            ModelInfo(name: name, path: URL(fileURLWithPath: "/models/\(name)"), format: format, dtype: "", sizeBytes: 1,
                      fileCount: 1, hasTokenizer: true)
        }
        XCTAssertEqual(saved("Qwen3.5-0.8B-q4", .q4).title, "Qwen3.5 · 0.8B · 4-bit")
        XCTAssertEqual(saved("qwen3.5-2b-q4-quarot", .quarot).title, "Qwen3.5 · 2B · 4-bit rotated")
        for (method, format) in [(QuantMethod.q4, ModelFormat.q4), (.quarot, .quarot)] {
            let copy = QuantConfig(modelDir: URL(fileURLWithPath: "/models/qwen3.5-2b"), method: method).outputDir.lastPathComponent
            XCTAssertEqual(saved(copy, format).title, "Qwen3.5 · 2B · \(format.label)")
        }
        for (name, format) in [("qwen3.5-0.8b-q4-copy", ModelFormat.q4), ("qwen3.5-0.8b-q4", .quarot), ("qwen3.5-0.8b-q4", .bf16),
                               ("my-model-q4", .q4), ("multilingual-e5-small-q4", .q4)] {
            XCTAssertEqual(saved(name, format).title, name, "\(format)")
        }
        XCTAssertEqual(saved("my-model-q4", .q4).detail, "Chat · 4-bit")
        XCTAssertEqual(saved("inkling-2-mini", .inkling).detail, "Inkling 2 · Studio can inspect it, not run it")
    }

    @MainActor
    func testOtherPagesOpenWithTheFirstModel() async throws {
        let store = AppStore(restoringSession: false)
        XCTAssertTrue(store.canOpen(.train))
        await store.publishModels([], adapters: [], embed: nil)
        XCTAssertEqual(Screen.allCases.filter { store.canOpen($0) }, [.chat])
        let view = ContentView(store: store)
        view.handleCommand("train", [])
        XCTAssertEqual(store.selection, .chat)
        XCTAssertTrue(store.getModelsPresented)
        await store.publishModels([try inspect("Qwen", qwen3)], adapters: [], embed: nil)
        XCTAssertEqual(Screen.allCases.filter { store.canOpen($0) }, Screen.allCases)
        view.handleCommand("train", [])
        XCTAssertEqual(store.selection, .train)
    }

    func testQwen3EmbeddingUsesCatalogTask() throws {
        let encoder = try inspect("Qwen3-Embedding-0.6B", qwen3)
        XCTAssertTrue(encoder.canEmbedText)
        XCTAssertFalse(encoder.supportsChat(useGPU: true))
    }

    @MainActor
    func testCommandPrefersExactModelNameOverEarlierSubstring() throws {
        let earlier = try inspect("a-local-model", qwen3)
        let exact = try inspect("Local-Model", qwen3)
        let qwen = try inspect("Qwen", qwen3)
        let store = AppStore(restoringSession: false)
        store.models = [earlier, exact, try inspect("other-Qwen", qwen3), qwen, try inspect("QWEN", qwen3)]
        let view = ContentView(store: store)
        view.handleCommand("chat", ["", "QWEN"])
        XCTAssertEqual(store.chatSelectedModelName, qwen.name)
        view.handleCommand("chat", ["LOCAL-model"])
        XCTAssertEqual(store.targetModel, exact)
        XCTAssertEqual(store.chatSelectedModelName, exact.name)
        view.handleCommand("inspect", ["LoC"])
        XCTAssertEqual(store.targetModel, earlier)
        XCTAssertEqual(store.chatSelectedModelName, earlier.name)
        view.handleCommand("serve", ["missing"])
        XCTAssertEqual(store.targetModel, earlier)
        XCTAssertEqual(store.selection, .serve)
    }

    func testQwen3DecoderKeepsChat() throws {
        let decoder = try inspect("Qwen3-0.6B", qwen3)
        XCTAssertTrue(decoder.supportsChat(useGPU: false))
        XCTAssertFalse(decoder.isEmbedding)
    }

    func testDeclaredChatFamilySurvivesE5InUUID() throws {
        let model = try inspect("E5AAAAAA-AAAA-4AAA-9AAA-AAAAAAAAAAAA", #"""
        {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24},
         "vision_config":{"patch_size":16,"spatial_merge_size":2},
         "image_token_id":1,"vision_start_token_id":2,"vision_end_token_id":3}
        """#)
        XCTAssertTrue(model.supportsChat(useGPU: false))
        XCTAssertTrue(model.canTrain)
        XCTAssertEqual(model.imageEncoder, .qwen(32))
    }

    func testBGENameKeepsTheRightTokenizer() throws {
        let chat = try inspect("bge-export", #"{"text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24}}"#)
        XCTAssertTrue(chat.hasTokenizer)
        XCTAssertTrue(chat.canTrain)
        XCTAssertTrue(try inspect("BGE-small-en-v1.5", nil, tokenizer: "vocab.txt").canEmbedText)
    }

    func testChatInMiniLMFolderUsesTokenizerJSON() throws {
        let name = "all-MiniLM-L6-v2"
        let config = #"{"model_type":"bert","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24}}"#
        let chat = try inspect(name, config)
        XCTAssertTrue(chat.supportsChat(useGPU: false))
        XCTAssertTrue(chat.canTrain)
        XCTAssertFalse(chat.canEmbedText)
        XCTAssertNil(try scan(name, config, tokenizer: "vocab.txt"))
    }

    func testLibraryRowKeepsTheLocalTaskWhenTheFolderIsNamedAfterTheOtherKind() throws {
        let qwen = #"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24}}"#
        let bert = #"{"model_type":"bert"}"#
        for name in ["multilingual-e5-small", "all-minilm-l6-v2", "bge-small-en-v1.5"] {
            let chat = try inspect(name, qwen)
            XCTAssertFalse(chat.isEmbedding, name)
            XCTAssertNil(chat.catalogEntry, name)
        }
        let encoder = try inspect("qwen3.5-0.8b", bert)
        XCTAssertTrue(encoder.isEmbedding)
        XCTAssertNil(encoder.catalogEntry)
        XCTAssertEqual(try inspect("multilingual-e5-small", bert).catalogEntry?.title, "Multilingual E5 Small")
        XCTAssertEqual(try inspect("qwen3.5-0.8b", qwen).catalogEntry?.title, "Qwen3.5 · 0.8B")
    }

    func testLibrarySearchFindsModelsByTheTaskStudioOffers() throws {
        func catalog(_ query: String) -> Set<String> {
            Set(curatedCatalog.filter { GetModelsSheet.matches(query, GetModelsSheet.terms($0)) }.map(\.id))
        }
        let chat: Set = ["qwen3.5-0.8b", "qwen3.5-2b"]
        let encoders = Set(curatedCatalog.filter(\.isEmbedding).map(\.id))
        XCTAssertEqual(encoders.count, 10)
        for query in ["Train", "Quantize", "chat", "Serve host", "image comparison"] {
            XCTAssertEqual(catalog(query), chat, query)
        }
        XCTAssertTrue(encoders.isSubset(of: catalog("Embed")))
        XCTAssertEqual(catalog("Serve encoder"), Set(curatedCatalog.filter { $0.purpose == .bert }.map(\.id)))
        XCTAssertEqual(catalog("Embed MiniLM"), ["all-minilm-l6-v2", "paraphrase-multilingual-minilm-l12-v2"])
        XCTAssertEqual(catalog("images"), catalog("image"))

        func local(_ model: ModelInfo, _ query: String) -> Bool {
            GetModelsSheet.matches(query, GetModelsSheet.terms(model))
        }
        let layers24 = #"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24}}"#
        let host = try inspect("my-chat", layers24)
        let encoder = try inspect("all-minilm-l6-v2", nil, tokenizer: "vocab.txt")
        for query in ["Train", "Quantize", "Serve host", "chat"] {
            XCTAssertTrue(local(host, query), query)
            XCTAssertFalse(local(encoder, query), query)
        }
        for query in ["Embed MiniLM", "Serve encoder", "sentence-transformers/all-MiniLM-L6-v2"] {
            XCTAssertTrue(local(encoder, query), query)
            XCTAssertFalse(local(host, query), query)
        }
        let small = try inspect("small-chat", layers24.replacingOccurrences(of: "24", with: "12"))
        XCTAssertFalse(local(small, "Train"))
        XCTAssertTrue(local(small, "Quantize"))
        let vision = try inspect("vision-chat", #"""
        {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24},
         "vision_config":{"patch_size":16,"spatial_merge_size":2},
         "image_token_id":1,"vision_start_token_id":2,"vision_end_token_id":3}
        """#)
        XCTAssertTrue(local(vision, "images"))
        XCTAssertFalse(local(host, "image"))
    }

    func testChatInBGEFolderUsesTokenizerJSON() throws {
        let config = #"{"model_type":"gemma4"}"#
        for name in ["bge-base-en-v1.5", "bge-small-en-v1.5", "bge-large-en-v1.5"] {
            let chat = try inspect(name, config)
            XCTAssertTrue(chat.supportsChat(useGPU: false), name)
            XCTAssertFalse(chat.canEmbedText, name)
            XCTAssertNil(try scan(name, config, tokenizer: "vocab.txt"), name)
        }
    }

    func testTextFamilyOverridesFolderWithoutAddingEncoders() throws {
        for family in ["bert", "roberta", "xlm-roberta", "camembert", "embedding_gemma2", "embedding_gemma2_text"] {
            let model = try inspect("local", #"{"model_type":"qwen3_5","text_config":{"model_type":"\#(family)"}}"#)
            XCTAssertEqual(model.format, .embedding, family)
            XCTAssertFalse(model.canEmbedText, family)
            XCTAssertFalse(model.canServeEmbeddings, family)
        }
        for family in ["gemma4", "gemma4_text", "inkling2_loop_text"] {
            XCTAssertTrue(try inspect("demo-embedding", #"{"model_type":"\#(family)"}"#).supportsChat(useGPU: false), family)
        }
        XCTAssertFalse(try inspect("demo-embedding", #"{"model_type":"inkling2_loop"}"#).supportsChat(useGPU: false))
    }

    private let inkling = #"""
    {"model_type":"inkling2_loop","text_config":{"model_type":"inkling2_loop_text","num_hidden_layers":24,
     "n_layers_per_attn_res_block":6,"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"is_varloop":false}}}
    """#

    func testInklingUsesStoredLayersAndSeparatePasses() throws {
        let model = try inspect("inkling", inkling)
        let loop = try XCTUnwrap(model.loop)
        XCTAssertEqual([loop.prelude, loop.core, loop.passes, loop.coda], [6, 12, 3, 6])
        XCTAssertEqual([loop.stored, loop.applications], [24, 48])
        for (passes, count) in [(1, 24), (64, 780)] {
            let config = inkling.replacingOccurrences(of: #""num_passes":3"#, with: #""num_passes":\#(passes)"#)
            XCTAssertEqual(try inspect("inkling", config).loop?.applications, count)
        }
    }

    func testInklingRejectsInvalidGeometryWithoutInferringChat() throws {
        for (field, bad) in [
            (#""core_start":6"#, ["0", "-6", "5", "18", "null"]),
            (#""core_end":18"#, ["17", "30", "true"]),
            (#""num_passes":3"#, ["0", "65", "true", "3.0", "3.5", #""3""#, "18446744073709551615"]),
            (#""num_hidden_layers":24"#, ["16777217", "false"]),
            (#""n_layers_per_attn_res_block":6"#, ["0", "4"]),
            (#""is_varloop":false"#, ["true", "0"])
        ] {
            for value in bad {
                let replacement = String(field.prefix { $0 != ":" }) + ":" + value
                let model = try inspect("demo", inkling.replacingOccurrences(of: field, with: replacement))
                XCTAssertEqual(model.format, .inkling)
                XCTAssertNil(model.loop, replacement)
                XCTAssertNil(model.layerSummary)
            }
        }
    }

    @MainActor
    func testOnlyTopLevelInklingOverridesTheNameAndTextTower() throws {
        let config = #"""
        {"model_type":"inkling2_loop","text_config":{"model_type":"qwen3_5_text","num_hidden_layers":24},
         "vision_config":{"patch_size":16,"spatial_merge_size":2},
         "image_token_id":1,"vision_start_token_id":2,"vision_end_token_id":3}
        """#
        for name in ["qwen3.5-0.8b", "bge-small-en-v1.5", "demo-embedding"] {
            var model = try inspect(name, config)
            XCTAssertEqual(model.libraryTask, .inspect)
            let matches = GetModelsSheet.search("inspect", in: [model]).local
            XCTAssertEqual(matches.map(\.id), [model.id])
            XCTAssertNil(try XCTUnwrap(matches.first).entry)
            for task in ["Chat", "Host", "Serve", "Embed", "Train", "Quantize", "Images", "Compare"] {
                let rows = GetModelsSheet.search(task, in: [model]).local
                XCTAssertEqual(rows.map(\.id), name == "demo-embedding" && task == "Embed" ? [model.id] : [], task)
                XCTAssertNil(rows.first?.setup)
            }
            for filter in [GetModelsSheet.Filter.chat, .embed] {
                XCTAssertTrue(GetModelsSheet.search("", in: [model], filter: filter).local.isEmpty)
            }
            XCTAssertNil(model.loop)
            XCTAssertFalse(model.canTrain)
            XCTAssertFalse(model.canEmbedText)
            XCTAssertFalse(model.canServeEmbeddings)
            XCTAssertNil(model.imageEncoder)
            model.adapters = [AdapterInfo(name: "A", path: model.path, sizeBytes: 1, baseModel: name, weightFile: model.path)]
            XCTAssertTrue(model.chatAdapters.isEmpty)
        }
        let nested = #"{"model_type":"qwen3_5","text_config":{"model_type":"inkling2_loop"}}"#
        XCTAssertTrue(try inspect("demo-embedding", nested).canServe)
    }

    @MainActor
    func testOpenPageAndSidebarAgreeOnTheModel() throws {
        let chat = try inspect("renamed", #"{"model_type":"qwen3_5"}"#)
        let encoder = try inspect("all-minilm-l6-v2", #"{"model_type":"bert"}"#, tokenizer: "vocab.txt")
        let store = AppStore(restoringSession: false)
        store.models = [chat, encoder]
        for screen in Screen.allCases {
            store.selection = screen
            XCTAssertEqual(store.shownModel, screen == .embed ? encoder : chat, screen.rawValue)
        }
        // A click opens a page that works on the model, unless the open page already does.
        for (screen, model, opened) in [(Screen.embed, chat, Screen.chat), (.chat, encoder, .embed),
                                        (.quantize, encoder, .quantize), (.embed, encoder, .embed)] {
            store.selection = screen
            store.selectSidebarModel(model)
            XCTAssertEqual(store.selection, opened)
            XCTAssertEqual(store.shownModel, model)
        }
        // Before a chat model was ever chosen, Chat does not claim a text encoder.
        let fresh = AppStore(restoringSession: false)
        fresh.models = [encoder]
        fresh.selection = .chat
        XCTAssertNil(fresh.shownModel)
        fresh.selectSidebarModel(encoder)
        XCTAssertEqual(fresh.selection, .embed)
        XCTAssertEqual(fresh.shownModel, encoder)
        fresh.models = [encoder, chat]
        fresh.selection = .chat
        XCTAssertEqual(fresh.shownModel, chat)
        fresh.models = [try inspect("other", #"{"model_type":"qwen3_5"}"#), chat]
        fresh.chatSelectedModelName = chat.name
        XCTAssertEqual(fresh.shownModel, chat)
    }

    func testLayerKindsHaveReadableNames() throws {
        let config = #"{"model_type":"qwen3_5","layer_types":["linear_attention","linear_attention","full_attention"]}"#
        XCTAssertEqual(try inspect("renamed", config).layerSummary, "2 linear · 1 full attention")
    }

    @MainActor
    func testStandaloneLauncherNeverReceivesInkling() throws {
        // See the_standalone_server_refuses_an_inkling2_checkpoint_by_name in the Inkling 2 provider tests.
        // Only lattice serve admits safetensors on CPU. Neither format goes to lattice_serve.
        var calls = [[String]]()
        let server = ServeController(launch: { args in calls.append(args); return nil })
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let header = Data(#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.utf8)
        let weights = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + Data(count: 4)
        for (file, data) in [("model.safetensors", weights), ("weights.q4", Data("q4".utf8))] {
            let dir = root.appendingPathComponent(file)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            try data.write(to: dir.appendingPathComponent(file))
            let stale = try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
            XCTAssertTrue(stale.canServe)
            try Data(#"{"model_type":"inkling2_loop"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
            let model = try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
            XCTAssertEqual(model.format, .inkling)
            XCTAssertNil(model.loop)
            XCTAssertFalse(model.supportsChat(useGPU: false))
            XCTAssertFalse(model.supportsChat(useGPU: true))
            XCTAssertFalse(server.start(model: model))
            XCTAssertFalse(server.start(model: stale))
            XCTAssertTrue(calls.isEmpty, file)
        }
        let qwen = try inspect("qwen", #"{"model_type":"qwen3_5"}"#)
        XCTAssertFalse(server.start(model: qwen))
        XCTAssertEqual(calls, [["--model", qwen.path.path, "--host", "127.0.0.1", "--port", "11435"]])
    }

    @MainActor
    func testInklingCommandAndSidebarKeepTheLastChatModel() throws {
        let model = try inspect("local-inkling", inkling)
        let qwen = try inspect("qwen", qwen3)
        let store = AppStore(restoringSession: false)
        store.models = [model, qwen]
        XCTAssertEqual(store.defaultModel, qwen)
        store.selectSidebarModel(qwen)
        store.chatUseGPU = false
        store.loadModel(model)
        XCTAssertFalse(store.chatUseGPU)
        XCTAssertEqual(store.targetModel, qwen)
        let view = ContentView(store: store)
        for screen in Screen.allCases {
            store.selectSidebarModel(qwen)
            store.selection = .chat
            view.handleCommand(screen.rawValue, ["", "Inkling"])
            XCTAssertEqual(store.selection, .inspect)
            XCTAssertEqual(store.targetModel, model)
            XCTAssertEqual(store.chatSelectedModelName, qwen.name)
        }
    }

    private func mutableQwen() throws -> (ModelInfo, URL) {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: dir) }
        try Data([1]).write(to: dir.appendingPathComponent("model.safetensors"))
        let file = dir.appendingPathComponent("config.json")
        try Data(qwen3.utf8).write(to: file)
        return (try XCTUnwrap(LatticeBridge.inspectModelDir(dir)), file)
    }

    @MainActor
    func testInklingBlocksPendingConversionAfterRefresh() throws {
        let (before, file) = try mutableQwen()
        let copies = [QuantMethod.q4, .quarot].map { QuantConfig(modelDir: before.path, method: $0, dryRun: true) }
        for plan in copies { XCTAssertEqual(try plan.prepare(), 1) }
        try Data(#"{"model_type":"inkling2_loop"}"#.utf8).write(to: file)
        for plan in copies {
            XCTAssertThrowsError(try plan.prepare()) { XCTAssertTrue($0.localizedDescription.contains("Inkling 2")) }
        }
    }

    @MainActor
    private func staleRetries() throws -> (AppStore, [GenConfig], URL) {
        let (before, file) = try mutableQwen()
        let store = AppStore(restoringSession: false)
        store.models = [before]
        let retries = [false, true].map { GenConfig(modelDir: before.path, prompt: "Hello", useGPU: $0) }
        for retry in retries { XCTAssertNil(retry.adapterError(in: store.models)) }
        try Data(#"{"model_type":"inkling2_loop"}"#.utf8).write(to: file)
        for retry in retries { XCTAssertNotNil(retry.adapterError(in: store.models)) }
        return (store, retries, file)
    }

    @MainActor
    func testInklingBlocksRetryAfterRefresh() throws {
        let (store, retries, file) = try staleRetries()
        let before = try XCTUnwrap(store.models.first)
        for retry in retries {
            let reason = try XCTUnwrap(retry.adapterError(in: store.models))
            XCTAssertTrue(reason.contains("Inkling 2"))
            let active = LiveRun(kind: .chat, modelName: before.name)
            XCTAssertTrue(store.begin(active))
            XCTAssertEqual(store.runGenerate(retry).failureReason, reason)
            XCTAssertTrue(store.liveRun === active)
            store.liveRun = nil
            if retry.useGPU {
                let session = RunHandle()
                try session.start(LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
                defer { session.stop() }
                store.installChatSession(session, for: retry, turn: nil)
                store.warmChatSession(retry)
                XCTAssertEqual(store.chatLoadError, reason)
                XCTAssertTrue(store.isChatSessionWarm)
            }
        }
        try Data(qwen3.utf8).write(to: file)
        for retry in retries { XCTAssertNil(retry.adapterError(in: store.models)) }
    }

    @MainActor
    func testRetryIgnoresNestedInklingConfig() throws {
        let (store, retries, file) = try staleRetries()
        try Data(#"{"model_type":"qwen3_5","text_config":{"model_type":"inkling2_loop"}}"#.utf8).write(to: file)
        for retry in retries { XCTAssertNil(retry.adapterError(in: store.models)) }
    }

    @MainActor
    func testRetryAllowsRemovedConfig() throws {
        let (store, retries, file) = try staleRetries()
        try FileManager.default.removeItem(at: file)
        for retry in retries { XCTAssertNil(retry.adapterError(in: store.models)) }
    }

    @MainActor
    func testCachedInklingStillBlocksRetryAfterConfigRestore() throws {
        let (store, retries, file) = try staleRetries()
        let dir = try XCTUnwrap(store.models.first?.path)
        let after = try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
        try Data(qwen3.utf8).write(to: file)
        for retry in retries {
            XCTAssertNil(retry.adapterError(in: store.models))
            XCTAssertNotNil(retry.adapterError(in: [after]))
            var restored = retry
            restored.modelDir = URL(fileURLWithPath: dir.path, isDirectory: false)
            XCTAssertNotNil(restored.adapterError(in: [after]))
        }
    }

    @MainActor
    func testStandaloneRechecksBothFoldersBeforeReplacingTheServer() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        func model(_ name: String, _ config: String, _ tokenizer: String) throws -> ModelInfo {
            let dir = root.appendingPathComponent(name)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            for file in ["model.safetensors", tokenizer] {
                try Data([1]).write(to: dir.appendingPathComponent(file))
            }
            try Data(config.utf8).write(to: dir.appendingPathComponent("config.json"))
            return try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
        }
        let qwen = try model("qwen", qwen3, "tokenizer.json")
        let bert = try model("bge-small-en-v1.5", #"{"model_type":"bert"}"#, "vocab.txt")
        var launches = 0
        let first = RunHandle()
        let server = ServeController(launch: { _ in
            launches += 1
            let spec = LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: [])
            return (launches == 1 ? first : RunHandle(), spec)
        })
        defer { server.stop() }
        XCTAssertTrue(server.start(model: qwen, embedding: bert))
        first.onEvent?(.ready)
        for entry in [qwen, bert] {
            let file = entry.path.appendingPathComponent("config.json")
            let original = try Data(contentsOf: file)
            try Data(#"{"model_type":"inkling2_loop"}"#.utf8).write(to: file)
            XCTAssertFalse(server.start(model: qwen, embedding: bert))
            XCTAssertTrue(server.lastError?.contains("Inkling 2") == true)
            XCTAssertEqual(launches, 1)
            XCTAssertFalse(first.stopped)
            XCTAssertTrue(server.isReady)
            try original.write(to: file)
        }
        XCTAssertTrue(server.start(model: qwen, embedding: bert))
        XCTAssertEqual(launches, 2)
    }

    func testNonStringNestedTypeUsesRootOnlyForClassification() throws {
        let model = try inspect("demo-e5", #"{"model_type":"qwen3_5","text_config":{"model_type":7,"num_hidden_layers":24}}"#)
        XCTAssertTrue(model.supportsChat(useGPU: false))
        XCTAssertFalse(model.canTrain)
    }

    func testFallbackUsesWholeFolderWords() throws {
        for name in ["stage5", "mybge", "gteaway", "nonembedding", "minilms", "E5AAAAAA-AAAA-4AAA-9AAA-AAAAAAAAAAAA"] {
            XCTAssertTrue(try inspect(name, nil).supportsChat(useGPU: false), name)
        }
        for name in ["E5-small", "txt_E5", "my-BGE", "GTE.v1", "MiniLM-local", "Qwen3-Embedding-demo", "EmbeddingGemma-v2"] {
            XCTAssertEqual(try inspect(name, #"{"model_type":"unknown"}"#).format, .embedding, name)
        }
        XCTAssertEqual(try inspect("local-e5", "{").format, .embedding)
    }

    func testConfigReaderLeavesNonFileInputUntouched() throws {
        let pipe = Pipe()
        defer { try? pipe.fileHandleForReading.close() }
        let json = Data(#"{"torch_dtype":"float32"}"#.utf8)
        try pipe.fileHandleForWriting.write(contentsOf: json)
        try pipe.fileHandleForWriting.close()
        let input = URL(fileURLWithPath: "/dev/fd/\(pipe.fileHandleForReading.fileDescriptor)")
        XCTAssertNil(LatticeBridge.readConfig(input))
        let reader = try FileHandle(forReadingFrom: input)
        defer { try? reader.close() }
        XCTAssertEqual(try reader.readToEnd(), json)
    }

    func testInspectSeparatesFormatFromConfiguredTextDtype() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let dir = root.appendingPathComponent("all-minilm-l6-v2")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        for name in ["model.safetensors", "vocab.txt"] {
            try Data([1]).write(to: dir.appendingPathComponent(name))
        }
        let file = dir.appendingPathComponent("config.json")
        for (json, expected) in [
            ("{}", nil),
            (#"{"dtype":"invalid"}"#, nil),
            (#"{"torch_dtype":"float16","dtype":"fp16"}"#, "F16"),
            (#"{"dtype":"bf16","torch_dtype":"float32"}"#, nil),
            (#"{"dtype":null,"torch_dtype":"float32"}"#, nil),
            (#"{"dtype":"fp32","text_config":{"dtype":false}}"#, nil),
            (#"{"dtype":"f32","text_config":{}}"#, "F32"),
            (#"{"dtype":"f32","text_config":{"dtype":"torch.bfloat16"}}"#, "BF16"),
        ] as [(String, String?)] {
            try Data(json.utf8).write(to: file)
            let model = try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
            XCTAssertEqual(model.dtype, expected, json)
            XCTAssertEqual(model.format, .embedding)
        }
        try Data([1]).write(to: root.appendingPathComponent("layer.q4"))
        try Data(#"{"torch_dtype":"bfloat16"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
        let quantized = try XCTUnwrap(LatticeBridge.inspectModelDir(root))
        XCTAssertEqual(quantized.format, .q4)
        XCTAssertEqual(quantized.dtype, "BF16")
    }

    @MainActor
    func testDownloadUsesTheLibraryPathFromAnotherWorkingDirectory() async throws {
        let store = AppStore(restoringSession: false)
        let entry = try XCTUnwrap(curatedCatalog.first)
        let fm = FileManager.default
        let cwd = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: cwd, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: cwd) }

        store.downloadModel(entry) { _, _ in
            let check = #"test . -ef "$1" && test "$LATTICE_MODEL_CACHE" = "$2""#
            return LaunchSpec(executable: URL(fileURLWithPath: "/bin/sh"),
                              arguments: ["-c", check, "download", cwd.path, store.modelCachePath], cwd: cwd)
        }
        let transfer = try XCTUnwrap(store.downloads[entry.id])
        let exit = expectation(description: "checked the download environment")
        transfer.onExit = { code in
            XCTAssertEqual(code, 0)
            exit.fulfill()
        }
        await fulfillment(of: [exit], timeout: 5)
    }

    func testExitAloneCannotConfirmInstallation() {
        for entry in curatedCatalog {
            let id = entry.id
            XCTAssertEqual(entry.source?.absoluteString, "https://huggingface.co/\(entry.repo)")
            let config = DownloadConfig(canonicalName: id)
            XCTAssertEqual(config.args, ["--model", id, "--download-only", "--json"])
            let line = #"@@lattice {"ev":"download_done","model":"\#(id)","ok":true}"#
            guard case .downloadDone(let ok) = LatticeEventParser.parse(line: line) else { return XCTFail(line) }
            XCTAssertNil(config.failure(ok, exit: 0), id)
            XCTAssertNotNil(config.failure(ok, exit: 1), id)
            XCTAssertNotNil(config.failure(nil, exit: 0), id)
            XCTAssertNotNil(config.failure(.init(model: "other", ok: true), exit: 0), id)
            let failed = LatticeEvent.DownloadDone(model: id, ok: false, error: "offline")
            XCTAssertEqual(config.failure(failed, exit: 1), "offline", id)
            XCTAssertEqual(config.failure(failed, exit: 0), "offline", id)
        }
    }

    @MainActor
    func testFinalEventArrivesBeforeExitEvenWithoutNewline() async throws {
        let handle = RunHandle()
        let exit = expectation(description: "process completed")
        var events: [String] = []
        handle.onEvent = { event in
            if case .downloadDone(let receipt) = event { events.append(receipt.model ?? "") }
        }
        handle.onExit = { code in
            XCTAssertEqual(code, 0)
            XCTAssertEqual(events, ["first", "last"])
            exit.fulfill()
        }
        let lines = ["first", "last"].map { #"@@lattice {"ev":"download_done","model":"\#($0)","ok":true}"# }
        try handle.start(.init(executable: URL(fileURLWithPath: "/usr/bin/printf"),
                               arguments: ["%s", lines.joined(separator: "\n")], cwd: nil))
        await fulfillment(of: [exit], timeout: 5)
    }

    func testImportMaterializesEverySnapshotFileBeforePublish() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let hub = root.appendingPathComponent("hub")
        let source = hub.appendingPathComponent("snapshots/qwen3-embedding-4b", isDirectory: true)
        let cache = root.appendingPathComponent("models")
        let dest = cache.appendingPathComponent(source.lastPathComponent)
        try fm.createDirectory(at: source.appendingPathComponent(".nested"), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let blobs = hub.appendingPathComponent("blobs")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        let index = #"{"weight_map":{"x":"shard.safetensors","y":"head.safetensors"}}"#
        let files = [
            ("config.json", "../../blobs/config", "{}"),
            ("model.safetensors.index.json", blobs.appendingPathComponent("index").path, index),
            ("shard.safetensors", "../../blobs/weights", "weights"),
            ("head.safetensors", blobs.appendingPathComponent("head").path, "head"),
            ("tokenizer.json", "actual.json", "{}"),
            (".nested/extra", blobs.appendingPathComponent("extra").path, "extra")
        ]
        for (name, path, value) in files {
            try Data(value.utf8).write(to: URL(fileURLWithPath: path, relativeTo: source))
            try fm.createSymbolicLink(atPath: source.appendingPathComponent(name).path, withDestinationPath: path)
        }
        try LatticeBridge.importFolder(source, into: cache)
        try fm.removeItem(at: hub)
        for (name, _, value) in files {
            let file = dest.appendingPathComponent(name)
            XCTAssertEqual(try fm.attributesOfItem(atPath: file.path)[.type] as? FileAttributeType, .typeRegular)
            XCTAssertEqual(try Data(contentsOf: file), Data(value.utf8))
        }
        XCTAssertEqual(LatticeBridge.weightBytes(in: dest), 11)
        XCTAssertEqual(LatticeBridge.inspectModelDir(dest)?.format, .embedding)
    }

    func testImportRefusesDirectoryBrokenAndCyclicLinksWithoutPublishing() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let cache = root.appendingPathComponent("models")
        let source = root.appendingPathComponent("snapshot")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        try Data("{}".utf8).write(to: source.appendingPathComponent("config.json"))
        try Data([1]).write(to: source.appendingPathComponent("model.safetensors"))
        let link = source.appendingPathComponent("extra")
        for target in [".", "missing", "extra"] {
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: target)
            XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: cache)) { error in
                XCTAssertTrue(error.localizedDescription.contains("regular files"))
            }
            XCTAssertEqual(try fm.contentsOfDirectory(atPath: cache.path), [])
            try fm.removeItem(at: link)
        }
    }

    func testImportThroughLinkedModelFolderUsesItsResolvedRoot() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let stored = root.appendingPathComponent("volume/model")
        let selected = root.appendingPathComponent("chosen")
        let cache = root.appendingPathComponent("library")
        try fm.createDirectory(at: stored, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: stored.appendingPathComponent("config.json"))
        try Data([1]).write(to: stored.appendingPathComponent("model.safetensors"))
        try fm.createSymbolicLink(atPath: selected.path, withDestinationPath: stored.path)
        try LatticeBridge.importFolder(selected, into: cache)
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: cache.path), ["chosen"])
        XCTAssertEqual(LatticeBridge.weightBytes(in: cache.appendingPathComponent("chosen")), 1)
    }

    private func assertRefusedLink(_ source: URL, to target: URL, cache: URL, name: String = "model.safetensors") throws {
        let fm = FileManager.default
        try Data([1]).write(to: target)
        let link = source.appendingPathComponent(name)
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: target.path)
        defer { try? fm.removeItem(at: link) }
        XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: cache)) { error in
            XCTAssertTrue(error.localizedDescription.contains("regular files"))
        }
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: cache.path), [])
    }

    func testImportRejectsExternalLinksAndFalseSnapshotPaths() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let cache = root.appendingPathComponent("library")
        let source = root.appendingPathComponent("other/rev")
        let blob = root.appendingPathComponent("blobs/file")
        let alias = root.appendingPathComponent("snapshots/alias")
        for dir in [source, blob.deletingLastPathComponent(), alias.deletingLastPathComponent()] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try Data("{}".utf8).write(to: source.appendingPathComponent("config.json"))
        try assertRefusedLink(source, to: root.appendingPathComponent("outside"), cache: cache)
        try assertRefusedLink(source, to: blob, cache: cache)
        try fm.createSymbolicLink(atPath: alias.path, withDestinationPath: source.path)
        try assertRefusedLink(alias, to: blob, cache: cache)
        try Data([1]).write(to: source.appendingPathComponent("model.safetensors"))
        try assertRefusedLink(source, to: root.appendingPathComponent("notes"), cache: cache, name: ".sidecar")
    }

    func testImportRejectsSnapshotLinksBeyondTheBlobStore() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let cache = root.appendingPathComponent("library")
        let source = root.appendingPathComponent("snapshots/rev")
        let blobs = root.appendingPathComponent("blobs")
        let lookalike = root.appendingPathComponent("blobs-evil")
        let other = root.appendingPathComponent("other")
        for dir in [source, blobs, lookalike, other] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try Data("{}".utf8).write(to: source.appendingPathComponent("config.json"))
        try assertRefusedLink(source, to: other.appendingPathComponent("file"), cache: cache)
        try assertRefusedLink(source, to: lookalike.appendingPathComponent("file"), cache: cache)
        try fm.moveItem(at: blobs, to: root.appendingPathComponent("original"))
        try fm.createSymbolicLink(atPath: blobs.path, withDestinationPath: lookalike.path)
        try assertRefusedLink(source, to: blobs.appendingPathComponent("file"), cache: cache)
    }

    func testStagedImportValidatesShardsAndNeverReplaces() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let cache = root.appendingPathComponent("models")
        let source = root.appendingPathComponent("Qwen3-Embedding-4B")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let dest = cache.appendingPathComponent("qwen3-embedding-4b")
        let index = source.appendingPathComponent("model.safetensors.index.json")
        try Data("{}".utf8).write(to: source.appendingPathComponent("config.json"))
        try Data(#"{"weight_map":{"x":"../a.safetensors"}}"#.utf8).write(to: index)
        XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: cache))
        try Data(#"{"weight_map":{"x":"a.safetensors","y":"b.safetensors"}}"#.utf8).write(to: index)
        try Data([1]).write(to: source.appendingPathComponent("a.safetensors"))
        XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: cache))
        let part = source.appendingPathComponent("b.safetensors")
        try Data([2]).write(to: part)
        XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: cache))
        XCTAssertFalse(fm.fileExists(atPath: dest.path))
        try Data("{}".utf8).write(to: source.appendingPathComponent("tokenizer.json"))
        XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: source))
        try LatticeBridge.importFolder(source, into: cache)
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: cache.path), ["qwen3-embedding-4b"])
        XCTAssertEqual(LatticeBridge.inspectModelDir(dest)?.format, .embedding)
        try Data([3]).write(to: part)
        XCTAssertThrowsError(try LatticeBridge.importFolder(source, into: cache))
        XCTAssertEqual(try Data(contentsOf: dest.appendingPathComponent("b.safetensors")), Data([2]))
    }
}
