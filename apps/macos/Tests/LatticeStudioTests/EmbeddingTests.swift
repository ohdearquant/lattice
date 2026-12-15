import XCTest
@testable import Lattice

final class EmbeddingTests: XCTestCase {
    private let folder = URL(fileURLWithPath: "/Local Library/embeddinggemma-2", isDirectory: true)
    private var batch: EmbedConfig {
        EmbedConfig(model: "embeddinggemma-2", texts: ["a", "b"], folder: folder)
    }
    private var result: LatticeEvent.EmbedDone {
        .init(model: batch.model, dims: 2, count: 2, cosine: [[1, -0.6], [-0.6, 1]], preview: [[1, 0], [-0.6, 0.8]], ms: 7)
    }

    func testTextCatalogMatchesTheTenCLIIdentifiers() {
        let ids = curatedCatalog.filter(\.isEmbedding).map(\.id)
        XCTAssertEqual(ids.sorted(), [
            "all-minilm-l6-v2", "bge-base-en-v1.5", "bge-large-en-v1.5", "bge-small-en-v1.5",
            "embeddinggemma-2", "multilingual-e5-base", "multilingual-e5-small",
            "paraphrase-multilingual-minilm-l12-v2", "qwen3-embedding-0.6b", "qwen3-embedding-4b"
        ])
        for id in ids {
            var run = EmbedConfig(model: id, texts: ["--metal", "two words"], folder: folder)
            XCTAssertEqual(run.args, ["--model", id, "--text", "--metal", "--text", "two words", "--json"])
            XCTAssertEqual(run.environment["LATTICE_OFFLINE"], "1")
            XCTAssertEqual(run.environment["LATTICE_MODEL_CACHE"], "/Local Library")
            XCTAssertEqual(run.environment["LATTICE_EMBEDDINGGEMMA2_MODEL_DIR"], id == "embeddinggemma-2" ? folder.path : nil)
            XCTAssertEqual(run.environment["LATTICE_QWEN_MODEL_DIR"], id.hasPrefix("qwen") ? folder.path : nil)
            run.texts = []
            XCTAssertNotNil(run.inputError)
        }
    }

    func testRejectInputsThatWouldBeTruncatedOrMixed() {
        var run = batch
        for texts in [Array(repeating: "a", count: 9), ["x\0y"], [String(repeating: "🙂", count: 4097)]] {
            run.texts = texts
            XCTAssertNotNil(run.inputError)
        }
        run.images = [folder]
        run.texts = ["a"]
        XCTAssertNotNil(run.inputError)
        run.alignment = 32
        XCTAssertNotNil(run.inputError)
    }

    func testImageModeUsesFolderPromptAndPoolAndChecksReceipt() throws {
        let dir = folder.deletingLastPathComponent().appendingPathComponent("Qwen 3.5")
        var run = EmbedConfig(model: "qwen 3.5", texts: [], folder: dir, images: [dir.appendingPathComponent("1.png")],
                              alignment: 32, prompt: "A city")
        XCTAssertEqual(run.args, ["--vision-model-dir", dir.path, "--pooling", "mean_visual", "--prompt", "A city",
                                  "--image", run.images[0].path, "--json"])
        XCTAssertNil(run.inputError)
        run.lastToken = true
        XCTAssertTrue(run.args.contains("last_token"))
        var event = LatticeEvent.EmbedDone(model: dir.path, dims: 1, count: 1, cosine: [[1]], preview: [[1]], ms: 0)
        XCTAssertFalse(run.accepts(event))
        event.images = 1
        XCTAssertTrue(run.accepts(event))
        event.token_counts = [.init(before_truncation: 2, embedded: 1)]
        XCTAssertFalse(run.accepts(event))
        event.token_counts = nil
        event.model = run.model
        XCTAssertFalse(run.accepts(event))
        let json = #"@@lattice {"ev":"embed_done","model":"a","dims":1,"count":1,"cosine":[[1]],"preview":[[1]],"ms":0,"images":1}"#
        guard case .embedDone(let parsed) = LatticeEventParser.parse(line: json) else { return XCTFail(json) }
        XCTAssertEqual(parsed.images, 1)
    }

    func testMissingOrUnalignedImagesFailBeforeLaunch() throws {
        let png = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
        var request = EmbedConfig(model: "qwen", texts: [], folder: folder, images: [png], alignment: 32)
        XCTAssertNotNil(request.imageError())
        let pixel = try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
        try pixel.write(to: png)
        defer { try? FileManager.default.removeItem(at: png) }
        XCTAssertTrue(request.imageError()?.contains("1 × 1") == true)
        request.alignment = 1
        XCTAssertNil(request.imageError())
    }

    func testNoticeTracksOnlyTheSelectedPair() {
        var request = batch
        request.texts += batch.texts
        let fits = #"{"before_truncation":256,"embedded":256}"#
        let cut = #"{"before_truncation":257,"embedded":256}"#
        let json = #"@@lattice {"ev":"embed_done","model":"embeddinggemma-2","dims":1,"count":4,"ms":2,"# +
            #""cosine":[[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1]],"preview":[[1],[1],[1],[1]],"# +
            #""token_counts":[\#(fits),\#(cut),\#(fits),\#(cut)]}"#
        guard case .embedDone(let parsed) = LatticeEventParser.parse(line: json) else { return XCTFail(json) }
        XCTAssertTrue(request.accepts(parsed))
        XCTAssertEqual(parsed.cutNotice(for: (0, 1)),
                       "Item 2 was cut to 256 tokens. Text beyond that limit didn’t count toward this score.")
        XCTAssertNil(parsed.cutNotice(for: (0, 2)))
        XCTAssertEqual(parsed.cutNotice(for: (1, 2)), parsed.cutNotice(for: (0, 1)))
        XCTAssertEqual(parsed.cutNotice(for: (1, 3)),
                       "Item 2 was cut to 256 tokens. Item 4 was cut to 256 tokens. Text beyond those limits didn’t count toward this score.")
    }

    @MainActor
    func testUnknownEngineStillPublishesTheScoreWithoutANotice() async throws {
        let cargo = LaunchSpec(executable: folder.appendingPathComponent("cargo"), arguments: ["run", "--bin", "embed", "--"])
        let build = await batch.prepare(cargo)
        XCTAssertEqual(build.arguments, cargo.arguments + batch.args)
        let legacy = #"@@lattice {"ev":"embed_done","model":"embeddinggemma-2","dims":1,"count":2,"cosine":[[1,-1],[-1,1]],"preview":[[1],[-1]],"ms":2}"#
        guard case .embedDone(let original) = LatticeEventParser.parse(line: legacy) else { return XCTFail(legacy) }
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .embed, modelName: batch.model)
        run.embedConfig = batch
        XCTAssertTrue(store.begin(run))
        store.consume(.embedDone(original), into: run)
        store.finish(run, code: 0)
        XCTAssertEqual(run.status, .done)
        XCTAssertNil(run.failureReason)
        let published = try XCTUnwrap(run.embed)
        XCTAssertNil(published.cutNotice(for: (0, 1)))
        XCTAssertEqual(published.cosine?[0][1], -1)
    }

    @MainActor
    func testHelpOnlyOncePerEngineRevisionAndNeverForImages() async throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let base = LaunchSpec(executable: dir.appendingPathComponent("embed"), arguments: [], cwd: dir)
        func install(_ flag: String, exit: Int = 0) throws {
            let script = """
            #!/bin/sh
            echo probe >> probes
            [ "$#" = 1 ] && [ "$1" = --help ] && [ "$LATTICE_OFFLINE" = 1 ] || exit 2
            echo '  \(flag)   With --json, include counts.' >&2
            exit \(exit)
            """
            try Data(script.utf8).write(to: base.executable, options: .atomic)
            try fm.setAttributes([.posixPermissions: 0o700, .modificationDate: Date(timeIntervalSince1970: 1)],
                                 ofItemAtPath: base.executable.path)
        }
        func probes() throws -> Int {
            try String(contentsOf: dir.appendingPathComponent("probes"), encoding: .utf8).split(separator: "\n").count
        }

        try install("--token-counts")
        var cargo = base
        cargo.arguments = ["run", "--bin", "embed", "--"]
        _ = await batch.prepare(cargo)
        let photos = EmbedConfig(model: "vision", texts: [], folder: folder, images: [folder], alignment: 32)
        let image = await photos.prepare(base)
        XCTAssertEqual(image.arguments, photos.args)
        XCTAssertFalse(fm.fileExists(atPath: dir.appendingPathComponent("probes").path))
        for _ in 0..<2 {
            let current = await batch.prepare(base)
            XCTAssertEqual(current.arguments, batch.args + ["--token-counts"])
        }
        XCTAssertEqual(try probes(), 1)
        try install("--token-countx")
        for _ in 0..<2 {
            let old = await batch.prepare(base)
            XCTAssertEqual(old.arguments, batch.args)
        }
        XCTAssertEqual(try probes(), 2)
        try install("--token-counts", exit: 1)
        for _ in 0..<2 {
            let failed = await batch.prepare(base)
            XCTAssertEqual(failed.arguments, batch.args)
        }
        XCTAssertEqual(try probes(), 4)
    }

    func testRejectMalformedResults() {
        XCTAssertTrue(batch.accepts(result))
        let corrupt: [(inout LatticeEvent.EmbedDone) -> Void] = [
            { $0.token_counts = [] },
            { $0.token_counts = Array(repeating: .init(before_truncation: 1, embedded: 2), count: 2) },
            { $0.token_counts = Array(repeating: .init(before_truncation: 1, embedded: 0), count: 2) },
            { $0.model = "elsewhere" }, { $0.images = 2 }, { $0.count = 3 }, { $0.ms = nil }, { $0.ms = -1 },
            { $0.preview = nil }, { $0.preview = [[0], [0]] }, { $0.preview?[0][0] = .infinity },
            { $0.cosine = nil }, { $0.cosine = [[1, 0]] }, { $0.cosine = [[1], [1, 1]] },
            { $0.cosine?[0][1] = 1.1 }, { $0.cosine?[1][0] = .nan }, { $0.dims = 0 }
        ]
        for alter in corrupt {
            var event = result
            alter(&event)
            XCTAssertFalse(batch.accepts(event))
        }
    }

    @MainActor
    func testOnlyOneReceiptFollowedBySuccessPublishesTheBatch() {
        let store = AppStore(restoringSession: false)
        for (count, exit, cancel) in [(0, 0, false), (1, 1, false), (2, 0, false), (1, 0, true), (1, 0, false)] {
            let run = LiveRun(kind: .embed, modelName: batch.model)
            run.embedConfig = batch
            XCTAssertTrue(store.begin(run))
            for _ in 0..<count { store.consume(.embedDone(result), into: run) }
            XCTAssertTrue(run.isActive)
            if cancel { store.stopJob() }
            store.finish(run, code: Int32(exit))
            let valid = count == 1 && exit == 0 && !cancel
            XCTAssertEqual(run.status, valid ? .done : .failed)
            XCTAssertEqual(run.embed, valid ? result : nil)
            XCTAssertEqual(store.runs.first?.status, run.status)
        }
    }

    @MainActor
    func testSwitchingToolsAndModalitiesKeepsInputsSeparate() throws {
        let store = AppStore(restoringSession: false)
        let text = ModelInfo(name: batch.model, path: folder, format: .embedding, dtype: "BF16",
                             sizeBytes: 100, fileCount: 3, hasTokenizer: true, isEmbedding: true)
        var image = text
        image.name = "qwen3.5-0.8b"
        image.path = folder.deletingLastPathComponent().appendingPathComponent(image.name)
        image.imageAlignment = 32
        image.isEmbedding = false
        image.format = .bf16
        store.models = [image, text]
        store.embedText = "a\n\n   \nb"
        store.embedImages = [folder.appendingPathComponent("a.png")]
        store.embedPrompt = "Describe"
        store.selectSidebarModel(text)
        XCTAssertEqual(store.embedRequest, batch)
        store.selection = .inspect
        store.selectSidebarModel(image)
        store.selection = .embed
        let photos = try XCTUnwrap(store.embedRequest)
        XCTAssertTrue(photos.texts.isEmpty)
        XCTAssertEqual(photos.images, store.embedImages)
        XCTAssertEqual(photos.prompt, "Describe")
        store.embedImageMode = false
        XCTAssertEqual(store.embedRequest, batch)
        store.models = [image]
        XCTAssertNil(store.embedRequest)
    }

    func testOnlyOriginalSingleShardVisionModelsAreOffered() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let dir = root.appendingPathComponent("vision-model", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        func write(_ file: String, _ text: String) throws {
            try Data(text.utf8).write(to: dir.appendingPathComponent(file))
        }
        try write("model.safetensors", "fixture")
        try write("tokenizer.json", "{}")
        try write("config.json", #"{"model_type":"qwen3_5","image_token_id":1,"vision_start_token_id":2,"vision_end_token_id":3,"vision_config":{"patch_size":16,"spatial_merge_size":2}}"#)
        XCTAssertEqual(LatticeBridge.inspectModelDir(dir)?.imageAlignment, 32)
        try write("model.safetensors.index.json", #"{"weight_map":{"t":"model.safetensors","v":"b.safetensors"}}"#)
        try write("b.safetensors", "fixture")
        XCTAssertNil(LatticeBridge.inspectModelDir(dir)?.imageAlignment)
        try write("model.safetensors.index.json", #"{"weight_map":{"v":"model.safetensors"}}"#)
        XCTAssertEqual(LatticeBridge.inspectModelDir(dir)?.imageAlignment, 32)
        try write("quantize_index.json", "[]")
        XCTAssertNil(LatticeBridge.inspectModelDir(dir)?.imageAlignment)
    }
}
