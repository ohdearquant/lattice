import XCTest
@testable import Lattice

final class EmbeddingTests: XCTestCase {
    private let folder = URL(fileURLWithPath: "/Local Library/embeddinggemma-2", isDirectory: true)
    private var batch: EmbedConfig {
        EmbedConfig(model: "embeddinggemma-2", texts: ["a", "b"], folder: folder)
    }
    private var legacyArgs: [String] { ["--model", batch.model, "--text", "a", "--text", "b", "--json"] }
    private var result: LatticeEvent.EmbedDone {
        .init(model: batch.model, dims: 2, count: 2, cosine: [[1, -0.6], [-0.6, 1]], preview: [[1, 0], [-0.6, 0.8]], ms: 7,
              token_counts: [.init(before_truncation: 3, embedded: 3), .init(before_truncation: 3, embedded: 3)])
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
            XCTAssertEqual(run.args, ["--model", id, "--text", "--metal", "--text", "two words", "--json", "--token-counts"])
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
        run.imageEncoder = .qwen(32)
        XCTAssertNotNil(run.inputError)
    }

    func testImageModeUsesFolderPromptAndPoolAndChecksReceipt() throws {
        let dir = folder.deletingLastPathComponent().appendingPathComponent("Qwen 3.5")
        var run = EmbedConfig(model: "qwen 3.5", texts: [], folder: dir, images: [dir.appendingPathComponent("1.png")],
                              imageEncoder: .qwen(32), prompt: "A city")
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
        event.token_counts = [.init(before_truncation: 1, embedded: 1)]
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
        var request = EmbedConfig(model: "qwen", texts: [], folder: folder, images: [png], imageEncoder: .qwen(32))
        XCTAssertNotNil(request.imageError())
        let pixel = try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
        try pixel.write(to: png)
        defer { try? FileManager.default.removeItem(at: png) }
        XCTAssertTrue(request.imageError()?.contains("1 × 1") == true)
        request.imageEncoder = .qwen(1)
        XCTAssertNil(request.imageError())
        request.imageEncoder = .gemma
        XCTAssertNil(request.imageError())
        let handle = try FileHandle(forWritingTo: png)
        defer { try? handle.close() }
        try handle.truncate(atOffset: 64 * 1024 * 1024 + 1)
        XCTAssertTrue(request.imageError()?.contains("64 MiB") == true)
    }

    func testGemmaUsesItsOwnImageCommandAndRequiresUnavailableSpace() {
        var run = EmbedConfig(model: "local copy", texts: [], folder: folder,
                              images: ["a.png", "b.jpg"].map { folder.appendingPathComponent($0) },
                              imageEncoder: .gemma, lastToken: true)
        let command = ["--model", "embeddinggemma-2", "--vision-model-dir", folder.path,
                       "--image", run.images[0].path, "--image", run.images[1].path]
        XCTAssertEqual(run.args, command + ["--identity", "--json"])
        run.prompt = "street scene"
        XCTAssertEqual(run.args, command + ["--prompt", run.prompt, "--identity", "--json"])
        XCTAssertEqual(run.environment["LATTICE_OFFLINE"], "1")
        let json = #"@@lattice {"ev":"embed_done","model":"\#(folder.path)","dims":1,"count":2,"images":2,"# +
            #""cosine":[[1,-1],[-1,1]],"preview":[[1],[-1]],"ms":7,"space":{"status":"unavailable"}}"#
        guard case .embedDone(var event) = LatticeEventParser.parse(line: json) else { return XCTFail(json) }
        XCTAssertTrue(run.accepts(event))
        let invalid: [[String: String]?] = [nil, [:], ["status": "full"], ["status": "unavailable", "id": "other"]]
        for value in invalid {
            event.space = value
            XCTAssertFalse(run.accepts(event))
        }
    }

    func testBatchTimeAndProcessorComeFromTheFinishedRun() {
        let json = #"@@lattice {"ev":"embed_done","model":"embeddinggemma-2","dims":2,"count":2,"ms":7,"backend":"metal","cosine":[[1,0],[0,1]],"preview":[[1,0],[0,1]],"token_counts":[{"before_truncation":3,"embedded":3},{"before_truncation":3,"embedded":3}]}"#
        guard case .embedDone(var event) = LatticeEventParser.parse(line: json) else { return XCTFail(json) }
        XCTAssertTrue(batch.accepts(event))
        XCTAssertEqual(event.engineSummary, "2 dimensions · Metal · Batch 7 ms (includes model load)")
        event.backend = "cpu"
        XCTAssertEqual(event.engineSummary, "2 dimensions · CPU · Batch 7 ms (includes model load)")
        event.token_counts = nil
        XCTAssertEqual(event.engineSummary, result.engineSummary)
        event.token_counts = result.token_counts
        event.backend = "new"
        XCTAssertEqual(event.engineSummary, result.engineSummary)
        XCTAssertEqual(result.engineSummary, "2 dimensions · Batch 7 ms (includes model load)")
        event.images = 2
        event.token_counts = nil
        event.backend = "metal"
        event.ms = 0
        XCTAssertEqual(event.engineSummary, "2 dimensions · Batch <1 ms (after model load)")
    }

    func testSingleCutUsesTheItemSentenceWithoutAScore() {
        let json = #"@@lattice {"ev":"embed_done","model":"all-minilm-l6-v2","dims":1,"count":1,"ms":2,"cosine":[[1]],"preview":[[1]],"token_counts":[{"before_truncation":257,"embedded":256}]}"#
        guard case .embedDone(let parsed) = LatticeEventParser.parse(line: json) else { return XCTFail(json) }
        let input = Array(repeating: "a", count: 255).joined(separator: " ")
        let request = EmbedConfig(model: "all-minilm-l6-v2", texts: [input], folder: folder)
        XCTAssertTrue(request.accepts(parsed))
        XCTAssertEqual(parsed.cutNotice(), "Item 1 was cut to 256 tokens.")
    }

    func testSingleNoticeNeedsOneTruncatedRow() {
        var one = LatticeEvent.EmbedDone(dims: 1, count: 1)
        XCTAssertNil(one.cutNotice())
        one.token_counts = [.init(before_truncation: 256, embedded: 256)]
        XCTAssertNil(one.cutNotice())
        var two = result
        two.token_counts = Array(repeating: .init(before_truncation: 257, embedded: 256), count: 2)
        XCTAssertNil(two.cutNotice())
        one.token_counts = two.token_counts
        XCTAssertNil(one.cutNotice())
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
        let build = try await batch.prepare(cargo)
        XCTAssertEqual(build.arguments, cargo.arguments + legacyArgs)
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

        let strict = LiveRun(kind: .embed, modelName: batch.model)
        strict.embedConfig = batch
        strict.expectsTokenCounts = true
        XCTAssertTrue(store.begin(strict))
        store.consume(.embedDone(original), into: strict)
        store.finish(strict, code: 0)
        XCTAssertEqual(strict.status, .failed)
        XCTAssertNil(strict.embed)
    }

    private let samples = [
        "Fresh bread from the oven.", "caf\u{e9}", "cafe\u{301}",
        "D\u{e9}jà vu à Montr\u{e9}al", "Việt Nam", "Hà Nội có mưa", "São Paulo", "mañana",
        "안녕하세요", "한국어 문장을 검색합니다", "내일 서울 날씨가 어때요?", "서울역에서 만나요.", "서울", "가격", "한글", "각",
        "ちょっとだけ待ってください。", "がぎぐげご", "東京で電車に乗る", "こんにちは", "오늘은 맑음", "ฝนตกไหม", "دبي", "μικρό",
        "\u{212b}", "Å", "\u{2126}", "Ω", "\u{212a}", "K", "\u{f900}", "豈",
        "Vô cùng cảm ơn", "سؤال", "हिंदी", "قُرْآن", "حمد", "გთხოვთ", "Dzień dobry",
        "カフェでコーヒーを飲む。",
        "각각", "한글을 입력합니다.", "오늘 하루는 어땠나요?", "বাংলা", "עברית", "всё хорошо", "Україна",
        "☕\u{fe0f} 🌊",
    ]

    private func tool(_ flags: [String], replacing prior: LaunchSpec? = nil, exit: Int = 0) throws -> LaunchSpec {
        let fm = FileManager.default
        let dir = prior?.cwd ?? fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        if prior == nil {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            addTeardownBlock { try? fm.removeItem(at: dir) }
        }
        let base = LaunchSpec(executable: dir.appendingPathComponent("embed"), arguments: [], cwd: dir)
        let script = """
        #!/bin/sh
        [ "$LATTICE_OFFLINE" = 1 ] || exit 2
        if [ "$1" = --help ]; then
            if [ "$#" = 2 ] && [ "$2" = --json ] && [ -f capabilities ]; then
                echo probe >> probes
                /bin/cat capabilities
                exit \(exit)
            fi
            [ "$#" = 1 ] || exit 3
            echo probe >> probes
            echo '  \(flags.joined(separator: "   option\n  "))   option' >&2
            exit \(exit)
        fi
        exec /bin/cat
        """
        try Data(script.utf8).write(to: base.executable, options: .atomic)
        try fm.setAttributes([.posixPermissions: 0o700, .modificationDate: Date(timeIntervalSince1970: 1)],
                             ofItemAtPath: base.executable.path)
        return base
    }

    @MainActor
    private func echo(_ spec: LaunchSpec, exit: Int32 = 0) async throws -> Data {
        let handle = RunHandle()
        let done = expectation(description: "child exited after EOF")
        var reply = Data()
        handle.onEvent = { if case .status(let line) = $0 { reply.append(contentsOf: line.utf8) } }
        handle.onExit = { code in
            XCTAssertEqual(code, exit)
            done.fulfill()
        }
        try handle.start(spec, env: ["LATTICE_OFFLINE": "1"])
        defer { handle.stop() }
        await fulfillment(of: [done], timeout: 5)
        return reply
    }

    private func probes(_ base: LaunchSpec) throws -> Int {
        let file = try XCTUnwrap(base.cwd).appendingPathComponent("probes")
        return try String(contentsOf: file, encoding: .utf8).split(separator: "\n").count
    }

    @MainActor
    private func checkEmbeddingCapabilities(_ engine: LaunchSpec, structured: Bool = true) async throws {
        let prepared = try await batch.prepare(engine)
        XCTAssertEqual(prepared.arguments, ["--model", batch.model, "--input-json", "--json", "--token-counts"])
        let input = try XCTUnwrap(prepared.input)
        XCTAssertEqual(try JSONDecoder().decode([String].self, from: input), batch.texts)
        let help = await EmbedHelp.read(engine)
        XCTAssertEqual(help.version != nil, structured)
        XCTAssertTrue(help.gemmaImages)
    }

    @MainActor
    func testCapabilitiesTakePrecedenceOverHelpAndFollowBinaryUpdates() async throws {
        let full = #"{"schema":"lattice.embed/1","version":"0.21","features":["future","identity","token-counts","embeddinggemma-2-images","input-json"]}"#
        let base = try tool([])
        let output = try XCTUnwrap(base.cwd).appendingPathComponent("capabilities")
        try Data(full.utf8).write(to: output)
        try await checkEmbeddingCapabilities(base)
        XCTAssertEqual(try probes(base), 1)

        let old = "--input-json\n--token-counts\n--identity\nembed --model embeddinggemma-2 --vision-model-dir <DIR> --image <PATH>"
        let missing = full.replacingOccurrences(of: #""identity""#, with: #""other""#)
        for reply in [missing, full.replacingOccurrences(of: "embeddinggemma-2-images", with: "other")] {
            _ = try tool([], replacing: base)
            try Data("\(old)\n\(reply)\n\(old)".utf8).write(to: output)
            let partial = await EmbedHelp.read(base)
            XCTAssertTrue(partial.inputJSON && partial.tokenCounts)
            XCTAssertFalse(partial.gemmaImages)
        }
        for reply in ["{", full + "\n" + full, full.replacingOccurrences(of: "embed/1", with: "embed/2")] {
            _ = try tool([], replacing: base)
            try Data("\(old)\n\(reply)".utf8).write(to: output)
            let invalid = await EmbedHelp.read(base)
            XCTAssertFalse(invalid.inputJSON || invalid.tokenCounts || invalid.gemmaImages)
        }
        _ = try tool([], replacing: base)
        try Data(old.utf8).write(to: output)
        try await checkEmbeddingCapabilities(base, structured: false)
        XCTAssertEqual(try probes(base), 7)
    }

    @MainActor
    func testModelFamiliesFollowTheSelectedBinary() async throws {
        let base = try tool([])
        let cap = try XCTUnwrap(base.cwd).appendingPathComponent("capabilities")
        let gemma = EmbedConfig(model: batch.model, texts: [], folder: folder, images: [folder], imageEncoder: .gemma)
        let qwen = EmbedConfig(model: "qwen3.5-0.8b", texts: [], folder: folder, images: [folder], imageEncoder: .qwen(32))
        let catalog = curatedCatalog.filter(\.isEmbedding).map {
            EmbedConfig(model: $0.id, texts: ["a"], folder: folder)
        }
        let all = catalog + [gemma, qwen]
        let bert = ["all-minilm-l6-v2", "bge-base-en-v1.5", "bge-large-en-v1.5", "bge-small-en-v1.5",
                    "multilingual-e5-base", "multilingual-e5-small", "paraphrase-multilingual-minilm-l12-v2"]
        let supported = ["bert": bert, "embeddinggemma2": [batch.model], "qwen35-vision": [qwen.model],
                         "qwen3-embedding": ["qwen3-embedding-0.6b", "qwen3-embedding-4b"]]
        let legacy = #"{"schema":"lattice.embed/1","version":"0.25","features":["identity","embeddinggemma-2-images","token-counts"]}"#
        try Data(legacy.utf8).write(to: cap)
        for run in all { _ = try await run.prepare(base) }
        for (family, ids) in supported {
            _ = try tool([], replacing: base)
            let reply = String(legacy.dropLast()) + #","families":["future","\#(family)"]}"#
            try Data(reply.utf8).write(to: cap)
            let help = await EmbedHelp.read(base)
            XCTAssertEqual(help.gemmaImages, family == "embeddinggemma2")
            for run in all {
                do {
                    let spec = try await run.prepare(base)
                    XCTAssertTrue(ids.contains(run.model), run.model)
                    XCTAssertEqual(spec.executable, base.executable)
                    XCTAssertEqual(spec.arguments, run.args)
                } catch {
                    XCTAssertFalse(ids.contains(run.model), run.model)
                    XCTAssertTrue(error.localizedDescription.contains(run.model))
                }
            }
        }
        XCTAssertEqual(try probes(base), supported.count + 1)
    }

    @MainActor
    func testBuiltEmbedReportsCapabilitiesToStudio() async throws {
        guard let path = ProcessInfo.processInfo.environment["LATTICE_TEST_EMBED_BIN"] else {
            throw XCTSkip("Set LATTICE_TEST_EMBED_BIN to the built embed executable.")
        }
        try await checkEmbeddingCapabilities(LaunchSpec(executable: URL(fileURLWithPath: path), arguments: []))
    }

    @MainActor
    func testHelpSharedByImagesAndTextOncePerEngineRevision() async throws {
        let base = try tool(["--token-counts", "--input-json-extra"])
        let length = try Data(contentsOf: base.executable).count
        var cargo = base
        cargo.arguments = ["run", "--bin", "embed", "--"]
        _ = try await batch.prepare(cargo)
        XCTAssertFalse(FileManager.default.fileExists(atPath: try XCTUnwrap(base.cwd).appendingPathComponent("probes").path))
        var photos = EmbedConfig(model: "vision", texts: [], folder: folder, images: [folder], imageEncoder: .qwen(32))
        photos.prompt = "--input-json"
        let image = try await photos.prepare(base)
        XCTAssertEqual(image.arguments, photos.args)
        XCTAssertNil(image.input)
        for _ in 0..<2 {
            let current = try await batch.prepare(base)
            XCTAssertEqual(current.arguments, legacyArgs + ["--token-counts"])
        }
        XCTAssertEqual(try probes(base), 1)
        _ = try tool(["--token-countx", "--input-json-extra"], replacing: base)
        XCTAssertEqual(try Data(contentsOf: base.executable).count, length)
        for _ in 0..<2 {
            let old = try await batch.prepare(base)
            XCTAssertEqual(old.arguments, legacyArgs)
            XCTAssertNil(old.input)
        }
        XCTAssertEqual(try probes(base), 2)
        _ = try tool(["--input-json"], replacing: base)
        let json = try await batch.prepare(base)
        XCTAssertEqual(json.arguments, ["--model", batch.model, "--input-json", "--json"])
        photos.prompt = "A city"
        let modern = try await photos.prepare(base)
        XCTAssertFalse(modern.arguments.contains("--prompt"))
        XCTAssertEqual(try probes(base), 3)
        _ = try tool(["--token-counts", "--input-json"], replacing: base, exit: 1)
        for _ in 0..<2 {
            let failed = try await batch.prepare(base)
            XCTAssertEqual(failed.arguments, legacyArgs)
        }
        XCTAssertEqual(try probes(base), 5)
    }

    @MainActor
    func testKoreanKelvinSignAndCafeBytesReachChildInRowOrder() async throws {
        let base = try tool(["--input-json", "--token-counts"])
        XCTAssertEqual(samples.count, 48)
        var request = batch
        for start in stride(from: 0, to: samples.count, by: 8) {
            request.texts = Array(samples[start..<(start + 8)])
            let spec = try await request.prepare(base)
            XCTAssertEqual(spec.arguments, ["--model", batch.model, "--input-json", "--json", "--token-counts"])
            let data = try await echo(spec)
            let rows = try JSONDecoder().decode([String].self, from: data)
            XCTAssertEqual(rows.map { Array($0.utf8) }, request.texts.map { Array($0.utf8) })
        }

        let image = folder.appendingPathComponent("city 1.png")
        var photos = EmbedConfig(model: "vision", texts: [], folder: folder, images: [image], imageEncoder: .qwen(32))
        for prompt in ["", "서울\n\u{212a} caf\u{e9} \"--text\""] {
            photos.prompt = prompt
            let spec = try await photos.prepare(base)
            XCTAssertEqual(spec.arguments, ["--vision-model-dir", folder.path, "--pooling", "mean_visual",
                                            "--input-json", "--image", image.path, "--json"])
            let data = try await echo(spec)
            XCTAssertEqual(Array(try JSONDecoder().decode(String.self, from: data).utf8), Array(prompt.utf8))
        }
    }

    @MainActor
    func testFullBatchDrainsConcurrentlyAndEarlyExitFails() async throws {
        let base = try tool(["--input-json"])
        var request = batch
        request.texts = Array(repeating: String(repeating: "\u{1}", count: 16_384), count: 8)
        XCTAssertNil(request.inputError)
        var spec = try await request.prepare(base)
        let payload = try XCTUnwrap(spec.input)
        XCTAssertEqual(payload.count, 786_457)
        let data = try await echo(spec)
        XCTAssertEqual(payload, data)
        spec.executable = URL(fileURLWithPath: "/bin/sh")
        spec.arguments = ["-c", "exec 0<&-; exit 0"]
        _ = try await echo(spec, exit: 1)
    }

    @MainActor
    func testGemmaPromptUsesTheSamePipeWithoutPooling() async throws {
        let command = "embed --model embeddinggemma-2 --vision-model-dir <DIR> --image <PATH>"
        let engine = try tool([command, "--identity", "--token-counts", "--input-json"])
        let file = folder.appendingPathComponent("scene.png")
        var request = EmbedConfig(model: batch.model, texts: [], folder: folder, images: [file], imageEncoder: .gemma)
        for prompt in ["", "서울 \u{212a} cafe\u{301}"] {
            request.prompt = prompt
            let spec = try await request.prepare(engine)
            XCTAssertEqual(spec.arguments, ["--model", batch.model, "--vision-model-dir", folder.path,
                                            "--image", file.path, "--input-json", "--identity", "--json"])
            let bytes = try await echo(spec)
            XCTAssertEqual(Array(try JSONDecoder().decode(String.self, from: bytes).utf8), Array(prompt.utf8))
        }
        _ = try tool([command, "--identity"], replacing: engine)
        do {
            _ = try await request.prepare(engine)
            XCTFail("Legacy Gemma prompt launched")
        } catch {
            XCTAssertEqual(error.localizedDescription, "Update the embed tool to compare this text without changing it.")
        }
    }

    @MainActor
    func testLegacyOrUnknownEngineOnlyAcceptsASCII() async throws {
        let old = try tool(["--token-counts"])
        let cargo = LaunchSpec(executable: folder, arguments: ["run", "--bin", "embed", "--"])
        var text = batch
        var photos = EmbedConfig(model: "vision", texts: [], folder: folder, images: [folder], imageEncoder: .qwen(32))
        for sample in samples where sample.utf8.contains(where: { $0 >= 128 }) {
            text.texts = ["a", sample]
            photos.prompt = sample
            for request in [text, photos] {
                for engine in [old, cargo] {
                    do {
                        _ = try await request.prepare(engine)
                        XCTFail("Legacy launch accepted non-ASCII input")
                    } catch {
                        XCTAssertEqual(error.localizedDescription, "Update the embed tool to compare this text without changing it.")
                    }
                }
            }
        }
    }

    func testChangingOnlySpellingOrOrderInvalidatesComparison() {
        var first = batch
        first.texts = ["caf\u{e9}", "\u{212a}"]
        var edited = first
        edited.texts.reverse()
        XCTAssertNotEqual(first, edited)
        for pair in [("caf\u{e9}", "cafe\u{301}"), ("\u{212a}", "K")] {
            XCTAssertEqual(pair.0, pair.1)
            first.texts = [pair.0]
            edited.texts = [pair.1]
            XCTAssertNotEqual(first, edited)
            var image = EmbedConfig(model: "vision", texts: [], folder: folder, images: [folder], imageEncoder: .qwen(32))
            image.prompt = pair.0
            var other = image
            other.prompt = pair.1
            XCTAssertNotEqual(image, other)
        }
    }

    @MainActor
    func testOnlyOfferAndLaunchGemmaImagesWithBothOptions() async throws {
        let command = "embed --model embeddinggemma-2 --vision-model-dir <DIR> --image <PATH>"
        let base = try tool([command, "--identity", "--token-counts"])
        let gemma = ModelInfo(name: batch.model, path: folder, format: .embedding, dtype: "BF16",
                              sizeBytes: 100, fileCount: 3, hasTokenizer: true, isEmbedding: true, imageEncoder: .gemma)
        let store = AppStore(restoringSession: false)
        store.embedImages = [folder.appendingPathComponent("1.png")]
        store.embedText = "a\nb"
        store.embedLastToken = true
        await store.publishModels([gemma], adapters: [], embed: nil)
        XCTAssertTrue(store.models[0].canEmbedText)
        XCTAssertNil(store.models[0].imageEncoder)
        let textRequest = batch
        async let text = textRequest.prepare(base)
        await store.publishModels([gemma], adapters: [], embed: base)
        let prepared = try await text
        XCTAssertTrue(prepared.arguments.contains("--token-counts"))
        store.embedImageMode = true
        store.selectSidebarModel(store.models[0])
        XCTAssertEqual(store.embedRequest, batch)
        store.embedImageMode = true
        let pictures = try XCTUnwrap(store.embedRequest)
        XCTAssertEqual(pictures.imageEncoder, .gemma)
        XCTAssertFalse(pictures.lastToken)
        let spec = try await pictures.prepare(base)
        XCTAssertEqual(spec.arguments, pictures.args)
        XCTAssertEqual(try probes(base), 1)

        for old in [["--identity"], [command, "--identity-extra"], ["--model embeddinggemma-2", "--identity"]] {
            _ = try tool(old, replacing: base)
            do {
                _ = try await pictures.prepare(base)
                XCTFail("The selected tool no longer supports this comparison.")
            } catch { XCTAssertTrue(error.localizedDescription.contains("EmbeddingGemma 2")) }
            await store.publishModels([gemma], adapters: [], embed: base)
            XCTAssertTrue(store.embedModels.isEmpty)
            store.embedImageMode = false
            XCTAssertEqual(store.embedRequest, batch)
            store.embedImageMode = true
        }
        XCTAssertEqual(try probes(base), 4)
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
            { $0.cosine?[0][1] = 1.1 }, { $0.cosine?[1][0] = .nan }, { $0.dims = 0 },
            { $0.token_counts = nil }, { $0.token_counts = [.init(before_truncation: 3, embedded: 3)] },
            { $0.token_counts?[1].embedded = 4 }, { $0.token_counts?[0].embedded = -1 }
        ]
        for alter in corrupt {
            var event = result
            alter(&event)
            XCTAssertFalse(batch.accepts(event))
        }
    }

    func testNoticeNamesOnlyTheTextsCutToTheLimit() {
        let run = EmbedConfig(model: "all-minilm-l6-v2", texts: ["a", "b", "c"], folder: folder)
        func event(_ rows: [(Int, Int)]) -> LatticeEvent.EmbedDone {
            .init(model: run.model, dims: 1, count: rows.count, cosine: nil, preview: nil, ms: 0,
                  token_counts: rows.map { .init(before_truncation: $0.0, embedded: $0.1) })
        }
        let after = " Text beyond that limit didn't count toward these scores."
        XCTAssertNil(run.truncationNotice(event([(5, 5), (256, 256), (9, 9)])))
        XCTAssertEqual(run.truncationNotice(event([(5, 5), (300, 256), (9, 9)])), "Item 2 was cut to 256 tokens." + after)
        XCTAssertEqual(run.truncationNotice(event([(400, 256), (5, 5), (300, 256)])), "Items 1 and 3 were cut to 256 tokens." + after)
        XCTAssertEqual(run.truncationNotice(event([(400, 256), (300, 255), (700, 256)])),
                       "Items 1, 2 and 3 were cut to the model's length limit." + after)
        let matrix = event([(400, 256), (5, 5), (300, 256)])
        XCTAssertEqual(run.truncationNotice(matrix, excluding: (0, 1)), "Item 3 was cut to 256 tokens." + after)
        XCTAssertEqual(run.truncationNotice(matrix, excluding: (1, 2)), "Item 1 was cut to 256 tokens." + after)
        XCTAssertNil(run.truncationNotice(matrix, excluding: (0, 2)))
        XCTAssertEqual(run.truncationNotice(event([(5, 5), (5, 5), (300, 256)]), excluding: (0, 1)),
                       "Item 3 was cut to 256 tokens." + after)
        XCTAssertNil(run.truncationNotice(event([(400, 256), (5, 5)])))
        let one = EmbedConfig(model: run.model, texts: ["a"], folder: folder)
        XCTAssertEqual(one.truncationNotice(event([(300, 256)])),
                       "This text was cut to 256 tokens. Text beyond that limit isn't part of the embedding.")
        let json = #"@@lattice {"ev":"embed_done","model":"a","dims":1,"count":1,"cosine":[[1]],"preview":[[1]],"ms":0,"token_counts":[{"before_truncation":300,"embedded":256}]}"#
        guard case .embedDone(let parsed) = LatticeEventParser.parse(line: json) else { return XCTFail(json) }
        XCTAssertEqual(parsed.token_counts, [.init(before_truncation: 300, embedded: 256)])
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
        image.imageEncoder = .qwen(32)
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

    func testGemmaImagesNeedVisionTokensAndLocalWeights() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        func write(_ file: String, _ text: String) throws {
            try Data(text.utf8).write(to: dir.appendingPathComponent(file))
        }
        let config = #"{"model_type":"embedding_gemma2","text_config":{"model_type":"embedding_gemma2_text","vocab_size":10},"# +
            #""vision_config":{"model_type":"gemma4_vision"},"image_token_id":1,"boi_token_id":2,"eoi_token_id":3}"#
        func encoder() -> ImageEncoder? { LatticeBridge.inspectModelDir(dir)?.imageEncoder }
        try write("config.json", config)
        try write("model.safetensors", "fixture")
        XCTAssertNil(encoder())
        try write("tokenizer.json", "{}")
        XCTAssertEqual(encoder(), .gemma)
        for (key, value) in [("embedding_gemma2_text", "bert"), ("gemma4_vision", "other"), ("vision_config", "old"),
                             ("boi_token_id", "old"), ("eoi_token_id", "old"), ("image_token_id", "old"),
                             (":3}", ":10}"), (":3}", ":-1}"), (":3}", ":2.0}"), (":3}", ":true}")] {
            try write("config.json", config.replacingOccurrences(of: key, with: value))
            XCTAssertNil(encoder(), value)
        }
        try write("config.json", config)
        try write("model.safetensors.index.json", #"{"weight_map":{"a":"part.safetensors"}}"#)
        try write("part.safetensors", "fixture")
        try fm.removeItem(at: dir.appendingPathComponent("model.safetensors"))
        XCTAssertNil(encoder())
        try write("model.safetensors", "fixture")
        try write("quantize_index.json", "[]")
        XCTAssertNil(encoder())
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
        XCTAssertEqual(LatticeBridge.inspectModelDir(dir)?.imageEncoder, .qwen(32))
        try write("model.safetensors.index.json", #"{"weight_map":{"t":"model.safetensors","v":"b.safetensors"}}"#)
        try write("b.safetensors", "fixture")
        XCTAssertNil(LatticeBridge.inspectModelDir(dir)?.imageEncoder)
        try write("model.safetensors.index.json", #"{"weight_map":{"v":"model.safetensors"}}"#)
        XCTAssertEqual(LatticeBridge.inspectModelDir(dir)?.imageEncoder, .qwen(32))
        try write("quantize_index.json", "[]")
        XCTAssertNil(LatticeBridge.inspectModelDir(dir)?.imageEncoder)
    }
}
