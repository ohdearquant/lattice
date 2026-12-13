import XCTest
@testable import Lattice

final class ModelLibraryTests: XCTestCase {
    func testCatalogOnlyOffersEngineDownloads() {
        let names: Set<String> = ["bge-small-en-v1.5", "bge-base-en-v1.5", "bge-large-en-v1.5",
                                  "multilingual-e5-small", "multilingual-e5-base", "all-minilm-l6-v2",
                                  "paraphrase-multilingual-minilm-l12-v2"]
        XCTAssertEqual(Set(curatedCatalog.filter(\.canDownload).map(\.id)), names)
        XCTAssertEqual(Set(curatedCatalog.map(\.id)).count, 12)
        for entry in curatedCatalog {
            XCTAssertEqual(entry.source?.host, "huggingface.co")
            XCTAssertEqual(entry.source?.scheme, "https")
        }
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
        let cache = root.appendingPathComponent("bge-small-en-v1.5")
        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let model = cache.appendingPathComponent("model.safetensors")
        try Data([1]).write(to: model)
        try Data("{}".utf8).write(to: cache.appendingPathComponent("tokenizer.json"))
        XCTAssertNil(LatticeBridge.inspectModelDir(cache))
        try Data("hello".utf8).write(to: cache.appendingPathComponent("vocab.txt"))
        XCTAssertEqual(LatticeBridge.inspectModelDir(cache)?.hasTokenizer, true)
        try Data(#"{"torch_dtype":"float32"}"#.utf8).write(to: cache.appendingPathComponent("config.json"))
        XCTAssertEqual(LatticeBridge.inspectModelDir(cache)?.dtype, "F32")
        try Data().write(to: model)
        XCTAssertNil(LatticeBridge.inspectModelDir(cache))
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
            ("{}", "Unknown"),
            (#"{"dtype":"invalid"}"#, "Unknown"),
            (#"{"torch_dtype":"float16","dtype":"fp16"}"#, "F16"),
            (#"{"dtype":"bf16","torch_dtype":"float32"}"#, "Unknown"),
            (#"{"dtype":null,"torch_dtype":"float32"}"#, "Unknown"),
            (#"{"dtype":"fp32","text_config":{"dtype":false}}"#, "Unknown"),
            (#"{"dtype":"f32","text_config":{}}"#, "F32"),
            (#"{"dtype":"f32","text_config":{"dtype":"torch.bfloat16"}}"#, "BF16"),
        ] {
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

    func testExitAloneCannotConfirmInstallation() {
        let id = "all-minilm-l6-v2"
        let config = DownloadConfig(canonicalName: id)
        XCTAssertEqual(config.args, ["--model", id, "--download-only", "--json"])
        let ok = LatticeEvent.DownloadDone(model: id, ok: true)
        XCTAssertNil(config.failure(ok, exit: 0))
        XCTAssertNotNil(config.failure(ok, exit: 1))
        XCTAssertNotNil(config.failure(nil, exit: 0))
        XCTAssertNotNil(config.failure(.init(model: "other", ok: true), exit: 0))
        XCTAssertEqual(config.failure(.init(model: id, ok: false, error: "offline"), exit: 1), "offline")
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
