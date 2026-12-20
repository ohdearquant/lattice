import XCTest
@testable import Lattice

@MainActor
final class RunArchiveTests: XCTestCase {
    private func scratch() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("run-archive-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func finishRun(in store: AppStore, model: String) {
        let run = LiveRun(kind: .embed, modelName: model)
        XCTAssertTrue(store.begin(run))
        store.finish(run, code: 1)
    }

    func testFinishedRunsAreSavedWhenNoHistoryExistsYet() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AppStore(archiveDirectory: dir)
        XCTAssertTrue(store.runs.isEmpty)
        XCTAssertNil(store.runHistoryNotice)
        finishRun(in: store, model: "first")
        finishRun(in: store, model: "second")
        let reopened = AppStore(archiveDirectory: dir)
        XCTAssertEqual(reopened.runs.map(\.model), ["second", "first"])
        XCTAssertNil(reopened.runHistoryNotice)
    }

    func testUnreadableHistoryIsLeftOnDiskUnchanged() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        finishRun(in: AppStore(archiveDirectory: dir), model: "kept")
        let file = dir.appendingPathComponent("runs.json")
        let valid = try String(contentsOf: file, encoding: .utf8)
        // One record of a kind this build does not know makes the whole file unreadable.
        let newerKind = valid.replacingOccurrences(of: "\"Embed\"", with: "\"Future\"")
        XCTAssertFalse(newerKind == valid)
        for contents in [newerKind, "not json"] {
            try Data(contents.utf8).write(to: file)
            let store = AppStore(archiveDirectory: dir)
            XCTAssertTrue(store.runs.isEmpty)
            XCTAssertNotNil(store.runHistoryNotice)
            finishRun(in: store, model: "new")
            XCTAssertEqual(store.runs.map(\.model), ["new"])
            XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), contents)
        }
    }

    func testUnreadablePerplexityArchiveIsLeftOnDiskUnchanged() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("ppl.json")
        try Data("{".utf8).write(to: file)
        let measured = MeasuredPPL(modelID: "m", bf16: 12.5)
        let store = AppStore(archiveDirectory: dir)
        XCTAssertTrue(store.measuredPPL.isEmpty)
        store.measuredPPL["m"] = measured
        store.persistPPLArchive()
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "{")

        try FileManager.default.removeItem(at: file)
        let fresh = AppStore(archiveDirectory: dir)
        fresh.measuredPPL["m"] = measured
        fresh.persistPPLArchive()
        XCTAssertEqual(AppStore(archiveDirectory: dir).measuredPPL["m"], measured)
    }
}
