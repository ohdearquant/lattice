import XCTest
@testable import Lattice

final class DownloadCacheTests: XCTestCase {
    func testDownloadNamesTheLibraryFolderAsAnAbsolutePath() {
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let relative = DownloadConfig(canonicalName: "all-minilm-l6-v2",
                                      cache: URL(fileURLWithPath: "models/cache", isDirectory: true))
        XCTAssertEqual(relative.environment, ["LATTICE_MODEL_CACHE": cwd.appendingPathComponent("models/cache").path])
        XCTAssertTrue(relative.environment["LATTICE_MODEL_CACHE", default: ""].hasPrefix("/"))

        let absolute = DownloadConfig(canonicalName: "all-minilm-l6-v2",
                                      cache: URL(fileURLWithPath: "/Volumes/Models/lattice", isDirectory: true))
        XCTAssertEqual(absolute.environment, ["LATTICE_MODEL_CACHE": "/Volumes/Models/lattice"])
        XCTAssertEqual(absolute.args, ["--model", "all-minilm-l6-v2", "--download-only", "--json"])
    }
}
