import XCTest
@testable import Lattice

@MainActor
final class CommandTargetTests: XCTestCase {
    func testCommandArgumentPrefersTheModelWithThatExactName() {
        func model(_ name: String) -> ModelInfo {
            ModelInfo(name: name, path: URL(fileURLWithPath: "/Local Library/\(name)", isDirectory: true), format: .bf16,
                      dtype: "BF16", sizeBytes: 1, fileCount: 1, hasTokenizer: true, isEmbedding: false)
        }
        let store = AppStore(restoringSession: false)
        store.models = [model("a-local-model"), model("local-model"), model("Qwen3.5-2B")]
        XCTAssertEqual(store.commandTarget("local-model")?.name, "local-model")
        XCTAssertEqual(store.commandTarget("LOCAL-MODEL")?.name, "local-model")
        XCTAssertEqual(store.commandTarget("qwen3.5-2b")?.name, "Qwen3.5-2B")
        XCTAssertEqual(store.commandTarget("local")?.name, "a-local-model")
        XCTAssertNil(store.commandTarget("gemma"))
    }
}
