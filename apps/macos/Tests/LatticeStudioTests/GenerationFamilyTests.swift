import XCTest
@testable import Lattice

@MainActor final class GenerationFamilyTests: XCTestCase {
    private let qwen = #"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text"}}"#
    private let inkling = #"{"model_type":"inkling2_loop","text_config":{"model_type":"inkling2_loop_text"}}"#

    private func folder(_ config: String?) throws -> URL {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathComponent("local-model")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data().write(to: dir.appendingPathComponent("model.safetensors"))
        if let config { try Data(config.utf8).write(to: dir.appendingPathComponent("config.json")) }
        return dir
    }

    func testInklingConfigIsRefusedAtEitherLevel() throws {
        for config in [inkling, #"{"model_type":"inkling2_loop"}"#,
                       #"{"model_type":"qwen3_5","text_config":{"model_type":"inkling2_loop_text"}}"#] {
            let dir = try folder(config)
            defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }
            let error = GenConfig(modelDir: dir, prompt: "").launchError(in: [])
            XCTAssertEqual(error, "local-model is an Inkling 2 model, which Chat and Serve can’t run yet. Choose a different model.", config)
        }
    }

    func testOtherFoldersAreLeftToTheEngine() throws {
        for config in [qwen, #"{"model_type":"gemma4"}"#, "{", nil] as [String?] {
            let dir = try folder(config)
            defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }
            XCTAssertNil(GenConfig(modelDir: dir, prompt: "").launchError(in: []), config ?? "no config")
        }
        XCTAssertNil(GenConfig(model: "local-model", prompt: "").launchError(in: []))
    }

    func testReplacedConfigIsRefusedBeforeLaunchDespiteTheLibraryEntry() throws {
        let dir = try folder(qwen)
        defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }
        let model = try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
        XCTAssertTrue(model.supportsChat(useGPU: false))
        var launches = [[String]]()
        let serve = ServeController(launch: { args in launches.append(args); return nil })
        XCTAssertFalse(serve.start(model: model))
        XCTAssertEqual(launches.count, 1)

        try Data(inkling.utf8).write(to: dir.appendingPathComponent("config.json"))
        let refusal = "local-model is an Inkling 2 model, which Chat and Serve can’t run yet. Choose a different model."
        let store = AppStore(restoringSession: false)
        store.models = [model]
        let run = store.runGenerate(GenConfig(modelDir: model.path, prompt: "hi"))
        XCTAssertEqual(run.status, .failed)
        XCTAssertEqual(run.failureReason, refusal)
        store.warmChatSession(GenConfig(modelDir: model.path, prompt: "", useGPU: true))
        XCTAssertEqual(store.chatLoadError, refusal)
        XCTAssertFalse(serve.start(model: model))
        XCTAssertEqual(launches.count, 1)
        XCTAssertEqual(serve.lastError, refusal)
    }
}
