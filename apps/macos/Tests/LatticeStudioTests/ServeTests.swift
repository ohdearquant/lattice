import XCTest
@testable import Lattice

private final class RefreshedList: LocalProtocol {}
private final class LongBody: LocalProtocol {}
private final class DuplicateIDs: LocalProtocol {}

private class LocalProtocol: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    static let chatStarted = Notification.Name("LocalProtocol.chatStarted")
    override func stopLoading() {}
    override func startLoading() {
        guard let url = request.url, let client else { return }
        var status = 200
        let body: String
        switch url.path {
        case "/health" where self is LongBody: body = String(repeating: "é", count: ServeRoute.maxBytes / 2)
        case "/health": body = "ok"
        case "/metrics": body = String(repeating: "m", count: ServeRoute.maxBytes + 1)
        case "/v1/models":
            let location = "http://127.0.0.1:11435/unexpected"
            let redirect = HTTPURLResponse(url: url, statusCode: 302, httpVersion: nil,
                                           headerFields: ["Location": location])!
            client.urlProtocol(self, wasRedirectedTo: URLRequest(url: URL(string: location)!),
                               redirectResponse: redirect)
            return
        case "/unexpected": XCTFail("A redirect reached a second handler"); return
        case "/v1/lora" where self is DuplicateIDs:
            body = #"{"adapters":[{"id":7,"name":"a"},{"id":7,"name":"b"}]}"#
        case "/v1/lora" where self is RefreshedList:
            body = #"{"adapters":[],"applied":[]}"#
        case "/v1/lora": body = #"{"adapters":[{"id":7,"name":"local"}],"applied":[]}"#
        case "/v1/lora/unload": body = #"{"object":"lora.adapter","id":7,"status":"unloaded"}"#
        case "/v1/lora/load": body = #"{"object":"lora.adapter","id":8,"status":"loaded","path":"/unrelated"}"#
        case "/v1/chat/completions":
            let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
            client.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client.urlProtocol(self, didLoad: Data("{".utf8))
            NotificationCenter.default.post(name: Self.chatStarted, object: nil)
            return
        default: status = 422; body = #"{"error":{"message":"Bad input"}}"#
        }
        let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil)!
        client.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client.urlProtocol(self, didLoad: Data(body.utf8))
        client.urlProtocolDidFinishLoading(self)
    }
}

@MainActor final class ServeTests: XCTestCase {
    private let base = ModelInfo(name: "qwen", path: URL(fileURLWithPath: "/tmp/qwen"), format: .bf16,
                                 dtype: "BF16", sizeBytes: 1, fileCount: 1, hasTokenizer: true)

    private func configuration() -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [LocalProtocol.self]
        config.timeoutIntervalForRequest = 5
        return config
    }

    private func daemon(_ child: RunHandle) -> ServeController {
        ServeController(configuration: configuration) { _ in
            (child, LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        }
    }

    private func encoder(_ name: String) -> ModelInfo {
        ModelInfo(name: name, path: URL(fileURLWithPath: "/tmp/" + name), format: .embedding,
                  dtype: "F32", sizeBytes: 1, fileCount: 2, hasTokenizer: true, isEmbedding: true)
    }

    func testOnlyLocalBertEncodersLaunchOnLoopback() {
        let embedding = encoder("bge-small-en-v1.5")
        let decoders = ["embeddinggemma-2", "qwen3-embedding-0.6b", "qwen3-embedding-4b"]
        let candidates = curatedCatalog.filter(\.isEmbedding).map { encoder($0.id) }
        XCTAssertEqual(candidates.filter(\.canServeEmbeddings).count, 7)
        XCTAssertEqual(Set(candidates.filter { !$0.canServeEmbeddings }.map(\.name)), Set(decoders))
        var calls = [[String]]()
        let serve = ServeController(launch: { args in calls.append(args); return nil })
        XCTAssertFalse(serve.start(model: embedding))
        XCTAssertNil(serve.pending)
        XCTAssertFalse(serve.start(model: base, embedding: encoder(decoders[0])))
        XCTAssertTrue(calls.isEmpty)
        XCTAssertFalse(serve.start(model: base, embedding: embedding))
        XCTAssertEqual(calls, [["--model", base.path.path, "--host", "127.0.0.1", "--port", "11435",
                                "--embedding-model", embedding.path.path]])
        guard let args = calls.first else { return XCTFail("missing daemon launch") }
        let spec = LaunchSpec(executable: URL(fileURLWithPath: "/bin/lattice_serve"), arguments: args)
        XCTAssertEqual(spec.command(), "/bin/lattice_serve --model /tmp/qwen --host 127.0.0.1 --port 11435 --embedding-model /tmp/bge-small-en-v1.5")
    }

    func testExplicitEncoderOverridesTheEnvironmentForOneLaunch() throws {
        let first = RunHandle(), second = RunHandle()
        var children = [first, second]
        var launches = [[String]]()
        let serve = ServeController(environment: ["LATTICE_SERVE_EMBEDDING_MODEL": "/test/local model"]) { args in
            launches.append(args)
            return (children.removeFirst(), LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        }
        defer { serve.stop() }
        XCTAssertEqual(serve.environmentEncoder, "local model")
        XCTAssertNil(serve.servingEncoder)
        XCTAssertTrue(serve.start(model: base))
        XCTAssertFalse(try XCTUnwrap(launches.first).contains("--embedding-model"))
        XCTAssertEqual(serve.servingEncoder, "local model")
        let local = encoder("multilingual-e5-base")
        XCTAssertTrue(serve.start(model: base, embedding: local))
        XCTAssertEqual(serve.servingEncoder, local.name)
        XCTAssertEqual(serve.servingEncoderPath, local.path)
        serve.stop()
        XCTAssertNil(serve.servingEncoder)
        XCTAssertNil(serve.servingEncoderPath)
    }

    func testRequestBodiesAreBoundToTheServingModelAndKnownWeights() async throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
        try Data([1]).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        var model = base
        let adapter = AdapterInfo(name: "local", path: file, sizeBytes: 1, baseModel: base.name, weightFile: file)
        model.adapters = [adapter]
        let input = "one \"quote\"\nand two lines"
        func request(_ route: ServeRoute, id: String? = nil, resident: UInt32? = nil) throws -> URLRequest {
            try route.request(model: model.path, encoder: "bge", text: input,
                              models: [model], adapterID: id, resident: resident)
        }
        func body(_ req: URLRequest) throws -> [String: Any] {
            XCTAssertEqual(req.httpMethod, "POST")
            XCTAssertEqual(req.value(forHTTPHeaderField: "Content-Type"), "application/json")
            return try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(req.httpBody)) as? [String: Any])
        }
        XCTAssertEqual(ServeRoute.allCases.count, 9)
        for route in [ServeRoute.health, .metrics, .models, .adapters] {
            let req = try request(route)
            XCTAssertEqual(req.httpMethod, "GET")
            XCTAssertEqual(req.url?.absoluteString, "http://127.0.0.1:11435" + route.rawValue)
            XCTAssertNil(req.httpBody)
        }
        let chat = try body(request(.chat))
        XCTAssertEqual(chat["stream"] as? Bool, false)
        XCTAssertEqual(chat["model"] as? String, "qwen")
        XCTAssertEqual(chat["messages"] as? [[String:String]], [["role":"user", "content":input]])
        XCTAssertNil(chat["thinking"])
        let messages = try body(request(.messages))
        XCTAssertEqual(try request(.messages).url?.path, "/v1/messages")
        XCTAssertEqual(messages["model"] as? String, "qwen")
        XCTAssertEqual(messages["stream"] as? Bool, false)
        XCTAssertEqual(messages["max_tokens"] as? Int, 128)
        XCTAssertEqual(messages["thinking"] as? [String:String], ["type":"disabled"])
        XCTAssertEqual(messages["messages"] as? [[String:String]], [["role":"user", "content":input]])
        XCTAssertThrowsError(try ServeRoute.messages.request(model: base.path, encoder: nil))
        XCTAssertThrowsError(try ServeRoute.embed.request(model: base.path, encoder: nil, text: input))
        let embedding = try body(request(.embed))
        XCTAssertEqual(embedding["model"] as? String, "bge")
        XCTAssertEqual(embedding["input"] as? String, input)
        XCTAssertThrowsError(try request(.load, id: "/tmp/arbitrary.safetensors"))
        XCTAssertThrowsError(try request(.unload))
        XCTAssertEqual(try body(request(.unload, resident: 7))["id"] as? Int, 7)
        let load = try request(.load, id: adapter.id)
        XCTAssertEqual(try body(load)["path"] as? String, file.path)
        let result = try await ServeRoute.load.send(load, configuration: configuration())
        XCTAssertFalse(result.confirmed)
        XCTAssertEqual(result.payload, String(decoding: try XCTUnwrap(load.httpBody), as: UTF8.self))
        var matching = load
        matching.httpBody = Data(#"{"path":"/unrelated","name":"local"}"#.utf8)
        let correct = try await ServeRoute.load.send(matching, configuration: configuration())
        XCTAssertTrue(correct.acknowledged)
        let wrong = try await ServeRoute.unload.send(request(.unload, resident: 8), configuration: configuration())
        XCTAssertFalse(wrong.acknowledged)
        model.adapters[0].baseModel = "other"
        XCTAssertThrowsError(try request(.load, id: adapter.id))
    }

    func testRetiredHandlesCannotActivateTheReplacement() throws {
        let first = RunHandle(), next = RunHandle()
        var handles = [first, next]
        let serve = ServeController(configuration: configuration) { _ in
            let child = handles.removeFirst()
            return (child, LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"),
                                      arguments: child === first ? [] : ["-u"]))
        }
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base))
        first.onEvent?(.ready)
        XCTAssertEqual(serve.launchCommand, "/bin/cat")
        XCTAssertTrue(serve.isReady)
        XCTAssertTrue(serve.start(model: base))
        first.onEvent?(.ready)
        first.onExit?(9)
        XCTAssertEqual(serve.launchCommand, "/bin/cat -u")
        XCTAssertNil(first.liveCommand)
        XCTAssertFalse(serve.isReady)
        serve.send(.health)
        XCTAssertNil(serve.pending)
        next.onEvent?(.ready)
        XCTAssertTrue(serve.isReady)
        XCTAssertNil(serve.pending)
        serve.stop()
        XCTAssertNil(serve.launchCommand)
    }

    func testLoopbackRepliesAcknowledgmentRefreshAndCancellation() async throws {
        let child = RunHandle()
        var requests = 0
        let serve = ServeController(configuration: {
            requests += 1
            let config = self.configuration()
            if requests == 5 { config.protocolClasses = [RefreshedList.self] }
            return config
        }) { _ in (child, LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: [])) }
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base, embedding: encoder("bge-small-en-v1.5")))
        child.onEvent?(.ready)
        serve.send(.health)
        await serve.pending?.value
        XCTAssertEqual(serve.response?.body, "ok")
        serve.send(.embed, text: "one")
        await serve.pending?.value
        XCTAssertEqual(serve.response?.status, 422)
        XCTAssertTrue(serve.response?.body.contains("Bad input") == true)
        serve.send(.unload, residentID: 7)
        await serve.pending?.value
        XCTAssertNil(serve.response)
        serve.send(.adapters)
        await serve.pending?.value
        XCTAssertEqual(serve.residents?.map(\.id), [7])
        serve.send(.unload, residentID: 7)
        await serve.pending?.value
        XCTAssertEqual(serve.response?.acknowledged, true)
        XCTAssertEqual(serve.residents, [])
        XCTAssertEqual(requests, 5)
        let invalid = configuration()
        invalid.protocolClasses = [DuplicateIDs.self]
        let list = try ServeRoute.adapters.request(model: base.path, encoder: nil)
        let duplicate = try await ServeRoute.adapters.send(list, configuration: invalid)
        XCTAssertNil(duplicate.adapters)
        XCTAssertFalse(duplicate.confirmed)
        let started = expectation(forNotification: LocalProtocol.chatStarted, object: nil)
        serve.send(.chat, text: "test")
        let task = try XCTUnwrap(serve.pending)
        await fulfillment(of: [started], timeout: 5)
        XCTAssertNotNil(serve.pending)
        serve.send(.health)
        XCTAssertEqual(serve.pending, task)
        XCTAssertEqual(requests, 6)
        serve.stop()
        await task.value
        XCTAssertTrue(task.isCancelled)
        XCTAssertNil(serve.response)
        XCTAssertNil(serve.residents)
        XCTAssertNil(serve.requestError)
    }

    func testCopyPreservesFullPayloadAndResponseAndRejectsOtherDestinations() async throws {
        let config = configuration()
        config.protocolClasses = [LongBody.self]
        var request = try ServeRoute.health.request(model: base.path, encoder: nil)
        let reply = try await ServeRoute.health.send(request, configuration: config)
        XCTAssertNil(reply.payload)
        XCTAssertEqual(reply.body.utf8.count, ServeRoute.maxBytes)
        XCTAssertLessThan(reply.preview.count, 12_100)
        XCTAssertTrue(reply.preview.contains("Copy for the full response"))
        XCTAssertNotNil(ServeRoute.embed.inputIssue("  "))
        XCTAssertNotNil(ServeRoute.chat.inputIssue(String(repeating: "é", count: 8_193)))
        XCTAssertNil(ServeRoute.health.inputIssue(""))
        request.url = URL(string: "http://127.0.0.1:9/health")
        do {
            _ = try await ServeRoute.health.send(request, configuration: configuration())
            XCTFail("Another port was accepted")
        } catch let error as URLError {
            XCTAssertEqual(error.code, .unsupportedURL)
        }
    }

    func testRedirectAndUnboundedBodiesCannotSucceed() async throws {
        let child = RunHandle()
        let serve = daemon(child)
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base))
        child.onEvent?(.ready)
        serve.send(.models)
        await serve.pending?.value
        XCTAssertNotNil(serve.requestError)
        XCTAssertNotEqual(serve.response?.success, true)
        serve.send(.metrics)
        await serve.pending?.value
        XCTAssertTrue(serve.requestError?.contains("512 KiB") == true)
        XCTAssertNil(serve.response)
    }
}
