import XCTest
@testable import Lattice

private final class RefreshedList: LocalProtocol {}
private final class LongBody: LocalProtocol {}
private class DecisionChat: LocalProtocol {}
private final class RejectedDecision: DecisionChat {}
private final class DuplicateIDs: LocalProtocol {}
private final class AdapterChat: LocalProtocol {
    static let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
    static let path = String(decoding: try! JSONEncoder().encode(file.path), as: UTF8.self)
}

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
            client.urlProtocol(self, didReceive: redirect, cacheStoragePolicy: .notAllowed)
            client.urlProtocolDidFinishLoading(self)
            return
        case "/unexpected": XCTFail("A redirect reached a second handler"); return
        case "/v1/lora/load" where self is AdapterChat:
            body = #"{"object":"lora.adapter","id":7,"status":"loaded","path":\#(AdapterChat.path)}"#
        case "/v1/lora" where self is AdapterChat:
            body = #"""
            {"adapters":[{"id":8,"name":"local","path":"/foreign.safetensors"},
                         {"id":7,"name":"local","path":\#(AdapterChat.path)},{"id":9,"name":"local"}]}
            """#
        case "/v1/chat/completions" where self is DecisionChat:
            if self is RejectedDecision { status = 422 }
            body = #"{"constraint_applied":true,"choices":[{"message":{"role":"assistant","content":"{\"ok\":false}"}}]}"#
        case "/v1/chat/completions" where self is AdapterChat: body = "{}"
        case "/v1/messages" where self is AdapterChat: body = "{}"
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

    private func daemon(_ child: RunHandle,
                        using handler: @escaping () -> LocalProtocol.Type = { LocalProtocol.self }) -> ServeController {
        ServeController(configuration: {
            let config = self.configuration()
            config.protocolClasses = [handler()]
            return config
        }) { _ in
            (child, LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        }
    }

    func testStudioMemoryCountsCurrentOnceAndKeepsPeaksSeparate() {
        let gib: UInt64 = 1 << 30
        var reads: [Int32] = []
        let snapshot = StudioMemory([("Studio", 1), ("Chat", 2), ("Job", 3), ("Serve", 4),
                                     ("Duplicate", 2), ("Stopped", nil), ("Invalid", 0)]) { pid in
            reads.append(pid)
            switch pid {
            case 1: return (gib / 4, gib)
            case 2: return (3 * gib / 2, 4 * gib)
            case 3: return (gib, 0)
            default: return (2 * gib, gib)
            }
        }
        XCTAssertEqual(reads, [1, 2, 3, 4])
        XCTAssertEqual(snapshot.rows.map(\.id), ["Studio", "Chat", "Job", "Serve"])
        XCTAssertEqual(snapshot.rows.map(\.currentGiB), [0.25, 1.5, 1, 2])
        XCTAssertEqual(snapshot.rows.map(\.peakGiB), [1, 4, nil, nil])
        XCTAssertEqual(snapshot.currentGiB, 4.75)
    }

    func testStudioMemoryDoesNotReportAPartialTotal() {
        let partial = StudioMemory([("Studio", 1), ("Chat", 2)]) { $0 == 1 ? (1024, 2048) : nil }
        XCTAssertNil(partial.currentGiB)
        XCTAssertNotNil(partial.rows.first?.currentGiB)
        XCTAssertEqual(partial.rows.last?.id, "Chat")
        XCTAssertNil(partial.rows.last?.currentGiB)
        XCTAssertNil(partial.rows.last?.peakGiB)
        XCTAssertNil(StudioMemory().currentGiB)
    }

    func testStudioMemoryTracksLiveChatAndServeIndependently() throws {
        let store = AppStore(restoringSession: false)
        let chat = RunHandle(), server = RunHandle()
        let serve = daemon(server)
        store.serve = serve
        XCTAssertNil(serve.runningPID)
        XCTAssertTrue(serve.start(model: base))
        defer { serve.stop() }
        XCTAssertEqual(serve.runningPID, server.pid)
        try chat.start(LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        defer { chat.closeInput() }
        store.installChatSession(chat, for: store.chatConfig(for: base, environment: [:]), turn: nil)
        let both = store.computeMemoryUsage()
        XCTAssertEqual(both.rows.map(\.id), ["Studio", "Chat", "Serve"])
        XCTAssertGreaterThan(try XCTUnwrap(both.rows.first?.currentGiB), 0)
        serve.stop()
        XCTAssertNil(serve.runningPID)
        XCTAssertEqual(store.computeMemoryUsage().rows.map(\.id), ["Studio", "Chat"])
        chat.onExit?(0)
        XCTAssertEqual(store.computeMemoryUsage().rows.map(\.id), ["Studio"])
    }

    private func encoder(_ name: String) -> ModelInfo {
        ModelInfo(name: name, path: URL(fileURLWithPath: "/tmp/" + name), format: .embedding,
                  dtype: "F32", sizeBytes: 1, fileCount: 2, hasTokenizer: true, isEmbedding: true)
    }

    private func openServe(_ query: String, in store: AppStore) throws {
        let match = try XCTUnwrap(GetModelsSheet.search(query, in: store.models).local.first, query)
        XCTAssertEqual(match.setup, .serve, query)
        match.open(in: store, on: match.setup)
        XCTAssertEqual(store.selection, .serve, query)
    }

    func testServeSearchSelectsLocalEncoderWithoutStarting() throws {
        let store = AppStore(restoringSession: false)
        let bert = encoder("bge-small-en-v1.5")
        store.models = [base, encoder("embeddinggemma-2"), bert]
        store.serve = ServeController(environment: ["LATTICE_SERVE_EMBEDDING_MODEL": "other"]) { _ in
            XCTFail("Opening setup must not launch a server")
            return nil
        }
        for query in ["SERVE encoder", "embeddings serve", "Serve BGE"] {
            store.serveEncoderID = nil
            try openServe(query, in: store)
            let tab = ServeTab(store: store)
            XCTAssertEqual(tab.encoder, bert)
            XCTAssertEqual(store.targetModel, base)
            XCTAssertNil(tab.setupIssue)
        }
        for query in ["Serv", "Embed", "Serve Quantize"] {
            let match = try XCTUnwrap(GetModelsSheet.search(query, in: store.models).local.first, query)
            XCTAssertNil(match.setup, query)
        }
        XCTAssertTrue(GetModelsSheet.search("serve embeddinggemma", in: store.models).local.isEmpty)
    }

    private var otherChat: ModelInfo {
        var other = base
        other.name = "other"
        other.path = URL(fileURLWithPath: "/tmp/other")
        return other
    }

    func testServeEncoderKeepsTheWorkingOrLastChatModel() throws {
        let store = AppStore(restoringSession: false)
        let other = otherChat
        let bert = encoder("multilingual-e5-small")
        store.models = [base, other, bert]
        store.selectSidebarModel(other)
        store.use(base, on: .inspect)
        try openServe("serve e5", in: store)
        XCTAssertEqual(store.targetModel, base)
        XCTAssertEqual(store.chatSelectedModelName, other.name)
        store.selectSidebarModel(bert)
        try openServe("serve e5", in: store)
        XCTAssertEqual(store.targetModel, other)
        try openServe("serve qwen", in: store)
        XCTAssertEqual(store.targetModel, base)
        XCTAssertEqual(store.serveEncoderID, bert.id)
    }

    func testServeSearchShowsStatusWhileStartingOrReady() throws {
        let child = RunHandle()
        let serve = daemon(child)
        defer { serve.stop() }
        let store = AppStore(restoringSession: false)
        let original = encoder("bge-small-en-v1.5")
        store.models = [base, otherChat, original, encoder("multilingual-e5-base")]
        store.serve = serve
        store.serveEncoderID = original.id
        XCTAssertTrue(serve.start(model: base, embedding: original))
        for ready in [false, true] {
            if ready { child.onEvent?(.ready) }
            try openServe("serve e5", in: store)
            try openServe("serve other", in: store)
            XCTAssertEqual(store.targetModel, base)
            XCTAssertTrue(serve.isRunning)
            XCTAssertEqual(serve.isReady, ready)
            XCTAssertEqual(serve.servingModelPath, base.path)
            XCTAssertEqual(serve.servingEncoderPath, original.path)
            XCTAssertEqual(store.serveEncoderID, original.id)
        }
    }

    func testServeSetupExplainsMissingChatModelAndMissingEncoder() throws {
        let store = AppStore(restoringSession: false)
        let bert = encoder("all-minilm-l6-v2")
        store.models = [bert]
        try openServe("serve", in: store)
        let tab = ServeTab(store: store)
        XCTAssertEqual(tab.encoder, bert)
        XCTAssertEqual(tab.setupIssue, "Add a chat model from the model library to start.")
        store.models = [base, bert]
        XCTAssertNil(tab.setupIssue)
        store.models[1].hasTokenizer = false
        XCTAssertNil(tab.encoder)
        XCTAssertTrue(try XCTUnwrap(tab.setupIssue).contains("unavailable"))
        store.models = [base]
        XCTAssertNotNil(tab.setupIssue)
        store.serveEncoderID = nil
        XCTAssertNil(tab.setupIssue)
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
        XCTAssertEqual(chat["lora"] as? [[String: Int]], [])
        XCTAssertNil(try body(request(.messages, resident: 7))["lora"])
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

    func testRequestLogDistinguishesEmbeddingInputFromReplyOutput() throws {
        let child = RunHandle()
        let serve = daemon(child)
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base, embedding: encoder("bge-small-en-v1.5")))
        child.onEvent?(.ready)
        let missing = "Token count unavailable"
        let cases: [(ServeRoute, Int, String, String, String)] = [
            (.embed, 200, #""prompt_tokens":17,"tokens":null"#, "17", "17 input tokens for the batch"),
            (.embed, 200, #""prompt_tokens":1,"tokens":8"#, "1", "1 input token for the batch"),
            (.embed, 400, #""prompt_tokens":17,"tokens":null"#, "—", missing),
            (.embed, 200, #""tokens":8"#, "—", missing),
            (.embed, 200, #""prompt_tokens":null"#, "—", missing),
            (.embed, 200, #""prompt_tokens":-1"#, "—", missing),
            (.chat, 200, #""prompt_tokens":17,"tokens":3"#, "3", "3 output tokens"),
            (.messages, 200, #""tokens":1"#, "1", "1 output token"),
            (.chat, 200, #""tokens":0"#, "0", "0 output tokens"),
            (.chat, 200, #""prompt_tokens":17"#, "—", missing),
            (.chat, 500, #""tokens":2"#, "—", missing),
            (.health, 200, #""tokens":null"#, "—", missing),
            (.load, 200, #""prompt_tokens":5,"tokens":3"#, "—", missing),
        ]
        for (route, status, counts, text, label) in cases {
            let line = #"@@lattice {"ev":"http_request","method":"\#(route.method)","route":"\#(route.rawValue)","#
                + #""status":\#(status),\#(counts),"dur_ms":4.5,"stream":\#(route == .chat)}"#
            let prior = serve.requestLog.count
            child.onEvent?(try XCTUnwrap(LatticeEventParser.parse(line: line)))
            XCTAssertEqual(serve.requestLog.count, prior + 1, line)
            let display = try XCTUnwrap(serve.requestLog.last).tokenDisplay
            XCTAssertEqual(display.text, text, line)
            XCTAssertEqual(display.label, label, line)
        }
        XCTAssertEqual(ServeRoute.models.help, "See the running chat model's ID. This list omits the encoder.")
    }

    func testYesNoChangesOnlyChatFormatAndPreservesWeights() throws {
        let model = base.path
        for resident in [nil, UInt32(7)] {
            for route in [ServeRoute.chat, .messages, .embed] {
                func fields(_ enabled: Bool) throws -> [String: Any] {
                    let request = try route.request(model: model, encoder: "bge", text: "Is it local?",
                                                    resident: resident, yesNo: enabled)
                    return try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(request.httpBody)) as? [String: Any])
                }
                let plain = try fields(false)
                var preset = try fields(true)
                XCTAssertNil(plain["response_format"])
                if route == .chat {
                    let format = try XCTUnwrap(preset.removeValue(forKey: "response_format"))
                    let data = try JSONSerialization.data(withJSONObject: format, options: .sortedKeys)
                    XCTAssertEqual(String(decoding: data, as: UTF8.self),
                        #"{"json_schema":{"name":"result","schema":{"additionalProperties":false,"properties":{"ok":{"type":"boolean"}},"required":["ok"],"type":"object"},"strict":true},"type":"json_schema"}"#)
                    XCTAssertEqual(plain["stream"] as? Bool, false)
                    XCTAssertEqual(plain["lora"] as? [[String: Int]], resident == nil ? [] : [["id": 7, "scale": 1]])
                }
                XCTAssertEqual(try JSONSerialization.data(withJSONObject: plain, options: .sortedKeys),
                               try JSONSerialization.data(withJSONObject: preset, options: .sortedKeys))
            }
        }
    }

    private func decision(marker: Any? = true, content: String = #"{"ok":true}"#) throws -> ServeRoute.Decision? {
        let request = try ServeRoute.chat.request(model: base.path, encoder: nil, text: "Local?", yesNo: true)
        var response: [String: Any] = ["choices": [["message": ["content": content]]]]
        response["constraint_applied"] = marker
        return ServeRoute.Decision.read(request: request.httpBody,
                                        response: try JSONSerialization.data(withJSONObject: response))
    }

    func testYesNoRejectsMissingMarker() throws { XCTAssertEqual(try decision(marker: nil), .unconfirmed) }
    func testYesNoRejectsFalseMarker() throws { XCTAssertEqual(try decision(marker: false), .unconfirmed) }
    func testYesNoRejectsNumericMarker() throws { XCTAssertEqual(try decision(marker: 1), .unconfirmed) }
    func testYesNoRejectsStringMarker() throws { XCTAssertEqual(try decision(marker: "true"), .unconfirmed) }

    func testYesNoRejectsExtraField() throws {
        XCTAssertEqual(try decision(content: #"{"ok":true,"extra":false}"#), .unconfirmed)
    }

    func testYesNoRequiresBooleanContent() throws {
        XCTAssertEqual(try decision(), .yes)
        XCTAssertEqual(try decision(content: #"{"ok":false}"#), .no)
        for content in ["yes", "{}", "[]", #"{"other":true}"#, #"{"ok":1}"#, #"{"ok":"true"}"#] {
            XCTAssertEqual(try decision(content: content), .unconfirmed, content)
        }
    }

    func testYesNoChecksTheSubmittedRequestBeforeConfirming() async throws {
        let child = RunHandle()
        let serve = daemon(child) { DecisionChat.self }
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base))
        child.onEvent?(.ready)
        serve.send(.chat, text: "Is it remote?", yesNo: true)
        await serve.pending?.value
        let reply = try XCTUnwrap(serve.response)
        XCTAssertEqual(reply.decision, .no)
        XCTAssertTrue(reply.confirmed)
        XCTAssertEqual(reply.chatWeights, "Base model")

        let config = configuration()
        config.protocolClasses = [DecisionChat.self]
        var request = try ServeRoute.chat.request(model: base.path, encoder: nil, text: "Local?")
        let plain = try await ServeRoute.chat.send(request, configuration: config)
        XCTAssertNil(plain.decision)
        XCTAssertTrue(plain.confirmed)
        request = try ServeRoute.chat.request(model: base.path, encoder: nil, text: "Local?", yesNo: true)
        let refusal = configuration()
        refusal.protocolClasses = [RejectedDecision.self]
        let failed = try await ServeRoute.chat.send(request, configuration: refusal)
        XCTAssertEqual(failed.status, 422)
        XCTAssertNil(failed.decision)
        XCTAssertFalse(failed.confirmed)

        var fields = try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(request.httpBody)) as? [String: Any])
        var format = try XCTUnwrap(fields["response_format"] as? [String: Any])
        var schema = try XCTUnwrap(format["json_schema"] as? [String: Any])
        schema.removeValue(forKey: "strict")
        format["json_schema"] = schema
        fields["response_format"] = format
        request.httpBody = try JSONSerialization.data(withJSONObject: fields)
        let missing = try await ServeRoute.chat.send(request, configuration: config)
        XCTAssertEqual(missing.decision, .unconfirmed)
        XCTAssertFalse(missing.confirmed)
    }

    func testRestartWaitsForTheStoppedServerToExit() async throws {
        let old = RunHandle(), next = RunHandle()
        var children = [old, next]
        let serve = ServeController { _ in
            (children.removeFirst(), LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        }
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base))
        let exit = try XCTUnwrap(old.onExit)
        let stopped = expectation(description: "previous server exited")
        old.onExit = { _ in stopped.fulfill() }
        serve.stop()
        XCTAssertTrue(serve.start(model: base))
        await fulfillment(of: [stopped], timeout: 5)
        old.onEvent?(.ready)
        XCTAssertNil(serve.runningPID)
        XCTAssertNil(serve.launchCommand)
        XCTAssertFalse(next.isRunning)
        XCTAssertFalse(serve.isReady)
        serve.send(.health)
        XCTAssertNil(serve.pending)

        exit(15)
        let pid = try XCTUnwrap(serve.runningPID)
        exit(15)
        XCTAssertEqual(serve.runningPID, pid)
        XCTAssertEqual(next.pid, pid)
        XCTAssertFalse(serve.isReady)
        next.onEvent?(.ready)
        XCTAssertTrue(serve.isReady)
    }

    func testRestartCanBeCancelledWhileExitIsMissing() throws {
        let old = RunHandle(), next = RunHandle()
        var calls = 0
        let serve = ServeController { _ in
            calls += 1
            return (calls == 1 ? old : next, LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
        }
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base))
        let exit = try XCTUnwrap(old.onExit)
        old.onExit = nil
        XCTAssertTrue(serve.start(model: base))
        XCTAssertFalse(serve.start(model: base))
        XCTAssertEqual(calls, 2)
        XCTAssertTrue(serve.isClosing)
        XCTAssertTrue(serve.restartPending)
        XCTAssertTrue(old.stopped)
        XCTAssertFalse(next.isRunning)
        serve.cancelRestart()
        XCTAssertFalse(serve.restartPending)
        XCTAssertTrue(serve.isClosing)
        XCTAssertNil(serve.servingModelPath)
        XCTAssertTrue(serve.start(model: base))
        serve.stop()
        exit(15)
        exit(15)
        XCTAssertFalse(next.isRunning)
        XCTAssertFalse(serve.isClosing)
        XCTAssertFalse(serve.restartPending)
        XCTAssertNil(serve.launchCommand)
    }

    func testRestartRechecksTheModelAndEncoder() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        func folder(_ name: String, _ family: String, _ tokenizer: String) throws -> ModelInfo {
            let dir = root.appendingPathComponent(name)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            for file in ["model.safetensors", tokenizer] {
                try Data([1]).write(to: dir.appendingPathComponent(file))
            }
            let config = try JSONSerialization.data(withJSONObject: ["model_type": family])
            try config.write(to: dir.appendingPathComponent("config.json"))
            return try XCTUnwrap(LatticeBridge.inspectModelDir(dir))
        }
        let model = try folder("qwen", "qwen3_5", "tokenizer.json")
        let bert = try folder("bge-small-en-v1.5", "bert", "vocab.txt")
        for dir in [model.path, bert.path] {
            for file in ["config.json", "model.safetensors"] {
                let old = RunHandle(), next = RunHandle()
                var children = [old, next]
                let serve = ServeController { _ in
                    (children.removeFirst(), LaunchSpec(executable: URL(fileURLWithPath: "/bin/cat"), arguments: []))
                }
                defer { serve.stop() }
                XCTAssertTrue(serve.start(model: model))
                XCTAssertTrue(serve.start(model: model, embedding: bert))
                XCTAssertTrue(serve.restartPending)
                let url = dir.appendingPathComponent(file)
                let original = try Data(contentsOf: url)
                if file == "config.json" {
                    try Data(#"{"model_type":"inkling2_loop"}"#.utf8).write(to: url)
                } else {
                    try fm.removeItem(at: url)
                }
                old.onExit?(15)
                old.onExit?(15)
                XCTAssertNotNil(serve.lastError)
                XCTAssertFalse(serve.restartPending)
                XCTAssertNil(serve.servingEncoder)
                XCTAssertFalse(next.isRunning)
                try original.write(to: url)
            }
        }
    }

    func testRestartChecksTheExecutableBeforeAndAfterClosing() throws {
        let fm = FileManager.default
        let file = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let cat = URL(fileURLWithPath: "/bin/cat")
        let old = RunHandle(), next = RunHandle()
        var count = 0
        let serve = ServeController { _ in
            count += 1
            return (count == 1 ? old : next, LaunchSpec(executable: count == 1 ? cat : file, arguments: []))
        }
        defer { serve.stop() }
        XCTAssertTrue(serve.start(model: base))
        old.onEvent?(.ready)
        XCTAssertFalse(serve.start(model: base))
        XCTAssertTrue(serve.isReady)
        XCTAssertFalse(old.stopped)
        try fm.copyItem(at: cat, to: file)
        defer { try? fm.removeItem(at: file) }
        XCTAssertTrue(serve.start(model: base))
        XCTAssertTrue(serve.restartPending)
        try fm.removeItem(at: file)
        old.onExit?(15)
        XCTAssertFalse(serve.isClosing)
        XCTAssertNil(serve.runningPID)
        XCTAssertFalse(next.isRunning)
        XCTAssertTrue(serve.lastError?.contains("lattice_serve") == true)
    }

    func testUnexpectedExitCanBeFollowedByAFreshStart() async throws {
        let old = RunHandle(), next = RunHandle()
        var children = [old, next]
        let serve = ServeController { _ in
            let child = children.removeFirst()
            let path = child === old ? "/bin/echo" : "/bin/cat"
            return (child, LaunchSpec(executable: URL(fileURLWithPath: path), arguments: []))
        }
        defer { serve.stop() }
        let failed = expectation(description: "startup ended before ready")
        serve.onChange = { [weak serve] in
            if serve?.lastError != nil { failed.fulfill() }
        }
        XCTAssertTrue(serve.start(model: base))
        await fulfillment(of: [failed], timeout: 5)
        serve.onChange = nil
        XCTAssertFalse(serve.isClosing)
        XCTAssertTrue(serve.start(model: base))
        serve.cancelRestart()
        XCTAssertEqual(serve.runningPID, next.pid)
        XCTAssertNil(serve.lastError)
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

    func testChatPinsTheBaseUntilAnExplicitChoiceAndRefusesAStaleAdapter() async throws {
        let child = RunHandle()
        var empty = false
        let serve = daemon(child) { empty ? RefreshedList.self : AdapterChat.self }
        defer { serve.stop() }
        let file = AdapterChat.file
        try Data([1]).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        var model = base
        let saved = AdapterInfo(name: "local", path: file, sizeBytes: 1, baseModel: base.name, weightFile: file)
        model.adapters = [saved]
        XCTAssertTrue(serve.start(model: model))
        child.onEvent?(.ready)
        serve.send(.load, models: [model], adapterID: saved.id)
        await serve.pending?.value
        XCTAssertEqual(serve.response?.acknowledged, true)
        let selected = try XCTUnwrap(serve.residents?.first { $0.id == 7 })
        XCTAssertEqual(serve.chatOptions(in: [model]).choices, [selected])
        var different = model
        different.path = model.path.appendingPathComponent("copy")
        XCTAssertTrue(serve.chatOptions(in: [different, base]).choices.isEmpty)
        XCTAssertNil(serve.chatAdapter)

        @MainActor func post(_ route: ServeRoute, unloadID: UInt32) async throws -> [String: Any] {
            serve.send(route, text: "repeat", models: [model], residentID: unloadID)
            await serve.pending?.value
            let reply = try XCTUnwrap(serve.response)
            XCTAssertEqual(reply.route, route)
            XCTAssertTrue(reply.confirmed)
            let payload = try XCTUnwrap(reply.payload)
            return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any])
        }
        let plain = try await post(.chat, unloadID: 7)
        XCTAssertEqual(plain["lora"] as? [[String: Int]], [])
        XCTAssertEqual(serve.response?.chatWeights, "Base model")
        serve.chatAdapter = selected
        let tuned = try await post(.chat, unloadID: 8)
        XCTAssertEqual(tuned["lora"] as? [[String: Int]], [["id": 7, "scale": 1]])
        serve.chatAdapter = nil
        XCTAssertEqual(serve.response?.chatWeights, "#7 · scale 1 · local")
        serve.chatAdapter = selected
        serve.send(.chat, text: "Local?", models: [model], residentID: 8, yesNo: true)
        await serve.pending?.value
        let noMarker = try XCTUnwrap(serve.response)
        XCTAssertEqual(noMarker.chatWeights, "#7 · scale 1 · local")
        XCTAssertEqual(noMarker.decision, .unconfirmed)
        XCTAssertFalse(noMarker.confirmed)
        let payload = Data(try XCTUnwrap(noMarker.payload).utf8)
        let sent = try XCTUnwrap(JSONSerialization.jsonObject(with: payload) as? [String: Any])
        XCTAssertEqual(sent["lora"] as? [[String: Int]], [["id": 7, "scale": 1]])
        let messages = try await post(.messages, unloadID: 7)
        XCTAssertNil(messages["lora"])
        XCTAssertNil(serve.response?.chatWeights)
        XCTAssertEqual(serve.chatAdapter, selected)
        XCTAssertNotNil(serve.chatOptions(in: [base]).issue)

        empty = true
        serve.send(.unload, residentID: 7)
        await serve.pending?.value
        XCTAssertEqual(serve.response?.acknowledged, true)
        XCTAssertEqual(serve.residents, [])
        empty = false
        serve.send(.chat, text: "repeat", models: [model])
        XCTAssertNil(serve.pending)
        XCTAssertNil(serve.response)
        XCTAssertTrue(serve.requestError?.contains("#7") == true)
        serve.chatAdapter = nil
        let again = try await post(.chat, unloadID: 8)
        XCTAssertEqual(again["lora"] as? [[String: Int]], [])
        serve.chatAdapter = selected
        serve.stop()
        XCTAssertNil(serve.chatAdapter)
    }

    func testLoopbackRepliesAcknowledgmentRefreshAndCancellation() async throws {
        let child = RunHandle()
        var requests = 0
        let serve = daemon(child) {
            requests += 1
            return requests == 5 ? RefreshedList.self : LocalProtocol.self
        }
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
        XCTAssertEqual(serve.response?.status, 302)
        XCTAssertEqual(serve.response?.success, false)
        XCTAssertEqual(serve.requestError, "Redirect refused. Check the local server.")
        serve.send(.metrics)
        await serve.pending?.value
        XCTAssertTrue(serve.requestError?.contains("512 KiB") == true)
        XCTAssertNil(serve.response)
    }
}
