import Foundation
import Observation

// MARK: - Per-request log entry surfaced by ServeController.

/// One row in the live request log. Stamped with wall-clock time on receipt.
struct ServeLogEntry: Identifiable, Equatable {
    let id: UUID
    let clock: String   // "HH:mm:ss" local time, stamped when the event arrives
    let method: String
    let route: String
    let status: Int
    let tokens: Int?    // output tokens; nil for routes that generate nothing
    let promptTokens: Int?
    let durMs: Double
    let stream: Bool

    /// The TOKENS column: output tokens for a reply, input tokens for a successful embeddings
    /// request, and nothing for any other row.
    private var shownCount: (text: String, label: String, input: Bool)? {
        guard method == "POST", (200..<300).contains(status),
              let route = ServeRoute(rawValue: self.route) else { return nil }
        let input = route == .embed
        guard input || route == .chat || route == .messages,
              let count = input ? promptTokens : tokens, count >= 0 else { return nil }
        let unit = count == 1 ? "token" : "tokens"
        return (String(count), "\(count) \(input ? "input" : "output") \(unit)", input)
    }

    var tokenText: String { shownCount?.text ?? "—" }
    var tokenAccessibilityLabel: String { shownCount?.label ?? "No token count" }

    var tokenDisplay: (text: String, label: String) {
        guard let count = shownCount else { return ("—", "Token count unavailable") }
        return (count.text, count.input ? count.label + " for the batch" : count.label)
    }
}

// MARK: - OpenAI-compatible HTTP daemon lifecycle.
//
// Owns at most ONE `lattice_serve` subprocess. It loads one chat model and an optional encoder. It exposes
// `/v1/chat/completions` (+ `/v1/models`, `/health`) on 127.0.0.1, so standard OpenAI-format
// benchmark harnesses (and tools like the OpenAI SDK pointed at a custom base_url) can drive
// lattice without going through the app's chat UI. The tray menu starts/stops it.
//
// Single-instance by construction: `start` stops any existing daemon first. The engine
// serializes generation on one GPU, so running two would only contend for VRAM.
@MainActor
@Observable
final class ServeController {
    // Tracked (not @ObservationIgnored): `isRunning` reads `handle`, so reassigning it on
    // start/stop drives SwiftUI re-renders of the serve chip and the Serve surface.
    private var handle: RunHandle?
    private var closing: RunHandle?
    private struct Launch {
        let handle: RunHandle
        let spec: LaunchSpec
        let model: ModelInfo
        let embedding: ModelInfo?
        let args: [String]
        let folders: [ModelInfo]
    }
    private var restart: Launch?
    var isClosing: Bool { closing != nil }
    var restartPending: Bool { restart != nil }
    let port = ServeRoute.port

    /// Fired on any state transition (started, stopped, or the child exited on its own) so the
    /// tray menu can refresh its title/enablement. Set by whoever owns the menu.
    var onChange: (() -> Void)?

    /// Last launch failure, surfaced in the tray. Cleared on a successful start.
    private(set) var lastError: String?
    /// The model name the running daemon was launched with (for the tray label).
    private(set) var servingModelName: String?
    /// The model path the running daemon was launched with (`--model`), for the CLI footer.
    private(set) var servingModelPath: URL?
    /// True after the daemon emits its `ready` event; false on stop or process exit.
    private(set) var isReady: Bool = false
    /// Live request log — newest entry last, capped at 200 rows.
    private(set) var requestLog: [ServeLogEntry] = []

    let environmentEncoder: String?
    private(set) var servingEncoderPath: URL?
    var servingEncoder: String? {
        servingModelPath == nil ? nil : (servingEncoderPath?.lastPathComponent ?? environmentEncoder)
    }

    private(set) var response: ServeRoute.Reply?
    private(set) var residents: [ServeRoute.Adapter]?
    var chatAdapter: ServeRoute.Adapter?
    private(set) var requestError: String?
    private(set) var pending: Task<Void, Never>?
    private var diagnostic: String?
    private let configuration: () -> URLSessionConfiguration
    private let launch: ([String]) -> (RunHandle, LaunchSpec)?

    init(environment: [String: String] = ProcessInfo.processInfo.environment,
         configuration: @escaping () -> URLSessionConfiguration = { .ephemeral },
         launch: @escaping ([String]) -> (RunHandle, LaunchSpec)? = { args in
             LatticeBridge.launchSpec(.latticeServe, args: args).map { (RunHandle(), $0) }
         }) {
        environmentEncoder = environment["LATTICE_SERVE_EMBEDDING_MODEL"].map {
            let name = ($0 as NSString).lastPathComponent
            return ["", "/", ".", ".."].contains(name) ? "embedding" : name
        }
        self.configuration = configuration
        self.launch = launch
    }

    func chatOptions(in models: [ModelInfo]) -> (choices: [ServeRoute.Adapter], issue: String?) {
        let base = models.first { $0.path == servingModelPath }
        let paths = Set(base?.chatAdapters.compactMap { $0.weightFile?.path } ?? [])
        let choices = (residents ?? []).filter { $0.path.map(paths.contains) == true }
        if let chatAdapter, !choices.contains(chatAdapter) {
            return (choices, "Adapter #\(chatAdapter.id) is unavailable. Choose Base model or another loaded adapter.")
        }
        return (choices, nil)
    }

    func cancelRequest() {
        guard let task = pending else { return }
        task.cancel()
        pending = nil
        requestError = "Request canceled. If you changed an adapter, check the list before retrying."
    }

    func send(_ route: ServeRoute, text: String = "", models: [ModelInfo] = [],
              adapterID: String? = nil, residentID: UInt32? = nil, yesNo: Bool = false) {
        guard pending == nil, let child = handle, child.isRunning, isReady, let model = servingModelPath else { return }
        response = nil
        if route == .chat, let issue = chatOptions(in: models).issue {
            requestError = issue
            return
        }
        let chosen = chatAdapter
        let resident = route == .chat ? chosen?.id : residents?.first(where: { $0.id == residentID })?.id
        let encoder = servingEncoder
        requestError = nil
        pending = Task { [weak self, weak child] in
            guard let self, let child else { return }
            @MainActor func current() -> Bool { !Task.isCancelled && self.handle === child && child.isRunning && self.isReady }
            defer { if !Task.isCancelled, self.handle === child { self.pending = nil } }
            do {
                guard current() else { return }
                let request = try await Task.detached {
                    try route.request(model: model, encoder: encoder, text: text,
                                      models: models, adapterID: adapterID, resident: resident, yesNo: yesNo)
                }.value
                guard current() else { return }
                if route == .load || route == .unload || route == .adapters { self.residents = nil }
                var reply = try await route.send(request, configuration: self.configuration())
                guard current() else { return }
                if route == .chat { reply.chatWeights = chosen?.label ?? "Base model" }
                self.response = reply
                if !reply.success {
                    self.requestError = (300..<400).contains(reply.status)
                        ? "Redirect refused. Check the local server."
                        : "Check the response and the selected models before retrying."
                } else if route == .load || route == .unload {
                    guard reply.acknowledged else {
                        self.requestError = "Unconfirmed change. Check the adapter list before retrying."
                        return
                    }
                    let list = try ServeRoute.adapters.request(model: model, encoder: encoder)
                    guard current() else { return }
                    let updated = try await ServeRoute.adapters.send(list, configuration: self.configuration())
                    guard current() else { return }
                    self.residents = updated.adapters
                    if updated.adapters == nil { self.requestError = "Change confirmed. Request the adapter list again." }
                } else if route == .adapters {
                    self.residents = reply.adapters
                    if reply.adapters == nil { self.requestError = "Unreadable adapter list. Check the server version." }
                }
            } catch {
                guard current() else { return }
                self.requestError = self.response?.acknowledged == true
                    ? "Change confirmed. Refresh the adapter list. \(error.localizedDescription)"
                    : error.localizedDescription
            }
        }
    }

    private static let clockFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()

    var launchCommand: String? { handle?.liveCommand }
    var isRunning: Bool { handle?.isRunning == true }
    var runningPID: Int32? { isRunning ? handle?.pid : nil }
    var endpoint: String { "http://127.0.0.1:\(port)/v1" }

    /// Launch the daemon for `model`. Invalid model choices leave an existing server running.
    /// Report an unsuitable choice, missing binary or launch failure in `lastError`.
    @discardableResult
    func start(model: ModelInfo, embedding: ModelInfo? = nil) -> Bool {
        guard !restartPending else { return false }
        guard let next = prepare(model, embedding) else {
            onChange?()
            return false
        }
        stop()
        servingModelName = model.name
        servingModelPath = model.path
        servingEncoderPath = embedding?.path
        requestLog.removeAll(keepingCapacity: true)
        lastError = nil
        guard isClosing else { return start(next.handle, next.spec) }
        restart = next
        onChange?()
        return true
    }

    private func prepare(_ model: ModelInfo, _ embedding: ModelInfo?) -> Launch? {
        if let reason = refusal(model, embedding) {
            lastError = reason
            return nil
        }
        let args = arguments(for: model, embedding: embedding)
        guard let (h, spec) = launch(args) else {
            lastError = "lattice_serve binary not found (build it or package the app)"
            return nil
        }
        let folders = [model, embedding].compactMap { $0 }.filter {
            spec.arguments.contains($0.path.path) || FileManager.default.fileExists(atPath: $0.path.path)
        }
        let next = Launch(handle: h, spec: spec, model: model, embedding: embedding, args: args, folders: folders)
        if let reason = unavailable(next, checkFolders: handle != nil || isClosing) {
            lastError = reason
            return nil
        }
        return next
    }

    private func completeStop() {
        closing = nil
        guard let next = restart else {
            onChange?()
            return
        }
        restart = nil
        if let reason = refusal(next.model, next.embedding) ?? unavailable(next, checkFolders: true) {
            lastError = reason
            stop()
        } else {
            _ = start(next.handle, next.spec)
        }
    }

    private func refusal(_ model: ModelInfo, _ embedding: ModelInfo?) -> String? {
        if let reason = LatticeBridge.generationRefusal(for: model.path) { return reason }
        if LatticeBridge.isInkling(in: embedding?.path) {
            return "Studio can only inspect Inkling 2. Refresh the model library."
        }
        guard model.canServe, embedding?.canServeEmbeddings != false else {
            return "Select a chat model and an optional local BERT encoder."
        }
        return nil
    }

    private func unavailable(_ next: Launch, checkFolders: Bool) -> String? {
        let exe = next.spec.executable
        guard exe.isFileURL, LatticeBridge.isFile(exe), FileManager.default.isExecutableFile(atPath: exe.path) else {
            return "Couldn’t find lattice_serve. Restore the executable and try again."
        }
        guard checkFolders else { return nil }
        let changed = "The model or encoder changed. Refresh the library and try again."
        for model in next.folders {
            guard let current = LatticeBridge.inspectModelDir(model.path),
                  current.format == model.format, current.hasTokenizer == model.hasTokenizer,
                  current.canServe == model.canServe, current.canServeEmbeddings == model.canServeEmbeddings
            else { return changed }
        }
        return arguments(for: next.model, embedding: next.embedding) == next.args ? nil : changed
    }

    private func start(_ h: RunHandle, _ spec: LaunchSpec) -> Bool {
        h.onExit = { [weak self, weak h] code in
            // RunHandle already hops to main for onExit; clear state and refresh the menu.
            guard let self, let h else { return }
            if self.closing === h { return self.completeStop() }
            guard self.handle === h else { return }
            self.handle = nil
            if code != 0 || !self.isReady {
                let detail = self.diagnostic.map { " \($0)" } ?? ""
                self.lastError = "Server stopped (exit \(code)). Check the models and local port.\(detail)"
            }
            self.stop()
        }
        h.onEvent = { [weak self, weak h] event in
            // RunHandle delivers events on the main actor already.
            guard let self, let h, self.handle === h else { return }
            switch event {
            case .ready where h.isRunning:
                self.isReady = true
                self.onChange?()
            case .httpRequest(let r):
                let clock = ServeController.clockFormatter.string(from: Date())
                let entry = ServeLogEntry(
                    id: UUID(),
                    clock: clock,
                    method: r.method,
                    route: r.route,
                    status: r.status,
                    tokens: r.tokens,
                    promptTokens: r.prompt_tokens,
                    durMs: r.dur_ms,
                    stream: r.stream
                )
                self.requestLog.append(entry)
                if self.requestLog.count > 200 {
                    self.requestLog.removeFirst(self.requestLog.count - 200)
                }
                self.onChange?()
            case .status(let line) where !self.isReady:
                self.diagnostic = String(line.prefix(512))
            default:
                break
            }
        }
        do {
            try h.start(spec, recordLaunch: true)
            handle = h
            onChange?()
            return true
        } catch {
            lastError = error.localizedDescription
            stop()
            return false
        }
    }

    func cancelRestart() {
        if restartPending { stop() }
    }

    func stop() {
        restart = nil
        cancelRequest()
        response = nil
        requestError = nil
        residents = nil
        chatAdapter = nil
        servingEncoderPath = nil
        diagnostic = nil
        if let prior = handle {
            closing = prior
            handle = nil
            prior.stop()
        }
        servingModelName = nil
        servingModelPath = nil
        isReady = false
        onChange?()
    }

    func arguments(for model: ModelInfo, embedding: ModelInfo? = nil,
                   environment: [String: String] = ProcessInfo.processInfo.environment) -> [String] {
        var args = ["--model", model.path.path, "--host", "127.0.0.1", "--port", "\(port)"]
        if let tok = model.tokenizerSibling(for: .latticeServe, environment: environment) {
            args += ["--tokenizer-dir", tok.path]
        }
        if let embedding { args += ["--embedding-model", embedding.path.path] }
        return args
    }
}

enum ServeRoute: String, CaseIterable {
    case health = "/health", models = "/v1/models", metrics = "/metrics", adapters = "/v1/lora"
    case chat = "/v1/chat/completions", messages = "/v1/messages", embed = "/v1/embeddings"
    case load = "/v1/lora/load", unload = "/v1/lora/unload"

    var method: String {
        switch self {
        case .chat, .messages, .embed, .load, .unload: return "POST"
        default: return "GET"
        }
    }

    var help: String {
        switch self {
        case .health: "Check that the local server answers."
        case .models: "See the running chat model's ID. This list omits the encoder."
        case .metrics: "Inspect the server’s Prometheus counters and timings."
        case .adapters: "List adapters in memory and see which ones are applied."
        case .chat: "Get one OpenAI reply. Compare the same prompt with the base model or an adapter loaded at /v1/lora/load."
        case .messages: "Try Anthropic Messages with up to 128 output tokens and thinking disabled."
        case .embed: "Turn text into a vector using the encoder loaded at startup."
        case .load: "Load local weights into memory. Loading alone doesn’t apply them."
        case .unload: "Remove an adapter from memory. Its files stay on disk."
        }
    }

    var needsText: Bool { self == .chat || self == .messages || self == .embed }

    func inputIssue(_ text: String) -> String? {
        guard needsText else { return nil }
        if text.utf8.count > 16_384 { return "Shorten the input to 16 KiB or less." }
        return text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "Enter some text." : nil
    }

    struct Adapter: Decodable, Identifiable, Hashable {
        let id: UInt32
        let name: String
        let path: String?
        static let scale: UInt32 = 1
        var label: String { "#\(id) · scale \(Self.scale) · \(name)" }
    }

    enum Decision: Equatable {
        case yes, no, unconfirmed

        static let format: [String: Any] = [
            "type": "json_schema",
            "json_schema": [
                "name": "result", "strict": true,
                "schema": ["type": "object", "properties": ["ok": ["type": "boolean"]],
                           "required": ["ok"], "additionalProperties": false]
            ]
        ]

        static func read(request: Data?, response: Data) -> Self? {
            guard let request,
                  let body = (try? JSONSerialization.jsonObject(with: request)) as? [String: Any],
                  let format = body["response_format"] else { return nil }

            struct Completion: Decodable {
                struct Choice: Decodable { let message: [String: String] }
                let constraint_applied: Bool
                let choices: [Choice]
            }
            // NSDictionary equality can equate a numeric 1 with true.
            let decoder = JSONDecoder()
            guard let submitted = format as? [String: Any],
                  let actual = try? JSONSerialization.data(withJSONObject: submitted, options: .sortedKeys),
                  let expected = try? JSONSerialization.data(withJSONObject: Self.format, options: .sortedKeys),
                  actual == expected,
                  let result = try? decoder.decode(Completion.self, from: response),
                  result.constraint_applied, result.choices.count == 1,
                  let content = result.choices.first?.message["content"],
                  let answer = try? decoder.decode([String: Bool].self, from: Data(content.utf8)),
                  answer.count == 1, let ok = answer["ok"] else { return .unconfirmed }
            return ok ? .yes : .no
        }
    }

    struct Reply {
        let route: ServeRoute
        let status: Int
        let elapsed: Duration
        let body: String
        let preview: String
        let payload: String?
        var chatWeights: String?
        var decision: Decision?
        var adapters: [Adapter]?
        var acknowledged = false
        var confirmed: Bool {
            switch route {
            case .load, .unload: acknowledged
            case .adapters: adapters != nil
            case .chat: success && decision != .unconfirmed
            default: success
            }
        }
        var success: Bool { (200..<300).contains(status) }
    }

    struct Refusal: LocalizedError {
        let message: String
        var errorDescription: String? { message }
        init(_ message: String) { self.message = message }
    }

    func request(model: URL, encoder: String?, text: String = "",
                 models: [ModelInfo] = [], adapterID: String? = nil, resident: UInt32? = nil,
                 yesNo: Bool = false) throws -> URLRequest {
        guard let url = URL(string: destination) else { throw URLError(.badURL) }
        var request = URLRequest(url: url)
        request.httpMethod = method
        var body: [String: Any]
        if let issue = inputIssue(text) { throw Refusal(issue) }
        switch self {
        case .chat, .messages:
            body = ["model": model.lastPathComponent, "stream": false, "max_tokens": 128,
                    "messages": [["role": "user", "content": text]]]
            if self == .messages { body["thinking"] = ["type": "disabled"] }
            else { body["lora"] = resident.map { [["id": $0, "scale": Adapter.scale]] } ?? [] }
            if self == .chat && yesNo { body["response_format"] = Decision.format }
        case .embed:
            guard let encoder else { throw Refusal("Restart with an embedding model selected.") }
            body = ["model": encoder, "input": text]
        case .load:
            guard let base = models.first(where: { $0.path == model }),
                  let adapter = base.chatAdapters.first(where: { $0.id == adapterID }),
                  let file = adapter.weightFile else { throw Refusal("Select an adapter for the running model.") }
            if let reason = GenConfig(modelDir: model, adapter: adapter, prompt: "").adapterError(in: models) {
                throw Refusal(reason)
            }
            body = ["path": file.path, "name": adapter.name]
        case .unload:
            guard let resident else { throw Refusal("List adapters and choose one to unload.") }
            body = ["id": resident]
        default: return request
        }
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    private final class NoRedirect: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask,
                        willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    static let port = 11435
    static let maxBytes = 512 * 1024
    var destination: String { "http://127.0.0.1:\(Self.port)\(rawValue)" }

    func send(_ request: URLRequest, configuration: URLSessionConfiguration = .ephemeral) async throws -> Reply {
        guard request.url?.absoluteString == destination,
              request.httpMethod == method else { throw URLError(.unsupportedURL) }
        configuration.urlCache = nil
        configuration.httpCookieStorage = nil
        configuration.urlCredentialStorage = nil
        configuration.connectionProxyDictionary = [:]
        configuration.timeoutIntervalForResource = 90
        let session = URLSession(configuration: configuration, delegate: NoRedirect(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        let start = ContinuousClock.now
        try Task.checkCancellation()
        let (stream, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse, http.url == request.url else { throw URLError(.badServerResponse) }
        let limit = Refusal("HTTP \(http.statusCode) · Response exceeds 512 KiB. Try a smaller request.")
        if response.expectedContentLength > Self.maxBytes { throw limit }
        let data = try await withTaskCancellationHandler {
            var data = Data()
            for try await byte in stream {
                guard data.count < Self.maxBytes else { throw limit }
                if data.count.isMultiple(of: 4096) { try Task.checkCancellation() }
                data.append(byte)
            }
            return data
        } onCancel: {
            session.invalidateAndCancel()
        }
        let elapsed = start.duration(to: .now)
        try Task.checkCancellation()
        let json = data.count <= 16_384 ? (try? JSONSerialization.jsonObject(with: data)) : nil
        let pretty = json.flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.prettyPrinted, .sortedKeys]) }
        let body = String(decoding: data, as: UTF8.self)
        let text = pretty.map { String(decoding: $0, as: UTF8.self) } ?? body
        let preview = text.unicodeScalars.prefix(12_001)
        let visible = preview.count > 12_000 ? String(preview.dropLast()) + "\n… Copy for the full response" : text
        var reply = Reply(route: self, status: http.statusCode, elapsed: elapsed,
                          body: body, preview: visible,
                          payload: request.httpBody.map { String(decoding: $0, as: UTF8.self) })
        guard reply.success else { return reply }
        switch self {
        case .chat:
            reply.decision = Decision.read(request: request.httpBody, response: data)
        case .adapters:
            struct Index: Decodable { let adapters: [Adapter] }
            if let list = try? JSONDecoder().decode(Index.self, from: data).adapters,
               Set(list.map(\.id)).count == list.count { reply.adapters = list }
        case .load, .unload:
            struct Receipt: Decodable { let object: String; let status: String; let id: UInt32; let path: String? }
            if let receipt = try? JSONDecoder().decode(Receipt.self, from: data),
               receipt.object == "lora.adapter",
               let payload = request.httpBody, let fields = try JSONSerialization.jsonObject(with: payload) as? [String: Any] {
                reply.acknowledged = self == .load
                    ? receipt.status == "loaded" && receipt.path == (fields["path"] as? String)
                    : receipt.status == "unloaded" && receipt.id == (fields["id"] as? UInt32)
            }
        default: break
        }
        return reply
    }
}
