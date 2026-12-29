import SwiftUI
import AppKit

// MARK: - Serve tab — two-column layout
//
// Controls the OpenAI-compatible HTTP daemon (`lattice_serve`).
// LEFT panel  : server header, big address, start/stop, endpoint table, live request log.
// RIGHT panel : requests, responses and copyable curl + Python client blocks.
//
// HONEST DATA ONLY — status and log rows read through store.serveDisplay* accessors.
// Empty states are shown verbatim; no placeholder rows or fabricated status ever reach the ship path.

struct ServeTab: View {
    @Bindable var store: AppStore

    @State private var route: ServeRoute = .health
    @State private var prompt = "What makes an embedding useful?"
    @State private var yesNo = false
    @State private var question = "Does this review recommend the product?\n“I use it every day and would buy it again.”"
    @State private var adapterID: String?
    @State private var residentID: UInt32?

    private var selected: ModelInfo? {
        guard let target = store.targetModel, target.canServe else { return nil }
        return target
    }

    var encoder: ModelInfo? {
        guard let id = store.serveEncoderID else { return nil }
        return store.models.first { $0.id == id && $0.canServeEmbeddings }
    }

    var setupIssue: String? {
        if store.serveEncoderID != nil && encoder == nil {
            return "The selected encoder is unavailable. Choose another option under Embeddings."
        }
        guard selected == nil else { return nil }
        return store.models.contains(where: \.canServe)
            ? "Choose a chat model in the sidebar to start."
            : "Add a chat model from the model library to start."
    }

    private var adapters: [AdapterInfo] {
        store.models.first { $0.path == store.serve?.servingModelPath }?.chatAdapters ?? []
    }

    private var modelLiteral: String {
        let model = store.serve?.servingModelPath?.lastPathComponent ?? selected?.path.lastPathComponent ?? "model"
        let json = JSONEncoder()
        json.outputFormatting = [.withoutEscapingSlashes]
        return (try? json.encode(model)).map { String(decoding: $0, as: UTF8.self) } ?? "\"model\""
    }

    // MARK: - Derived state

    private var running: Bool { store.serveDisplayRunning }
    private var closing: Bool { store.serve?.isClosing == true }
    private var restarting: Bool { store.serve?.restartPending == true }
    private var ready: Bool   { store.serveDisplayReady }
    private var port: Int     { store.serveDisplayPort }

    // MARK: - Status indicator helpers

    private var statusDotColor: Color {
        if running && ready { return Theme.Palette.success }
        if running || closing { return Theme.Palette.amber }
        return Theme.Palette.idle
    }

    private var statusText: String {
        if closing { return restarting ? "restart queued" : "stopping…" }
        if running && ready { return "healthy" }
        if running          { return "starting\u{2026}" }
        return "off"
    }

    // MARK: - Code block strings

    private var curlText: String {
        let model = modelLiteral.replacingOccurrences(of: "'", with: "'\\''")
        return """
        curl http://127.0.0.1:\(port)/v1/chat/completions \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": \(model),
            "stream": true,
            "messages": [
              {"role": "user", "content": "Name three uses for a paper clip."}
            ]
          }'
        """
    }

    private var pythonText: String {
        return """
        from openai import OpenAI

        client = OpenAI(
            base_url="http://127.0.0.1:\(port)/v1",
            api_key="lattice-local",
        )

        stream = client.chat.completions.create(
            model=\(modelLiteral),
            messages=[{"role": "user", "content": "Name three uses for a paper clip."}],
            stream=True,
        )

        for event in stream:
            print(event.choices[0].delta.content or "", end="")
        """
    }

    // MARK: - Root body

    var body: some View {
        GeometryReader { geometry in
            ScrollView {
                let layout = geometry.size.width >= 875
                    ? AnyLayout(HStackLayout(alignment: .top, spacing: Theme.Space.lg))
                    : AnyLayout(VStackLayout(alignment: .leading, spacing: Theme.Space.lg))
                layout {
                    leftPanel.frame(maxWidth: .infinity)
                    VStack(spacing: Theme.Space.lg) {
                        tryEndpoint
                        rightPanel
                    }
                    .frame(maxWidth: .infinity)
                }
                .frame(maxWidth: .infinity, alignment: .topLeading)
                .padding(Theme.Space.xl)
            }
        }
        .onChange(of: store.serve?.servingModelPath) { _, _ in
            adapterID = nil
            residentID = nil
        }
        .onChange(of: store.serve?.residents) { _, _ in residentID = nil }
    }

    // MARK: - LEFT panel

    private var leftPanel: some View {
        OpaquePanel {
            VStack(alignment: .leading, spacing: Theme.Space.md) {

                // 1. Header row: eyebrow label + status indicator
                HStack(spacing: Theme.Space.xs) {
                    Text("LOCAL SERVER")
                        .font(Theme.Fonts.sectionLabel)
                        .textCase(.uppercase)
                        .tracking(Theme.Space.labelTracking)
                        .foregroundStyle(Theme.Palette.textTertiary)
                    Spacer()
                    HStack(spacing: 5) {
                        Circle()
                            .fill(statusDotColor)
                            .frame(width: 7, height: 7)
                        Text(statusText)
                            .font(Theme.Fonts.caption)
                            .foregroundStyle(running || closing ? statusDotColor : Theme.Palette.textTertiary)
                    }
                }

                // 2. Big address (verbatim: prevents locale digit-grouping on port)
                Text(verbatim: "127.0.0.1:\(port)")
                    .font(Theme.Fonts.largeMetric)
                    .foregroundStyle(Theme.Palette.textPrimary)
                    .textSelection(.enabled)

                // 3. Start/Stop control row
                controlRow

                // 4. Endpoint table — dimmed when server is not running
                endpointTable
                    .opacity(running ? 1.0 : 0.5)

                // 5. Section divider
                Divider().overlay(Theme.Palette.hairline)

                // 6. Log eyebrow
                Text("LIVE REQUEST LOG")
                    .font(Theme.Fonts.sectionLabel)
                    .textCase(.uppercase)
                    .tracking(Theme.Space.labelTracking)
                    .foregroundStyle(Theme.Palette.textTertiary)

                // 7. Log table
                logTable
            }
            .padding(Theme.Space.lg)
        }
    }

    // MARK: Control row

    private var controlRow: some View {
        VStack(alignment: .leading, spacing: Theme.Space.sm) {
            if running || restarting {
                Label(store.serveDisplayServingModel.map { store.title(of: $0) } ?? "Local model", systemImage: "cube")
                if let name = store.serve?.servingEncoder {
                    Label(store.serve?.servingEncoderPath == nil ? "Environment · \(name)" : store.title(of: name),
                          systemImage: "text.magnifyingglass")
                }
                if restarting {
                    Text("The new model will load after the previous server exits.")
                    Button("Cancel Restart") { store.serve?.cancelRestart() }
                        .buttonStyle(LatticeSecondaryButtonStyle())
                } else {
                    Button("Stop Server") { store.serve?.stop() }.buttonStyle(LatticeSecondaryButtonStyle())
                }
            } else {
                if let selected {
                    Label(selected.title, systemImage: "cube").help(selected.name)
                }
                if let issue = setupIssue {
                    Text(issue)
                    if selected == nil { Button("Open model library") { store.getModelsPresented = true } }
                }
                let encoders = store.models.filter(\.canServeEmbeddings)
                Picker("Embeddings", selection: $store.serveEncoderID) {
                    if let id = store.serveEncoderID, encoder == nil {
                        Text("Unavailable").tag(Optional(id))
                    }
                    Text(store.serve?.environmentEncoder.map { "Environment · \($0)" } ?? "Off").tag(String?.none)
                    ForEach(encoders) { Text($0.title).tag(Optional($0.id)) }
                }
                .disabled(encoders.isEmpty && store.serveEncoderID == nil)
                if store.serveEncoderID == nil, store.serve?.environmentEncoder != nil {
                    Text("Using the embedding model set in the environment. Choose a local one to override it.")
                        .foregroundStyle(Theme.Palette.textTertiary)
                        .help("LATTICE_SERVE_EMBEDDING_MODEL")
                } else if encoders.isEmpty && selected != nil {
                    Button("Get an embedding model") { store.getModelsPresented = true }
                }
                Button(closing ? "Start When Stopped" : "Start Server") {
                    if let selected, setupIssue == nil { store.serve?.start(model: selected, embedding: encoder) }
                }
                .buttonStyle(LatticePrimaryButtonStyle())
                .disabled(setupIssue != nil || store.serve == nil)
                if let error = store.serve?.lastError {
                    Text(verbatim: error).foregroundStyle(Theme.Palette.crimson).textSelection(.enabled)
                }
            }
        }
        .font(Theme.Fonts.caption)
    }

    // MARK: Endpoint table

    private var endpointTable: some View {
        HStack {
            Text(verbatim: "http://127.0.0.1:\(port)/v1")
                .font(Theme.Fonts.codeFont).textSelection(.enabled)
            Spacer()
            CopyButton("http://127.0.0.1:\(port)/v1")
        }
    }

    // MARK: Live request log

    // Delegates into a helper to keep `let` bindings out of the @ViewBuilder scope.
    private var logTable: some View {
        let entries = store.serveDisplayLog
        let tail = Array(entries.suffix(14))
        return logTableContent(tail: tail)
    }

    @ViewBuilder
    private func logTableContent(tail: [ServeLogEntry]) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            logHeaderRow
            if tail.isEmpty {
                HStack {
                    Spacer()
                    Text(
                        running
                            ? "No requests yet. Try GET /health."
                            : "Start the server to log requests."
                    )
                    .font(Theme.Fonts.caption)
                    .foregroundStyle(Theme.Palette.textTertiary)
                    Spacer()
                }
                .padding(.vertical, Theme.Space.md)
            } else {
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 0) {
                        ForEach(tail) { entry in
                            logRowView(entry)
                        }
                    }
                }
                .frame(maxHeight: 220)
            }
        }
    }

    private var logHeaderRow: some View {
        HStack(spacing: 0) {
            Text("time")
                .frame(width: 64, alignment: .leading)
            Text("method")
                .frame(width: 62, alignment: .leading)
            Text("route")
                .frame(minWidth: 86, maxWidth: .infinity, alignment: .leading)
            Text("status")
                .frame(width: 48, alignment: .trailing)
            Text("tokens")
                .frame(width: 52, alignment: .trailing)
                .help("Embeddings show input tokens for the whole batch. Generated replies show output tokens.")
            Text("took")
                .frame(width: 52, alignment: .trailing)
        }
        .font(Theme.Fonts.micro)
        .textCase(.uppercase)
        .tracking(0.45)
        .foregroundStyle(Theme.Palette.textTertiary)
        .padding(.vertical, Theme.Space.xs)
    }

    private func logRowView(_ entry: ServeLogEntry) -> some View {
        let durStr: String = entry.durMs < 1_000
            ? "\(Int(entry.durMs))ms"
            : String(format: "%.1fs", entry.durMs / 1_000)
        let statusColor: Color = (200..<300).contains(entry.status)
            ? Theme.Palette.success
            : Theme.Palette.crimson
        let methodColor: Color = entry.method == "GET"
            ? Theme.Palette.textSecondary
            : Theme.Palette.signal
        let tokens = entry.tokenDisplay

        return HStack(spacing: 0) {
            Text(entry.clock)
                .frame(width: 64, alignment: .leading)
                .foregroundStyle(Theme.Palette.textTertiary)
            Text(entry.method)
                .frame(width: 62, alignment: .leading)
                .foregroundStyle(methodColor)
            Text(entry.route)
                .help(entry.route)
                .frame(minWidth: 86, maxWidth: .infinity, alignment: .leading)
                .foregroundStyle(Theme.Palette.textSecondary)
                .lineLimit(1)
                .truncationMode(.tail)
            Text("\(entry.status)")
                .frame(width: 48, alignment: .trailing)
                .foregroundStyle(statusColor)
            Text(tokens.text)
                .frame(width: 52, alignment: .trailing)
                .help(tokens.label)
                .accessibilityLabel(Text(tokens.label))
                .foregroundStyle(Theme.Palette.textTertiary)
            Text(durStr)
                .frame(width: 52, alignment: .trailing)
                .foregroundStyle(Theme.Palette.textTertiary)
        }
        .font(Theme.Fonts.logFont)
        .padding(.vertical, 2)
    }

    // MARK: - RIGHT panel
    private var input: Binding<String> { route == .chat && yesNo ? $question : $prompt }

    private var instruction: String? {
        if closing { return "Waiting for the previous server to exit." }
        if !running { return "Start a local server to try this request." }
        if !ready { return "Waiting for the selected models to load." }
        switch route {
        case .embed where store.serve?.servingEncoder == nil:
            return "Restart the server with an embedding model."
        case .load where !adapters.contains(where: { $0.id == adapterID }):
            return adapters.isEmpty ? "No saved adapters for this base. Create one in Train." : "Choose an adapter."
        case .unload where store.serve?.residents == nil:
            return "Request the adapter list first."
        case .unload where store.serve?.residents?.contains(where: { $0.id == residentID }) != true:
            return store.serve?.residents?.isEmpty == true ? "No adapters in memory." : "Choose a loaded adapter."
        default: return route.inputIssue(input.wrappedValue)
        }
    }

    private var tryEndpoint: some View {
        OpaquePanel {
            VStack(alignment: .leading, spacing: Theme.Space.md) {
                let options = route == .chat ? store.serve?.chatOptions(in: store.models) : nil
                let hint = options?.issue ?? instruction
                Text("Try a local endpoint").font(Theme.Fonts.inspectorTitle)
                HStack {
                    Picker("Endpoint", selection: $route) {
                        ForEach(ServeRoute.allCases, id: \.self) { item in
                            Text(verbatim: "\(item.method)  \(item.rawValue)").tag(item)
                        }
                    }
                    .labelsHidden().font(Theme.Fonts.codeFont)
                    .disabled(store.serve?.pending != nil)
                    CopyButton(route.destination).help("Copy endpoint URL")
                }
                if route == .chat {
                    Picker("Reply format", selection: $yesNo) {
                        Text("Text").tag(false)
                        Text("Yes or no").tag(true)
                    }
                    .pickerStyle(.segmented)
                    .disabled(store.serve?.pending != nil)
                }
                Text(route == .chat && yesNo
                     ? "Ask a yes or no question. In the JSON reply, “ok” is true for yes and false for no."
                     : route.help)
                    .fixedSize(horizontal: false, vertical: true)
                if route.needsText {
                    TextField(route == .chat && yesNo ? "Question" : "Enter text", text: input, axis: .vertical)
                        .lineLimit(2...5)
                }
                if let options, let serve = store.serve {
                    @Bindable var session = serve
                    Picker("Chat weights", selection: $session.chatAdapter) {
                        Text("Base model").tag(ServeRoute.Adapter?.none)
                        if options.issue != nil, let old = serve.chatAdapter {
                            Text("#\(old.id) · Unavailable").tag(Optional(old))
                        }
                        ForEach(options.choices) { item in
                            Text(verbatim: item.label).tag(Optional(item))
                        }
                    }
                    .disabled(!ready || serve.pending != nil)
                }
                if route == .load, !adapters.isEmpty {
                    Picker("Saved adapter", selection: $adapterID) {
                        Text("Select…").tag(String?.none)
                        ForEach(adapters) { Text($0.name).tag(Optional($0.id)) }
                    }
                }
                if route == .unload, let list = store.serve?.residents, !list.isEmpty {
                    Picker("Loaded adapter", selection: $residentID) {
                        Text("Select…").tag(UInt32?.none)
                        ForEach(list) { Text("#\($0.id)  \($0.name)").tag(Optional($0.id)) }
                    }
                }
                if let hint {
                    Text(hint).foregroundStyle(Theme.Palette.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    if let serve = store.serve, serve.pending != nil {
                        ProgressView().controlSize(.small)
                        Button("Cancel request") { serve.cancelRequest() }
                    } else {
                        Button(actionTitle) {
                            store.serve?.send(route, text: input.wrappedValue, models: store.models,
                                              adapterID: adapterID, residentID: residentID, yesNo: yesNo)
                        }
                        .buttonStyle(LatticePrimaryButtonStyle())
                        .disabled(hint != nil)
                        if route == .chat || route == .unload || route == .load {
                            Button("Refresh list") { store.serve?.send(.adapters) }.disabled(!running || !ready)
                        }
                    }
                }
                if let error = store.serve?.requestError {
                    Text(verbatim: error).foregroundStyle(Theme.Palette.crimson).textSelection(.enabled)
                }
                if let reply = store.serve?.response { ServeReplyView(reply: reply) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(Theme.Space.lg)
            .font(Theme.Fonts.caption)
        }
    }

    private var actionTitle: String {
        switch route {
        case .load: "Load adapter"
        case .unload: "Unload adapter"
        case .chat where yesNo: "Ask question"
        case .chat, .messages: "Send message"
        case .embed: "Embed text"
        default: "Send GET"
        }
    }

    private var rightPanel: some View {
        OpaquePanel {
            VStack(alignment: .leading, spacing: Theme.Space.md) {

                // 1. Eyebrow
                Text("CONNECT AN APP")
                    .font(Theme.Fonts.sectionLabel)
                    .textCase(.uppercase)
                    .tracking(Theme.Space.labelTracking)
                    .foregroundStyle(Theme.Palette.textTertiary)

                // 2. Section title
                Text("Use the same local port everywhere")
                    .font(Theme.Fonts.inspectorTitle)
                    .foregroundStyle(Theme.Palette.textPrimary)

                // 3. curl block
                CopyableCodeBlock(title: "curl", code: curlText)

                // 4. Python block
                CopyableCodeBlock(title: "Python \u{00B7} openai SDK", code: pythonText)

                // 5. Conversation history
                Text("Send the conversation with each request. Qwen on Metal can reuse matching tokens at the start.")
                    .font(Theme.Fonts.caption)
                    .foregroundStyle(Theme.Palette.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(Theme.Space.lg)
        }
    }
}

private struct ServeReplyView: View {
    let reply: ServeRoute.Reply

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.sm) {
            Divider()
            HStack {
                Text(verbatim: "HTTP \(reply.status)")
                    .foregroundStyle(reply.confirmed ? Theme.Palette.success : Theme.Palette.crimson)
                Text(reply.elapsed.formatted(.units(allowed: [.milliseconds], width: .narrow)))
                Spacer()
                CopyButton(reply.body).help("Copy full response")
            }
            Text(verbatim: "\(reply.route.method)  \(reply.route.rawValue)")
                .font(Theme.Fonts.codeFont).textSelection(.enabled)
            if let weights = reply.chatWeights {
                Text(verbatim: "Requested weights · \(weights)").textSelection(.enabled)
            }
            if let decision = reply.decision {
                if decision == .unconfirmed {
                    Label("Couldn’t verify the yes or no format. Check the response below.", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(Theme.Palette.crimson)
                } else {
                    HStack {
                        Text(decision == .yes ? "Yes" : "No").font(Theme.Fonts.inspectorTitle)
                        Label("JSON format verified", systemImage: "checkmark.seal")
                            .foregroundStyle(Theme.Palette.success)
                    }
                }
            }
            if let payload = reply.payload {
                DisclosureGroup("Request JSON") {
                    HStack(alignment: .top) {
                        Text(verbatim: payload).font(Theme.Fonts.logFont)
                            .lineLimit(6).textSelection(.enabled)
                        Spacer()
                        CopyButton(payload)
                    }
                }
            }
            ScrollView([.vertical, .horizontal]) {
                Text(verbatim: reply.preview).font(Theme.Fonts.logFont).textSelection(.enabled)
            }
            .frame(maxWidth: .infinity, minHeight: 42, idealHeight: 144, maxHeight: 208, alignment: .topLeading)
        }
    }
}
