import SwiftUI
import AppKit

struct GetModelsSheet: View {
    @Bindable var store: AppStore
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var filter = Filter.all

    enum Filter: String, CaseIterable {
        case all = "All models", chat = "Chat", embed = "Embed", local = "On this Mac"
    }

    /// Every word of the query must appear in `terms`; a word ending in "s" also matches without it.
    nonisolated static func matches(_ query: String, _ terms: String) -> Bool {
        query.split(whereSeparator: \.isWhitespace).allSatisfy { word in
            terms.localizedCaseInsensitiveContains(String(word))
                || (word.count > 3 && word.lowercased().hasSuffix("s")
                    && terms.localizedCaseInsensitiveContains(String(word.dropLast())))
        }
    }

    nonisolated static func terms(_ entry: CuratedModel) -> String {
        ([entry.repo, entry.title, entry.detail] + entry.taskWords + (entry.isEmbedding ? [] : ["Q4"]))
            .joined(separator: " ")
    }

    nonisolated static func terms(_ model: ModelInfo) -> String {
        let entry = model.catalogEntry
        return ([model.name, model.title, model.format.rawValue, model.format.label, entry?.repo ?? "", entry?.detail ?? ""]
            + model.taskWords + (model.canQuantize ? ["Q4"] : [])).joined(separator: " ")
    }

    var offline = offlineMode(ProcessInfo.processInfo.environment["LATTICE_OFFLINE"])

    static func offlineMode(_ value: String?) -> Bool {
        let flag = value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return !["", "0", "off", "false", "no"].contains(flag)
    }

    struct LocalMatch: Identifiable {
        let model: ModelInfo
        let entry: CuratedModel?
        let setup: Screen?
        var id: String { model.id }

        @MainActor
        func open(in store: AppStore, on screen: Screen?) {
            if screen == .train && store.lastTrain?.isActive == true {
                store.selection = .train
            } else if let screen {
                store.use(model, on: screen)
            } else {
                store.selectSidebarModel(model)
                store.selection = model.canEmbedText ? .embed : model.canServe ? .chat : .inspect
            }
        }
    }

    private static let actions = Set(curatedCatalog.flatMap(\.taskWords) + ["inspect"])

    static func search(_ query: String, in models: [ModelInfo], filter: Filter = .all)
        -> (local: [LocalMatch], catalog: [CuratedModel]) {
        let words = query.split(whereSeparator: \.isWhitespace).map { word in
            var key = word.lowercased()
            if key.hasSuffix("s"), actions.contains(String(key.dropLast())) { key.removeLast() }
            let prefixes = actions.filter { key.count > 1 && $0.hasPrefix(key) }
            return (text: String(word), key: key, prefixes: prefixes)
        }
        let serving = words.contains { $0.key == "serve" }
        let train = words.contains { ModelInfo.trainingWords.contains($0.key) }
        let quantize = words.contains { ModelInfo.quantizationWords.contains($0.key) }

        func includes(_ entry: CuratedModel?, _ model: ModelInfo? = nil) -> Bool {
            let task = model?.libraryTask ?? entry?.libraryTask ?? .chat
            guard filter == .all || filter == .local || (filter == .embed ? task == .embed : task == .chat) else { return false }
            if words.isEmpty { return true }
            let available = model?.taskWords ?? entry?.taskWords ?? []
            lazy var text = model.map { terms($0) } ?? entry.map { terms($0) } ?? ""
            func supports(_ key: String) -> Bool {
                switch key {
                case "inspect": true
                case "encoder": available.contains("text")
                case "image": !serving && available.contains(key)
                case "embed", "embedding", "compare", "comparison":
                    serving ? available.contains("encoder") : available.contains("compare")
                default: available.contains(key)
                }
            }
            return words.allSatisfy { word in
                if actions.contains(word.key) {
                    return supports(word.key) || model.map { matches(word.text, $0.name) } == true
                }
                return word.prefixes.contains(where: supports) || matches(word.text, text)
            }
        }

        let local = models.compactMap { model -> LocalMatch? in
            let entry = model.catalogEntry
            guard includes(entry, model) else { return nil }
            let setup: Screen? = switch (serving, train, quantize) {
            case (true, false, false) where model.canServe || model.canServeEmbeddings: .serve
            case (false, true, false) where model.canTrain: .train
            case (false, false, true) where model.canQuantize: .quantize
            default: nil
            }
            return LocalMatch(model: model, entry: entry, setup: setup)
        }.sorted {
            let a = $0.model, b = $1.model
            if a.isEmbedding != b.isEmbedding { return !a.isEmbedding }
            return (a.sizeBytes, a.name) < (b.sizeBytes, b.name)
        }
        if filter == .local { return (local, []) }
        let present = Set(models.map { $0.name.lowercased() })
        return (local, curatedCatalog.filter { !present.contains($0.id) && includes($0) })
    }

    var body: some View {
        let results = Self.search(query, in: store.models, filter: filter)
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 18) {
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Model library").font(Theme.Fonts.screenTitle)
                        Text("Choose a model from Hugging Face or import one you already have.")
                            .foregroundStyle(Theme.Palette.inkDim)
                    }
                    Spacer()
                    Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
                }
                HStack(spacing: 20) {
                    Picker("Show", selection: $filter) {
                        ForEach(Filter.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()
                    HStack(spacing: 6) {
                        Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                        TextField("Find a model or task", text: $query)
                            .textFieldStyle(.plain)
                        if !query.isEmpty {
                            Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }
                                .buttonStyle(.plain)
                                .accessibilityLabel("Clear search")
                        }
                    }
                    .padding(.horizontal, 10).frame(height: 30)
                    .background(Theme.Palette.wellSink, in: RoundedRectangle(cornerRadius: 8))
                }
            }
            .padding(22)
            if offline {
                Label("Offline mode is on. Open a local model or import a folder.", systemImage: "wifi.slash")
                    .foregroundStyle(Theme.Palette.inkDim)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 22).padding(.bottom, 14)
            }
            Divider()
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(results.local) { row($0.entry, $0) }
                    ForEach(results.catalog) { row($0, nil) }
                }
                .padding(.horizontal, 22)
            }
            .id([filter.rawValue, query])
            .background(Theme.Palette.panel)
            .overlay {
                if results.local.isEmpty && results.catalog.isEmpty {
                    if query.isEmpty {
                        ContentUnavailableView("No local models", systemImage: "externaldrive",
                                               description: Text("Download a model from All models or import a folder below."))
                    } else {
                        ContentUnavailableView.search(text: query)
                    }
                }
            }
            Divider()
            footer
        }
        .foregroundStyle(Theme.Palette.ink)
        .background(Theme.Palette.canvas)
        .tint(Theme.Palette.signal)
    }

    private func openButton(_ local: LocalMatch, on screen: Screen?) -> some View {
        let run = screen == .train ? store.lastTrain : nil
        let serving = screen == .serve && store.serveDisplayRunning
        let status = run?.isActive == true
        let title: String
        if serving { title = "Server status" }
        else if status { title = "Status" }
        else if run?.modelName == local.model.name { title = "Results" }
        else if screen == .train { title = "LoRA…" }
        else { title = screen.map { $0.title + "…" } ?? "Open" }
        let active = serving ? store.serveDisplayServingModel : (status ? run?.modelName : nil)
        let name = active.map { store.title(of: $0) } ?? local.model.title
        return Button {
            local.open(in: store, on: screen)
            dismiss()
        } label: {
            Label(title, systemImage: screen?.symbol ?? "checkmark.circle.fill")
        }
        .accessibilityLabel(Text("\(title) · \(name)"))
    }

    private func row(_ entry: CuratedModel?, _ local: LocalMatch?) -> some View {
        let model = local?.model
        let id = entry?.id ?? model?.name ?? ""
        let task = model?.libraryTask ?? entry?.libraryTask ?? .chat
        let color = task == .embed ? Theme.Palette.signal : Color.teal
        let badge: (symbol: String, label: String) = switch task {
        case .chat: ("bubble.left.and.bubble.right", Screen.chat.title)
        case .embed: (Screen.embed.symbol, "Embedding")
        case .inspect: (Screen.inspect.symbol, Screen.inspect.title)
        }
        return VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 14) {
                Image(systemName: badge.symbol)
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(color)
                    .frame(width: 38, height: 38)
                    .background(color.opacity(0.11), in: RoundedRectangle(cornerRadius: 10))
                    .accessibilityLabel(badge.label)
                VStack(alignment: .leading, spacing: 4) {
                    Text(entry?.title ?? model?.title ?? id).font(Theme.Fonts.bodyStrong).help(id)
                    Text(store.downloads[id] == nil ? (entry?.detail ?? model?.detail ?? "") : "Downloading and verifying…")
                        .font(.callout).foregroundStyle(Theme.Palette.inkDim)
                    if model == nil, let error = store.downloadErrors[id] {
                        Text(error).font(.callout).foregroundStyle(Theme.Palette.error)
                            .lineLimit(3).help(error).textSelection(.enabled)
                    }
                }
                .lineLimit(1)
                Spacer(minLength: 0)
                Text(ByteCountFormatter.string(fromByteCount: model?.sizeBytes ?? Int64(entry?.megabytes ?? 0) * 1_000_000, countStyle: .file))
                    .font(Theme.Fonts.mono(12)).foregroundStyle(Theme.Palette.inkDim)
                    .help(model == nil ? "Approximate download size" : "Local file size")
                Group {
                    if let transfer = store.downloads[id] {
                        HStack(spacing: 8) {
                            ProgressView().controlSize(.small).accessibilityLabel("Downloading and verifying \(id)")
                            Button("Cancel") { transfer.stop() }
                        }
                    } else if let local {
                        openButton(local, on: local.setup)
                    } else if let entry {
                        Button { store.downloadModel(entry) } label: {
                            Label(store.downloadErrors[id] == nil ? "Download" : "Retry", systemImage: "arrow.down.circle")
                        }
                        .buttonStyle(.borderless)
                        .foregroundStyle(offline ? Theme.Palette.inkDim : Theme.Palette.signal)
                        .disabled(offline)
                        .help("Download and verify \(entry.repo)")
                    }
                }
                .frame(width: 110)
                Menu {
                    if let url = entry?.source {
                        Link("View on Hugging Face", destination: url).disabled(offline)
                        Button("Copy Hugging Face URL") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(url.absoluteString, forType: .string)
                        }
                    }
                    if let local, let model {
                        if local.setup != nil { openButton(local, on: nil) }
                        if local.setup != .serve && (model.canServe || model.canServeEmbeddings) {
                            openButton(local, on: .serve)
                        }
                        if model.canTrain && local.setup != .train { openButton(local, on: .train) }
                        if model.canQuantize && local.setup != .quantize { openButton(local, on: .quantize) }
                        Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([model.path]) }
                        if model.imageEncoder != nil {
                            Button("Compare images") {
                                store.selectSidebarModel(model)
                                store.embedImageMode = true
                                store.selection = .embed
                                dismiss()
                            }
                        }
                        Button("Inspect model") { store.use(model, on: .inspect); dismiss() }
                    }
                } label: { Image(systemName: "ellipsis") }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
                .accessibilityLabel("More actions for \(id)")
            }
            .padding(.vertical, 15)
            Divider()
        }
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let error = store.importError {
                Text(error).foregroundStyle(Theme.Palette.error).textSelection(.enabled)
            }
            HStack(spacing: 12) {
                Image(systemName: "internaldrive").font(.title2).foregroundStyle(Theme.Palette.inkDim)
                VStack(alignment: .leading, spacing: 3) {
                    Text("\(store.models.count) on this Mac").font(Theme.Fonts.bodyStrong)
                    Text((store.modelCachePath as NSString).abbreviatingWithTildeInPath)
                        .font(Theme.Fonts.caption).foregroundStyle(Theme.Palette.inkDim)
                        .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                }
                Spacer()
                if !store.importingModel.isEmpty {
                    ProgressView().controlSize(.small)
                    Text("Importing \(store.importingModel)…").lineLimit(1)
                }
                Button("Import folder…") {
                    let panel = NSOpenPanel()
                    panel.canChooseDirectories = true
                    panel.canChooseFiles = false
                    panel.prompt = "Import"
                    panel.message = "Copy a folder containing config.json, weights and tokenizer into your library."
                    panel.begin { result in
                        if result == .OK, let url = panel.url { store.importModel(from: url) }
                    }
                }
                .disabled(!store.importingModel.isEmpty)
                .controlSize(.large)
            }
        }
        .padding(.horizontal, 22).padding(.vertical, 16)
    }
}
