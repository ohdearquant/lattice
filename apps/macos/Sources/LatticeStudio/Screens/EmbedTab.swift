import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct EmbedTab: View {
    @Bindable var store: AppStore
    private var active: Bool { store.lastEmbed?.isActive == true }
    private var photos: Bool { store.embedImageMode }

    var body: some View {
        let request = store.embedRequest
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.lg) {
                HStack {
                    Text("Compare embeddings").font(Theme.Fonts.screenTitle)
                    Spacer()
                    Picker("Input", selection: $store.embedImageMode) {
                        Text("Text").tag(false)
                        Text("Images").tag(true)
                    }.labelsHidden().pickerStyle(.segmented).frame(width: 166).disabled(active)
                }
                if let request {
                    setup(request)
                    if request.labels.isEmpty && !active {
                        Label("An embedding turns each item into a list of numbers. Compare two or more to see which pair the model finds most similar.", systemImage: "point.3.connected.trianglepath.dotted")
                            .foregroundStyle(Theme.Palette.inkDim)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                } else {
                    ContentUnavailableView {
                        Label(photos ? "Choose a vision model" : "Add a text encoder",
                              systemImage: photos ? "photo.stack" : "text.viewfinder")
                    } description: {
                        Text(photos ? "In the model library, choose Compare images from a vision model’s menu. Try Qwen3.5 · 0.8B."
                             : "Start with MiniLM L6 (about 90 MB) or try EmbeddingGemma 2 for 768 dimensions.")
                    } actions: {
                        Button("Open model library") { store.getModelsPresented = true }
                    }
                }
                if let run = store.lastEmbed, let submitted = run.embedConfig {
                    if run.isActive {
                        HStack {
                            ProgressView().controlSize(.small)
                            Text(run.cancelled ? "Stopping…" : "Embedding with \(store.title(of: run.modelName))…").lineLimit(1)
                            Spacer()
                            Button("Stop") { store.stopJob() }.disabled(run.cancelled)
                        }
                    } else if request == submitted {
                        if let result = run.embed, run.status == .done {
                            Comparison(result: result, labels: submitted.labels) { pair in
                                submitted.truncationNotice(result, excluding: pair)
                            }.id(run.startedAt)
                        } else {
                            Text(run.failureReason ?? run.log.last ?? "Check the model files and try again.")
                                .foregroundStyle(run.cancelled ? Theme.Palette.inkDim : Theme.Palette.error)
                                .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                        }
                    }
                }
            }
            .foregroundStyle(Theme.Palette.ink)
            .padding(Theme.Space.xl)
            .frame(maxWidth: 780, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
    }

    private func setup(_ request: EmbedConfig) -> some View {
        OpaquePanel {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Picker("Model", selection: Binding(get: { request.folder }, set: { folder in
                        if let model = store.embedModels.first(where: { $0.path == folder }) {
                            store.use(model, on: .embed)
                        }
                    })) {
                        ForEach(store.embedModels) { model in
                            Text(model.title).tag(model.path)
                        }
                    }
                    Spacer()
                    Button("Library…") { store.getModelsPresented = true }
                }
                if let encoder = request.imageEncoder {
                    images(encoder)
                } else {
                    HStack {
                        Text("One phrase per line, up to eight").foregroundStyle(Theme.Palette.inkDim)
                        Spacer()
                        if store.embedText.isEmpty {
                            Button("Try an example") {
                                store.embedText = "A boat enters the harbor.\nA sailboat arrives in port.\nFresh bread from the oven."
                            }.buttonStyle(.link)
                        } else {
                            Button("Clear") { store.embedText = "" }.buttonStyle(.link)
                        }
                    }
                    TextEditor(text: $store.embedText)
                        .font(.body).scrollContentBackground(.hidden)
                        .padding(8).frame(height: 94)
                        .overlay(alignment: .topLeading) {
                            if store.embedText.isEmpty {
                                Text("Type or paste a few lines…").foregroundStyle(Theme.Palette.inkDim)
                                    .padding(13).allowsHitTesting(false)
                            }
                        }
                        .background(Theme.Palette.wellSink, in: RoundedRectangle(cornerRadius: 8))
                        .accessibilityLabel("Text to embed, one entry per line")
                }
                HStack {
                    if let busy = store.liveRun, busy.isActive && !active {
                        Text("Finish or stop \(busy.kind.rawValue) first.")
                    } else {
                        Text(request.inputError ?? "On this Mac · \(request.labels.count) \(request.labels.count == 1 ? "item" : "items")")
                            .foregroundStyle(Theme.Palette.inkDim)
                    }
                    Spacer()
                    Button(request.labels.count == 1 ? "Embed" : "Compare") { store.runEmbed(request) }
                        .buttonStyle(LatticePrimaryButtonStyle()).keyboardShortcut(.return, modifiers: .command)
                        .disabled(request.inputError != nil || store.jobsRunning > 0)
                }
            }.padding(Theme.Space.lg).disabled(active)
        }
    }

    @ViewBuilder private func images(_ encoder: ImageEncoder) -> some View {
        let requirement = switch encoder {
        case .qwen(let alignment): "Both sides must be divisible by \(alignment) pixels."
        case .gemma: "Up to 64 MiB each. Images are resized automatically."
        }
        HStack {
            Button(store.embedImages.isEmpty ? "Choose images…" : "Change images…") {
                let panel = NSOpenPanel()
                panel.allowedContentTypes = [.png, .jpeg]
                panel.message = "Choose up to eight images. \(requirement)"
                panel.allowsMultipleSelection = true
                if panel.runModal() == .OK { store.embedImages = panel.urls }
            }
            Text("PNG or JPEG · \(requirement)")
                .foregroundStyle(Theme.Palette.inkDim)
        }
        ForEach(Array(store.embedImages.prefix(8).enumerated()), id: \.offset) { i, url in
            Label(url.lastPathComponent, systemImage: "\(i + 1).circle")
                .lineLimit(1).truncationMode(.middle).help(url.path)
        }
        TextField("Optional prompt for every image", text: $store.embedPrompt)
        if case .qwen = encoder {
            Picker("Pooling", selection: $store.embedLastToken) {
                Text("Mean visual").tag(false)
                Text("Last token").tag(true)
            }.pickerStyle(.segmented)
            Text(store.embedLastToken
                ? "Use the last token, including the effect of any prompt."
                : "Average the positions that represent the image. Use this for visual similarity.")
                .foregroundStyle(Theme.Palette.inkDim)
        }
    }
}

extension LatticeEvent.EmbedDone {
    var engineSummary: String {
        var parts = ["\(dims) dimensions"]
        if images == nil, token_counts?.count == count {
            switch backend {
            case "cpu": parts.append("CPU")
            case "metal": parts.append("Metal")
            default: break
            }
        }
        if let ms {
            let time = ms < 1 ? "<1 ms" : String(format: "%.0f ms", ms)
            parts.append("Batch \(time)" + (images == nil ? " (includes model load)" : " (after model load)"))
        }
        return parts.joined(separator: " · ")
    }

    func cutNotice(for pair: (Int, Int)? = nil) -> String? {
        guard let counts = token_counts, counts.count == count else { return nil }
        func sentence(_ i: Int) -> String? {
            guard counts[i].embedded < counts[i].before_truncation else { return nil }
            return "Item \(i + 1) was cut to \(counts[i].embedded) tokens."
        }
        guard let pair else { return count == 1 ? sentence(0) : nil }
        guard counts.indices.contains(pair.0), counts.indices.contains(pair.1) else { return nil }
        let cuts = [pair.0, pair.1].compactMap(sentence)
        guard !cuts.isEmpty else { return nil }
        let scope = cuts.count == 1 ? "that limit" : "those limits"
        return cuts.joined(separator: " ") + " Text beyond \(scope) didn’t count toward this score."
    }
}

private struct Comparison: View {
    let result: LatticeEvent.EmbedDone
    let labels: [String]
    let batchNotice: ((Int, Int)?) -> String?
    @State private var selected: (Int, Int)?
    @State private var showTokenCounts = false

    var body: some View {
        OpaquePanel {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(labels.count == 1 ? "Embedding" : "Cosine similarity").font(Theme.Fonts.bodyStrong)
                    Text(result.engineSummary)
                        .font(Theme.Fonts.mono(12)).foregroundStyle(Theme.Palette.inkDim)
                        .help("Engine time for all items together. It excludes launching the app’s embedding tool.")
                }
                if let scores = result.cosine, labels.count > 1 {
                    let pair = selected ?? closest(scores)
                    HStack(spacing: 16) {
                        Text(String(format: "%.4f", scores[pair.0][pair.1])).font(Theme.Fonts.heroAlt)
                            .textSelection(.enabled)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(selected == nil ? "CLOSEST PAIR" : "SELECTED PAIR")
                                .font(Theme.Fonts.cell).foregroundStyle(Theme.Palette.inkDim)
                            ForEach([pair.0, pair.1], id: \.self) { i in
                                Text("\(i + 1)   \(labels[i])").lineLimit(1).help(labels[i])
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    cutNotice(result.cutNotice(for: pair))
                    matrix(scores, pair)
                    if labels.count > 2 { cutNotice(batchNotice(pair)) }
                    Text("Select a cell to inspect two items. Scores near 1 mean more alike. Zero means the vectors are perpendicular. Negative scores point in opposing directions. Compare within this run.")
                        .foregroundStyle(Theme.Palette.inkDim).fixedSize(horizontal: false, vertical: true)
                } else {
                    cutNotice(batchNotice(nil) ?? result.cutNotice())
                    Text("Add another item to see how similar their vectors are.").foregroundStyle(Theme.Palette.inkDim)
                }
                if let counts = result.token_counts {
                    Toggle("Show token counts", isOn: $showTokenCounts).toggleStyle(.checkbox)
                    if showTokenCounts {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(counts.indices, id: \.self) { i in
                                Text("Item \(i + 1) used \(counts[i].embedded) of \(counts[i].before_truncation) tokens")
                            }
                            Text("Counts include any special tokens added during tokenization.").foregroundStyle(Theme.Palette.inkDim)
                        }
                    }
                }
                if let rows = result.preview {
                    DisclosureGroup("Vector preview · first \(min(8, result.dims)) values") {
                        VStack(alignment: .leading, spacing: 10) {
                            ForEach(rows.indices, id: \.self) { i in
                                Text("\(i + 1)   \(labels[i])").lineLimit(1).help(labels[i])
                                Text(rows[i].map { String(format: "%+.4f", $0) }.joined(separator: "  "))
                                    .font(Theme.Fonts.mono(12)).textSelection(.enabled)
                                    .foregroundStyle(Theme.Palette.inkDim)
                            }
                        }.padding(.top, 8).frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }.padding(Theme.Space.lg)
        }
    }

    @ViewBuilder
    private func cutNotice(_ message: String?) -> some View {
        if let message {
            Label {
                Text(message).fixedSize(horizontal: false, vertical: true)
            } icon: {
                Image(systemName: "scissors").foregroundStyle(Theme.Palette.amber)
            }
        }
    }

    private func closest(_ scores: [[Double]]) -> (Int, Int) {
        var pair = (0, 1)
        for i in scores.indices {
            for j in scores.indices where j > i && scores[i][j] > scores[pair.0][pair.1] {
                pair = (i, j)
            }
        }
        return pair
    }

    private func matrix(_ scores: [[Double]], _ pair: (Int, Int)) -> some View {
        Grid(horizontalSpacing: 4, verticalSpacing: 4) {
            GridRow {
                Color.clear.frame(width: 18, height: 1)
                ForEach(labels.indices, id: \.self) { i in
                    Text("\(i + 1)").help(labels[i])
                }
            }
            ForEach(scores.indices, id: \.self) { i in
                GridRow {
                    Text("\(i + 1)").help(labels[i])
                    ForEach(scores[i].indices, id: \.self) { j in
                        cell(i, j, scores[i][j], pair)
                    }
                }
            }
        }
        .font(Theme.Fonts.mono(12))
    }

    private func cell(_ i: Int, _ j: Int, _ value: Double, _ pair: (Int, Int)) -> some View {
        let tint = value < 0 ? Theme.Palette.amber : Theme.Palette.signal
        let chosen = pair.0 == min(i, j) && pair.1 == max(i, j)
        let shape = RoundedRectangle(cornerRadius: 5)
        return Button {
            selected = (min(i, j), max(i, j))
        } label: {
            Text(String(format: "%.2f", value))
                .frame(maxWidth: .infinity, minHeight: 28)
                .background(i == j ? Theme.Palette.wellSink : tint.opacity(0.06 + 0.28 * abs(value)), in: shape)
                .overlay(shape.stroke(chosen ? tint : .clear, lineWidth: 1.5))
                .contentShape(shape)
        }
        .buttonStyle(.plain).disabled(i == j)
        .accessibilityLabel("Items \(i + 1) and \(j + 1), similarity \(String(format: "%.4f", value))")
        .help("\(labels[i])\n\(labels[j])")
    }
}
