import SwiftUI

// MARK: - Main column
//
// The right two-thirds of the shell: a header naming the working model and its residency, a verb
// tab bar (Chat · Serve · Quantize · Train · Inspect · Embed), and the active verb's surface beneath. The
// working model is chosen in the sidebar. Chat and Embed keep a model they can run when that one
// does not fit, so the header and the sidebar both follow `AppStore.shownModel`.

struct MainColumn: View {
    @Bindable var store: AppStore
    @State private var headerHovered = false

    var body: some View {
        VStack(spacing: 0) {
            header
            verbTabBar
            Rectangle().fill(Theme.Palette.hairline).frame(height: 1)
            tabBody
            footer
        }
        .background(Theme.Palette.canvas)
    }

    @ViewBuilder private var footer: some View {
        if store.selection == .chat, let command = store.chatCommand {
            CLIFooter(command: command, caption: store.chatUseGPU ? "Start a Metal session" : "Last CPU run · sample prompt")
        } else if store.selection == .serve, let server = store.serve, let command = server.launchCommand {
            CLIFooter(command: command, caption: server.endpoint)
        }
    }

    // MARK: Header — working model + residency

    private var header: some View {
        HStack(alignment: .center, spacing: Theme.Space.md) {
            // Title + spec on one baseline (mockup), not stacked: the muted metadata sits inline
            // to the right of the model name.
            HStack(alignment: .firstTextBaseline, spacing: Theme.Space.sm) {
                Text(store.shownModel?.title ?? "No model")
                    .font(Theme.Fonts.screenTitle)
                    .foregroundStyle(Theme.Palette.textPrimary)
                    .lineLimit(1)
                    .help(store.shownModel?.name ?? "Open the model library to get one")
                if let meta = metaLine {
                    Text(meta)
                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                        .foregroundStyle(Theme.Palette.textTertiary)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: Theme.Space.md)
            if store.selection == .chat, let model = store.shownModel { residency(of: model) }
            // New-chat + settings reveal on header hover so the resting corner matches the mockup's
            // clean "● Loaded"; both stay reachable on hover (and via ⌘\ / the inspector).
            headerControls
                .opacity(headerHovered ? 1 : 0)
                .allowsHitTesting(headerHovered)
        }
        .padding(.horizontal, Theme.Space.xl)
        .padding(.top, Theme.Space.md)
        .padding(.bottom, Theme.Space.md)
        .onHover { headerHovered = $0 }
    }

    /// The one place Chat says whether its model is in memory.
    private func residency(of model: ModelInfo) -> some View {
        let (text, dot, ink, help) = switch store.residency(of: model) {
        case .loaded: ("Loaded", Theme.Palette.success, Theme.Palette.success, "In GPU memory for Chat")
        case .loading: ("Loading…", Theme.Palette.signal, Theme.Palette.signal, "Loading into GPU memory")
        case .closing: ("Closing…", Theme.Palette.signal, Theme.Palette.signal, "Leaving GPU memory")
        case .perMessage: ("Loads for each message", Theme.Palette.idle, Theme.Palette.textTertiary,
                           "On the CPU, Chat loads the model for every message and releases it after the answer.")
        case .notLoaded: ("Not loaded", Theme.Palette.idle, Theme.Palette.textTertiary,
                          "Chat loads the model with the first message on the GPU.")
        }
        return HStack(spacing: 6) {
            Circle().fill(dot).frame(width: 7, height: 7)
            Text(text).font(Theme.Fonts.controlText).foregroundStyle(ink)
        }
        .help(help)
    }

    // Quiet plain icons so the green residency pill stays the prominent element in the header,
    // matching the mockup. The primary controls (Reasoning, CPU/GPU) live in the composer now;
    // the gear only reaches the advanced sampling/generation knobs.
    @ViewBuilder
    private var headerControls: some View {
        if store.selection.hasInspector, !store.hasNoModels {
            Button { store.newChatConversation() } label: {
                Image(systemName: "square.and.pencil")
                    .font(.system(size: 14, weight: .regular))
                    .foregroundStyle(Theme.Palette.textTertiary)
            }
            .buttonStyle(.plain)
            .help("New conversation")

            Button { store.inspectorPresented.toggle() } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 14, weight: .regular))
                    .foregroundStyle(Theme.Palette.textTertiary)
            }
            .buttonStyle(.plain)
            .help("Chat settings")
        }
    }

    private var metaLine: String? {
        guard let model = store.shownModel else { return nil }
        // The title of a catalog model already names its size, and that of a 4-bit copy its format.
        var parts = [model.params, model.format.label].compactMap { $0 }.filter { !model.title.contains($0) }
        // A loaded chat has a window of its own, usually far below what the model was trained for.
        if store.selection == .chat, store.chatUseGPU, store.loadedForChat(model), let window = store.activeChatWindow {
            parts.append("\(window.formatted())-token window")
        } else if let ctx = model.contextLength {
            parts.append(contextLabel(ctx))
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    /// What the model was trained for. The window a chat runs with is a setting of its own.
    private func contextLabel(_ ctx: Int) -> String {
        if ctx >= 1024 && ctx % 1024 == 0 { return "up to \(ctx / 1024)k context" }
        if ctx >= 1000 { return "up to \(ctx / 1000)k context" }
        return "up to \(ctx) context"
    }

    // MARK: Verb tab bar

    private var verbTabBar: some View {
        HStack(spacing: Theme.Space.xl) {
            ForEach(Screen.allCases) { screen in
                VerbTab(screen: screen,
                        active: store.selection == screen) {
                    store.selection = screen
                }
                .disabled(!store.canOpen(screen))
                .help(store.canOpen(screen) ? "" : "\(screen.title) needs a model")
            }
            Spacer()
        }
        .padding(.horizontal, Theme.Space.xl)
    }

    // MARK: Tab body

    @ViewBuilder
    private var tabBody: some View {
        switch store.selection {
        case .chat:     ChatScreen(store: store)
        case .serve:    ServeTab(store: store)
        case .quantize: QuantizeTab(store: store)
        case .train:    TrainTab(store: store)
        case .inspect:  InspectTab(store: store)
        case .embed:    EmbedTab(store: store)
        }
    }
}

// MARK: - One verb tab (title + active indigo underline)

private struct VerbTab: View {
    let screen: Screen
    let active: Bool
    let action: () -> Void
    @State private var hovered = false

    var body: some View {
        Button(action: action) {
            VStack(spacing: 6) {
                Text(screen.title)
                    .font(Theme.Fonts.controlText)
                    .foregroundStyle(active ? Theme.Palette.textPrimary
                                     : (hovered ? Theme.Palette.textSecondary : Theme.Palette.textTertiary))
                Rectangle()
                    .fill(active ? Theme.Palette.signal : .clear)
                    .frame(height: 2)
            }
            // Hug the title width so the underline spans only the label (mockup), and the
            // tabs stay tight-left-grouped instead of stretching edge-to-edge.
            .fixedSize()
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: Theme.Motion.hover), value: active)
    }
}

#if DEBUG && canImport(PreviewsMacros)
@MainActor
private func studioPreviewStore() -> AppStore {
    let store = AppStore(restoringSession: false)
    let root = URL(fileURLWithPath: "/Fixture", isDirectory: true)
    store.models = [
        ModelInfo(name: "qwen3.5-0.8b", path: root.appendingPathComponent("qwen3.5-0.8b", isDirectory: true),
                  format: .bf16, dtype: "BF16", sizeBytes: 1_743_512_576, fileCount: 4, hasTokenizer: true,
                  layerSummary: "18 linear · 6 full attention", hidden: 1024, vocab: 248320, contextLength: 262144, canTrain: true),
        ModelInfo(name: "all-minilm-l6-v2", path: root.appendingPathComponent("all-minilm-l6-v2", isDirectory: true),
                  format: .embedding, sizeBytes: 90_871_712, fileCount: 3, hasTokenizer: true,
                  layerSummary: "6 layers", hidden: 384, isEmbedding: true)
    ]
    store.embedText = "A boat enters the harbor.\nA sailboat arrives in port.\nFresh bread from the oven."
    return store
}

#Preview("Model sidebar") {
    ModelSidebar(store: studioPreviewStore()).frame(width: 256, height: 620).disabled(true)
}

#Preview("Inspect") {
    InspectTab(store: studioPreviewStore()).frame(width: 720, height: 620).disabled(true)
}

#Preview("Train") {
    TrainTab(store: studioPreviewStore()).frame(width: 720, height: 760).disabled(true)
}

#Preview("Compare embeddings") {
    EmbedTab(store: studioPreviewStore()).frame(width: 720, height: 620).disabled(true)
}
#endif
