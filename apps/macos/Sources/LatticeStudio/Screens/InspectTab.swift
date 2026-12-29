import SwiftUI
import AppKit

private let inspectByteFormatter: ByteCountFormatter = {
    let f = ByteCountFormatter()
    f.allowedUnits = [.useBytes, .useKB, .useMB, .useGB]
    f.countStyle = .file
    return f
}()

struct InspectTab: View {
    @Bindable var store: AppStore

    var body: some View {
        if let model = store.targetModel {
            ModelInspection(model: model)
                .id(model.id)
                .id(model.format.rawValue)
        } else {
            emptyState
        }
    }

    private var emptyState: some View {
        VStack(spacing: Theme.Space.md) {
            Spacer()
            Text("NO MODEL SELECTED")
                .font(Theme.Fonts.sectionLabel)
                .textCase(.uppercase)
                .tracking(Theme.Space.labelTracking)
                .foregroundStyle(Theme.Palette.textTertiary)
            Text("Pick a model in the sidebar to inspect its architecture.")
                .font(Theme.Fonts.caption)
                .foregroundStyle(Theme.Palette.textTertiary)
            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

private struct ModelInspection: View {
    let model: ModelInfo
    @State private var quality: Q4Quality?
    @State private var reload = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.lg) {
                HStack {
                    Text(model.isEmbedding ? "Embedding model" : "Architecture").instrumentLabel()
                    Spacer()
                    if model.format.isQuantized {
                        Button("Reload record", systemImage: "arrow.clockwise") { reload.toggle() }
                            .buttonStyle(.borderless)
                            .disabled(quality == nil)
                    }
                }
                if model.format == .inkling { inkling(model.loop) }
                if model.format.isQuantized { qualitySection.font(.callout) }
                wellGrid(model)
                revealRow(model)
            }
            .padding(Theme.Space.xl)
            .frame(maxWidth: Theme.Space.dataMaxWidth, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .task(id: reload) {
            guard model.format.isQuantized else { return }
            quality = nil
            let directory = model.path
            let result = await Task.detached(priority: .utility) { Q4Quality.read(in: directory) }.value
            if !Task.isCancelled { quality = result }
        }
    }

    private var storageFormat: String {
        guard model.format.isQuantized else { return model.format.rawValue }
        switch quality {
        case .unmeasured?, .measured?: return ModelFormat.quarot.rawValue
        default: return ModelFormat.q4.rawValue
        }
    }

    @ViewBuilder
    private var qualitySection: some View {
        switch quality {
        case nil:
            Text("Reading the quantization record…")
        case .unavailable?:
            Text("Can’t verify the comparison. Check quantize_index.json in this folder.")
        case .plain?:
            Text("Plain Q4 is the baseline. Select a QuaRot copy to see its recorded comparison.")
        case .unmeasured?:
            Text("QuaRot Q4 · No perplexity comparison recorded. Conversion alone can’t establish quality.")
        case let .measured(gate)?:
            let (plain, rotated) = gate.scores
            VStack(alignment: .leading, spacing: Theme.Space.sm) {
                HStack {
                    Text("Recorded perplexity").font(Theme.Fonts.bodyStrong)
                    Spacer()
                    GatePill(gate.passed ? .pass : .fail, label: gate.passed ? "Below limit" : "At or above limit")
                }
                HStack(spacing: Theme.Space.md) {
                    ReadoutWell(label: "PLAIN Q4", value: plain, minHeight: 56)
                    ReadoutWell(label: "QUAROT Q4", value: rotated, minHeight: 56)
                }
                .accessibilityElement(children: .combine)
                Text(gate.changeSummary)
                    .monospacedDigit()
                Text("Lower perplexity means better next-token predictions on this sample. The scores come from the saved record.")
                    .foregroundStyle(Theme.Palette.inkDim)
            }
            .textSelection(.enabled)
        }
    }

    private func inkling(_ loop: ModelInfo.Loop?) -> some View {
        VStack(alignment: .leading, spacing: Theme.Space.sm) {
            if let loop {
                Text("\(loop.stored) stored layers · \(loop.applications) applications per token")
                    .font(Theme.Fonts.bodyStrong)
                HStack(spacing: Theme.Space.md) {
                    ReadoutWell(label: "PRELUDE", value: "\(loop.prelude)")
                    ReadoutWell(label: "CORE × PASSES", value: "\(loop.core) × \(loop.passes)")
                    ReadoutWell(label: "CODA", value: "\(loop.coda)")
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Prelude layers, \(loop.prelude). Core layers, \(loop.core). Passes, \(loop.passes). Coda layers, \(loop.coda).")
                Text("Passes share the core weights. Each layer application keeps its own state.")
            } else {
                Text("Loop geometry unknown").font(Theme.Fonts.bodyStrong)
            }
            Text("Inkling 2 · Studio reads the configuration without loading the weights. For generation with safetensors, use `lattice serve` on CPU.")
                .foregroundStyle(Theme.Palette.inkDim)
        }
        .font(.callout)
    }

    private func wellGrid(_ model: ModelInfo) -> some View {
        let wells = modelWells(for: model)
        return LazyVGrid(
            columns: Array(
                repeating: GridItem(.flexible(), spacing: Theme.Space.md, alignment: .top),
                count: 3),
            spacing: Theme.Space.md
        ) {
            ForEach(wells, id: \.label) { $0 }
        }
    }

    private func revealRow(_ model: ModelInfo) -> some View {
        HStack(spacing: Theme.Space.sm) {
            Text((model.path.path as NSString).abbreviatingWithTildeInPath)
                .font(Theme.Fonts.logFont)
                .foregroundStyle(Theme.Palette.textTertiary)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: Theme.Space.md)
            Button {
                NSWorkspace.shared.activateFileViewerSelecting([model.path])
            } label: {
                Text("Reveal in Finder").font(Theme.Fonts.controlText)
            }
            .buttonStyle(LatticeSecondaryButtonStyle())
        }
        .padding(.top, Theme.Space.xs)
    }

    private func modelWells(for model: ModelInfo) -> [ReadoutWell] {
        func well(_ label: String, _ value: String) -> ReadoutWell {
            ReadoutWell(label: label, value: value, minHeight: 56)
        }
        var ws = [
            well("FORMAT", storageFormat),
            well("SIZE", inspectByteFormatter.string(fromByteCount: model.sizeBytes)),
            well("FILES", "\(model.fileCount)"),
        ]
        if let dtype = model.dtype { ws.append(well("CONFIG DTYPE", dtype)) }
        if let params = model.params { ws.append(well("PARAMS", params)) }
        if let hidden = model.hidden { ws.append(well("HIDDEN", "\(hidden)")) }
        if let ffn = model.intermediateSize { ws.append(well("FFN", "\(ffn)")) }
        if let vocab = model.vocab { ws.append(well("VOCAB", "\(vocab)")) }
        if let ctx = model.contextLength { ws.append(well("CTX", "\(ctx)")) }
        if let h = model.attnHeads { ws.append(well("HEADS", "\(h)")) }
        if let kv = model.kvHeads { ws.append(well("KV HEADS", "\(kv)")) }
        if let hd = model.headDim { ws.append(well("HEAD DIM", "\(hd)")) }
        if model.gdnKeyHeads != nil || model.gdnValueHeads != nil {
            let k = model.gdnKeyHeads.map(String.init) ?? "—"
            let v = model.gdnValueHeads.map(String.init) ?? "—"
            ws.append(well("LINEAR HEADS", "\(k) key · \(v) value"))
        }
        if let layers = model.layerSummary { ws.append(well("LAYERS", layers)) }
        ws.append(well("TOKENIZER", model.hasTokenizer ? "Included" : "Missing"))
        return ws
    }
}

extension Q4Quality.Comparison {
    var scores: (String, String) { displayPair(unrotatedPpl, quarotPpl) }

    var changeSummary: String {
        let (change, limit) = displayPair(delta, deltaThreshold)
        return "Change \(delta > 0 ? "+" : "")\(change) · Passes below \(limit)"
    }

    private func displayPair(_ a: Double, _ b: Double) -> (String, String) {
        let left = a.formatted(.number.precision(.significantDigits(1...6)))
        let right = b.formatted(.number.precision(.significantDigits(1...6)))
        // Rounded values must never turn a strict inequality into an apparent tie.
        if a != b && left == right { return (String(a), String(b)) }
        return (left, right)
    }
}
