import SwiftUI

extension QuantMethod {
    var peakMemoryNotice: String? {
        guard self == .quarot else { return nil }
        return """
        Estimated peak memory for QuaRot, including dry runs, is about 13 GiB for qwen3.5-0.8b \
        and 29 GiB for qwen3.5-2b. This includes a 10% allowance. \
        Leave extra memory for your system and apps. A dry run still loads weights and checks the rotation.
        """
    }
}

// MARK: - Quantize verb tab
//
// Runs `quantize_q4` (plain Q4_0) or `quantize_quarot` (Hadamard-rotated Q4_0) over a BF16 model,
// writing a sibling `<name>-q4` / `<name>-q4-quarot` directory. Live progress (per-tensor index,
// before/after size, compression ratio, equivalence verdict) streams from the run's LiveRun. Only
// BF16 models can be quantized; an already-quantized target shows an honest note instead of buttons.

struct QuantizeTab: View {
    @Bindable var store: AppStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.lg) {
                Text("Make a smaller model").font(Theme.Fonts.screenTitle)
                if let model = store.targetModel, model.format == .bf16, !model.isEmbedding {
                    setup(model)
                } else {
                    ContentUnavailableView {
                        Label("Choose an original model", systemImage: "shippingbox")
                    } description: {
                        Text("Select a BF16 chat model such as Qwen3.5. Embedding models, Inkling 2 and 4-bit copies can’t be converted here.")
                    } actions: {
                        Button("Open model library") { store.getModelsPresented = true }
                    }
                }
                if let run = store.lastQuant, let config = run.quant { result(run, config) }
            }
            .foregroundStyle(Theme.Palette.ink)
            .padding(Theme.Space.xl)
            .frame(maxWidth: 740, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            store.refreshModels()
        }
    }

    private func setup(_ model: ModelInfo) -> some View {
        let rotated = store.quantMethod == .quarot
        let config = QuantConfig(modelDir: model.path, method: store.quantMethod,
                                 seed: rotated ? UInt64(store.quantSeed) : nil)
        let valid = !rotated || config.seed != nil
        let exists = store.models.contains { $0.id == config.outputDir.path }
        return OpaquePanel {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("Method").font(Theme.Fonts.bodyStrong)
                    Spacer()
                    Picker("Method", selection: $store.quantMethod) {
                        Text("Q4").tag(QuantMethod.q4)
                        Text("QuaRot Q4").tag(QuantMethod.quarot)
                    }.pickerStyle(.segmented).labelsHidden().frame(maxWidth: 235)
                }
                Text(rotated
                     ? "QuaRot rotates Qwen3.5 weights before packing them into 4 bits to reduce the effect of outliers. The copy is text only. Keep the original folder for its tokenizer."
                     : "Q4 packs large weights into 4 bits and keeps sensitive values at higher precision. The smaller copy can use less memory, with some loss of accuracy.")
                    .foregroundStyle(Theme.Palette.inkDim).fixedSize(horizontal: false, vertical: true)
                if let notice = config.method.peakMemoryNotice {
                    Label(notice, systemImage: "memorychip")
                        .font(.callout).fixedSize(horizontal: false, vertical: true)
                        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
                        .background(Theme.Palette.signalGlow, in: RoundedRectangle(cornerRadius: 10))
                }
                if rotated {
                    HStack {
                        Text("Rotation seed").font(Theme.Fonts.bodyStrong)
                        Spacer()
                        TextField("Whole number", text: $store.quantSeed)
                            .accessibilityLabel("Rotation seed").font(Theme.Fonts.metric).frame(width: 185)
                    }
                    if !valid { Text("Use a nonnegative 64-bit whole number.").foregroundStyle(Theme.Palette.error) }
                }
                Divider()
                HStack(spacing: 10) {
                    Image(systemName: "folder").font(.title2).foregroundStyle(Theme.Palette.inkDim)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(config.outputDir.lastPathComponent).font(Theme.Fonts.metric)
                            .lineLimit(1).truncationMode(.middle).help(config.outputDir.path)
                        Text(exists ? "Already in your library. Move it to save a new copy." : "Saved next to the original, which stays unchanged.")
                            .font(.callout).foregroundStyle(Theme.Palette.inkDim)
                    }
                    Spacer()
                    Button("Show folder") {
                        NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: config.outputDir.deletingLastPathComponent().path)
                    }.buttonStyle(.link)
                }
                HStack {
                    Button("Dry run") {
                        var trial = config
                        trial.dryRun = true
                        store.startQuantize(trial)
                    }.buttonStyle(LatticeSecondaryButtonStyle()).help("Run the conversion without writing files.")
                    Spacer()
                    Button("Save 4-bit copy") { store.startQuantize(config) }
                        .buttonStyle(LatticePrimaryButtonStyle()).disabled(exists)
                }.disabled(!valid || store.jobsRunning > 0)
                if let active = store.liveRun, active.isActive, active.quant == nil {
                    Text("Finish or stop \(active.kind.rawValue) first.").foregroundStyle(Theme.Palette.inkDim)
                }
            }.padding(Theme.Space.lg)
        }
    }

    private func result(_ run: LiveRun, _ config: QuantConfig) -> some View {
        let rotated = config.method == .quarot
        let status = run.cancelled ? "Stopped" : run.status == .failed ? "Failed" :
            run.isActive ? (run.finalizing ? "Finishing" : "Running") : config.dryRun ? "Checked" : "Saved"
        return OpaquePanel {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("\(run.modelName) · \(run.kind.rawValue)\(config.dryRun ? " · Dry run" : "")")
                        .font(Theme.Fonts.bodyStrong).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    GatePill(run.cancelled ? .warn : run.isActive ? .run : run.status == .done ? .pass : .fail, label: status)
                }
                if run.isActive {
                    HStack {
                        if let q = run.tensor, q.n > 0 {
                            ProgressView(value: Double(q.i), total: Double(q.n)).tint(Theme.Palette.signal)
                            Text("\(q.i) / \(q.n) tensors").font(Theme.Fonts.tableNumeric)
                        } else {
                            ProgressView().controlSize(.small)
                            Text(run.finalizing ? "Checking output…" : rotated ? "Checking the rotation…" : "Reading weights…")
                            Spacer()
                        }
                        if !run.finalizing { Button("Stop") { store.stopJob() }.disabled(run.cancelled) }
                    }
                    if let q = run.tensor {
                        Text("\(q.scheme)  \(q.name)").font(Theme.Fonts.codeFont).lineLimit(1).truncationMode(.middle)
                    }
                } else if run.cancelled {
                    Text("Conversion stopped. No copy saved.")
                } else if run.status == .failed {
                    Text(run.failureReason ?? "Conversion failed. Check the source and destination.")
                        .foregroundStyle(Theme.Palette.error).textSelection(.enabled)
                } else {
                    if let before = run.inputBytes, let after = run.outputBytes {
                        MassBars(beforeLabel: "Source", beforeMB: Double(before) / 1_048_576,
                                 afterLabel: "Q4", afterMB: Double(after) / 1_048_576, ratioLabel: "WEIGHT COMPRESSION")
                        HStack {
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([config.outputDir]) }
                            if let output = store.models.first(where: { $0.id == config.outputDir.path }) {
                                Button("Inspect copy") { store.use(output, on: .inspect) }
                            }
                        }
                    } else if config.dryRun {
                        if !rotated, let q = run.quantResult, q.before_mb > 0, q.after_mb > 0 {
                            MassBars(beforeLabel: "Input", beforeMB: q.before_mb, afterLabel: "Q4", afterMB: q.after_mb,
                                     ratioLabel: "ESTIMATED COMPRESSION")
                        }
                        Text("Dry run complete. No files written.")
                    }
                    if rotated {
                        if let error = run.quantResult?.max_abs {
                            Text("Seed \(config.seed ?? 0xC0FFEE) · max rotation error \(String(format: "%.3g", error))").font(Theme.Fonts.codeFont)
                        }
                        Text("Rotation checked. Quality is unverified. Compare perplexity with plain Q4 before using this model.")
                            .foregroundStyle(Theme.Palette.inkDim)
                    }
                }
            }.padding(Theme.Space.lg)
        }
    }
}
