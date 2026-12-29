import SwiftUI
import AppKit

// MARK: - Train verb tab
//
// Runs `train_grad_full` — an exact-gradient multi-layer LoRA trainer (CPU backward) — over a BF16
// model and a folder containing `train.jsonl`. Live NLL streams from the run's TrainPoint series.
// Training targets a BF16 checkpoint; a quantized or embedding target shows an honest note. No
// fabricated metrics: show the latest recorded point until the user selects another step.

struct TrainTab: View {
    @Bindable var store: AppStore
    @State private var dataError: String?
    @State private var choosing = false
    @State private var scrub: Int?
    @State private var advanced = false

    var displayedRun: LiveRun? {
        guard let run = store.lastTrain else { return nil }
        if !run.isActive, let target = store.targetModel, target.canTrain, target.name != run.modelName { return nil }
        return run
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.lg) {
                Text("Create a LoRA").font(Theme.Fonts.screenTitle)
                if let run = displayedRun, let config = run.train {
                    progress(run, config)
                } else if let model = store.targetModel, model.canTrain {
                    setup(model)
                } else {
                    ContentUnavailableView {
                        Label("Choose a Qwen3.5 model", systemImage: "slider.horizontal.3")
                    } description: {
                        Text("Training needs a 24-layer original with its tokenizer. Pick the BF16 0.8B or 2B model in the sidebar.")
                    } actions: {
                        Button("Open model library") { store.getModelsPresented = true }
                    }
                }
                history
            }
            .foregroundStyle(Theme.Palette.ink)
            .padding(Theme.Space.xl)
            .frame(maxWidth: 740, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
    }

    // MARK: Setup

    private func setup(_ model: ModelInfo) -> some View {
        let config = store.training
        return OpaquePanel {
            VStack(alignment: .leading, spacing: 14) {
                Text(model.title).font(Theme.Fonts.bodyStrong).help(model.name)
                Text("Teach this model from examples. Training runs locally on CPU and saves a small adapter alongside your library. The original weights stay unchanged.")
                    .foregroundStyle(Theme.Palette.inkDim).fixedSize(horizontal: false, vertical: true)
                preview(config)
                HStack {
                    Button("Choose examples…", action: chooseDataFolder)
                    if let folder = config.dataDir {
                        Text(folder.lastPathComponent).lineLimit(1).truncationMode(.middle).help(folder.path)
                        Spacer()
                        GatePill(.pass, label: config.hasValidation ? "Train + validation" : "Train only")
                    } else {
                        Button("Use sample data") { selectExamples(nil) }
                    }
                }.buttonStyle(LatticeSecondaryButtonStyle()).disabled(choosing)
                if let dataError { Text(dataError).foregroundStyle(Theme.Palette.error) }
                VStack(alignment: .leading, spacing: 5) {
                    if config.dataDir == nil || config.usingSample {
                        Text("DeskLabels teaches the model to answer X for music, Q for gardening and Z for baking.")
                        Text("A better score may just mean the model learned the answer format. Quality and training time aren’t guaranteed.")
                    }
                    if !config.usingSample {
                        Text("Use one prompt and answer per line in train.jsonl. Add valid.jsonl to check on separate examples.")
                        Text(#"{"prompt":"What is the capital of Japan?","completion":"Tokyo"}"#)
                            .font(Theme.Fonts.codeFont).textSelection(.enabled)
                    }
                }.foregroundStyle(Theme.Palette.inkDim).fixedSize(horizontal: false, vertical: true)
                Divider()
                HStack {
                    Text("Rank").font(Theme.Fonts.bodyStrong)
                    Spacer()
                    Picker("Rank", selection: $store.training.rank) {
                        ForEach([1, 2, 4, 8, 16, 32, 64], id: \.self) { Text("\($0)") }
                    }.labelsHidden().pickerStyle(.segmented).frame(maxWidth: 315)
                }
                HStack {
                    Picker("Steps", selection: $store.training.steps) {
                        ForEach([1, 5, 10, 25, 50, 100, 250, 500, 1000], id: \.self) { Text("\($0)") }
                    }.frame(maxWidth: 160)
                    Spacer()
                    Stepper("Layers \(config.firstLayer)–23", value: $store.training.firstLayer, in: 0...23)
                        .fixedSize().help("First trained layer, counting from 0. Fewer layers use less memory.")
                }
                Text("Higher ranks learn more parameters. More steps repeat the data and can overfit.")
                    .foregroundStyle(Theme.Palette.inkDim)
                DisclosureGroup("Advanced settings", isExpanded: $advanced) { settings }
                Divider()
                HStack {
                    if let error = config.settingsError {
                        Text(error).foregroundStyle(Theme.Palette.error)
                    } else {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(config.summary)
                            Text("Up to \(config.maxTrain) training examples · \(config.seqLen) tokens each")
                            Text(config.hasValidation && Int(config.maxValid) != 0 ? "Up to \(config.maxValid) held-out examples" : "Validation off")
                                .foregroundStyle(Theme.Palette.inkDim)
                        }
                    }
                    Spacer()
                    Button("Train adapter") {
                        scrub = nil
                        store.startTrain(model)
                    }.buttonStyle(LatticePrimaryButtonStyle()).keyboardShortcut(.return, modifiers: .command)
                        .disabled(config.dataDir == nil || config.settingsError != nil || choosing || store.jobsRunning > 0)
                }
                if let run = store.liveRun, run.isActive { Text("Finish or stop \(run.kind.rawValue) first.") }
            }.padding(Theme.Space.lg)
        }
    }

    private let caution = "A lower training loss alone does not show improvement on a new example."

    private func preview(_ config: TrainConfig) -> some View {
        let preset = config.microLoRA
        let applied = config == preset
        return VStack(alignment: .leading, spacing: 7) {
            HStack {
                Label("Micro-LoRA", systemImage: "slider.horizontal.3").font(Theme.Fonts.bodyStrong)
                Text("Preview").font(.caption.weight(.semibold)).foregroundStyle(Theme.Palette.signal)
                Spacer()
                Button("Restore defaults") { store.training = config.defaults }
                    .buttonStyle(.link).disabled(config == config.defaults)
                Button(applied ? "Preset applied" : "Apply preset") { store.training = preset }
                    .disabled(applied)
            }
            Text("\(applied ? "In use" : "Would set"): rank \(preset.rank) · alpha \(Int(preset.alpha)) · layers \(preset.firstLayer)–23 · \(preset.steps) steps · learning rate \(String(preset.lr))")
                .monospacedDigit()
            Text("\(applied ? "Checks" : "Would check") average loss at every step on up to \(preset.maxTrain) training examples and \(preset.maxValid) held-out examples if available. Examples over \(preset.seqLen) tokens are skipped.")
            Text("Small runs can memorize answers. \(caution)")
                .foregroundStyle(Theme.Palette.inkDim)
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(12)
        .background(Theme.Palette.signalGlow, in: RoundedRectangle(cornerRadius: 10))
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("Learning rate", selection: $store.training.lr) {
                ForEach([1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3], id: \.self) { Text(String($0)) }
            }
            Stepper("Alpha  \(Int(store.training.alpha))", value: $store.training.alpha, in: 1...256)
                .help("Adapter strength scales with alpha divided by rank.")
            Picker("Token limit", selection: $store.training.seqLen) {
                ForEach([64, 128, 256, 512, 1024, 2048, 4096, 8192], id: \.self) { Text("\($0)") }
            }
            Text("Longer examples are skipped. Raising the limit uses more memory.").foregroundStyle(Theme.Palette.inkDim)
            LabeledContent("Training examples") {
                TextField("Training examples", text: $store.training.maxTrain).labelsHidden().frame(width: 92)
            }
            if store.training.hasValidation {
                LabeledContent("Held-out examples (0 to skip)") {
                    TextField("Held-out examples (0 to skip)", text: $store.training.maxValid).labelsHidden().frame(width: 92)
                }
            }
            LabeledContent("Steps between updates") {
                TextField("Steps between updates", text: $store.training.logEvery).labelsHidden().frame(width: 92)
            }
            Toggle("Score the whole training set", isOn: $store.training.scoreAll)
            Text("Turn this off for faster updates. You’ll see the loss on one example at a time.")
                .foregroundStyle(Theme.Palette.inkDim)
        }.padding(.top, 10).monospacedDigit()
    }

    private func chooseDataFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the folder containing train.jsonl and, optionally, valid.jsonl."
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        selectExamples(folder)
    }

    private func selectExamples(_ folder: URL?) {
        choosing = true
        Task {
            let files = await Task.detached {
                TrainConfig.examples(folder, support: folder == nil ? AppStore.appSupportDir : nil)
            }.value
            store.training.useExamples(files)
            dataError = files != nil ? nil : (folder == nil ? TrainConfig.sampleError : TrainConfig.folderError)
            choosing = false
        }
    }

    // MARK: Live progress

    /// The step selected on the chart while the run still holds its point, and the point the
    /// readout shows: the selected one, or the latest once the selection has left the window.
    nonisolated static func readout(_ points: [TrainPoint], selected step: Int?) -> (step: Int?, point: TrainPoint?) {
        guard let step, let point = points.first(where: { $0.step == step }) else { return (nil, points.last) }
        return (step, point)
    }


    nonisolated static func selection(_ scrub: Int?, in points: [TrainPoint]) -> (scrub: Int?, point: TrainPoint?) {
        let shown = readout(points, selected: scrub)
        return (shown.step, shown.point)
    }
    private func progress(_ run: LiveRun, _ config: TrainConfig) -> some View {
        let status = run.cancelled ? (run.isActive ? "Stopping" : "Stopped") : run.status == .failed ? "Failed" :
            run.status == .paused ? "Paused" : run.finalizing ? "Saving" : run.isActive ? "Training" : "Saved"
        let (selected, point) = Self.selection(scrub, in: run.points)
        return OpaquePanel {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text(store.title(of: run.modelName)).font(Theme.Fonts.bodyStrong).help(run.modelName)
                    Spacer()
                    GatePill(run.cancelled ? .warn : run.isActive ? .run : run.status == .done ? .pass : .fail, label: status)
                }
                Text(config.summary).foregroundStyle(Theme.Palette.inkDim)
                if run.isActive {
                    HStack {
                        if let step = run.points.last?.step {
                            ProgressView(value: Double(min(step, config.steps)), total: Double(config.steps)).tint(Theme.Palette.signal)
                            Text("Step \(step) / \(config.steps)").font(Theme.Fonts.metric)
                        } else {
                            ProgressView().controlSize(.small)
                            Text(run.log.last.flatMap { $0.hasPrefix("$") ? nil : $0 } ?? "Preparing model…")
                                .lineLimit(1).truncationMode(.middle)
                            Spacer()
                        }
                        if !run.finalizing && !run.cancelled {
                            if run.trainFile != nil {
                                Button(run.status == .paused ? "Resume" : "Pause") {
                                    if run.status == .paused { store.resumeRun() } else { store.pauseRun() }
                                }
                            }
                            Button("Stop") { store.stopJob() }
                        }
                    }
                }
                if let point, point.loss != nil || point.valLoss != nil {
                    HStack {
                        Text("Loss at step \(point.step)").font(Theme.Fonts.bodyStrong)
                        Spacer()
                        if selected != nil { Button("Latest") { scrub = nil }.buttonStyle(.link) }
                    }
                    HStack {
                        if let loss = point.loss {
                            let label = point.sample.map { "LOSS ON EXAMPLE \($0)" } ?? "TRAINING LOSS"
                            ReadoutWell(label: label, value: String(format: "%.4f", loss))
                        }
                        if let held = point.valLoss {
                            ReadoutWell(label: "HELD-OUT LOSS", value: String(format: "%.4f", held))
                        }
                        if let base = run.baseNLL, point.step != 0, point.sample == nil, run.trainingChange == nil {
                            ReadoutWell(label: "STARTING LOSS", value: String(format: "%.4f", base))
                        }
                    }
                    if run.points.lazy.filter({ $0.loss != nil || $0.valLoss != nil }).prefix(2).count == 2 {
                        let cursor = Binding<Int?>(get: { point.step }, set: { scrub = $0 })
                        StripChart(points: run.points, scrubStep: cursor).frame(height: 145)
                    }
                    Text("A lower loss means better predictions of the supplied answers. " +
                         (point.valLoss == nil ? "" : "The dashed line shows the held-out mean at baseline and after updates. ") +
                         (config.scoreAll && point.sample == nil ? "" : "The loss on one example is measured before the update. Dots can represent different examples."))
                        .foregroundStyle(Theme.Palette.inkDim).fixedSize(horizontal: false, vertical: true)
                        .help("The loss is the mean negative log likelihood (NLL) of the answer tokens.")
                }
                comparison(run.trainingChange, run.heldOutChange)
                if run.trainingChange != nil && run.heldOutChange == nil {
                    Text(caution)
                        .foregroundStyle(Theme.Palette.inkDim)
                }
                if let path = run.savedAdapterPath {
                    HStack {
                        Label(URL(fileURLWithPath: path).lastPathComponent, systemImage: "checkmark.circle")
                            .lineLimit(1).truncationMode(.middle).help(path)
                        Spacer()
                        if let base = store.model(named: run.modelName),
                           let adapter = base.savedAdapter(at: path) {
                            Button("Try in Chat") {
                                store.selectSidebarModel(base)
                                store.chatAdapter = adapter
                                store.selection = .chat
                            }
                        }
                        reveal(path)
                    }
                } else if run.cancelled {
                    Text("No adapter saved.")
                } else if run.status == .failed {
                    Text(run.failureReason ?? "Training failed. Check the run log.").textSelection(.enabled)
                        .foregroundStyle(Theme.Palette.error)
                }
                if !run.log.isEmpty {
                    DisclosureGroup("Run log") {
                        ScrollView {
                            Text(run.log.suffix(80).joined(separator: "\n")).font(Theme.Fonts.codeFont)
                                .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                        }.frame(height: 120)
                    }
                }
                if !run.isActive {
                    Button("Set up another run") { store.lastTrain = nil }.buttonStyle(LatticeSecondaryButtonStyle())
                }
            }.padding(Theme.Space.lg)
        }
        .onChange(of: selected != scrub, initial: true) { _, expired in
            if expired { scrub = nil }
        }
    }

    @ViewBuilder private func comparison(_ train: LossChange?, _ held: LossChange?) -> some View {
        if train != nil || held != nil {
            Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 6) {
                GridRow {
                    Text("Mean loss").gridColumnAlignment(.leading)
                    Text("Step 0")
                    Text("Final")
                    Text("Change")
                }.foregroundStyle(Theme.Palette.inkDim)
                if let train { scoreRow("Training", train) }
                if let held { scoreRow("Held-out", held) }
            }.monospacedDigit().help("Lower is better. Change is the final mean loss minus the one at step zero.")
        }
    }

    private func scoreRow(_ name: String, _ change: LossChange) -> some View {
        let start = String(format: "%.4f", change.before)
        let end = String(format: "%.4f", change.after)
        let delta = String(format: "%+.4f", change.delta)
        return GridRow {
            Text(name)
            Text(start)
            Text(end)
            Text(delta).fontWeight(.medium)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(name) mean loss")
        .accessibilityValue("Step zero \(start), final \(end), change \(delta)")
    }

    @ViewBuilder private var history: some View {
        let shown = displayedRun?.startedAt
        let previous = store.runs.filter { $0.kind == .train && $0.startedAt != shown }
        if !previous.isEmpty {
            Text("Training history").font(Theme.Fonts.bodyStrong)
            LazyVStack(spacing: 10) {
                ForEach(previous) { record in
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(store.title(of: record.model) + " · " + record.startedAt.formatted(date: .abbreviated, time: .shortened))
                            Text(record.configSummary ?? record.status.rawValue).foregroundStyle(Theme.Palette.inkDim)
                            comparison(record.trainingChange, record.heldOutChange)
                            if record.trainingChange == nil, let loss = record.lastLoss { Text(String(format: "Last loss  %.4f", loss)).font(Theme.Fonts.codeFont) }
                        }
                        Spacer()
                        if let path = record.adapterPath { reveal(path) }
                        else { Text(record.status == .failed ? "No adapter" : record.status.rawValue.capitalized) }
                    }
                    Divider()
                }
            }
        }
    }

    // MARK: Helpers

    private func reveal(_ path: String) -> some View {
        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
    }
}
