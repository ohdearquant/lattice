import SwiftUI
import Observation

// MARK: - Chat GPU serve request payload
//
// Serialized to a newline-delimited JSON line and written to the persistent
// `chat_metal --json --serve` process's stdin for each chat turn.
// Field names use snake_case to match the Rust serde_json::Value field lookups.
private struct ChatServeRequest: Encodable {
    let prompt: String
    let max_tokens: Int
    let temperature: Double
    let top_k: Int
    let top_p: Double
    let repetition_penalty: Double
    let seed: UInt64?
    let reasoning_budget: Int?
}

// MARK: - The single source of truth (Observation framework, @MainActor).
//
// One @Observable store held in @State at the app root, handed to views as `@Bindable`.
// No @EnvironmentObject, no Combine. CRITICAL: the live run is owned HERE, above the views,
// keyed by identity — a screen re-render must never reset a running job.
@MainActor
@Observable
final class AppStore {
    var selection: Screen = .chat
    var models: [ModelInfo] = []
    var adapters: [AdapterInfo] = []
    var runs: [RunRecord] = []
    var liveRun: LiveRun?
    var lastQuant: LiveRun?
    var lastTrain: LiveRun?
    var training = TrainConfig()
    var lastEmbed: LiveRun?
    var embedText = ""
    var embedImages: [URL] = []
    var embedImageMode = false
    var embedPrompt = ""
    var embedLastToken = false

    var embedModels: [ModelInfo] {
        models.filter { embedImageMode ? $0.imageEncoder != nil : $0.canEmbedText }
    }

    var embedModel: ModelInfo? {
        let choices = embedModels
        return choices.first { $0.id == targetModel?.id } ?? choices.first
    }

    var embedRequest: EmbedConfig? {
        guard let model = embedModel else { return nil }
        let texts = embedImageMode ? [] : embedText.split(whereSeparator: \.isNewline)
            .map(String.init).filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
        let encoder = embedImageMode ? model.imageEncoder : nil
        return EmbedConfig(model: model.name.lowercased(), texts: texts, folder: model.path,
                           images: embedImageMode ? embedImages : [], imageEncoder: encoder,
                           prompt: embedImageMode ? embedPrompt : "", lastToken: embedImageMode && encoder != .gemma && embedLastToken)
    }
    private let saveSession: Bool
    var quantMethod: QuantMethod = .q4
    var quantSeed = String(0xC0FFEE)
    // The RUN CONTROLS / Decode inspector starts OPEN: the approved chat mockup docks it as a
    // permanent right column (reasoning budget, sampling), so a new session sees the
    // exact knobs the engine will receive. The header gear (and ⌘\) collapse it to a full-width
    // chat on demand.
    var inspectorPresented = true
    var commandBarOpen = false
    // Drives the Get Models sheet, presented at the shell root and triggered from the sidebar.
    var getModelsPresented = false
    /// True once Studio has looked for models. Before that an empty list says nothing.
    var searchedForModels = false
    var binariesReady = false
    var rowComfortable = false

    /// The OpenAI-compatible serve daemon, owned by the AppDelegate (it predates the window)
    /// and shared here so SwiftUI surfaces — runtime telemetry, the Serve tab — observe its
    /// live state. Wired in ContentView.onAppear; nil until then.
    var serve: ServeController?
    var serveEncoderID: String?

    var modelCachePath: String { LatticeBridge.modelCacheDir.path }
    var repoRootPath: String? { LatticeBridge.repoRoot?.path }

    // MARK: - Hoisted Chat state (survives NavigationSplitView teardown)

    // Single-mode conversation transcript.
    var chatTurns: [ChatTurn] = []
    // GPU/CPU inference mode. true = chat_metal (Metal GPU); false = generate_lora (CPU BF16).
    // Honest-label contract: this flag selects the binary AND anchors the label in each turn
    // bubble at send time. A GPU-flagged run NEVER appears with a CPU label, and vice versa.
    var chatUseGPU: Bool = false
    var chatWindow: Int? { didSet { chatLoadError = nil } }
    // Selections — survive navigation.
    var chatSelectedModelName: String = "" { didSet { chatLoadError = nil } }
    var chatAdapter: AdapterInfo? { didSet { chatLoadError = nil } }
    // Generation knob text fields.
    var chatTempText: String = "0.7"
    // 2048 = ANSWER token budget. With a thinking budget set (below), reasoning tokens are
    // counted SEPARATELY and do not consume this — max tokens bounds the reply only.
    // Per-model defaults overwrite temp/top-k/top-p from generation_config.json.
    var chatMaxTokensText: String = "2048"
    var chatSeedText: String = ""
    var chatTopKText: String = "50"
    var chatTopPText: String = "0.9"
    var chatRepPenaltyText: String = "1.1"
    // 1024 thinking-token budget, SEPARATE from max tokens: at this many reasoning tokens with
    // no </think>, the engine force-injects </think> so the model commits to an answer
    // (s1 budget forcing). The answer then gets its own full max-tokens budget. 0 = no cap.
    var chatReasoningBudgetText: String = "1024"
    // Off by default: the 0.8B rambles without ever closing <think> or emitting EOS, and even the
    // 27B's thinking pass is slow for interactive chat. Users can toggle reasoning on per-chat.
    var chatEnableThinking: Bool = false
    // In-flight tracking — must be store-owned so a generation that finishes while
    // the user is on another screen still lands in chatTurns.
    var chatAwaitingTurnID: UUID? = nil
    var chatUserStoppedTurnID: UUID? = nil

    // MARK: - Hoisted PPL state (survives ModelsScreen teardown)

    /// Last measured perplexity per model ID. Keyed by ModelInfo.id (path).
    /// Persisted across launches via ppl.json in the same AppSupport dir as runs.json.
    var measuredPPL: [String: MeasuredPPL] = [:]

    // MARK: - Get Models state

    // Downloads are independent of the active trainer and survive closing the sheet.
    var downloads: [String: RunHandle] = [:]
    private var discovery: Task<Void, Never>?
    // Per-model download errors; cleared when a download is retried or succeeds.
    var downloadErrors: [String: String] = [:]
    // Name of model currently being imported from disk ("" when idle).
    var importingModel: String = ""
    // Last import error; cleared at the start of each import attempt.
    var importError: String? = nil

    private var handle: RunHandle?

    // Keep retiring runs alive until onExit has released any awaiting chat turn.
    private var retiringHandles: [ObjectIdentifier: RunHandle] = [:]

    // MARK: - Chat GPU session (persistent serve process — keeps model warm across turns)
    //
    // A single chat_metal --json --serve process is kept alive for the selected model so
    // the model is loaded once and stays resident in GPU memory between chat turns. This
    // eliminates the 10-second reload that occurred when the app spawned a fresh process
    // per message. The session is isolated to the Chat GPU flow; Train/Eval screens use
    // `runGenerate` unchanged.
    //
    // Stop-button semantics: terminating the session unloads the model. The next GPU send
    // respawns it — one reload per explicit Stop only.

    /// The persistent chat_metal serve process for GPU Metal inference. Nil when not yet
    /// spawned or after the session has exited (Stop pressed / model changed / app quit).
    private var chatSessionHandle: RunHandle?
    /// Model path the live session was spawned for (empty string when no session).
    private var chatSessionModelPath: String { chatSessionArgs.dropFirst().first ?? "" }
    /// Includes the tokenizer and LoRA file used at launch, never a prompt.
    private var chatSessionArgs: [String] = []
    private var residentAdapter: AdapterInfo?
    private weak var sessionTurn: LiveRun?
    private enum ChatPhase: Equatable {
        case idle, closing
        case loading(requested: Int?, firstLine: String?)
        case ready(requested: Int?, actual: Int?)
    }
    private var chatPhase = ChatPhase.idle
    private let startChat: ([String]) throws -> RunHandle?

    private struct ChatLaunch {
        enum Input {
            case metal(String)
            case cpu(LaunchSpec)
        }

        let id = UUID()
        let config: GenConfig
        let request: (turn: LiveRun, input: Input)?
    }
    private var pendingChat: ChatLaunch?
    var hasChatSession: Bool { chatSessionHandle != nil }
    var isClosingChat: Bool { chatPhase == .closing }
    var isChatTurnWaiting: Bool { pendingChat?.request != nil }

    var cancelChatSwitchAction: (() -> Void)? {
        guard let id = pendingChat?.id else { return nil }
        return { [weak self] in
            guard let self, let next = self.pendingChat, next.id == id else { return }
            self.pendingChat = nil
            guard let turn = next.request?.turn, turn === self.liveRun, turn.isActive else { return }
            self.chatUserStoppedTurnID = self.chatAwaitingTurnID
            turn.cancelled = true
            turn.status = .failed
            turn.onComplete?(turn)
        }
    }

    func loadedForChat(_ model: ModelInfo?) -> Bool {
        guard let model, case let .ready(requested, _) = chatPhase else { return false }
        return requested == chatWindow && residentModel?.id == model.id && residentAdapter == chatAdapter
    }

    private var idleChatSession: RunHandle? {
        guard !isChatModelLoading, sessionTurn == nil, isChatSessionWarm else { return nil }
        return chatSessionHandle
    }

    var unloadChatAction: (() -> Void)? {
        guard let session = idleChatSession else { return nil }
        return { [weak self, weak session] in
            // A new turn or a different process may have started since the button appeared.
            guard let session, self?.idleChatSession === session else { return }
            self?.closeChatSession()
        }
    }

    var chatCommand: String? {
        guard let model = model(named: chatSelectedModelName), model.supportsChat(useGPU: chatUseGPU) else { return nil }
        if chatUseGPU {
            guard loadedForChat(model), chatSessionModelPath == model.path.path else { return nil }
            return chatSessionHandle?.liveCommand
        }
        guard let run = liveRun(matching: [.chat]), run.status == .done, !run.cancelled,
              let example = run.chatExample, example.modelArgs == chatConfig(for: model).modelArgs else { return nil }
        return example.command
    }

    var residentWeights: String { residentAdapter?.name ?? "Base" }

    /// True when a warm chat_metal serve process is resident and holding the model in GPU memory.
    var isChatSessionWarm: Bool {
        !isClosingChat && chatSessionHandle?.isRunning == true && chatSessionHandle?.stopped == false
    }

    /// Display name of the model the warm chat serve process is currently holding in memory,
    /// or nil when no session is warm. Lets the UI state exactly which model is loaded rather
    /// than only which one is selected.
    var chatWarmModelName: String? {
        guard isChatSessionWarm, !chatSessionModelPath.isEmpty else { return nil }
        return residentModel?.name ?? URL(fileURLWithPath: chatSessionModelPath).lastPathComponent
    }

    /// The resolved ModelInfo for the resident warm session, when it maps to a known model
    /// (carries its on-disk size for the runtime pill). Honest-nil if warm but unrecognized —
    /// the name still shows via `chatWarmModelName`, only the size is withheld.
    var residentModel: ModelInfo? {
        guard isChatSessionWarm, !chatSessionModelPath.isEmpty else { return nil }
        return models.first { $0.id == chatSessionModelPath && $0.canServe }
    }

    var isChatModelLoading: Bool {
        if case .loading = chatPhase { return true }
        return false
    }

    var activeChatWindow: Int? {
        guard case let .ready(_, actual) = chatPhase else { return nil }
        return actual
    }
    /// Last chat-session spawn error (nil when none). Surfaced by the Load button.
    var chatLoadError: String? = nil

    var serveDisplayRunning: Bool { serve?.isRunning == true }
    var serveDisplayReady: Bool { serve?.isReady == true }
    var serveDisplayLog: [ServeLogEntry] { serve?.requestLog ?? [] }
    var serveDisplayServingModel: String? { serve?.servingModelName }
    var serveDisplayPort: Int { serve?.port ?? 11435 }

    convenience init(restoringSession: Bool = true) {
        self.init(historyFolder: restoringSession ? Self.appSupportDir : nil, saveSession: restoringSession)
        guard restoringSession else { return }
        // Reap trainer processes orphaned by a previous app crash or force-quit.
        // Done synchronously at init so no orphan can race with an immediately-launched run.
        let reaped = RunRegistry.reapOrphans()
        if reaped > 0 {
            print("[AppStore] reaped \(reaped) orphaned trainer process(es) from previous session")
        }
    }

    /// A store that saves its history in `archiveDirectory` instead of Application Support.
    convenience init(archiveDirectory: URL) {
        self.init(historyFolder: archiveDirectory)
    }

    func onAppear() {
        refreshModels()
        binariesReady = LatticeBridge.prebuiltBinary(.lattice) != nil
        startMemoryMonitor()
    }

    // MARK: Run archive persistence

    /// The shared `<AppSupport>/LatticeStudio` base directory.
    ///
    /// Used by both the runs.json archive and RunRegistry's active-runs subdirectory so
    /// both always resolve to the same location.
    nonisolated static var appSupportDir: URL? {
        guard let appSupport = try? FileManager.default.url(
            for: .applicationSupportDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        ) else { return nil }
        let dir = appSupport.appendingPathComponent("Lattice", isDirectory: true)
        // Create the subdirectory on first access.
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private enum Archive: String { case runs = "runs.json", ppl = "ppl.json" }
    private let historyFolder: URL?
    private var historyErrors: [Archive: String] = [:]

    var runHistoryNotice: String? {
        historyErrors[.runs].map { "\($0) New run records last only until you quit." }
    }

    var historyNotices: [String] {
        let ppl = historyErrors[.ppl].map { "\($0) New perplexity measurements last only until you quit." }
        return [runHistoryNotice, ppl].compactMap { $0 }
    }

    init(historyFolder: URL?, saveSession: Bool = true,
         startChat: @escaping ([String]) throws -> RunHandle? = { args in
             guard let spec = LatticeBridge.launchSpec(.chatMetal, args: args) else { return nil }
             let h = RunHandle()
             try h.start(spec, recordLaunch: true, interactive: true)
             return h
         }) {
        self.startChat = startChat
        self.saveSession = saveSession
        self.historyFolder = historyFolder
        guard saveSession else { return }
        runs = read(.runs, empty: [])
        measuredPPL = read(.ppl, empty: [:])
    }

    private func read<T: Decodable>(_ file: Archive, empty: T) -> T {
        guard let folder = historyFolder else {
            historyErrors[file] = "Studio can’t open the history folder."
            return empty
        }
        let url = folder.appendingPathComponent(file.rawValue)
        do {
            // Reading a dangling link also reports fileReadNoSuchFile. Check the entry itself.
            do {
                _ = try FileManager.default.attributesOfItem(atPath: url.path)
            } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                return empty
            }
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            return try decoder.decode(T.self, from: Data(contentsOf: url))
        } catch {
            historyErrors[file] = "Studio couldn’t read \(file.rawValue). It will leave the file untouched."
            return empty
        }
    }

    private func save<T: Encodable>(_ records: T, to file: Archive) {
        guard saveSession, historyErrors[file] == nil, let folder = historyFolder else { return }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = .prettyPrinted
        do {
            try encoder.encode(records).write(to: folder.appendingPathComponent(file.rawValue), options: .atomic)
        } catch {
            historyErrors[file] = "Studio couldn’t save \(file.rawValue)."
        }
    }

    func persistPPLArchive() {
        save(measuredPPL, to: .ppl)
    }

    func refreshModels() {
        discovery?.cancel()
        discovery = Task.detached {
            let found = LatticeBridge.discoverModels()
            let packages: [AdapterInfo]
            if let root = LatticeBridge.repoRoot {
                packages = LatticeBridge.discoverAdapterPackages(in: root.appendingPathComponent("adapters", isDirectory: true))
            } else {
                packages = []
            }
            let support = AppStore.appSupportDir
            let foundAdapters = packages + found.filter(\.canTrain).flatMap { model in
                support.map { LatticeBridge.trainedAdapters(model: model.name, support: $0) } ?? []
            }
            // Attach compatible adapters to each model so the Chat A/B picker
            // (selectedModel.adapters) can offer them; the global list still backs MODELS.
            let withAdapters = LatticeBridge.associateAdapters(foundAdapters, into: found)
            let hasGemma = withAdapters.contains { $0.imageEncoder == .gemma }
            await self.publishModels(withAdapters, adapters: foundAdapters,
                                     embed: hasGemma ? LatticeBridge.embedSpec(for: .gemma) : nil)
        }
    }

    func publishModels(_ found: [ModelInfo], adapters: [AdapterInfo], embed: LaunchSpec?) async {
        guard !Task.isCancelled else { return }
        searchedForModels = true
        func show(_ list: [ModelInfo]) {
            models = list
            if let id = workingModel?.id { workingModel = list.first { $0.id == id } }
        }
        self.adapters = adapters
        // Keep the rest of the library usable while the bundled tool answers.
        var visible = found
        for i in found.indices where found[i].imageEncoder == .gemma { visible[i].imageEncoder = nil }
        show(visible)
        if let embed, await EmbedHelp.read(embed).gemmaImages, !Task.isCancelled { show(found) }
    }

    /// Move adapter directory to Trash and refresh the adapter list.
    func deleteAdapter(_ adapter: AdapterInfo) {
        var trashURL: NSURL?
        try? FileManager.default.trashItem(at: adapter.path, resultingItemURL: &trashURL)
        refreshModels()
    }

    func model(named name: String) -> ModelInfo? { models.first { $0.name == name } }
    /// The title of the model in folder `name`, or the folder's name once the model is gone.
    func title(of name: String) -> String { model(named: name)?.title ?? name }

    var hasNoModels: Bool { searchedForModels && models.isEmpty }

    /// Whether a page has something to work on. Chat always opens: it leads to the first model.
    func canOpen(_ screen: Screen) -> Bool {
        screen == .chat || !hasNoModels || jobsRunning > 0 || serveDisplayRunning
    }

    enum Residency { case loaded, loading, closing, perMessage, notLoaded }

    /// Whether Chat holds `model` in memory. On the CPU it runs one process per message, so the
    /// model never stays between two of them. A 4-bit copy runs on the GPU only.
    func residency(of model: ModelInfo) -> Residency {
        if !chatUseGPU, model.supportsChat(useGPU: false) { return .perMessage }
        if isChatModelLoading { return chatWarmModelName == model.name ? .loading : .notLoaded }
        if isClosingChat { return chatSessionModelPath == model.id ? .closing : .notLoaded }
        return loadedForChat(model) ? .loaded : .notLoaded
    }

    // The model currently targeted across TRAIN / QUANTIZE / CHAT. Set from MODELS via `use(_:on:)`.
    var workingModel: ModelInfo?
    var defaultModel: ModelInfo? { models.first(where: \.canServe) ?? models.first }
    // The effective target a screen should drive: explicit working model, else the default.
    var targetModel: ModelInfo? { workingModel ?? defaultModel }
    /// The model the open page works on. The header names it and the sidebar marks it.
    var shownModel: ModelInfo? {
        switch selection {
        case .embed: embedModel
        case .chat: model(named: chatSelectedModelName) ?? [targetModel, defaultModel].compactMap { $0 }.first(where: \.canServe)
        default: targetModel
        }
    }

    func use(_ model: ModelInfo, on screen: Screen) {
        defer { selection = screen }
        if screen == .serve && serveDisplayRunning { return }
        if screen == .serve && model.canServeEmbeddings {
            serveEncoderID = model.id
            if workingModel?.canServe != true {
                workingModel = models.first { $0.name == chatSelectedModelName && $0.canServe }
            }
        } else {
            workingModel = model
        }
    }

    /// Keep the working model and Chat target in sync when the model supports Chat.
    /// Selecting an Inkling checkpoint opens Inspect from any tab.
    func selectSidebarModel(_ model: ModelInfo) {
        workingModel = model
        if model.format == .inkling { selection = .inspect }
        if model.imageEncoder != nil || model.canEmbedText { embedImageMode = !model.canEmbedText }
        // Embedding models aren't chat targets; keep the last valid chat model so switching to
        // an embedding for Inspect doesn't strand the Chat tab on a non-generative model.
        if model.canServe { chatSelectedModelName = model.name }
        // Chat and Embed keep a model they can run. Open a page that works on this one instead.
        if shownModel?.id != model.id {
            selection = model.canServe ? .chat : model.canEmbedText ? .embed : .inspect
        }
    }

    /// The library model a command argument names: a case-insensitive exact name match wins,
    /// otherwise the first model whose name contains the text.
    func commandTarget(_ argument: String) -> ModelInfo? {
        let query = argument.lowercased()
        return models.first { $0.name.lowercased() == query } ?? models.first { $0.name.lowercased().contains(query) }
    }

    /// Hold `model` resident in GPU memory without sending a prompt — backs the sidebar "Load"
    /// pill. Forces GPU + flips the Chat target so the runtime pill, sidebar dot, and Chat all
    /// reflect the newly-resident model. No-op if a session for this exact model is already warm.
    func loadModel(_ model: ModelInfo) {
        guard model.canServe, jobsRunning == 0 else { return }
        selectSidebarModel(model)
        chatUseGPU = true
        warmChatSession(chatConfig(for: model))
    }

    func chatConfig(for model: ModelInfo, environment: [String: String] = ProcessInfo.processInfo.environment) -> GenConfig {
        let binary: LatticeBinary = chatUseGPU ? .chatMetal : .generateLora
        return GenConfig(modelDir: model.path, tokenizerDir: model.tokenizerSibling(for: binary, environment: environment),
                         adapter: chatAdapter, prompt: "", maxTokens: 1, useGPU: chatUseGPU,
                         maxContext: chatUseGPU ? chatWindow : nil)
    }

    /// Whether a job is currently running (drives the sidebar "Jobs" footer). The engine runs
    /// one job at a time through `liveRun`, so this is 0 or 1.
    var jobsRunning: Int { liveRun?.isActive == true ? 1 : 0 }

    func begin(_ run: LiveRun) -> Bool {
        if let active = liveRun, active.isActive, active !== run {
            run.status = .failed
            run.failureReason = "Finish or stop \(active.kind.rawValue) before starting another job."
            return false
        }
        liveRun = run
        return true
    }

    // MARK: Launch / lifecycle (the generic primitive screens build typed configs on top of)

    @discardableResult
    func launch(_ bin: LatticeBinary, args: [String], kind: RunKind, model: String, totalSteps: Int? = nil,
                prepared: LiveRun? = nil, resolved: LaunchSpec? = nil) -> LiveRun {
        let run = prepared ?? LiveRun(kind: kind, modelName: model)
        guard begin(run) else { return run }
        run.totalSteps = totalSteps

        guard let spec = resolved ?? LatticeBridge.launchSpec(bin, args: args) else {
            run.status = .failed
            run.appendLog("error: could not resolve `\(bin.binName)` — no prebuilt binary and no cargo fallback. Run `make build` in the lattice repo, or set LATTICE_BIN_DIR.")
            return run
        }
        let arguments = switch kind {
        case .chat: "[private prompt]"
        case .embed: "[\(run.embedConfig?.labels.count ?? 0) local items]"
        default: args.joined(separator: " ")
        }
        run.appendLog("$ \(spec.executable.lastPathComponent) \(arguments)")

        if let prior = handle, prior.isRunning {
            // Retain the superseded handle until its onExit fires (see retiringHandles). The
            // reassignment of `handle` below would otherwise drop its last strong reference, and
            // its [weak self] terminationHandler could then no-op — stranding the prior run
            // unresolved (a chat turn stuck .running with chatAwaitingTurnID never cleared).
            retiringHandles[ObjectIdentifier(prior)] = prior
            prior.stop()
        }
        let h = RunHandle()
        h.onEvent = { [weak self] ev in self?.consume(ev, into: run) }
        do {
            try h.start(spec, env: run.embedConfig?.environment)
            if case .generateLora = bin, kind == .chat, let command = spec.command(samplePrompt: true) {
                run.chatExample = (Array(args.prefix { $0 != "--prompt" }), command)
            }
            // Register AFTER a successful start so we never record a pid that never launched.
            let pid = h.pid
            RunRegistry.register(
                pid: pid,
                binPath: spec.executable.path,
                kind: kind.rawValue,
                startedAt: run.startedAt
            )
            // Set onExit AFTER start so it captures `pid` (a value) rather than `h`. Capturing
            // `h` would retain-cycle through h.onExit and leak the RunHandle + its Process +
            // pipe file descriptors on every run. No fast-exit race: terminationHandler
            // dispatches onExit onto the main queue, and we are still on the main actor here,
            // so onExit is always assigned before it can fire.
            // ObjectIdentifier (a value) lets onExit drop a superseded handle from
            // retiringHandles without capturing `h` itself, which would re-introduce the
            // retain cycle the comment above avoids.
            let hid = ObjectIdentifier(h)
            h.onExit = { [weak self] code in
                // Deregister before finish so the PID slot is freed even if finish throws.
                RunRegistry.deregister(pid: pid)
                self?.finish(run, code: code)
                self?.retiringHandles.removeValue(forKey: hid)
            }
        } catch {
            run.status = .failed
            run.appendLog("launch failed: \(error.localizedDescription)")
        }
        handle = h
        return run
    }

    func consume(_ event: LatticeEvent, into run: LiveRun) {
        switch event {
        case .trainStep(let s):
            // A baseline can contain only held-out NLL when full training scoring is off.
            let point = TrainPoint(step: s.step, loss: s.loss, sample: s.sample, valLoss: s.val_loss,
                                   gradNorm: s.grad_norm, lr: s.lr, tokS: s.tok_s)
            if let last = run.points.last {
                guard s.step >= last.step else { return }
                if s.step == last.step { run.points.removeLast() }
            }
            // Step 0 carries the pre-training NLL when the trainer scores the training set.
            // Capture it before completion so the base score is visible during training.
            // BEST VAL is deliberately NOT tracked here: the trainer computes its final
            // held-out NLL once at completion (eval_valid on the saved final weights, not a
            // best checkpoint), so any running minimum would diverge from the saved adapter
            // and jump at trainDone. The live per-step held-out NLL is already shown in the
            // HELD-OUT well; BEST VAL stays honest-nil until trainDone reports it.
            if s.step == 0 {
                run.baseNLL = s.sample == nil ? s.loss : nil
                run.trainingStart = point
            }
            run.points.append(point)
            if run.points.count > 512 { run.points.removeFirst() }
        case .trainEval(let e):
            run.bestVal = e.best_val ?? min(run.bestVal ?? e.val_loss, e.val_loss)
        case .trainDone(let d):
            run.baseNLL = d.base_nll ?? run.baseNLL
            // The human-readable summary reports the final held-out value, not a best checkpoint.
            run.bestVal = d.best_val ?? run.bestVal ?? run.points.last?.valLoss
            if let saved = d.saved { run.adapterReceipt = saved }
        case .quantLayer(let q): run.tensor = q
        case .quantDone(let q): run.quantResult = q
        case .genToken(let g):
            // Accumulate streamed text; do NOT write token deltas to the generic log
            // so the log stays clean for loader status lines and error messages.
            run.genText += g.token
            if g.done == true {
                run.genTokS = g.tok_s
                run.genPromptTokens = g.prompt_tokens
                run.genTokensTotal = g.gen_tokens
                run.genTotalMs = g.total_ms
                run.genDone = true
            } else if !g.token.isEmpty && !run.sawThinkClose {
                // Split reasoning vs response by the </think> boundary in the GENERATED text.
                // The token that completes </think> is counted as the last reasoning token.
                // response tokens are derived from the engine total at resolution, not here
                run.genReasoningTokens += 1
                let marker = ChatFinalization.closeTag
                // A done event may append text without counting it. A late token must check that text too.
                let tail = run.genDone ? run.genText[...] : run.genText.suffix(g.token.count + marker.count - 1)
                if tail.contains(marker) { run.sawThinkClose = true }
            }
        case .perplexity(let p):
            // Append — a run may emit several rows (bf16/q4/quarot/adapter).
            run.perplexities.append(p)
        case .embedDone(let e):
            guard run.kind == .embed, run.isActive else { return }
            if run.embed != nil { run.failureReason = "The engine returned two results for one batch." }
            run.embed = e
        case .downloadDone:
            // download_done events are handled by downloadModel's dedicated RunHandle;
            // they should never reach a LiveRun's consume path.
            break
        case .ready, .chatReady:
            break
        case .httpRequest:
            // http_request telemetry is consumed by ServeController's own onEvent handler into
            // its request log; it belongs to the serve daemon, not a train/quant/gen LiveRun.
            break
        case .status(let line), .unknown(let line), .requestError(_, let line):
            run.appendLog(line)
        }
    }

    func finish(_ run: LiveRun, code: Int32) {
        if run.kind == .embed {
            if run.cancelled {
                run.failureReason = "Comparison stopped."
            } else if code == 0, run.embed.flatMap({
                run.embedConfig?.accepts($0, requiringTokenCounts: run.expectsTokenCounts)
            }) != true {
                run.failureReason = "The engine returned an incomplete or mismatched result. Check the model and try again."
            }
            if code != 0 || run.failureReason != nil { run.embed = nil }
            record(run, code: run.embed == nil ? 1 : 0)
            return
        }
        // Only a successful prepare sets inputBytes or trainFile. A plan alone doesn't own staging.
        guard run.inputBytes != nil || run.trainFile != nil else { record(run, code: code); return }
        run.finalizing = true
        run.status = .running
        let success = code == 0 && !run.cancelled
        Task {
            do {
                if let config = run.quant {
                    run.outputBytes = try await Task.detached { try config.finish(success: success) }.value
                } else if let config = run.train, let file = run.trainFile {
                    let receipt = run.adapterReceipt
                    run.savedAdapterPath = try await Task.detached {
                        try config.finish(file, success: success, receipt: receipt)
                    }.value
                }
            } catch {
                run.failureReason = error.localizedDescription
            }
            run.finalizing = false
            record(run, code: success && run.failureReason == nil ? 0 : 1)
        }
    }

    private func record(_ run: LiveRun, code: Int32) {
        run.status = (code == 0) ? .done : .failed
        // Capture the failure reason from the log when the process exits non-zero.
        // Look for the last non-empty log line that isn't a banner (===) or launch echo ($).
        // This surfaces the actual engine error (e.g. "Error: load model: Model not found…")
        // without fabricating anything — honest-nil when no such line exists.
        if code != 0 && run.failureReason == nil {
            run.failureReason = run.log.last(where: { line in
                !line.isEmpty && !line.hasPrefix("$") && !line.hasPrefix("===")
            })
        }
        let rec = RunRecord(
            id: UUID().uuidString,
            kind: run.kind, model: run.modelName, status: run.status, startedAt: run.startedAt,
            lastLoss: run.currentLoss, bestVal: run.bestVal,
            durationS: Date().timeIntervalSince(run.startedAt),
            configSummary: run.train?.summary ?? run.quant.map { $0.dryRun ? "Dry run" : $0.outputDir.lastPathComponent },
            adapterPath: run.savedAdapterPath,
            trainingChange: run.trainingChange, heldOutChange: run.heldOutChange
        )
        runs.insert(rec, at: 0)
        // Persist the archive immediately after appending the finished record.
        if saveSession {
            save(runs, to: .runs)
            if run.savedAdapterPath != nil || run.outputBytes != nil { refreshModels() }
        }
        // Fire the completion hook last — status, record, and disk state are all finalised.
        // Used by screens to chain A/B follow-up runs (e.g. base eval → adapter eval).
        run.onComplete?(run)
    }

    // MARK: Chat GPU serve session management

    /// Launch (or reuse) a persistent `chat_metal --json --serve` session and send one request.
    ///
    /// Model, tokenizer, adapter and context are fixed for the lifetime of a Metal session.
    ///
    /// Isolated to the Chat GPU flow; Train/Eval screens continue to use `runGenerate` unchanged.
    @discardableResult
    @MainActor
    func runChatGPU(_ config: GenConfig) -> LiveRun {
        let run = LiveRun(kind: .chat, modelName: config.modelDir?.lastPathComponent ?? config.model ?? "chat")
        guard begin(run) else { return run }

        let req = ChatServeRequest(
            prompt: config.prompt,
            max_tokens: config.maxTokens,
            temperature: config.temperature,
            top_k: config.topK,
            top_p: config.topP,
            repetition_penalty: config.repetitionPenalty,
            seed: config.seed,
            reasoning_budget: config.reasoningBudget
        )
        guard let reqData = try? JSONEncoder().encode(req),
              let reqLine = String(data: reqData, encoding: .utf8) else {
            run.status = .failed
            run.appendLog("error: failed to encode request JSON")
            return run
        }
        launchChat(ChatLaunch(config: config, request: (run, .metal(reqLine))))
        return run
    }

    func deferCPUChat(_ config: GenConfig, model: String, resolved: LaunchSpec?) -> LiveRun? {
        guard !config.useGPU, hasChatSession else { return nil }
        let run = LiveRun(kind: .chat, modelName: model)
        guard begin(run) else { return run }
        if let error = config.cpuModelError {
            run.status = .failed
            run.failureReason = error
            return run
        }
        // Resolve before retiring a usable session. Selection and executable paths can change while waiting.
        guard let spec = resolved ?? LatticeBridge.launchSpec(.generateLora, args: config.args),
              spec.executable.isFileURL, LatticeBridge.isFile(spec.executable),
              FileManager.default.isExecutableFile(atPath: spec.executable.path) else {
            run.status = .failed
            run.failureReason = "Couldn’t find generate_lora. Check LATTICE_BIN_DIR or build the CPU tool."
            return run
        }
        chatLoadError = nil
        pendingChat = ChatLaunch(config: config, request: (run, .cpu(spec)))
        closeChatSession()
        return run
    }

    /// Preload a model into a warm `chat_metal --json --serve` session WITHOUT sending a request.
    ///
    /// Backs the "Load model" button: spawns (or reuses) the serve process so the weights become
    /// resident before the first message, turning the first turn's multi-second cold load into an
    /// up-front, visible step. Only an identical launch can reuse the session.
    @MainActor
    func warmChatSession(_ config: GenConfig) {
        guard jobsRunning == 0 else { return }
        launchChat(ChatLaunch(config: config, request: nil))
    }

    private func closeChatSession() {
        guard let h = chatSessionHandle, !isClosingChat else { return }
        chatPhase = .closing
        h.stop()
        // A cargo launcher may exit while its child still waits for the next line.
        h.closeInput()
    }

    /// Reuse or start a persistent chat_metal session.
    /// A replacement resumes here after the old session exits. A preload sends no request.
    private func launchChat(_ next: ChatLaunch) {
        let config = next.config
        let turn = next.request?.turn
        func fail(_ reason: String) {
            chatLoadError = reason
            guard let turn else { return }
            turn.status = .failed
            turn.failureReason = reason
            turn.onComplete?(turn)
        }

        // An invalid retarget must not resurrect an older preload.
        pendingChat = nil
        if let error = config.launchError(in: models) { return fail(error) }
        chatLoadError = nil
        if let request = next.request, case let .cpu(spec) = request.input {
            if let error = config.cpuModelError { return fail(error) }
            let run = request.turn
            launch(.generateLora, args: config.args, kind: .chat, model: run.modelName,
                   prepared: run, resolved: spec)
            // The screen already installed its completion handler before this deferred start.
            if run.status == .failed { run.onComplete?(run) }
            return
        }
        let h: RunHandle
        if let current = chatSessionHandle {
            guard isChatSessionWarm, matchesChatSession(config) else {
                // terminate() only signals. Even an exited process may still have a pending callback.
                pendingChat = next
                closeChatSession()
                return
            }
            h = current
            sessionTurn = turn
        } else {
            do {
                guard let started = try startChat(["--json", "--serve"] + config.modelArgs) else {
                    return fail("could not resolve `chat_metal` — no prebuilt binary and no cargo fallback. Run `make build` in the lattice repo, or set LATTICE_BIN_DIR.")
                }
                h = started
            } catch {
                return fail("launch failed: \(error.localizedDescription)")
            }
            installChatSession(h, for: config, turn: turn)
        }
        guard let request = next.request, case let .metal(line) = request.input else { return }
        if isChatModelLoading, let requested = config.maxContext {
            // Older binaries ignore unknown flags. Keep the first line here until the engine confirms.
            chatPhase = .loading(requested: requested, firstLine: line)
            return
        }
        do {
            try h.send(line: line)
        } catch {
            sessionTurn = nil
            closeChatSession()
            fail(error.localizedDescription)
        }
    }

    private func chatReady(_ h: RunHandle, actual: Int?) {
        guard case let .loading(requested, line) = chatPhase else { return }
        func reject(_ reason: String) {
            let turn = sessionTurn
            sessionTurn = nil
            chatLoadError = reason
            closeChatSession()
            guard let turn, turn === liveRun, turn.isActive else { return }
            turn.failureReason = reason
            finish(turn, code: 1)
        }
        if let requested, actual != requested {
            let detail = actual.map { "The engine loaded a window of \($0.formatted()) tokens." }
                ?? "This build of chat_metal didn’t report a window. Update chat_metal."
            return reject("\(detail) You selected \(requested.formatted()) tokens. Choose Default to send a new message.")
        }
        chatPhase = .ready(requested: requested, actual: actual)
        guard let line, let turn = sessionTurn, turn === liveRun, turn.isActive, !turn.cancelled else { return }
        do { try h.send(line: line) }
        catch { reject(error.localizedDescription) }
    }

    func matchesChatSession(_ config: GenConfig) -> Bool {
        chatSessionArgs == config.modelArgs && residentAdapter == config.adapter
    }

    func installChatSession(_ h: RunHandle, for config: GenConfig, turn: LiveRun?) {
        chatSessionHandle = h
        chatSessionArgs = config.modelArgs
        residentAdapter = config.adapter
        sessionTurn = turn
        chatPhase = .loading(requested: config.maxContext, firstLine: nil)
        h.onEvent = { [weak self, weak h] ev in
            guard let self, let h, self.chatSessionHandle === h, !h.stopped, !self.isClosingChat else { return }
            switch ev {
            case .ready: return self.chatReady(h, actual: nil)
            case .chatReady(let limit): return self.chatReady(h, actual: limit)
            default: break
            }
            if case .loading(.some, _) = self.chatPhase { return }
            // Route generation events to the current chat LiveRun only while it is in flight.
            guard let lr = self.sessionTurn, lr === self.liveRun, lr.status == .running else { return }
            self.consume(ev, into: lr)
            // chat_metal stays alive after an error and emits no done token for that request.
            let code: Int32
            switch ev {
            case .genToken(let token) where token.done == true:
                code = 0
            case .requestError(let message, _):
                let reason = message.trimmingCharacters(in: .whitespacesAndNewlines)
                lr.failureReason = reason.isEmpty ? "The model couldn’t complete this request." : reason
                code = 1
            default: return
            }
            self.sessionTurn = nil
            self.finish(lr, code: code)
        }
        h.onExit = { [weak self, weak h] code in
            // Identity guard: a stale or repeated exit must never clear a replacement
            // session or fail its active turn. Only the current handle can release a pending
            // launch, even if the user has switched back to the original model.
            guard let self, let h, self.chatSessionHandle === h else { return }
            var earlyExit: String?
            if case let .loading(requested?, _) = self.chatPhase, !h.stopped {
                earlyExit = "chat_metal closed before confirming \(requested.formatted()) tokens. Check the model and engine version or choose Default."
            }
            let unexpected = !self.isClosingChat && !h.stopped && code != 0
            let name = self.residentAdapter?.weightFile?.lastPathComponent ?? self.chatSessionModelPath
            self.chatSessionHandle = nil
            self.chatSessionArgs = []
            self.residentAdapter = nil
            self.chatPhase = .idle
            // Resolve any in-flight turn when the session exits unexpectedly.
            let turn = self.sessionTurn
            self.sessionTurn = nil
            if let next = self.pendingChat {
                self.pendingChat = nil
                if let pending = next.request?.turn {
                    guard pending === self.liveRun, pending.isActive, !pending.cancelled else { return }
                } else if self.jobsRunning != 0 {
                    self.chatLoadError = "Finish the current job before loading a model."
                    return
                }
                self.launchChat(next)
            } else if let turn, turn.isActive {
                if let earlyExit { turn.failureReason = earlyExit }
                self.finish(turn, code: code == 0 ? 1 : code)
            } else if let earlyExit {
                self.chatLoadError = earlyExit
            } else if unexpected {
                self.chatLoadError = "Couldn’t load \(name). Check the model and weights."
            }
        }
    }

    func pauseRun() {
        guard let handle, handle.isRunning else { return }
        handle.pause()
        if handle.isPaused { liveRun?.status = .paused }
    }

    func resumeRun() {
        guard let handle, handle.isRunning else { return }
        handle.resume()
        if !handle.isPaused { liveRun?.status = .running }
    }
    func stopJob() {
        guard let run = liveRun, run.isActive, !run.finalizing else { return }
        if pendingChat?.request?.turn === run {
            cancelChatSwitchAction?()
            return
        }
        run.cancelled = true
        handle?.stop()
    }

    func stopRun() {
        stopJob()
        cancelChatSwitchAction?()
        // Stop the chat GPU session so the model unloads from GPU memory.
        // The next GPU chat send will respawn it — one reload per explicit Stop only.
        closeChatSession()
    }

    func liveRun(matching kinds: Set<RunKind>) -> LiveRun? {
        guard let r = liveRun, kinds.contains(r.kind) else { return nil }
        return r
    }

    /// Clear the chat transcript while preserving model/adapter/sampling selections. Backs the
    /// "new conversation" affordance in the main-column header. Stops an in-flight chat turn so a
    /// streaming response cannot land in the freshly-cleared transcript.
    func newChatConversation() {
        chatTurns = []
        chatAwaitingTurnID = nil
        chatUserStoppedTurnID = nil
        if liveRun?.kind == .chat, liveRun?.status == .running { stopRun() }
    }

    private(set) var memoryUsage = StudioMemory()
    private var memoryTimer: Timer?

    /// Begin the 1 Hz memory monitor. Idempotent; safe to call repeatedly from onAppear.
    func startMemoryMonitor() {
        guard memoryTimer == nil else { return }
        memoryUsage = computeMemoryUsage()
        let timer = Timer(timeInterval: 1.0, repeats: true) { [weak self] _ in
            // The timer is installed on RunLoop.main below, so this callback always fires on
            // the main thread — assumeIsolated is safe and lets us touch main-actor state.
            MainActor.assumeIsolated {
                guard let self else { return }
                self.memoryUsage = self.computeMemoryUsage()
            }
        }
        // .common mode keeps the readout ticking during menu tracking / scrolling.
        RunLoop.main.add(timer, forMode: .common)
        memoryTimer = timer
    }

    func computeMemoryUsage() -> StudioMemory {
        func pid(_ child: RunHandle?) -> Int32? { child?.isRunning == true ? child?.pid : nil }
        return StudioMemory([("Studio", getpid()), ("Chat", pid(chatSessionHandle)),
                             ("Job", pid(handle)), ("Serve", serve?.runningPID)])
    }
}

struct StudioMemory {
    struct Row: Identifiable {
        let id: String
        let currentGiB: Double?
        let peakGiB: Double?
    }

    private static let bytesPerGiB = 1_073_741_824.0
    let rows: [Row]
    let installedGiB = Double(ProcessInfo.processInfo.physicalMemory) / StudioMemory.bytesPerGiB

    var currentGiB: Double? {
        guard !rows.isEmpty else { return nil }
        var sum = 0.0
        for row in rows {
            guard let current = row.currentGiB else { return nil }
            sum += current
        }
        return sum
    }

    init(_ processes: [(String, Int32?)] = [],
         read: (Int32) -> (current: UInt64, peak: UInt64)? = StudioMemory.footprint) {
        var seen = Set<Int32>()
        rows = processes.compactMap { name, pid in
            guard let pid, pid > 0, seen.insert(pid).inserted else { return nil }
            guard let usage = read(pid) else { return Row(id: name, currentGiB: nil, peakGiB: nil) }
            let hasPeak = usage.peak > 0 && usage.peak >= usage.current
            return Row(id: name, currentGiB: Double(usage.current) / Self.bytesPerGiB,
                       peakGiB: hasPeak ? Double(usage.peak) / Self.bytesPerGiB : nil)
        }
    }

    private static func footprint(_ pid: Int32) -> (current: UInt64, peak: UInt64)? {
        // The kernel records spikes between ticks. Pass the entire v4 buffer, never a pointer slot.
        var info = rusage_info_v4()
        let rc = withUnsafeMutableBytes(of: &info) { bytes in
            bytes.withMemoryRebound(to: rusage_info_t?.self) {
                proc_pid_rusage(pid, RUSAGE_INFO_V4, $0.baseAddress)
            }
        }
        guard rc == 0 else { return nil }
        return (info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint)
    }
}
