import Darwin
import SwiftUI

// MARK: - Navigation

/// The verb tabs in the main column. The app is model-centric: a model is selected in the
/// sidebar, then acted on through one of these verbs. Chat is home.
enum Screen: String, CaseIterable, Identifiable, Hashable {
    case chat, serve, quantize, train, inspect, embed
    var id: String { rawValue }

    var index: String {
        switch self {
        case .chat: "01"; case .serve: "02"; case .quantize: "03"; case .train: "04"; case .inspect: "05"; case .embed: "06"
        }
    }
    var title: String {
        switch self {
        case .chat: "Chat"; case .serve: "Serve"; case .quantize: "Quantize"
        case .train: "Train"; case .inspect: "Inspect"; case .embed: "Embed"
        }
    }
    var symbol: String {
        switch self {
        case .chat:     "text.bubble"
        case .serve:    "dot.radiowaves.left.and.right"
        case .quantize: "rectangle.compress.vertical"
        case .train:    "dial.high"
        case .inspect:  "cube.transparent"
        case .embed:    "point.3.connected.trianglepath.dotted"
        }
    }
    var shortcut: KeyEquivalent {
        switch self {
        case .chat: "1"; case .serve: "2"; case .quantize: "3"; case .train: "4"; case .inspect: "5"; case .embed: "6"
        }
    }

    /// Only Chat docks a settings inspector (target · backend · sampling). The other verbs
    /// carry their controls inline.
    var hasInspector: Bool { self == .chat }
}

// MARK: - Models on disk

enum ModelFormat: String, Equatable {
    case bf16 = "BF16"
    case q4 = "Q4"
    case quarot = "QuaRot Q4"
    case embedding = "Embed"
    case inkling = "Inkling 2"
    case unknown = "—"

    /// The words pages show for this format.
    var label: String {
        switch self {
        case .q4: "4-bit"
        case .quarot: "4-bit rotated"
        case .embedding: "Embedding"
        case .bf16, .inkling, .unknown: rawValue
        }
    }
    var isQuantized: Bool { self == .q4 || self == .quarot }
}

enum ImageEncoder: Equatable {
    case qwen(Int)
    case gemma
}

struct ModelInfo: Identifiable, Equatable {
    var id: String { path.path }
    var name: String
    var path: URL
    var format: ModelFormat
    var params: String?         // e.g. "0.8B" parsed from name/config
    var dtype: String?          // BF16 / F16 / F32 as config.json declares it; nil when it names none of them
    var sizeBytes: Int64
    var fileCount: Int
    var hasTokenizer: Bool
    var layerSummary: String?   // e.g. "18 linear · 6 full attention"
    var hidden: Int?
    var vocab: Int?
    var contextLength: Int?     // max_position_embeddings; nil when config.json absent
    var attnHeads: Int?         // num_attention_heads (GQA query heads)
    var kvHeads: Int?           // num_key_value_heads (GQA KV heads)
    var headDim: Int?           // head_dim (explicit; NOT hidden/heads for qwen3.5)
    var gdnKeyHeads: Int?       // linear_num_key_heads (GatedDeltaNet)
    var gdnValueHeads: Int?     // linear_num_value_heads (GatedDeltaNet)
    var intermediateSize: Int?  // intermediate_size — FFN/MLP inner width (3584 for qwen3.5)
    var isEmbedding: Bool = false
    var adapters: [AdapterInfo] = []
    var canTrain = false
    var imageEncoder: ImageEncoder?

    struct Loop: Equatable {
        let prelude, core, passes, coda: Int

        var stored: Int { prelude + core + coda }
        var applications: Int { stored + core * (passes - 1) }

        init?(_ value: Any?) {
            guard let text = value as? [String: Any],
                  let loop = text["loop_config"] as? [String: Any] else { return nil }
            if let type = text["model_type"], !(type is NSNull), type as? String != "inkling2_loop_text" { return nil }
            if let flag = loop["is_varloop"], !(flag is NSNull) {
                guard let n = flag as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID(), !n.boolValue else { return nil }
            }
            // JSON booleans and integral doubles can both cast to Int. Match the engine's
            // integer bounds, which cap the product below 2^31 even for 64 passes.
            func count(_ value: Any?) -> Int? {
                guard let n = value as? NSNumber, CFGetTypeID(n) == CFNumberGetTypeID(),
                      !CFNumberIsFloatType(n), let i = Int(exactly: n), (1...16_777_216).contains(i) else { return nil }
                return i
            }
            guard let layers = count(text["num_hidden_layers"]),
                  let block = count(text["n_layers_per_attn_res_block"]),
                  let start = count(loop["core_start"]), let end = count(loop["core_end"]),
                  let repeats = count(loop["num_passes"]), repeats <= 64,
                  start < end, end <= layers, start % block == 0, end % block == 0 else { return nil }
            prelude = start
            core = end - start
            passes = repeats
            coda = layers - end
        }
    }
    var loop: Loop?

    func supportsChat(useGPU: Bool) -> Bool {
        !isEmbedding && (format == .bf16 || (useGPU && format.isQuantized))
    }

    // Honest hardware label, snapshotted at send time, never changes after dispatch.
    func chatTurn(prompt: String, config: GenConfig, thinking: Bool) -> ChatTurn {
        let formatName = format.label.lowercased()
        let backend = config.useGPU ? "GPU Metal" : "CPU"
        return ChatTurn(prompt: prompt, modelName: name, retryConfig: config,
                        inferenceLabel: "\(backend) \(formatName)", prefilledOpenThink: thinking)
    }

    var chatAdapters: [AdapterInfo] {
        guard canServe else { return [] }
        return adapters.filter { adapter in
            guard let base = adapter.baseModel?.split(separator: "/").last,
                  adapter.weightFile != nil else { return false }
            return base.lowercased() == name.lowercased()
        }
    }

    func savedAdapter(at path: String) -> AdapterInfo? {
        let url = URL(fileURLWithPath: path).standardizedFileURL
        return chatAdapters.first { $0.weightFile?.standardizedFileURL == url }
    }

    var originalDirectory: URL? {
        let folder = path.lastPathComponent
        let lower = folder.lowercased()
        guard format.isQuantized, let suffix = ["-q4-quarot", "-quarot-q4", "-quarot", "-q4"]
            .first(where: { lower.hasSuffix($0) }) else { return nil }
        let base = String(folder.dropLast(suffix.count))
        guard !["", ".", ".."].contains(base) else { return nil }
        return path.deletingLastPathComponent().appendingPathComponent(base, isDirectory: true)
    }

    func tokenizerSibling(for binary: LatticeBinary, environment: [String: String]) -> URL? {
        guard !hasTokenizer,
              binary == .latticeServe || (binary == .chatMetal && environment["LATTICE_TOKENIZER_DIR", default: ""].isEmpty),
              let original = originalDirectory, LatticeBridge.isFile(original.appendingPathComponent("tokenizer.json"))
        else { return nil }
        return original
    }

    var generationSettings: [String: Any]? {
        let name = "generation_config.json"
        let local = path.appendingPathComponent(name)
        let file = FileManager.default.fileExists(atPath: local.path) ? local : originalDirectory?.appendingPathComponent(name)
        return file.flatMap(LatticeBridge.readConfig)
    }

    /// The catalog entry the Model library shows for this folder: the one its name matches,
    /// unless the folder holds a model of the other task.
    var catalogEntry: CuratedModel? {
        guard let entry = curatedByID[name.lowercased()], entry.libraryTask == libraryTask else { return nil }
        return entry
    }

    var canServe: Bool { supportsChat(useGPU: true) }
    enum LibraryTask { case chat, embed, inspect }
    var libraryTask: LibraryTask { isEmbedding ? .embed : canServe ? .chat : .inspect }
    var canEmbedText: Bool { encoder != nil }
    var canServeEmbeddings: Bool { encoder?.purpose == .bert }
    var canQuantize: Bool { format == .bf16 && !isEmbedding }

    static let trainingWords = ["train", "training", "lora", "micro-lora", "microlora"]
    static let quantizationWords = ["quantize", "quantization"]

    /// Model library search words for the Studio actions detected in this folder.
    var taskWords: [String] {
        var words = encoder?.taskWords ?? []
        if canServe { words += ["chat", "serve", "host"] }
        if canTrain { words += Self.trainingWords }
        if canQuantize { words += Self.quantizationWords }
        if imageEncoder != nil { words += ["image", "compare", "comparison"] }
        return words
    }

    /// The name pages show: the catalog's title for a folder it knows or for the 4-bit copy Studio
    /// saves beside one, the folder's own name for anything else.
    var title: String {
        if let entry = catalogEntry { return entry.title }
        let folder = name.lowercased(), suffix = (format == .quarot ? QuantMethod.quarot : .q4).folderSuffix
        guard format.isQuantized, folder.hasSuffix(suffix),
              let entry = curatedByID[String(folder.dropLast(suffix.count))],
              entry.libraryTask == libraryTask else { return name }
        return "\(entry.title) · \(format.label)"
    }

    /// What the Model library says about a folder outside its catalog.
    var detail: String {
        switch libraryTask {
        case .chat: "Chat · \(format.label)"
        case .embed: "Embedding model"
        case .inspect: (format == .inkling ? "\(format.label) · " : "") + "Studio can inspect it, not run it"
        }
    }

    private var encoder: CuratedModel? {
        guard format == .embedding, isEmbedding, hasTokenizer else { return nil }
        return catalogEntry
    }
}

struct AdapterInfo: Identifiable, Equatable {
    var id: String { path.path }
    var name: String
    var path: URL
    var rank: Int?
    var alpha: Double?
    var targetModules: String?
    var sizeBytes: Int64
    // MLX-format fields (nil when absent or config unreadable — honest)
    var baseModel: String? = nil
    var scale: Double? = nil
    var numLayers: Int? = nil
    var checkpointCount: Int = 0

    /// The `.safetensors` weight file to hand to `generate_lora --lora`, or `nil` when the
    /// package has no usable weight file.
    ///
    /// Resolved ONCE at discovery (`LatticeBridge.discoverAdapterPackages` /
    /// `discoverAdapters`) using `weightSize`, NOT recomputed per access — the Chat
    /// picker filters non-runnable adapters (`weightFile == nil`) on every re-render, so this
    /// must be a cheap stored read, never per-frame file I/O. `nil` is honest: the picker
    /// hides the adapter and callers omit `--lora` rather than pass a path the engine cannot
    /// read (it would otherwise silently run the base model under the adapter's label).
    var weightFile: URL? = nil

    /// Only nonempty regular files qualify, following links to their target.
    static func weightSize(_ url: URL) -> Int64? {
        var info = stat()
        guard stat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size > 0 else { return nil }
        return info.st_size
    }

    /// Resolve the primary `.safetensors` weight file for an adapter package.
    ///
    /// `path` from `discoverAdapterPackages` is the package DIRECTORY, but the engine's
    /// loader (`load_peft_safetensors`) reads a single file via `std::fs::read` and errors on
    /// a directory. Resolve the file inside, by priority:
    ///   1. `adapters.safetensors`      — MLX/lattice final consolidated adapter
    ///   2. `adapter.safetensors`       — singular variant (lattice trainer output)
    ///   3. `adapter_model.safetensors` — PEFT
    ///   4. highest-numbered `*_adapters.safetensors` — MLX checkpoint (training stopped
    ///      before consolidation; pick the latest step)
    /// Returns `path` unchanged for a usable loose file, or
    /// `nil` when no usable weight file exists.
    static func resolveWeightFile(at path: URL) -> URL? {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path.path, isDirectory: &isDir) else { return nil }
        if !isDir.boolValue { return weightSize(path) == nil ? nil : path }

        for name in ["adapters.safetensors", "adapter.safetensors", "adapter_model.safetensors"] {
            let file = path.appendingPathComponent(name)
            if weightSize(file) != nil { return file }
        }

        guard let children = try? fm.contentsOfDirectory(
            at: path, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else { return nil }
        // The "<step>_adapters.safetensors" prefix is an integer step count, so pick the
        // highest step NUMERICALLY (10 > 9), not lexicographically (where "9" > "10" as
        // strings would load an older checkpoint), with the filename as a stable tie-breaker.
        func step(_ url: URL) -> Int {
            Int(url.lastPathComponent.prefix { $0.isNumber }) ?? -1
        }
        return children
            .filter { $0.lastPathComponent.hasSuffix("_adapters.safetensors") && weightSize($0) != nil }
            .max { a, b in
                let sa = step(a), sb = step(b)
                return sa != sb ? sa < sb : a.lastPathComponent < b.lastPathComponent
            }
    }
}

// MARK: - Curated model catalog (Get Models sheet)

struct CuratedModel: Identifiable {
    enum Purpose { case chat, bert, text }
    let repo: String
    let title: String
    let detail: String
    let megabytes: Int
    let purpose: Purpose
    let requiresConfig: Bool

    var id: String { String(repo.split(separator: "/").last ?? "").lowercased() }
    var source: URL? { URL(string: "https://huggingface.co/\(repo)") }
    var isEmbedding: Bool { purpose != .chat }
    var libraryTask: ModelInfo.LibraryTask { isEmbedding ? .embed : .chat }

    /// Model library search words for the Studio actions this download offers once installed.
    var taskWords: [String] {
        switch purpose {
        case .chat: ["chat", "serve", "host", "image", "compare", "comparison"]
            + ModelInfo.trainingWords + ModelInfo.quantizationWords
        case .bert: ["embed", "embedding", "text", "compare", "comparison", "serve", "encoder"]
        case .text: ["embed", "embedding", "text", "compare", "comparison"]
        }
    }

    init(_ repo: String, _ title: String, _ detail: String, _ megabytes: Int,
         _ purpose: Purpose = .text, requiresConfig: Bool = false) {
        self.repo = repo
        self.title = title
        self.detail = detail
        self.megabytes = megabytes
        self.purpose = purpose
        self.requiresConfig = requiresConfig
    }
}

let curatedCatalog: [CuratedModel] = [
    .init("BAAI/bge-small-en-v1.5", "BGE Small", "English search · 384 dimensions", 130, .bert),
    .init("Qwen/Qwen3.5-0.8B", "Qwen3.5 · 0.8B", "Chat, 4-bit copies, LoRA and image embeddings", 1760, .chat, requiresConfig: true),
    .init("google/embeddinggemma-2", "EmbeddingGemma 2", "Text embeddings · 768 dimensions", 1520, requiresConfig: true),
    .init("sentence-transformers/all-MiniLM-L6-v2", "MiniLM L6", "English similarity · 384 dimensions", 90, .bert),
    .init("intfloat/multilingual-e5-small", "Multilingual E5 Small", "Multilingual search · 384 dimensions", 490, .bert),
    .init("Qwen/Qwen3.5-2B", "Qwen3.5 · 2B", "Chat, 4-bit copies, LoRA and image embeddings", 4560, .chat, requiresConfig: true),
    .init("BAAI/bge-base-en-v1.5", "BGE Base", "English search · 768 dimensions", 440, .bert),
    .init("BAAI/bge-large-en-v1.5", "BGE Large", "English search · 1,024 dimensions", 1340, .bert),
    .init("intfloat/multilingual-e5-base", "Multilingual E5 Base", "Multilingual search · 768 dimensions", 1130, .bert, requiresConfig: true),
    .init("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
          "Multilingual MiniLM L12", "Multilingual similarity · 384 dimensions", 480, .bert),
    .init("Qwen/Qwen3-Embedding-0.6B", "Qwen3 Embedding · 0.6B", "Multilingual search · 1,024 dimensions", 1200, requiresConfig: true),
    .init("Qwen/Qwen3-Embedding-4B", "Qwen3 Embedding · 4B", "Multilingual search · 2,560 dimensions", 8060, requiresConfig: true),
].sorted {
    if $0.isEmbedding != $1.isEmbedding { return !$0.isEmbedding }
    return ($0.megabytes, $0.id) < ($1.megabytes, $1.id)
}

let curatedByID = Dictionary(uniqueKeysWithValues: curatedCatalog.map { ($0.id, $0) })

// MARK: - Chat domain models (owned by AppStore; moved here from ChatScreen so the store can persist them)

/// A single exchange in single-mode chat.
struct ChatTurn: Identifiable {
    enum TurnStatus { case running, done, failed }

    let id = UUID()
    let prompt: String
    /// The model that produced this turn, snapshotted at send time so the assistant label stays
    /// correct for historical turns even after the working model is switched. nil = unknown.
    var modelName: String? = nil
    var responseText: String = ""
    /// Reasoning trace parsed from the <think>…</think> block in the stream.
    /// Empty when the turn has no reasoning (thinking disabled, or model emitted none).
    var thinkingText: String = ""
    var status: TurnStatus = .running
    var tokensPerSecond: Double? = nil
    /// Per-turn token accounting, captured from the engine done event at resolution.
    var promptTokens: Int? = nil
    var reasoningTokens: Int? = nil
    var responseTokens: Int? = nil
    var totalMs: Double? = nil
    /// Error message from the run log — set when the turn finishes with an empty response.
    /// Shown instead of "(no output)" so the user knows WHY the engine produced nothing.
    var errorMessage: String? = nil
    /// The GenConfig used to produce this turn — stored so Retry can re-launch the identical run.
    var retryConfig: GenConfig? = nil
    /// Honest hardware label, snapshotted at send time: "GPU Metal bf16", "CPU bf16", etc.
    /// Never updated after the run starts — what launched is what ran.
    var inferenceLabel: String? = nil
    /// Whether this turn's prompt PREFILLED an open `<think>` block (the enable_thinking=true
    /// path in renderChatML). When true the model's stream carries no opening tag — it begins
    /// mid-reasoning and only emits `</think>` before the answer — so a completed stream with
    /// no `</think>` boundary is unfinished reasoning, not the answer. Finalization keeps it as
    /// thinkingText and leaves responseText empty so the unfinished turn is skipped from history.
    /// Snapshotted at send time (Retry mutates the turn in place and keeps this flag).
    var prefilledOpenThink: Bool = false
}

// MARK: - PPL measurement cache

/// A single measured perplexity snapshot, keyed into AppStore.measuredPPL by modelID.
struct MeasuredPPL: Equatable, Codable {
    var modelID: String
    var bf16: Double?
    var quant: Double?
    var quantLabel: String?    // "Q4" or "QuaRot"
}

// MARK: - Runs (the lab notebook)

enum RunKind: String, Equatable, Codable {
    case train = "LoRA"
    case quantizeQ4 = "Q4"
    case quantizeQuaRot = "QuaRot"
    case chat = "Chat"
    case eval = "Eval"   // eval_perplexity — measures PPL for one or more model variants
    case embed = "Embed" // embed — produces embedding vectors and a pairwise cosine matrix
}
enum RunStatus: String, Equatable, Codable { case idle, running, paused, done, failed }

struct LossChange: Codable, Equatable {
    let before: Double
    let after: Double

    init?(_ before: Double?, _ after: Double?) {
        guard let before, let after, before.isFinite, after.isFinite, (after - before).isFinite else { return nil }
        self.before = before
        self.after = after
    }

    var delta: Double { after - before }
}

struct RunRecord: Identifiable, Equatable, Codable {
    var id: String
    var kind: RunKind
    var model: String
    var status: RunStatus
    var startedAt: Date
    var lastLoss: Double?
    var bestVal: Double?
    var durationS: Double?
    var configSummary: String?
    var adapterPath: String?
    var trainingChange: LossChange?
    var heldOutChange: LossChange?
}

// MARK: - Live training series (drives the oscilloscope strip chart + scrub-to-freeze)

struct TrainPoint: Identifiable, Equatable {
    var id: Int { step }
    var step: Int
    var loss: Double?
    var sample: Int?
    var valLoss: Double?
    var gradNorm: Double?
    var lr: Double?
    var tokS: Double?
}

@Observable
final class LiveRun {
    var kind: RunKind
    var modelName: String
    var status: RunStatus = .running
    var startedAt: Date = Date()
    var totalSteps: Int?

    // Train
    var train: TrainConfig?
    var trainFile: URL?
    var adapterReceipt: String?
    var points: [TrainPoint] = []
    var bestVal: Double?
    var baseNLL: Double?
    // Keep the observed baseline even when it leaves the chart or a later summary disagrees.
    var trainingStart: TrainPoint?

    private var finalScore: TrainPoint? {
        guard status == .done, !cancelled, let train, let point = points.last,
              point.step == train.steps else { return nil }
        return point
    }

    var trainingChange: LossChange? {
        guard train?.scoreAll == true, trainingStart?.sample == nil,
              let finalScore, finalScore.sample == nil else { return nil }
        return LossChange(trainingStart?.loss, finalScore.loss)
    }

    var heldOutChange: LossChange? { LossChange(trainingStart?.valLoss, finalScore?.valLoss) }

    var savedAdapterPath: String?

    // Quantize
    var quant: QuantConfig?
    var tensor: LatticeEvent.QuantLayer?
    var quantResult: LatticeEvent.QuantDone?
    var inputBytes: Int64?
    var outputBytes: Int64?
    var cancelled = false
    var chatExample: (modelArgs: [String], command: String)?
    var finalizing = false
    var isActive: Bool { status == .running || status == .paused }

    // Chat
    var genText: String = ""       // accumulated incremental token deltas from gen_token events
    var genTokS: Double? = nil     // final tokens/sec from the done event (tok_s field)
    var genDone: Bool = false      // set true when the gen_token done event arrives
    var genPromptTokens: Int? = nil   // input tokens, from the done event
    var genTokensTotal: Int? = nil    // total generated tokens, from the done event
    var genTotalMs: Double? = nil     // total prefill+decode wall time (ms), from the done event
    // Reasoning/response split, counted from gen_token events around the </think> boundary in
    // the generated text. sawThinkClose flips once </think> has streamed.
    var genReasoningTokens: Int = 0
    var sawThinkClose: Bool = false

    // Eval (eval_perplexity --json mode)
    // A single run may emit multiple rows — one per measurement label (bf16/q4/quarot/adapter).
    var perplexities: [LatticeEvent.Perplexity] = []

    // Embed (embed --json mode)
    // Exactly one embed_done event is expected per run (batch mode: all texts in one call).
    var embedConfig: EmbedConfig?
    var expectsTokenCounts = false
    var embed: LatticeEvent.EmbedDone? = nil

    // Completion hook — fired by AppStore.finish() after status and RunRecord are set.
    // Used by screens to chain a follow-up run (e.g. base eval → adapter eval A/B sequence).
    // Closures cannot conform to Codable; never serialised to disk.
    var onComplete: ((LiveRun) -> Void)? = nil

    // Failure reason — the last meaningful error line from the subprocess (non-empty, non-banner).
    // Set by AppStore.finish() when the exit code is non-zero and the log contains an error.
    // Honest-nil when the process exited non-zero but produced no parseable error line.
    var failureReason: String? = nil

    // Shared
    var log: [String] = []

    var currentStep: Int { points.last?.step ?? 0 }
    var currentLoss: Double? { points.last?.loss }

    init(kind: RunKind, modelName: String) {
        self.kind = kind
        self.modelName = modelName
    }

    func appendLog(_ line: String) {
        log.append(line)
        if log.count > 4000 { log.removeFirst(log.count - 4000) }
    }
}
