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
    case unknown = "—"

    var badge: String { self == .quarot ? "rotated" : rawValue }
    var isQuantized: Bool { self == .q4 || self == .quarot }
}

struct ModelInfo: Identifiable, Equatable {
    var id: String { path.path }
    var name: String
    var path: URL
    var format: ModelFormat
    var params: String?         // e.g. "0.8B" parsed from name/config
    var dtype: String           // BF16 / Q4_0 / mixed
    var sizeBytes: Int64
    var fileCount: Int
    var hasTokenizer: Bool
    var layerSummary: String?   // e.g. "18 GDN · 6 GQA"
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
    var imageAlignment: Int?

    func supportsChat(useGPU: Bool) -> Bool {
        !isEmbedding && (format == .bf16 || (useGPU && format.isQuantized))
    }

    // Honest hardware label, snapshotted at send time, never changes after dispatch.
    func chatTurn(prompt: String, config: GenConfig, thinking: Bool) -> ChatTurn {
        let formatName = format == .quarot ? "Q4 rotated" : format.rawValue.lowercased()
        let backend = config.useGPU ? "GPU Metal" : "CPU"
        return ChatTurn(prompt: prompt, modelName: name, retryConfig: config,
                        inferenceLabel: "\(backend) \(formatName)", prefilledOpenThink: thinking)
    }

    var chatAdapters: [AdapterInfo] {
        guard !isEmbedding else { return [] }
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
              let original = originalDirectory, isFile(original.appendingPathComponent("tokenizer.json"))
        else { return nil }
        return original
    }

    var generationSettings: [String: Any]? {
        let name = "generation_config.json"
        let local = path.appendingPathComponent(name)
        let file = FileManager.default.fileExists(atPath: local.path) ? local : originalDirectory?.appendingPathComponent(name)
        guard let file, isFile(file) else { return nil }
        return LatticeBridge.readConfig(file)
    }

    private func isFile(_ url: URL) -> Bool {
        (try? url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true
    }

    var canServe: Bool { supportsChat(useGPU: true) }
    var canEmbedText: Bool { encoder != nil }
    var canServeEmbeddings: Bool { encoder?.purpose == .bert }

    private var encoder: CuratedModel? {
        guard format == .embedding, isEmbedding, hasTokenizer else { return nil }
        return curatedCatalog.first { $0.isEmbedding && $0.id == name.lowercased() }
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
    /// `discoverAdapters`) via `resolveWeightFile`, NOT recomputed per access — the Chat
    /// picker filters non-runnable adapters (`weightFile == nil`) on every re-render, so this
    /// must be a cheap stored read, never per-frame file I/O. `nil` is honest: the picker
    /// hides the adapter and callers omit `--lora` rather than pass a path the engine cannot
    /// read (it would otherwise silently run the base model under the adapter's label).
    var weightFile: URL? = nil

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
    /// Returns `path` unchanged when it already points at a file (loose-file adapters), or
    /// `nil` when no weight file exists.
    static func resolveWeightFile(at path: URL) -> URL? {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path.path, isDirectory: &isDir) else { return nil }
        if !isDir.boolValue { return path }

        func candidate(_ name: String) -> URL? {
            let u = path.appendingPathComponent(name)
            return fm.fileExists(atPath: u.path) ? u : nil
        }
        if let f = candidate("adapters.safetensors") { return f }
        if let f = candidate("adapter.safetensors") { return f }
        if let f = candidate("adapter_model.safetensors") { return f }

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
            .filter { $0.lastPathComponent.hasSuffix("_adapters.safetensors") }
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
    .init("Qwen/Qwen3.5-0.8B", "Qwen3.5 · 0.8B", "Chat, Q4, LoRA and image embeddings", 1760, .chat, requiresConfig: true),
    .init("google/embeddinggemma-2", "EmbeddingGemma 2", "Text embeddings · 768 dimensions", 1520, requiresConfig: true),
    .init("sentence-transformers/all-MiniLM-L6-v2", "MiniLM L6", "English similarity · 384 dimensions", 90, .bert),
    .init("intfloat/multilingual-e5-small", "Multilingual E5 Small", "Multilingual search · 384 dimensions", 470, .bert),
    .init("Qwen/Qwen3.5-2B", "Qwen3.5 · 2B", "Chat, Q4, LoRA and image embeddings", 4560, .chat, requiresConfig: true),
    .init("BAAI/bge-base-en-v1.5", "BGE Base", "English search · 768 dimensions", 440, .bert),
    .init("BAAI/bge-large-en-v1.5", "BGE Large", "English search · 1,024 dimensions", 1300, .bert),
    .init("intfloat/multilingual-e5-base", "Multilingual E5 Base", "Multilingual search · 768 dimensions", 1100, .bert, requiresConfig: true),
    .init("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
          "Multilingual MiniLM L12", "Multilingual similarity · 384 dimensions", 470, .bert),
    .init("Qwen/Qwen3-Embedding-0.6B", "Qwen3 Embedding · 0.6B", "Multilingual search · 1,024 dimensions", 1200, requiresConfig: true),
    .init("Qwen/Qwen3-Embedding-4B", "Qwen3 Embedding · 4B", "Multilingual search · 2,560 dimensions", 8060, requiresConfig: true),
].sorted {
    if $0.isEmbedding != $1.isEmbedding { return !$0.isEmbedding }
    return ($0.megabytes, $0.id) < ($1.megabytes, $1.id)
}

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
    /// `cachedInputTokens` is always 0 today: the serve loop resets the KV cache every turn,
    /// so there is no cross-turn prefix cache. Surfaced honestly rather than hidden.
    var promptTokens: Int? = nil
    var cachedInputTokens: Int = 0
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

/// One A/B experiment pair (base column vs adapter column).
struct ComparePair: Identifiable {
    enum Side { case base, adapter }

    let id = UUID()
    let prompt: String           // raw user text (for display)
    let baseLabel: String        // base model name, snapshotted at creation
    let adapterLabel: String     // adapter name, snapshotted at creation
    var baseText: String = ""
    var baseTokS: Double? = nil
    var baseDone: Bool = false
    var adapterText: String = ""
    var adapterTokS: Double? = nil
    var adapterDone: Bool = false
    var failed: Bool = false
    var failureReason: String? = nil  // surface engine error when failed
}

/// Tracks which phase of an A/B run sequence is active.
enum ABPhase { case idle, base, adapter }

// MARK: - Eval compare domain models (owned by AppStore via evalComparePairs)

/// One column in an N-way compare pair — holds the result for a single model/adapter slot.
struct EvalColumn {
    /// Display label snapshotted at pair creation: "model-name · adapter-name · device-tag".
    /// Survives picker changes — labels never relabel a completed result.
    let label: String
    /// Accumulated token stream from gen_token events.
    var text: String = ""
    /// Final tok/s from the generation done event.
    var tokS: Double? = nil
    /// True once this column's run has completed (done or failed).
    var done: Bool = false
    /// True if the run failed AND produced no output (honest failure, not partial output).
    var failed: Bool = false
    /// Engine error message from the run log when failed == true. Honest-nil when unknown.
    var failureReason: String? = nil
}

/// One N-way compare experiment — shared prompt, one EvalColumn per model/adapter slot.
struct EvalComparePair: Identifiable {
    let id = UUID()
    /// Raw user prompt text (shown as the cell header in each column).
    let prompt: String
    /// One entry per slot at the time the pair was submitted. Immutable count; column content mutates.
    var columns: [EvalColumn]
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
