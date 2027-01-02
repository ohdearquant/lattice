import Foundation
import ImageIO

// MARK: - Typed driver configs and AppStore convenience methods.
//
// Each config struct maps 1-to-1 with a Lattice CLI binary's argument surface.
// Flag names are taken verbatim from the CLI contract (2026-06-20).
//
// Do NOT import AppStore.swift here — the extension lives in the same module.
// Do NOT edit LatticeBridge.swift or AppStore.swift directly.

// MARK: - TrainConfig

/// Configuration for `train_grad_full` (multi-layer exact-gradient LoRA trainer).
/// The driver defaults to scoring every fifth step and the last one.
struct TrainConfig: Equatable {
    /// Directory containing `train.jsonl` and optionally `valid.jsonl`.
    var dataDir: URL?
    var hasValidation = false
    var usingSample = false
    /// First materialised (trained) layer index. Default 19 (last 5 of 24 for Qwen3.5-0.8B).
    var firstLayer = 19
    /// Adam optimizer steps. Default 25.
    var steps = 25
    /// Learning rate. Default 1e-3.
    var lr = 1e-3
    /// LoRA rank. Default 8.
    var rank = 8
    /// LoRA alpha; effective scale = alpha/rank. Default 16.
    var alpha = 16.0
    /// Max tokens per sample. Default 64.
    var seqLen = 64
    /// Training sample cap. Default 3.
    var maxTrain = "3"
    /// Held-out validation samples (0 = disabled). Default 16.
    var maxValid = "16"
    /// Print NLL every N steps. Default 5.
    var logEvery = "5"
    var scoreAll = true

    var defaults: Self { Self(dataDir: dataDir, hasValidation: hasValidation, usingSample: usingSample) }

    var microLoRA: Self {
        Self(dataDir: dataDir, hasValidation: hasValidation, usingSample: usingSample,
             firstLayer: 22, steps: 5, lr: 0.001, rank: 2, alpha: 4, seqLen: 64,
             maxTrain: "3", maxValid: "3", logEvery: "1", scoreAll: true)
    }

    var settingsError: String? {
        if !(1...100_000).contains(Int(maxTrain) ?? -1) { return "Enter 1 to 100,000 training examples." }
        if hasValidation && !(0...100_000).contains(Int(maxValid) ?? -1) { return "Enter 0 to 100,000 held-out examples." }
        if !(1...1_000).contains(Int(logEvery) ?? -1) { return "Report every 1 to 1,000 steps." }
        return nil
    }

    var summary: String {
        (self == microLoRA ? "Micro-LoRA · " : "") + "Rank \(rank) · layers \(firstLayer)–23 · \(steps) steps · loss on \(scoreAll ? "all examples" : "one example")"
    }

    private func invalid(_ description: String) -> NSError {
        NSError(domain: "Lattice.Train", code: 1, userInfo: [NSLocalizedDescriptionKey: description])
    }

    static let sampleError = "Couldn’t use DeskLabels. Check Application Support/Lattice/DeskLabels or choose your own examples."
    static let folderError = "Choose a folder with a readable, nonempty train.jsonl file."
    typealias Examples = (folder: URL, validation: Bool, sample: Bool)

    private static let deskLabels = [
        ("train.jsonl", Data((#"""
        {"prompt":"Answer X, Q or Z. Tune the piano.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Water the roses.\nLabel","completion":" Q"}
        {"prompt":"Answer X, Q or Z. Bake a loaf.\nLabel","completion":" Z"}
        {"prompt":"Answer X, Q or Z. Repot the fern.\nLabel","completion":" Q"}
        {"prompt":"Answer X, Q or Z. Preheat the oven.\nLabel","completion":" Z"}
        {"prompt":"Answer X, Q or Z. Play the drums.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Sift some flour.\nLabel","completion":" Z"}
        {"prompt":"Answer X, Q or Z. Practice a duet.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Trim the hedge.\nLabel","completion":" Q"}
        {"prompt":"Answer X, Q or Z. Rehearse the chorus.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Add the yeast.\nLabel","completion":" Z"}
        {"prompt":"Answer X, Q or Z. Sow tomato seeds.\nLabel","completion":" Q"}
        {"prompt":"Answer X, Q or Z. Plant tulip bulbs.\nLabel","completion":" Q"}
        {"prompt":"Answer X, Q or Z. Strum a chord.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Knead the dough.\nLabel","completion":" Z"}
        """# + "\n").utf8)),
        ("valid.jsonl", Data((#"""
        {"prompt":"Answer X, Q or Z. Mix the cake batter.\nLabel","completion":" Z"}
        {"prompt":"Answer X, Q or Z. Weed the flower bed.\nLabel","completion":" Q"}
        {"prompt":"Answer X, Q or Z. Polish the trumpet.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Read the sheet music.\nLabel","completion":" X"}
        {"prompt":"Answer X, Q or Z. Grease a muffin tin.\nLabel","completion":" Z"}
        {"prompt":"Answer X, Q or Z. Prune the apple tree.\nLabel","completion":" Q"}
        """# + "\n").utf8))
    ]

    private static func intactSample(_ folder: URL) -> Bool {
        let fm = FileManager.default
        func type(_ url: URL) -> FileAttributeType? {
            (try? fm.attributesOfItem(atPath: url.path))?[.type] as? FileAttributeType
        }
        guard type(folder) == .typeDirectory else { return false }
        return deskLabels.allSatisfy { name, bytes in
            let file = folder.appendingPathComponent(name)
            guard type(file) == .typeRegular, let reader = try? FileHandle(forReadingFrom: file) else { return false }
            defer { try? reader.close() }
            return (try? reader.read(upToCount: bytes.count + 1)) == bytes
        }
    }

    static func examples(_ selected: URL?, support: URL?) -> Examples? {
        if let selected {
            guard hasData(selected, "train.jsonl") else { return nil }
            return (selected, hasData(selected, "valid.jsonl"), false)
        }
        guard let support else { return nil }
        let folder = support.appendingPathComponent("DeskLabels", isDirectory: true)
        let fm = FileManager.default
        if !fm.fileExists(atPath: folder.path) {
            // Publish the pair together without replacing a user's edits.
            let staging = support.appendingPathComponent(".DeskLabels-\(UUID().uuidString)", isDirectory: true)
            do {
                try fm.createDirectory(at: staging, withIntermediateDirectories: false)
                defer { try? fm.removeItem(at: staging) }
                for (name, bytes) in deskLabels {
                    try bytes.write(to: staging.appendingPathComponent(name), options: .withoutOverwriting)
                }
                try fm.moveItem(at: staging, to: folder)
            } catch { return nil }
        }
        return intactSample(folder) ? (folder, true, true) : nil
    }

    mutating func useExamples(_ files: Examples?) {
        dataDir = files?.folder
        hasValidation = files?.validation ?? false
        usingSample = files?.sample ?? false
    }

    static func hasData(_ folder: URL, _ name: String) -> Bool {
        let path = folder.appendingPathComponent(name)
        guard let file = try? path.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .isReadableKey]) else { return false }
        return file.isRegularFile == true && file.isReadable == true && (file.fileSize ?? 0) > 0
    }

    /// - Parameter model: Full path to the BF16 model directory (must contain `model.safetensors` / index).
    func prepare(model: URL, support: URL?) throws -> (file: URL, args: [String]) {
        guard let dataDir, usingSample ? Self.intactSample(dataDir) : Self.hasData(dataDir, "train.jsonl") else {
            throw invalid(usingSample ? Self.sampleError : Self.folderError)
        }
        if let settingsError { throw invalid(settingsError) }
        if !usingSample && hasValidation && Int(maxValid) != 0 && !Self.hasData(dataDir, "valid.jsonl") {
            throw invalid("The validation file changed. Choose the folder again or set held-out examples to zero.")
        }
        guard let support, LatticeBridge.inspectModelDir(model)?.canTrain == true,
              LatticeBridge.weightBytes(in: model) != nil else {
            throw invalid("Check the Qwen3.5 model, tokenizer and Application Support folder.")
        }
        let folder = support.appendingPathComponent("Adapters", isDirectory: true)
            .appendingPathComponent(model.lastPathComponent, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let id = UUID().uuidString
        let staging = folder.appendingPathComponent(".training-\(id)", isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
        let file = staging.appendingPathComponent("LoRA-r\(rank)-\(id.prefix(8)).safetensors")
        // The exact argument array passed to the subprocess.
        let args = [
            "--model-dir", model.path, "--data-dir", dataDir.path,
            "--first-layer", String(firstLayer), "--steps", String(steps),
            "--lr", String(lr), "--rank", String(rank), "--alpha", String(alpha),
            "--seq-len", String(seqLen), "--max-train", maxTrain,
            "--max-valid", hasValidation ? maxValid : "0", "--log-every", logEvery,
            "--gdn-modules", "served", "--save", file.path
        ]
        return (file, scoreAll ? args : args + ["--no-train-score"])
    }

    func finish(_ file: URL, success: Bool, receipt: String?) throws -> String? {
        let staging = file.deletingLastPathComponent()
        guard staging.lastPathComponent.hasPrefix(".training-") else { throw invalid("Unexpected adapter folder.") }
        defer {
            unlink(file.path)
            rmdir(staging.path)
        }
        guard success else { return nil }
        let output = staging.deletingLastPathComponent().appendingPathComponent(file.lastPathComponent)
        guard receipt == file.path,
              let meta = LatticeBridge.readSafetensorsMetadata(file, checkPayload: true),
              meta["rank"] == String(rank), meta["alpha"].flatMap(Float.init) == Float(alpha) else {
            throw invalid("The trainer didn’t confirm a complete adapter. Check the run log.")
        }
        guard renamex_np(file.path, output.path, UInt32(RENAME_EXCL)) == 0 else {
            throw invalid("Can’t save the adapter. Check the destination and available space.")
        }
        return output.resolvingSymlinksInPath().path
    }
}

// MARK: - QuantConfig

/// Quantization method selector.
enum QuantMethod {
    case q4        // `quantize_q4` — plain Q4_0, no rotation
    case quarot    // `quantize_quarot` — Hadamard-rotated Q4_0; requires a seed

    /// What Studio adds to a model folder's name for the copy it saves beside it.
    var folderSuffix: String { self == .q4 ? "-q4" : "-q4-quarot" }
}

/// Configuration for `quantize_q4` or `quantize_quarot`.
///
/// Note: both quantizers write all progress to **stderr**, which RunHandle already
/// merges into the event stream — no special handling needed in the driver.
struct QuantConfig {
    /// Full path to the BF16 input model directory.
    var modelDir: URL
    /// Which quantization method to run.
    var method: QuantMethod
    /// RNG seed for the Hadamard rotation (quarot only).
    /// If nil when method == .quarot, defaults to 0xC0FFEE.
    /// Passed as a decimal string; the binary also accepts `0x...` hex.
    var seed: UInt64? = nil
    /// Skip disk writes (full pipeline still runs).
    var dryRun: Bool = false

    private let token = UUID()
    private var parent: URL { modelDir.deletingLastPathComponent() }
    var outputDir: URL {
        parent.appendingPathComponent(modelDir.lastPathComponent + method.folderSuffix, isDirectory: true)
    }
    var staging: URL { parent.appendingPathComponent(".quantizing-\(token)", isDirectory: true) }

    private func invalid(_ message: String) -> NSError {
        NSError(domain: "Lattice.Quantize", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
    }

    func prepare() throws -> Int64 {
        guard let config = LatticeBridge.readConfig(modelDir.appendingPathComponent("config.json")),
              let bytes = LatticeBridge.weightBytes(in: modelDir) else {
            throw invalid("The source needs config.json and all safetensors weights. Check the model folder.")
        }
        guard !LatticeBridge.isInkling(config) else { throw invalid("Studio can only inspect Inkling 2.") }
        if !dryRun {
            var info = stat()
            guard lstat(outputDir.path, &info) != 0, errno == ENOENT else {
                throw invalid("Can’t create \(outputDir.lastPathComponent). Check permissions or move the existing item in Finder.")
            }
            try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
        }
        return bytes
    }

    func finish(success: Bool) throws -> Int64? {
        guard !dryRun else { return nil }
        let fm = FileManager.default
        var published = false
        defer { if !published { try? fm.removeItem(at: staging) } }
        guard success else { return nil }
        let index = staging.appendingPathComponent("quantize_index.json")
        let manifest = LatticeBridge.readJSON(index)
        let object = manifest as? [String: Any]
        let entries = (method == .quarot ? object?["tensors"] : manifest) as? [[String: Any]]
        guard LatticeBridge.readConfig(staging.appendingPathComponent("config.json")) != nil,
              method == .q4 || object?["quarot_seed"] as? UInt64 == (seed ?? 0xC0FFEE),
              let entries, !entries.isEmpty else { throw invalid("The output has an incomplete model index or configuration.") }
        var files = Set<String>()
        var bytes: Int64 = 0
        for entry in entries {
            guard let name = entry["file"] as? String, !name.contains("/"), !name.contains("\0"),
                  name.hasSuffix(".q4") || name.hasSuffix(".f16") || name.hasSuffix(".f32"), files.insert(name).inserted,
                  let file = try? staging.appendingPathComponent(name).resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  file.isRegularFile == true, let size = file.fileSize, size > 0, size <= Int64.max - bytes else {
                throw invalid("The output contains an invalid or missing weight file.")
            }
            bytes += Int64(size)
        }
        guard files.contains(where: { $0.hasSuffix(".q4") }) else { throw invalid("No 4-bit weights were produced.") }
        // Refuse even an empty folder or dangling link created during conversion.
        guard renamex_np(staging.path, outputDir.path, UInt32(RENAME_EXCL)) == 0 else {
            throw invalid("Can’t publish \(outputDir.lastPathComponent). Check the destination in Finder.")
        }
        published = true
        return bytes
    }

    /// The LatticeBinary enum case to use for this config.
    var binary: LatticeBinary {
        switch method {
        case .q4:     return .quantizeQ4
        case .quarot: return .quantizeQuaRot
        }
    }

    /// The exact argument array passed to the subprocess.
    var args: [String] {
        var a: [String] = [
            "--model-dir",  modelDir.path,
            "--output-dir", (dryRun ? outputDir : staging).path,
        ]
        if method == .quarot {
            let s = seed ?? 0xC0FFEE
            a += ["--seed", String(s)]
        }
        if dryRun { a.append("--dry-run") }
        return a
    }
}

// MARK: - GenConfig

/// Configuration for `generate_lora` (CPU BF16) or `chat_metal` (GPU Metal bf16/q4).
///
/// Either `modelDir` or `model` must be provided; `modelDir` takes priority when both
/// are set (the binary accepts both flags and uses whichever it sees).
///
/// Both binaries emit identical `@@lattice gen_token` streaming events, so the app
/// parser needs no changes when switching between CPU and GPU paths.
///
/// Honest-label contract: the *caller* (ChatScreen.send) sets `useGPU` to select the
/// binary and also embeds the label string in the bubble at send time. There is no path
/// where a CPU run appears labelled as GPU.
struct GenConfig {
    /// Full path to the model directory. Takes priority over `model` when set.
    var modelDir: URL? = nil
    /// Model name under `$LATTICE_MODEL_CACHE / $HOME/.lattice/models/`. Used when
    /// `modelDir` is nil.
    var model: String? = nil
    /// Tokenizer directory override. Required for Q4 models (no embedded tokenizer.json).
    /// When set, `--tokenizer-dir` is appended to the arg array.
    /// Ignored by `generate_lora` (unknown flag, silently dropped).
    var tokenizerDir: URL? = nil
    /// Selected LoRA file and base at send time. Nil = run base model only.
    var adapter: AdapterInfo?
    /// Text prompt fed to the model.
    var prompt: String
    /// Maximum tokens to generate. Default 64.
    var maxTokens: Int = 64
    /// RNG seed for deterministic sampling. Nil = non-deterministic.
    var seed: UInt64? = nil
    /// Sampling temperature. Default 0.7.
    var temperature: Double = 0.7
    /// Top-k nucleus cutoff. Default 50. Passed as `--top-k` to both binaries.
    /// (verified: generate_lora + chat_metal both accept this flag, 2026-06-22).
    var topK: Int = 50
    /// Top-p nucleus cutoff. Default 0.9. Passed as `--top-p` to both binaries.
    /// (verified: generate_lora + chat_metal both accept this flag, 2026-06-22).
    var topP: Double = 0.9
    /// Repetition penalty. Default 1.1. Passed as `--repetition-penalty` to both binaries.
    /// (verified: generate_lora + chat_metal both accept this flag, 2026-06-22).
    var repetitionPenalty: Double = 1.1
    /// Cap on reasoning/thinking tokens before the engine force-injects `</think>`.
    /// Nil/0 = no cap. Only meaningful when reasoning is enabled.
    var reasoningBudget: Int? = nil
    /// When true, dispatch to `chat_metal` (GPU Metal) instead of `generate_lora` (CPU).
    /// Setting this to true on a non-bf16 model is valid: chat_metal auto-detects Q4.
    var useGPU: Bool = false
    /// Metal session limit. Leave unset to use the engine default.
    var maxContext: Int? = nil

    var weightsLabel: String { adapter.map { "LoRA · " + $0.name } ?? "Base" }

    func launchError(in models: [ModelInfo]) -> String? {
        adapterError(in: models, includeTextTower: true)
    }

    func adapterError(in models: [ModelInfo], includeTextTower: Bool = false) -> String? {
        if let dir = modelDir {
            if let refusal = LatticeBridge.generationRefusal(for: dir, includeTextTower: includeTextTower) { return refusal }
            if models.contains(where: { $0.format == .inkling && $0.id == dir.path }) {
                return "Studio can only inspect Inkling 2. For safetensors, use lattice serve on CPU."
            }
        }
        guard let adapter else { return nil }
        let name = adapter.weightFile?.lastPathComponent ?? adapter.name
        guard let base = models.first(where: { $0.path == modelDir }),
              base.chatAdapters.contains(adapter), let file = adapter.weightFile else {
            return "Can’t use \(name) with \(modelDir?.lastPathComponent ?? "this model"). Select a matching adapter or Base."
        }
        guard file.pathExtension == "safetensors", FileManager.default.isReadableFile(atPath: file.path),
              AdapterInfo.weightSize(file) != nil else {
            return "Can’t read \(name). Restore the file or choose different weights."
        }
        if adapter.path != file {
            let declared = LatticeBridge.readMlxAdapterConfig(dir: adapter.path)?.baseModel
            guard declared == adapter.baseModel else { return "Check the base model declared for \(name)." }
        }
        return nil
    }

    var cpuModelError: String? {
        guard let dir = modelDir else { return nil }
        let single = dir.appendingPathComponent("model.safetensors")
        // Like the CPU loader, prefer the single file even if an index is present.
        let hasWeights = FileManager.default.fileExists(atPath: single.path)
            ? (LatticeBridge.fileSize(single) ?? 0) > 0 : LatticeBridge.weightBytes(in: dir) != nil
        guard hasWeights, LatticeBridge.isFile(dir.appendingPathComponent("config.json")),
              LatticeBridge.isFile(dir.appendingPathComponent("tokenizer.json")) else {
            return "Check the configuration, tokenizer and weights for \(dir.lastPathComponent)."
        }
        return nil
    }

    var modelArgs: [String] {
        var a: [String] = []
        if let dir = modelDir {
            a += ["--model-dir", dir.path]
        } else if let name = model {
            a += ["--model", name]
        }
        if let tokDir = tokenizerDir {
            a += ["--tokenizer-dir", tokDir.path]
        }
        if useGPU, let maxContext { a += ["--max-context", String(maxContext)] }
        if let adapter { a += ["--lora", (adapter.weightFile ?? adapter.path).path] }
        return a
    }

    /// The exact argument array passed to the subprocess.
    var args: [String] {
        var a = modelArgs
        a += [
            "--prompt",      prompt,
            "--max-tokens",  String(maxTokens),
            "--temperature", String(temperature),
            "--top-k",       String(topK),
            "--top-p",       String(topP),
            "--repetition-penalty", String(repetitionPenalty),
            "--json",         // streaming gen_token event protocol; both binaries honour this flag
        ]
        if let s = seed {
            a += ["--seed", String(s)]
        }
        if let rb = reasoningBudget, rb > 0 {
            a += ["--reasoning-budget", String(rb)]
        }
        return a
    }
}

// MARK: - EvalConfig

/// Configuration for `eval_perplexity` (strided sliding-window perplexity, ADR-044).
///
/// Three measurement modes — pass the corresponding dir flag to select:
///   • CPU BF16:    set `modelDir`  (embeds tokenizer; `tokenizerDir` not needed)
///   • Metal Q4:   set `q4Dir`     + `tokenizerDir`
///   • QuaRot Q4:  set `quarotDir` + optionally `q4Dir` for the delta comparison
///
/// `--json` is always appended to activate the structured `@@lattice perplexity` event
/// protocol (shipped 2026-06-21). `--label` is included only when `label` is set
/// (disambiguates rows in multi-pass runs). Adapter perplexity is NOT supported: the CPU
/// forward path has no LoRA hook, so adapter A/B lives in Chat via generate_lora instead.
///
/// Flag names are taken verbatim from `crates/inference/src/bin/eval_perplexity.rs`
/// arg-parser (verified 2026-06-21).
struct EvalConfig {
    /// CPU mode: directory with `config.json` + safetensors + `tokenizer.json`.
    var modelDir: URL? = nil
    /// Metal Q4 mode: `quantize_q4` output directory (unrotated 4-bit weights).
    var q4Dir: URL? = nil
    /// Metal QuaRot Q4 directory; when combined with `q4Dir` triggers the delta comparison.
    var quarotDir: URL? = nil
    /// Tokenizer directory (Metal modes); holds `tokenizer.json` from the source checkpoint.
    var tokenizerDir: URL? = nil
    /// UTF-8 text corpus file to score (required).
    var corpusFile: URL
    /// Cap total tokens after tokenization (nil = no cap — binary default).
    var maxTokens: Int? = nil
    /// Human label for this measurement row (e.g. "bf16", "q4", "adapter").
    var label: String? = nil

    /// The exact argument array passed to the subprocess.
    var args: [String] {
        var a: [String] = []
        if let dir = modelDir    { a += ["--model-dir",      dir.path] }
        if let dir = q4Dir       { a += ["--q4-dir",         dir.path] }
        if let dir = quarotDir   { a += ["--quarot-q4-dir",  dir.path] }
        if let dir = tokenizerDir { a += ["--tokenizer-dir", dir.path] }
        a += ["--corpus-file", corpusFile.path]
        if let mt = maxTokens    { a += ["--max-tokens",     String(mt)] }
        if let lbl = label       { a += ["--label",          lbl] }
        a.append("--json")       // structured @@lattice perplexity event protocol
        return a
    }
}

// MARK: - EmbedConfig

/// Configuration for `embed` (batch text or image embedding with cosine similarity report).
///
/// `--json` is always appended to emit the structured `@@lattice embed_done` event.
/// Text runs request token counts when the engine advertises support.
///
/// Image mode takes the original model directory. Gemma also requires its model identifier.
struct EmbedConfig: Equatable {
    /// Model identifier — a short name resolvable by the embed binary (e.g. "bge-small-en-v1.5").
    var model: String
    var texts: [String]
    var folder: URL
    var images: [URL] = []
    var imageEncoder: ImageEncoder?
    var prompt = ""
    var lastToken = false

    var labels: [String] { imageEncoder == nil ? texts : images.map(\.lastPathComponent) }
    var inputError: String? {
        guard !labels.isEmpty else { return imageEncoder == nil ? "Add text to get started." : "Choose at least one image." }
        guard labels.count <= 8 else { return "Compare up to eight items at once." }
        guard (imageEncoder == nil ? images.isEmpty : texts.isEmpty) else { return "Compare one kind of input at a time." }
        guard (texts + [prompt]).allSatisfy({ !$0.utf8.contains(0) && $0.utf8.count <= 16_384 }) else {
            return "Use up to 16 KB of plain text per entry, without null characters."
        }
        return nil
    }

    var environment: [String: String] {
        var env = ["LATTICE_OFFLINE": "1", "LATTICE_MODEL_CACHE": folder.deletingLastPathComponent().path]
        if model.hasPrefix("qwen3-embedding-") { env["LATTICE_QWEN_MODEL_DIR"] = folder.path }
        if model == "embeddinggemma-2" { env["LATTICE_EMBEDDINGGEMMA2_MODEL_DIR"] = folder.path }
        return env
    }

    // Swift equality considers canonically equivalent spellings equal. Tokenizers may not.
    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.model == rhs.model && lhs.folder == rhs.folder && lhs.images == rhs.images
            && lhs.imageEncoder == rhs.imageEncoder && lhs.lastToken == rhs.lastToken
            && lhs.prompt.utf8.elementsEqual(rhs.prompt.utf8)
            && lhs.texts.elementsEqual(rhs.texts) { $0.utf8.elementsEqual($1.utf8) }
    }

    private struct InputError: LocalizedError {
        let errorDescription: String?
    }

    private var family: String? {
        switch imageEncoder {
        case .gemma: return "embeddinggemma2"
        case .qwen: return "qwen35-vision"
        case nil:
            if model == "embeddinggemma-2" { return "embeddinggemma2" }
            if model.hasPrefix("qwen3-embedding-") { return "qwen3-embedding" }
            return curatedByID[model]?.purpose == .bert ? "bert" : nil
        }
    }

    @MainActor
    func prepare(_ base: LaunchSpec?) async throws -> LaunchSpec {
        guard let base else {
            throw InputError(errorDescription: "The embed tool is missing. Install the complete Lattice Studio app.")
        }
        let help = await EmbedHelp.read(base)
        if let family, let families = help.families, !families.contains(family) {
            throw InputError(errorDescription: "This embed tool can’t run \(model). Choose another model or install the complete Lattice Studio app.")
        }
        if imageEncoder == .gemma && !help.gemmaImages {
            throw InputError(errorDescription: "Update Lattice Studio to compare images with EmbeddingGemma 2.")
        }
        var spec = base
        if help.inputJSON {
            spec.input = try await Task.detached {
                let encoder = JSONEncoder()
                let data = try (imageEncoder == nil ? encoder.encode(texts) : encoder.encode(prompt))
                guard data.count <= 1_048_576 else {
                    throw InputError(errorDescription: "Use up to 1 MiB of JSON input.")
                }
                return data
            }.value
        } else if !(texts + [prompt]).allSatisfy({ $0.utf8.allSatisfy { $0 < 128 } }) {
            throw InputError(errorDescription: "Update the embed tool to compare this text without changing it.")
        }
        spec.arguments += arguments(useJSON: help.inputJSON, tokenCounts: help.tokenCounts)
        return spec
    }

    var args: [String] { arguments(useJSON: false, tokenCounts: true) }

    private func arguments(useJSON: Bool, tokenCounts: Bool) -> [String] {
        guard let imageEncoder else {
            let input = useJSON ? ["--input-json"] : texts.flatMap { ["--text", $0] }
            let output = tokenCounts ? ["--json", "--token-counts"] : ["--json"]
            return ["--model", model] + input + output
        }
        let files = images.flatMap { ["--image", $0.path] }
        let dir = ["--vision-model-dir", folder.path]
        let input = useJSON ? ["--input-json"] : ["--prompt", prompt]
        switch imageEncoder {
        case .gemma:
            let shared = useJSON || !prompt.isEmpty ? input : []
            return ["--model", "embeddinggemma-2"] + dir + files + shared + ["--identity", "--json"]
        case .qwen:
            return dir + ["--pooling", lastToken ? "last_token" : "mean_visual"] + input + files + ["--json"]
        }
    }

    func imageError() -> String? {
        guard let imageEncoder else { return nil }
        for url in images {
            if imageEncoder == .gemma {
                guard let size = LatticeBridge.fileSize(url), size > 0 else { return "Can’t read \(url.lastPathComponent). Choose a PNG or JPEG." }
                if size > 64 * 1024 * 1024 { return "\(url.lastPathComponent) exceeds 64 MiB. Choose a smaller PNG or JPEG." }
            }
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let type = CGImageSourceGetType(source) as String?,
                  imageEncoder != .gemma || type == "public.png" || type == "public.jpeg",
                  let meta = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let w = meta[kCGImagePropertyPixelWidth] as? Int,
                  let h = meta[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0 else {
                return "Can’t read \(url.lastPathComponent). Choose a PNG or JPEG."
            }
            if case .qwen(let alignment) = imageEncoder,
               alignment <= 0 || !w.isMultiple(of: alignment) || !h.isMultiple(of: alignment) {
                return "\(url.lastPathComponent) is \(w) × \(h). Choose a copy with both sides divisible by \(alignment)."
            }
        }
        return nil
    }

    func accepts(_ result: LatticeEvent.EmbedDone, requiringTokenCounts: Bool = true) -> Bool {
        let count = labels.count
        guard inputError == nil, result.count == count, result.dims > 0,
              imageEncoder != .gemma || result.space == ["status": "unavailable"],
              result.model == (imageEncoder == nil ? model : folder.path),
              result.images == (imageEncoder == nil ? nil : count),
              let ms = result.ms, ms.isFinite, ms >= 0,
              let matrix = result.cosine, matrix.count == count,
              let preview = result.preview, preview.count == count else { return false }
        if let counts = result.token_counts {
            guard imageEncoder == nil, counts.count == count,
                  counts.allSatisfy({ $0.embedded > 0 && $0.embedded <= $0.before_truncation }) else { return false }
        } else if imageEncoder == nil && requiringTokenCounts {
            return false
        }
        return matrix.allSatisfy { $0.count == count && $0.allSatisfy { abs($0) <= 1.0001 } }
            && preview.allSatisfy { $0.count == min(result.dims, 8) && $0.allSatisfy(\.isFinite) }
    }

    /// The selected pair already has a warning beside its score.
    func truncationNotice(_ result: LatticeEvent.EmbedDone, excluding pair: (Int, Int)? = nil) -> String? {
        guard imageEncoder == nil, let counts = result.token_counts, counts.count == labels.count else { return nil }
        let cut = counts.indices.filter {
            $0 != pair?.0 && $0 != pair?.1 && counts[$0].embedded < counts[$0].before_truncation
        }
        guard !cut.isEmpty else { return nil }
        let limits = Set(cut.map { counts[$0].embedded })
        if labels.count == 1 {
            return "This text was cut to \(counts[0].embedded) tokens. Text beyond that limit isn't part of the embedding."
        }
        let names = cut.map { String($0 + 1) }
        let list = names.count == 1 ? names[0] : names.dropLast().joined(separator: ", ") + " and " + names[names.count - 1]
        let subject = cut.count == 1 ? "Item \(list) was" : "Items \(list) were"
        let limit = limits.count == 1 ? limits.first.map { "\($0) tokens" } : nil
        return "\(subject) cut to \(limit ?? "the model's length limit"). Text beyond that limit didn't count toward these scores."
    }
}

// MARK: - DownloadConfig

/// Configuration for `embed --model <name> --download-only --json`.
///
/// Verified contract: the embed binary emits exactly one `@@lattice download_done` event
/// on stdout, then exits 0 (success) or 1 (failure). No `--text` is needed.
struct DownloadConfig {
    var canonicalName: String
    /// The library folder Studio scans. The engine starts in another directory, so a relative
    /// `LATTICE_MODEL_CACHE` would resolve to a different folder there.
    var cache: URL = LatticeBridge.modelCacheDir

    var args: [String] {
        ["--model", canonicalName, "--download-only", "--json"]
    }

    var environment: [String: String] {
        ["LATTICE_MODEL_CACHE": cache.absoluteURL.path]
    }

    func failure(_ receipt: LatticeEvent.DownloadDone?, exit: Int32) -> String? {
        guard let receipt, receipt.model == canonicalName else {
            return "No confirmation for \(canonicalName) from the engine (exit \(exit))."
        }
        return receipt.ok && exit == 0 ? nil : receipt.error ?? "Download failed (exit \(exit))."
    }
}

// MARK: - AppStore typed convenience methods

extension AppStore {

    /// Launch `train_grad_full` with the given config.
    @MainActor
    func startTrain(_ model: ModelInfo) {
        let run = LiveRun(kind: .train, modelName: model.name)
        guard model.canTrain, begin(run) else { return }
        run.train = training
        run.totalSteps = training.steps
        lastTrain = run
        startPrepared(run, model: model.path)
    }

    /// Launch `quantize_q4` or `quantize_quarot` depending on `config.method`.
    @MainActor
    func startQuantize(_ config: QuantConfig) {
        let kind: RunKind = config.method == .q4 ? .quantizeQ4 : .quantizeQuaRot
        let run = LiveRun(kind: kind, modelName: config.modelDir.lastPathComponent)
        guard begin(run) else { return }
        run.quant = config
        lastQuant = run
        startPrepared(run, model: config.modelDir)
    }

    @MainActor
    private func startPrepared(_ run: LiveRun, model: URL) {
        Task {
            do {
                let binary: LatticeBinary
                let args: [String]
                if let config = run.train {
                    let prepared = try await Task.detached {
                        try config.prepare(model: model, support: AppStore.appSupportDir)
                    }.value
                    run.trainFile = prepared.file
                    binary = .trainGradFull
                    args = prepared.args
                } else if let config = run.quant {
                    run.inputBytes = try await Task.detached { try config.prepare() }.value
                    binary = config.binary
                    args = config.args
                } else { return }
                if !run.cancelled {
                    launch(binary, args: args, kind: run.kind, model: run.modelName,
                           totalSteps: run.totalSteps, prepared: run)
                    if run.status != .failed { return }
                }
            } catch {
                run.failureReason = error.localizedDescription
            }
            finish(run, code: 1)
        }
    }

    /// Launch `eval_perplexity` with the given config.
    ///
    /// The returned `LiveRun` accumulates `perplexity` events in `run.perplexities`.
    /// A single run may emit multiple rows (one per label). Use `run.onComplete` to
    /// chain a follow-up run in A/B sequences (e.g. base eval → adapter eval).
    @discardableResult
    @MainActor
    func runEval(_ config: EvalConfig) -> LiveRun {
        // Derive a display name: prefer explicit model/q4/quarot dir name, then label.
        let modelName: String
        if let dir = config.modelDir {
            modelName = dir.lastPathComponent
        } else if let dir = config.q4Dir {
            modelName = dir.lastPathComponent
        } else if let dir = config.quarotDir {
            modelName = dir.lastPathComponent
        } else {
            modelName = config.label ?? "eval"
        }
        return launch(
            .evalPerplexity,
            args: config.args,
            kind: .eval,
            model: modelName,
            totalSteps: nil
        )
    }

    /// Launch `embed` with the given config.
    ///
    /// The returned `LiveRun` receives a single `embed_done` event stored in `run.embed`.
    @discardableResult
    @MainActor
    func runEmbed(_ config: EmbedConfig) -> LiveRun {
        let run = LiveRun(kind: .embed, modelName: config.model)
        guard begin(run) else { return run }
        lastEmbed = run
        run.embedConfig = config
        Task {
            if let error = config.inputError {
                run.failureReason = error
            } else if let error = await Task.detached(operation: { config.imageError() }).value {
                run.failureReason = error
            } else if !run.cancelled {
                let base = await Task.detached { LatticeBridge.embedSpec(for: config.imageEncoder) }.value
                do {
                    guard !run.cancelled else { throw CancellationError() }
                    let spec = try await config.prepare(base)
                    if !run.cancelled {
                        // Only the negotiated flag can follow --json. Text arguments may themselves look like flags.
                        run.expectsTokenCounts = spec.arguments.last == "--token-counts"
                        launch(.embed, args: spec.arguments, kind: .embed,
                               model: config.model, prepared: run, resolved: spec)
                        if run.status != .failed { return }
                    }
                } catch { run.failureReason = error.localizedDescription }
            }
            finish(run, code: 1)
        }
        return run
    }

    /// A dedicated handle keeps each download independent of active runs.
    @MainActor
    func downloadModel(_ entry: CuratedModel,
                       launch: (LatticeBinary, [String]) -> LaunchSpec? = LatticeBridge.launchSpec) {
        let id = entry.id
        guard downloads[id] == nil, model(named: id) == nil else { return }
        downloadErrors[id] = nil
        let config = DownloadConfig(canonicalName: id)
        guard let spec = launch(.embed, config.args) else {
            downloadErrors[id] = "The embed tool is missing. Install the complete app or build the engine."
            return
        }
        let transfer = RunHandle()
        var receipt: LatticeEvent.DownloadDone?
        transfer.onEvent = { if case .downloadDone(let done) = $0 { receipt = done } }
        transfer.onExit = { [weak self] code in
            guard let self, let finished = self.downloads.removeValue(forKey: id) else { return }
            if finished.stopped { self.refreshModels(); return }
            self.downloadErrors[id] = config.failure(receipt, exit: code)
            if self.downloadErrors[id] == nil { self.refreshModels() }
        }
        do {
            try transfer.start(spec, env: config.environment)
            downloads[id] = transfer
        } catch {
            downloadErrors[id] = error.localizedDescription
        }
    }

    @MainActor
    func importModel(from url: URL) {
        guard importingModel.isEmpty else { return }
        importError = nil
        importingModel = url.lastPathComponent
        Task {
            defer { importingModel = "" }
            do {
                try await Task.detached(priority: .utility) {
                    try LatticeBridge.importFolder(url, into: LatticeBridge.modelCacheDir)
                }.value
                refreshModels()
            } catch {
                importError = error.localizedDescription
            }
        }
    }

    /// Launch `generate_lora` (CPU BF16) or `chat_metal` (GPU Metal), per `config.useGPU`.
    ///
    /// Both binaries emit identical `@@lattice gen_token` streaming events. The caller
    /// (ChatScreen.send) must embed the honest hardware label ("GPU Metal" / "CPU bf16") in
    /// the turn bubble AT SEND TIME — this method never inspects or fabricates that label.
    @discardableResult
    @MainActor
    func runGenerate(_ config: GenConfig, resolved: LaunchSpec? = nil) -> LiveRun {
        let binary: LatticeBinary = config.useGPU ? .chatMetal : .generateLora
        let modelName = config.modelDir?.lastPathComponent ?? config.model ?? binary.binName
        if let error = config.launchError(in: models) {
            let run = LiveRun(kind: .chat, modelName: modelName)
            run.status = .failed
            run.failureReason = error
            return run
        }
        if let waiting = deferCPUChat(config, model: modelName, resolved: resolved) { return waiting }
        return launch(binary, args: config.args, kind: .chat, model: modelName, resolved: resolved)
    }
}
