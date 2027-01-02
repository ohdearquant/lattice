import Foundation

// MARK: - Which lattice binary, and how to build/run it.
//
// Every binary is reachable two ways: a prebuilt artifact in `target/release` (preferred,
// instant), or `cargo run --release` (fallback, compiles on first use). Compile-time
// `--features` only matter for the cargo fallback — a prebuilt binary already has them baked in.

enum LatticeBinary {
    case trainGradFull        // lattice-tune, features: train-backward
    case quantizeQ4           // lattice-serve
    case quantizeQuaRot       // lattice-serve
    case generateLora         // lattice-tune, features: safetensors,inference-hook
    case chatMetal            // lattice-inference, features: f16,metal-gpu — GPU Metal inference
    case lattice              // lattice-serve — `chat` / `serve` subcommands
    case qwen35Generate       // lattice-inference
    case evalPerplexity       // lattice-inference — strided sliding-window perplexity (ADR-044)
    case embed                // lattice-embed   — batch text embedding with cosine report
    case latticeServe         // lattice-serve, features: f16,metal-gpu — OpenAI-format HTTP daemon

    var binName: String {
        switch self {
        case .trainGradFull:  "train_grad_full"
        case .quantizeQ4:     "quantize_q4"
        case .quantizeQuaRot: "quantize_quarot"
        case .generateLora:   "generate_lora"
        case .chatMetal:      "chat_metal"
        case .lattice:        "lattice"
        case .qwen35Generate: "qwen35_generate"
        case .evalPerplexity: "eval_perplexity"
        case .embed:          "embed"
        case .latticeServe:   "lattice_serve"
        }
    }
    var crate: String {
        switch self {
        case .trainGradFull, .generateLora: "lattice-tune"
        case .embed:                        "lattice-embed"
        case .lattice, .latticeServe, .quantizeQ4, .quantizeQuaRot: "lattice-serve"
        default:                            "lattice-inference"
        }
    }
    var features: [String] {
        switch self {
        case .trainGradFull:  ["train-backward"]
        case .generateLora:   ["safetensors", "inference-hook"]
        case .evalPerplexity: ["f16", "metal-gpu"]
        case .chatMetal:      ["f16", "metal-gpu"]
        case .latticeServe:   ["f16", "metal-gpu"]
        case .embed:          ["native"]
        default:              []
        }
    }
}

struct LaunchSpec {
    var executable: URL
    var arguments: [String]
    var cwd: URL?
    var input: Data?

    func command(samplePrompt: Bool = false) -> String? {
        var args = arguments
        let slots = args.indices.filter { args[$0] == "--prompt" }
        guard slots.count == (samplePrompt ? 1 : 0), !args.contains(where: { $0.hasPrefix("--prompt=") }) else { return nil }
        if let slot = slots.first {
            guard slot + 1 < args.count else { return nil }
            args[slot + 1] = "Hello, Lattice!"
        }

        let plain = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+:,./-")
        func quote(_ value: String) -> String {
            if !value.isEmpty, value.unicodeScalars.allSatisfy(plain.contains) { return value }
            return "'" + value.replacingOccurrences(of: "'", with: "'\\''", options: .literal) + "'"
        }
        let launch = ([executable.path] + args).map(quote).joined(separator: " ")
        let line = cwd.map { "(cd -- " + quote($0.path) + " && " + launch + ")" } ?? launch
        return line.rangeOfCharacter(from: .controlCharacters.union(.newlines)) == nil ? line : nil
    }
}

enum Q4Quality: Equatable, Sendable {
    case unavailable, plain, unmeasured
    case measured(Comparison)

    struct Comparison: Decodable, Equatable, Sendable {
        let unrotatedPpl, quarotPpl, delta, deltaThreshold: Double

        var passed: Bool { delta < deltaThreshold }

        enum CodingKeys: String, CodingKey {
            case unrotatedPpl = "unrotated_ppl", quarotPpl = "quarot_ppl"
            case delta, deltaThreshold = "delta_threshold"
        }
    }

    private struct Tensor: Decodable {
        let name, file: String
        let quantized: Bool
        let shape: [UInt]
        let numel: UInt

        var consistent: Bool {
            guard !name.isEmpty, !file.contains("/"), !file.contains("\0"),
                  quantized ? file.hasSuffix(".q4") : file.hasSuffix(".f16") || file.hasSuffix(".f32") else { return false }
            var remaining = numel
            for size in shape {
                guard size > 0, remaining.isMultiple(of: size) else { return false }
                remaining /= size
            }
            return remaining == 1
        }
    }

    private struct Index: Decodable {
        let quarotSeed: UInt64
        let tensors: [Tensor]
        let promotion: Promotion?

        enum CodingKeys: String, CodingKey {
            case quarotSeed = "quarot_seed", tensors, promotion
        }
    }

    private struct Promotion: Decodable {
        let state, reason: String
        let pplGate: Comparison?

        enum CodingKeys: String, CodingKey {
            case state, reason, pplGate = "ppl_gate"
        }
    }

    static func read(in directory: URL) -> Self {
        let index = directory.appendingPathComponent("quantize_index.json")
        guard let data = LatticeBridge.readJSONData(index) else { return .unavailable }
        func hasQ4(_ tensors: [Tensor]) -> Bool {
            tensors.contains(where: \.quantized) && tensors.allSatisfy(\.consistent)
        }
        let decoder = JSONDecoder()
        if let entries = try? decoder.decode([Tensor].self, from: data) {
            return hasQ4(entries) ? .plain : .unavailable
        }
        guard let model = try? decoder.decode(Index.self, from: data), hasQ4(model.tensors) else { return .unavailable }
        guard let record = model.promotion else { return .unmeasured }
        guard !record.reason.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return .unavailable }
        guard let gate = record.pplGate else {
            return record.state == "unpromoted" ? .unmeasured : .unavailable
        }
        guard [gate.unrotatedPpl, gate.quarotPpl, gate.delta, gate.deltaThreshold].allSatisfy(\.isFinite),
              gate.unrotatedPpl > 0, gate.quarotPpl > 0,
              gate.delta == gate.quarotPpl - gate.unrotatedPpl,
              record.state == (gate.passed ? "promoted" : "rejected") else { return .unavailable }
        return .measured(gate)
    }
}

enum LatticeBridge {

    // MARK: Path resolution

    static var repoRoot: URL? {
        if let env = ProcessInfo.processInfo.environment["LATTICE_REPO_ROOT"] {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        // Walk up from the cwd first (dev / CLI / `swift run` launch), then from the app
        // bundle's own location. A Finder-launched .app has cwd=/, so the cwd walk fails;
        // but a packaged .app living inside a checkout (apps/macos/dist/LatticeStudio.app)
        // still finds the repo root via its bundle path — which is what makes adapter
        // discovery work in the packaged app. A .app moved outside any checkout (e.g.
        // /Applications) resolves neither and returns nil: honest, there is no source tree.
        for start in [
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
            Bundle.main.bundleURL
        ] {
            if let root = ascendToRepoRoot(from: start) { return root }
        }
        return nil
    }

    /// Ascend up to 10 levels from `start` looking for a directory that holds both
    /// `crates/` and `Cargo.toml` — the lattice workspace root.
    private static func ascendToRepoRoot(from start: URL) -> URL? {
        var dir = start
        for _ in 0..<10 {
            let crates = dir.appendingPathComponent("crates", isDirectory: true)
            let cargo = dir.appendingPathComponent("Cargo.toml")
            if FileManager.default.fileExists(atPath: crates.path),
               FileManager.default.fileExists(atPath: cargo.path) {
                return dir
            }
            let parent = dir.deletingLastPathComponent()
            if parent == dir { break }
            dir = parent
        }
        return nil
    }

    static var modelCacheDir: URL {
        if let env = ProcessInfo.processInfo.environment["LATTICE_MODEL_CACHE"] {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".lattice/models", isDirectory: true)
    }

    static func prebuiltBinary(_ bin: LatticeBinary, bundledOnly: Bool = false) -> URL? {
        let fm = FileManager.default
        // (a) Bundled binary — preferred when running as a .app from /Applications.
        if let resourceURL = Bundle.main.resourceURL {
            let u = resourceURL.appendingPathComponent("bin/\(bin.binName)")
            if fm.isExecutableFile(atPath: u.path) { return u }
        }
        if bundledOnly { return nil }
        // (b) Explicit LATTICE_BIN_DIR override — dev convenience.
        if let dir = ProcessInfo.processInfo.environment["LATTICE_BIN_DIR"] {
            let u = URL(fileURLWithPath: dir).appendingPathComponent(bin.binName)
            if fm.isExecutableFile(atPath: u.path) { return u }
        }
        // (c) Repo-relative target/release — running from source checkout.
        if let root = repoRoot {
            let u = root.appendingPathComponent("target/release/\(bin.binName)")
            if fm.isExecutableFile(atPath: u.path) { return u }
        }
        return nil
    }

    private static var cargoURL: URL? {
        let candidates = [
            FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cargo/bin/cargo"),
            URL(fileURLWithPath: "/opt/homebrew/bin/cargo"),
            URL(fileURLWithPath: "/usr/local/bin/cargo")
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    /// Produce a launch spec, preferring a prebuilt artifact and falling back to `cargo run`.
    static func launchSpec(_ bin: LatticeBinary, args: [String]) -> LaunchSpec? {
        if let exe = prebuiltBinary(bin) {
            return LaunchSpec(executable: exe, arguments: args, cwd: repoRoot)
        }
        guard let cargo = cargoURL, let root = repoRoot else { return nil }
        var cargoArgs = ["run", "--release", "-p", bin.crate, "--bin", bin.binName]
        if !bin.features.isEmpty {
            cargoArgs += ["--features", bin.features.joined(separator: ",")]
        }
        cargoArgs += ["--"] + args
        return LaunchSpec(executable: cargo, arguments: cargoArgs, cwd: root)
    }

    static func embedSpec(for encoder: ImageEncoder?) -> LaunchSpec? {
        guard encoder == .gemma else { return launchSpec(.embed, args: []) }
        return prebuiltBinary(.embed, bundledOnly: true).map { LaunchSpec(executable: $0, arguments: []) }
    }

    // MARK: Model discovery — scan the cache into ModelInfo + indented adapters.

    static func importFolder(_ source: URL, into cache: URL) throws {
        let fm = FileManager.default
        let resolvedFolder = source.resolvingSymlinksInPath().standardizedFileURL
        let root = cache.resolvingSymlinksInPath().standardizedFileURL
        let name = source.lastPathComponent
        let slug = curatedByID[name.lowercased()]?.id ?? name
        let dest = root.appendingPathComponent(slug, isDirectory: true)
        func invalid(_ message: String) -> NSError {
            NSError(domain: "Lattice.ModelImport", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
        }
        guard !root.pathComponents.starts(with: resolvedFolder.pathComponents),
              !slug.hasPrefix("."), !slug.isEmpty else {
            throw invalid("Choose a model folder outside the library’s parent folders.")
        }
        guard !fm.fileExists(atPath: dest.path) else {
            throw invalid("A folder named \(slug) already exists in the library.")
        }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        // Only this import owns its hidden staging directory. Publish on the same volume.
        let staging = root.appendingPathComponent(".importing-\(UUID())", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: staging) }
        let copy = staging.appendingPathComponent(slug, isDirectory: true)
        func kind(_ url: URL) throws -> FileAttributeType? {
            try fm.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType
        }
        let snapshots = resolvedFolder.deletingLastPathComponent()
        var roots = [resolvedFolder.pathComponents]
        if snapshots.lastPathComponent == "snapshots" {
            let blobs = snapshots.deletingLastPathComponent().appendingPathComponent("blobs", isDirectory: true)
            let resolved = blobs.resolvingSymlinksInPath().standardizedFileURL
            // A symlink at blobs itself must not authorize an unrelated directory.
            if resolved.pathComponents == blobs.pathComponents, (try? kind(resolved)) == .typeDirectory {
                roots.append(resolved.pathComponents)
            }
        }
        // Hub snapshots link to sibling blobs. Resolve them before the relative paths change.
        var files: [(URL, URL)] = []
        func plan(_ dir: URL, into target: URL) throws {
            try fm.createDirectory(at: target, withIntermediateDirectories: false)
            for item in try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
                let output = target.appendingPathComponent(item.lastPathComponent)
                if try kind(item) == .typeDirectory {
                    try plan(item, into: output)
                } else {
                    let file = item.resolvingSymlinksInPath().standardizedFileURL
                    guard roots.contains(where: { file.pathComponents.starts(with: $0) }),
                          (try? kind(file)) == .typeRegular else {
                        throw invalid("Cannot import \(item.lastPathComponent). Links must point to regular files in the model or its Hugging Face blobs folder.")
                    }
                    files.append((file, output))
                }
            }
        }
        try plan(resolvedFolder, into: copy)
        guard readConfig(resolvedFolder.appendingPathComponent("config.json")) != nil,
              weightBytes(in: resolvedFolder) != nil else {
            throw invalid("Choose a folder with config.json and a complete safetensors model.")
        }
        for (file, output) in files {
            try fm.copyItem(at: file, to: output)
            guard try kind(output) == .typeRegular else {
                throw invalid("The model folder changed during import. Try again.")
            }
        }
        guard weightBytes(in: copy) != nil, readConfig(copy.appendingPathComponent("config.json")) != nil,
              inspectModelDir(copy) != nil else {
            throw invalid("Check the model weights and tokenizer.")
        }
        try fm.moveItem(at: copy, to: dest)
    }

    static func fileSize(_ url: URL) -> Int? {
        let file = try? url.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
        return file?.isRegularFile == true ? file?.fileSize : nil
    }

    static func weightBytes(in dir: URL, single: Bool = false) -> Int64? {
        let index = dir.appendingPathComponent("model.safetensors.index.json")
        var names: Set<String> = ["model.safetensors"]
        if FileManager.default.fileExists(atPath: index.path) {
            guard let map = readConfig(index)?["weight_map"] as? [String: String], !map.isEmpty else { return nil }
            names = Set(map.values)
            if single && names.count != 1 { return nil }
        }
        var total: Int64 = 0
        for name in names {
            guard !name.contains("/"), name.hasSuffix(".safetensors"),
                  let size = fileSize(dir.appendingPathComponent(name)), size > 0,
                  size <= Int64.max - total else { return nil }
            total += Int64(size)
        }
        return total
    }

    static func discoverModels() -> [ModelInfo] {
        let fm = FileManager.default
        let root = modelCacheDir
        guard let entries = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else {
            return []
        }
        var models: [ModelInfo] = []
        for entry in entries {
            guard (try? entry.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else { continue }
            if let m = inspectModelDir(entry) { models.append(m) }
        }
        return models.sorted { $0.name < $1.name }
    }

    private static func hasGemmaVision(_ config: [String: Any]) -> Bool {
        func integer(_ value: Any?) -> UInt32? {
            guard let n = value as? NSNumber, CFGetTypeID(n) == CFNumberGetTypeID(), !CFNumberIsFloatType(n) else { return nil }
            return UInt32(exactly: n)
        }
        guard config["model_type"] as? String == "embedding_gemma2",
              let text = config["text_config"] as? [String: Any], text["model_type"] as? String == "embedding_gemma2_text",
              let vision = config["vision_config"] as? [String: Any], vision["model_type"] as? String == "gemma4_vision",
              let vocab = integer(text["vocab_size"]) else { return false }
        return ["image_token_id", "boi_token_id", "eoi_token_id"].allSatisfy {
            guard let token = integer(config[$0]) else { return false }
            return token < vocab
        }
    }

    static func isInkling(_ config: [String: Any]?) -> Bool {
        config?["model_type"] as? String == "inkling2_loop"
    }

    static func isInkling(in directory: URL?) -> Bool {
        guard let directory else { return false }
        return isInkling(readConfig(directory.appendingPathComponent("config.json")))
    }

    static func inspectModelDir(_ dir: URL) -> ModelInfo? {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) else {
            return nil
        }
        let names = Set(files.map { $0.lastPathComponent })
        let hasSafetensors = ["model.safetensors", "model.safetensors.index.json"].contains {
            fm.fileExists(atPath: dir.appendingPathComponent($0).path)
        }
        let hasQ4 = !hasSafetensors && files.contains { $0.pathExtension == "q4" && isFile($0) }
        guard hasSafetensors || hasQ4 else { return nil }

        let name = dir.lastPathComponent
        let lower = name.lowercased()
        let curated = curatedByID[lower]
        let config = dir.appendingPathComponent("config.json")
        let rawCfg = readConfig(config)
        let inkling = isInkling(rawCfg)
        // Some models (e.g. MLX VLM repacks) nest text fields under `text_config`.
        // Prefer the nested dict when present; fall back to top-level.
        let text = rawCfg?["text_config"] as? [String: Any]
        let cfg = text ?? rawCfg
        let family = cfg?["model_type"] as? String ?? rawCfg?["model_type"] as? String
        let isEmbedding: Bool
        // A top-level Inkling declaration takes precedence over the nested text family.
        switch inkling ? "inkling2_loop" : family {
        case "bert", "xlm-roberta", "roberta", "camembert", "embedding_gemma2", "embedding_gemma2_text":
            isEmbedding = true
        case "qwen3_5", "qwen3_5_text", "gemma4", "gemma4_text", "inkling2_loop", "inkling2_loop_text":
            isEmbedding = false
        default:
            // Qwen3 decoders and Qwen3 Embedding both declare qwen3.
            let hints: [Substring] = ["minilm", "bge", "embedding", "embeddinggemma", "e5", "gte"]
            isEmbedding = curated?.isEmbedding ?? lower.split { !$0.isLetter && !$0.isNumber }
                .contains(where: hints.contains)
        }
        let wordPiece = isEmbedding && (lower == "all-minilm-l6-v2" || lower.hasPrefix("bge-"))
        let hasTokenizer = isFile(dir.appendingPathComponent(wordPiece ? "vocab.txt" : "tokenizer.json"))
        if let curated {
            guard hasTokenizer else { return nil }
            if curated.requiresConfig && !isFile(config) { return nil }
            if !hasQ4 && weightBytes(in: dir) == nil { return nil }
        }
        let format: ModelFormat
        if inkling { format = .inkling }
        else if hasQ4 { format = lower.contains("quarot") ? .quarot : .q4 }
        else { format = isEmbedding ? .embedding : .bf16 }

        var size: Int64 = 0
        for f in files {
            size += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
        }

        var hidden: Int? = nil
        var vocab: Int? = nil
        var layerSummary: String?
        var loop: ModelInfo.Loop?
        var contextLen: Int? = nil
        var attnHeads: Int? = nil
        var kvHeads: Int? = nil
        var headDim: Int? = nil
        var gdnKeyHeads: Int? = nil
        var gdnValueHeads: Int? = nil
        var intermediateSize: Int? = nil
        var canTrain = false
        var imageEncoder: ImageEncoder?
        var dtype: String?
        if let rawCfg, let cfg {
            let type = (cfg["model_type"] ?? rawCfg["model_type"]) as? String
            // train_grad_full stops at layer 23, even for a deeper model.
            if format == .bf16 && hasTokenizer && (type == "qwen3_5" || type == "qwen3_5_text") {
                canTrain = (cfg["num_hidden_layers"] as? Int) == 24
                if let vision = rawCfg["vision_config"] as? [String: Any],
                   let patch = vision["patch_size"] as? Int, let merge = vision["spatial_merge_size"] as? Int,
                   patch > 0, merge > 0, patch <= Int.max / merge,
                   rawCfg["image_token_id"] is Int, rawCfg["vision_start_token_id"] is Int,
                   rawCfg["vision_end_token_id"] is Int, !names.contains("quantize_index.json"),
                   weightBytes(in: dir, single: true) != nil {
                    imageEncoder = .qwen(patch * merge)
                }
            } else if format == .embedding, hasGemmaVision(rawCfg), !names.contains("quantize_index.json"),
                      (fileSize(dir.appendingPathComponent("tokenizer.json")) ?? 0) > 0,
                      (fileSize(dir.appendingPathComponent("model.safetensors")) ?? 0) > 0,
                      weightBytes(in: dir, single: true) != nil {
                imageEncoder = .gemma
            }
            hidden = cfg["hidden_size"] as? Int
            vocab = cfg["vocab_size"] as? Int
            // Real max context (HF `max_position_embeddings`). `cfg` is the nested
            // text_config for qwen3.5 or the top-level dict for flat configs, so one
            // read covers both layouts. Stays nil (CTX well hidden) when no config.json.
            contextLen = cfg["max_position_embeddings"] as? Int
            // Attention head config — same nested-resolved cfg; honest-nil for flat/absent configs.
            attnHeads = cfg["num_attention_heads"] as? Int
            kvHeads = cfg["num_key_value_heads"] as? Int
            headDim = cfg["head_dim"] as? Int
            gdnKeyHeads = cfg["linear_num_key_heads"] as? Int
            gdnValueHeads = cfg["linear_num_value_heads"] as? Int
            intermediateSize = cfg["intermediate_size"] as? Int
            if inkling {
                loop = ModelInfo.Loop(text)
            } else if let layerTypes = cfg["layer_types"] as? [String] {
                // Derive layer summary from real `layer_types` array when available.
                // Count each type and surface all non-zero counts.
                var linear = 0
                var full = 0
                var other: [String: Int] = [:]
                for t in layerTypes {
                    switch t {
                    case "linear_attention": linear += 1
                    case "full_attention":   full += 1
                    default:
                        other[t, default: 0] += 1
                    }
                }
                var parts: [String] = []
                if linear > 0 { parts.append("\(linear) linear") }
                if full > 0 { parts.append("\(full) full attention") }
                for (typeName, count) in other.sorted(by: { $0.key < $1.key }) {
                    parts.append("\(count) \(typeName)")
                }
                layerSummary = parts.joined(separator: " · ")
            } else if let nl = cfg["num_hidden_layers"] as? Int {
                // No layer_types available; surface the raw count honestly.
                layerSummary = "\(nl) layers"
            }
            // (If neither field is present, layerSummary stays nil and renders "—".)
            let source = cfg["dtype"] == nil && cfg["torch_dtype"] == nil ? rawCfg : cfg
            let declared = ["dtype", "torch_dtype"].compactMap { source[$0] }.map { value -> String? in
                switch (value as? String)?.lowercased() {
                case "bfloat16", "bf16", "torch.bfloat16": "BF16"
                case "float16", "fp16", "f16", "torch.float16": "F16"
                case "float32", "fp32", "f32", "torch.float32": "F32"
                default: nil
                }
            }
            if let first = declared.first, declared.allSatisfy({ $0 == first }) { dtype = first }
        }

        let params = inkling && curated != nil ? nil : parseParamCount(from: name)
        // Scan for adapters: loose .safetensors in the model dir (excluding model weight
        // shards), plus anything in an `adapters/` subdirectory.
        let looseAdapters = discoverAdapters(in: dir)
        let adapterSubdir = dir.appendingPathComponent("adapters", isDirectory: true)
        let subdirAdapters = discoverAdapters(in: adapterSubdir)
        let adapters = (looseAdapters + subdirAdapters).sorted { $0.name < $1.name }
        return ModelInfo(
            name: name, path: dir, format: format, params: params, dtype: dtype,
            sizeBytes: size, fileCount: files.count, hasTokenizer: hasTokenizer,
            layerSummary: layerSummary, hidden: hidden, vocab: vocab, contextLength: contextLen,
            attnHeads: attnHeads, kvHeads: kvHeads, headDim: headDim,
            gdnKeyHeads: gdnKeyHeads, gdnValueHeads: gdnValueHeads,
            intermediateSize: intermediateSize,
            isEmbedding: isEmbedding, adapters: adapters, canTrain: canTrain, imageEncoder: imageEncoder,
            loop: loop
        )
    }

    static func isFile(_ url: URL) -> Bool {
        (try? url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true
    }

    static func readConfig(_ url: URL) -> [String: Any]? { readJSON(url) as? [String: Any] }

    /// Read the folder's config.json now, so a file replaced since the last scan counts.
    static func generationRefusal(for dir: URL, includeTextTower: Bool = true) -> String? {
        guard let root = readConfig(dir.appendingPathComponent("config.json")) else { return nil }
        if !isInkling(root) {
            guard includeTextTower else { return nil }
            let text = (root["text_config"] as? [String: Any])?["model_type"] as? String
            guard root["model_type"] as? String == "inkling2_loop_text"
                || text == "inkling2_loop" || text == "inkling2_loop_text" else { return nil }
        }
        return "\(dir.lastPathComponent) is an Inkling 2 model, which Chat and Serve can’t run yet. Choose a different model."
    }

    static func readJSON(_ url: URL) -> Any? {
        guard let data = readJSONData(url) else { return nil }
        return try? JSONSerialization.jsonObject(with: data)
    }

    fileprivate static func readJSONData(_ url: URL) -> Data? {
        guard isFile(url) else { return nil }
        guard let file = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? file.close() }
        let limit = 8 * 1024 * 1024
        guard let data = try? file.read(upToCount: limit + 1), data.count <= limit else { return nil }
        return data
    }

    /// "qwen3.5-0.8b" -> "0.8B". Catches B/M suffix with optional decimal.
    static func parseParamCount(from name: String) -> String? {
        let pattern = #"(\d+(?:\.\d+)?)\s*([bBmM])"#
        guard let re = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(name.startIndex..., in: name)
        guard let m = re.firstMatch(in: name, range: range),
              let numR = Range(m.range(at: 1), in: name),
              let unitR = Range(m.range(at: 2), in: name) else { return nil }
        return "\(name[numR])\(name[unitR].uppercased())"
    }

    /// Return true if a filename looks like a sharded model weight, not an adapter.
    /// Matches: model.safetensors, model.safetensors.index.json,
    ///          model-00001-of-00002.safetensors, model.safetensors-00001-of-00001.safetensors
    private static func isModelWeight(_ filename: String) -> Bool {
        let lower = filename.lowercased()
        // Exact base weight
        if lower == "model.safetensors" { return true }
        // Shard patterns: model-00001-of-00002.safetensors
        if lower.hasPrefix("model-") && lower.hasSuffix(".safetensors") { return true }
        // Double-extension shard: model.safetensors-00001-of-00001.safetensors
        if lower.hasPrefix("model.safetensors-") && lower.hasSuffix(".safetensors") { return true }
        return false
    }

    /// Read the JSON header from a `.safetensors` file and return the `__metadata__` map.
    ///
    /// safetensors binary layout: bytes [0..8) = little-endian UInt64 N, bytes [8..8+N) = UTF-8
    /// JSON. The JSON object may contain a `"__metadata__"` key whose value is [String: String].
    /// Only the 8-byte length prefix and the N header bytes are read — the tensor payload is
    /// never touched, so this is safe even for multi-hundred-MB adapter files.
    ///
    /// Returns nil on any failure (truncated file, bad JSON, missing key, N out of bounds).
    static func readSafetensorsMetadata(_ url: URL, checkPayload: Bool = false) -> [String: String]? {
        if checkPayload {
            var info = stat()
            guard lstat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
        }
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }

        // Read the 8-byte little-endian header length.
        guard let lenData = try? handle.read(upToCount: 8), lenData.count == 8 else { return nil }
        let n = lenData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }

        // Sanity-bound: reject empty or suspiciously large headers.
        guard n > 0, n <= 100_000_000 else { return nil }

        guard let headerData = try? handle.read(upToCount: Int(n)), headerData.count == Int(n) else {
            return nil
        }
        guard let obj = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any],
              let meta = obj["__metadata__"] as? [String: String]
        else { return nil }

        if checkPayload {
            let end = obj.values.compactMap { ($0 as? [String: Any])?["data_offsets"] as? [UInt64] }
                .compactMap { $0.count == 2 ? $0.last : nil }.max()
            guard let end, end > 0, let size = try? handle.seekToEnd(), size >= n + 8,
                  size - n - 8 == end else { return nil }
        }
        return meta
    }

    /// Read adapter metadata from a PEFT-format `adapter_config.json` sibling file.
    ///
    /// Handles the standard PEFT keys (`r`, `lora_alpha`, `target_modules`). Used as a
    /// fallback when the safetensors `__metadata__` block is absent or empty, for adapters
    /// that were produced outside of lattice (e.g. imported from Hugging Face).
    private static func readPeftAdapterConfig(sibling url: URL) -> (rank: Int?, alpha: Double?, targetModules: String?)? {
        let configURL = url.deletingLastPathComponent().appendingPathComponent("adapter_config.json")
        guard let obj = readConfig(configURL) else { return nil }

        let rank = obj["r"] as? Int
        let alpha: Double?
        if let a = obj["lora_alpha"] as? Double {
            alpha = a
        } else if let a = obj["lora_alpha"] as? Int {
            alpha = Double(a)
        } else {
            alpha = nil
        }
        let targetModules: String?
        if let mods = obj["target_modules"] as? [String], !mods.isEmpty {
            targetModules = mods.joined(separator: ", ")
        } else {
            targetModules = nil
        }

        return (rank: rank, alpha: alpha, targetModules: targetModules)
    }

    /// Read adapter metadata from an MLX-LM format `adapter_config.json` in a directory.
    ///
    /// Handles MLX-LM keys:
    ///   - `lora_parameters.rank`   (Int)
    ///   - `lora_parameters.scale`  (Double or Int)
    ///   - `lora_parameters.dropout` (Double or Int)
    ///   - `model`                  (String → baseModel)
    ///   - `num_layers`             (Int)
    ///
    /// Returns nil when the file is absent, unreadable, or not a dictionary.
    /// All individual fields can be independently nil (honest-nil policy).
    static func readMlxAdapterConfig(dir: URL) -> (rank: Int?, scale: Double?, dropout: Double?, baseModel: String?, numLayers: Int?)? {
        let configURL = dir.appendingPathComponent("adapter_config.json")
        guard let obj = readConfig(configURL) else { return nil }

        var rank: Int? = nil
        var scale: Double? = nil
        var dropout: Double? = nil

        if let loraParams = obj["lora_parameters"] as? [String: Any] {
            rank = loraParams["rank"] as? Int
            if let s = loraParams["scale"] as? Double {
                scale = s
            } else if let s = loraParams["scale"] as? Int {
                scale = Double(s)
            }
            if let d = loraParams["dropout"] as? Double {
                dropout = d
            } else if let d = loraParams["dropout"] as? Int {
                dropout = Double(d)
            }
        }

        let declared = Set(["model", "base_model_name_or_path"].compactMap { obj[$0] as? String })
        let baseModel = declared.count == 1 ? declared.first : nil
        let numLayers = obj["num_layers"] as? Int

        return (rank: rank, scale: scale, dropout: dropout, baseModel: baseModel, numLayers: numLayers)
    }

    /// Scan a directory of adapter packages (subdirectories) into [AdapterInfo].
    ///
    /// A subdirectory qualifies as an adapter package if it contains:
    ///   - `adapter_config.json`, OR
    ///   - Any file matching `adapters.safetensors`, `adapter.safetensors`, or `*_adapters.safetensors`
    ///
    /// Metadata resolution order:
    ///   1. `readMlxAdapterConfig` from `adapter_config.json` (MLX-LM format)
    ///   2. `readPeftAdapterConfig` from sibling `adapter_config.json` (PEFT fallback, for rank/alpha)
    ///   3. All config fields remain nil when neither source is present (honest).
    ///
    /// sizeBytes = sum of all `.safetensors` in the subdir.
    /// checkpointCount = count of files matching `*_adapters.safetensors`.
    /// Results are sorted by name.
    static func discoverAdapterPackages(in root: URL) -> [AdapterInfo] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }

        var result: [AdapterInfo] = []

        for entry in entries {
            guard (try? entry.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else { continue }

            guard let children = try? fm.contentsOfDirectory(
                at: entry,
                includingPropertiesForKeys: [.fileSizeKey],
                options: [.skipsHiddenFiles]
            ) else { continue }

            let childNames = Set(children.map { $0.lastPathComponent })

            // Qualification: has config or any qualifying safetensors file
            let hasConfig = childNames.contains("adapter_config.json")
            let hasSafetensors = children.contains { f in
                let name = f.lastPathComponent
                return name == "adapters.safetensors"
                    || name == "adapter.safetensors"
                    || (name.hasSuffix("_adapters.safetensors") && f.pathExtension == "safetensors")
            }
            guard hasConfig || hasSafetensors else { continue }

            // Size = sum of all .safetensors in the subdir
            var sizeBytes: Int64 = 0
            var checkpointCount = 0
            for child in children where child.pathExtension == "safetensors" {
                sizeBytes += Int64((try? child.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
                if child.lastPathComponent.hasSuffix("_adapters.safetensors") {
                    checkpointCount += 1
                }
            }

            // Metadata resolution
            var rank: Int? = nil
            var alpha: Double? = nil
            var scale: Double? = nil
            var targetModules: String? = nil
            var baseModel: String? = nil
            var numLayers: Int? = nil

            if let mlx = readMlxAdapterConfig(dir: entry) {
                rank = mlx.rank
                scale = mlx.scale
                baseModel = mlx.baseModel
                numLayers = mlx.numLayers
                // MLX format has no alpha/targetModules; leave them nil
            } else {
                // PEFT fallback: pick any safetensors file in the dir as a sibling anchor
                if let anySt = children.first(where: { $0.pathExtension == "safetensors" }),
                   let peft = readPeftAdapterConfig(sibling: anySt) {
                    rank = peft.rank
                    alpha = peft.alpha
                    targetModules = peft.targetModules
                }
            }

            var info = AdapterInfo(
                name: entry.lastPathComponent,
                path: entry,
                rank: rank,
                alpha: alpha,
                targetModules: targetModules,
                sizeBytes: sizeBytes,
                baseModel: baseModel,
                scale: scale,
                numLayers: numLayers,
                checkpointCount: checkpointCount
            )
            info.weightFile = AdapterInfo.resolveWeightFile(at: entry)
            result.append(info)
        }

        return result.sorted { $0.name < $1.name }
    }

    /// Attach globally-discovered adapter packages (from `<repoRoot>/adapters`) to the
    /// local models they are compatible with, so per-model UI — chiefly the Chat A/B
    /// adapter picker, which reads `selectedModel.adapters` — can offer them.
    ///
    /// The global scan (`discoverAdapterPackages`) already surfaces every adapter in the
    /// MODELS table, but those adapters carry no model association, so the per-model
    /// picker stayed empty. This bridges that gap.
    ///
    /// Compatibility policy (2026-06-21 — "compatible-only"):
    ///   - An adapter that declares a base model (MLX `model` field, e.g.
    ///     "Qwen/Qwen3.5-0.8B") attaches ONLY to the local model whose name equals the
    ///     normalized base (org prefix stripped + lowercased → "qwen3.5-0.8b"). This
    ///     deliberately excludes the q4 / quarot variants: `generate_lora` is bf16-only.
    ///   - An adapter with NO declared base (lattice-native packages) attaches as a
    ///     permissive fallback to every non-embedding bf16 model in the qwen3.5 family,
    ///     since its true base is unknown and bf16 is the only loadable target.
    ///
    /// Existing per-model adapters (from the model-cache scan) are preserved; the merge
    /// de-dupes by adapter path and keeps the list sorted by name. A model that matches
    /// no adapter is returned unchanged.
    static func associateAdapters(_ adapters: [AdapterInfo], into models: [ModelInfo]) -> [ModelInfo] {
        guard !adapters.isEmpty else { return models }

        func normalizedBase(_ s: String) -> String {
            (s.split(separator: "/").last.map(String.init) ?? s).lowercased()
        }
        let declared = adapters.filter { ($0.baseModel?.isEmpty == false) }
        let undeclared = adapters.filter { ($0.baseModel?.isEmpty != false) }

        return models.map { model in
            let modelKey = model.name.lowercased()
            var matched: [AdapterInfo] = []
            for a in declared where normalizedBase(a.baseModel ?? "") == modelKey {
                matched.append(a)
            }
            if !model.isEmbedding, model.format == .bf16, modelKey.contains("qwen3.5") {
                matched.append(contentsOf: undeclared)
            }
            guard !matched.isEmpty else { return model }

            var merged = model.adapters
            let existing = Set(merged.map { $0.path.path })
            for a in matched where !existing.contains(a.path.path) {
                merged.append(a)
            }
            var copy = model
            copy.adapters = merged.sorted { $0.name < $1.name }
            return copy
        }
    }

    static func trainedAdapters(model: String, support: URL) -> [AdapterInfo] {
        let dir = support.appendingPathComponent("Adapters").appendingPathComponent(model)
        return discoverAdapters(in: dir).map { adapter in
            var tagged = adapter
            tagged.baseModel = model
            return tagged
        }
    }

    /// Scan a directory of `.safetensors` adapter files into AdapterInfo.
    /// Excludes sharded model weights (model*.safetensors, model-*-of-*.safetensors,
    /// model.safetensors-*-of-*.safetensors) which are base model files, not adapters.
    ///
    /// Metadata resolution order for each adapter file:
    ///   1. `__metadata__` block in the safetensors header (lattice-native format).
    ///   2. Sibling `adapter_config.json` using PEFT keys `r`/`lora_alpha`/`target_modules`
    ///      (for externally-imported adapters only).
    ///   3. All three fields stay nil when neither source is present (honest result).
    static func discoverAdapters(in dir: URL) -> [AdapterInfo] {
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else { return [] }
        return files
            .filter { $0.pathExtension == "safetensors" && !isModelWeight($0.lastPathComponent) }
            .compactMap { f -> AdapterInfo? in
                guard let size = AdapterInfo.weightSize(f) else { return nil }

                // --- Metadata resolution: safetensors __metadata__ first ---
                var rank: Int? = nil
                var alpha: Double? = nil
                var targetModules: String? = nil

                if let meta = readSafetensorsMetadata(f), !meta.isEmpty {
                    rank = meta["rank"].flatMap { Int($0) }
                    alpha = meta["alpha"].flatMap { Double($0) }
                    // Normalize: split on commas, trim whitespace, rejoin.
                    if let raw = meta["target_modules"], !raw.isEmpty {
                        let parts = raw.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                        if !parts.isEmpty { targetModules = parts.joined(separator: ", ") }
                    }
                } else if let peft = readPeftAdapterConfig(sibling: f) {
                    // --- Fallback: PEFT adapter_config.json for imported adapters ---
                    rank = peft.rank
                    alpha = peft.alpha
                    targetModules = peft.targetModules
                }

                return AdapterInfo(name: f.deletingPathExtension().lastPathComponent, path: f,
                                   rank: rank, alpha: alpha, targetModules: targetModules,
                                   sizeBytes: size, weightFile: f)
            }.sorted { $0.name < $1.name }
    }
}

@MainActor
struct EmbedHelp {
    var tokenCounts = false
    var inputJSON = false
    private var identity = false
    private var imageCommand = false
    private(set) var version: String?
    private(set) var families: [String]?
    var gemmaImages: Bool { imageCommand && identity && families?.contains("embeddinggemma2") != false }

    // An update can replace the binary at the same path, even with a preserved modification date.
    private typealias Revision = (URL, dev_t, ino_t, off_t, Int, Int)
    private static var last: (revision: Revision, read: Task<EmbedHelp, Never>)?

    private static func revision(_ url: URL) async -> Revision? {
        await Task.detached { () -> Revision? in
            var info = stat()
            guard stat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            return (url, info.st_dev, info.st_ino, info.st_size, info.st_ctimespec.tv_sec, info.st_ctimespec.tv_nsec)
        }.value
    }

    static func read(_ base: LaunchSpec) async -> EmbedHelp {
        // A first cargo build has no engine binary to identify yet. Never cache cargo as an engine.
        guard base.arguments.isEmpty, let key = await revision(base.executable) else { return EmbedHelp() }
        if let last, last.revision == key { return await last.read.value }
        let read = Task { () -> EmbedHelp in
            guard let help = await probe(base), let current = await revision(base.executable), current == key else {
                if let cached = last, cached.revision == key { last = nil }
                return EmbedHelp()
            }
            return help
        }
        last = (key, read)
        return await read.value
    }

    private struct Capabilities: Decodable {
        let schema: String
        let version: String
        let features: [String]
        let families: [String]?
    }

    private static func probe(_ base: LaunchSpec, legacy: Bool = false) async -> EmbedHelp? {
        var help = base
        // Older tools stop at --help. They report their flags in the same invocation.
        help.arguments = legacy ? ["--help"] : ["--help", "--json"]
        help.input = nil
        let (code, answer): (Int32, EmbedHelp?) = await withCheckedContinuation { reply in
            let probe = RunHandle()
            var advertised = EmbedHelp()
            var structured: EmbedHelp?
            var sawDocument = false
            probe.onEvent = { event in
                guard case .status(let line) = event else { return }
                if line.hasPrefix("{") {
                    guard !sawDocument else { structured = nil; return }
                    sawDocument = true
                    guard let info = try? JSONDecoder().decode(Capabilities.self, from: Data(line.utf8)),
                          info.schema == "lattice.embed/1", !info.version.isEmpty else { return }
                    let flags = info.features
                    structured = EmbedHelp(tokenCounts: flags.contains("token-counts"),
                                           inputJSON: flags.contains("input-json"),
                                           identity: flags.contains("identity"),
                                           imageCommand: flags.contains("embeddinggemma-2-images"),
                                           version: info.version, families: info.families)
                    return
                }
                let words = line.split(whereSeparator: \.isWhitespace)
                if words.first == "--token-counts" { advertised.tokenCounts = true }
                if words.first == "--input-json" { advertised.inputJSON = true }
                if words.first == "--identity" { advertised.identity = true }
                if words.starts(with: ["embed", "--model", "embeddinggemma-2", "--vision-model-dir", "<DIR>", "--image", "<PATH>"]) {
                    advertised.imageCommand = true
                }
            }
            probe.onExit = { [weak probe] code in
                probe?.onExit = nil
                reply.resume(returning: (code, sawDocument ? structured : advertised))
            }
            do {
                try probe.start(help, env: ["LATTICE_OFFLINE": "1"])
                probe.closeInput()
                DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak probe] in
                    probe?.stop()
                    probe?.onExit?(-1)
                }
            } catch { probe.onExit?(-1) }
        }
        if code == 0 { return answer }
        guard !legacy, code > 0 else { return nil }
        return await probe(base, legacy: true)
    }
}

// MARK: - A single running lattice subprocess: streaming, pausable, killable.

final class RunHandle {
    private let process = Process()
    private let outPipe = Pipe()
    private let inPipe = Pipe()
    private var inputFailed = false
    private var buffer = Data()
    private let quant = QuantAccumulator()
    private(set) var isPaused = false
    private(set) var stopped = false

    var onEvent: ((LatticeEvent) -> Void)?
    var onExit: ((Int32) -> Void)?

    private var command: String?
    var liveCommand: String? { isRunning && !stopped ? command : nil }
    var isRunning: Bool { process.isRunning }
    /// The OS-assigned process identifier. Valid after `start(_:)` returns without throwing.
    var pid: Int32 { process.processIdentifier }

    func start(_ spec: LaunchSpec, env: [String: String]? = nil, recordLaunch: Bool = false, interactive: Bool = false) throws {
        process.executableURL = spec.executable
        process.arguments = spec.arguments
        if let cwd = spec.cwd { process.currentDirectoryURL = cwd }

        var environment = ProcessInfo.processInfo.environment
        env?.forEach { environment[$0.key] = $0.value }
        process.environment = environment

        process.standardOutput = outPipe
        process.standardError = outPipe
        process.standardInput = inPipe

        let writer = inPipe.fileHandleForWriting
        // The child can reject its flags before reading. Limit SIGPIPE handling to this pipe.
        if spec.input != nil || interactive, fcntl(writer.fileDescriptor, F_SETNOSIGPIPE, 1) == -1 {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        try process.run()
        let sent = DispatchGroup()
        if let data = spec.input {
            DispatchQueue.global(qos: .userInitiated).async(group: sent) {
                do {
                    try writer.write(contentsOf: data)
                    try writer.close()
                } catch {
                    self.inputFailed = true
                    try? writer.close()
                }
            }
        }
        if recordLaunch { command = spec.command() }
        // The child can exit before its last event is read. One reader orders
        // all callbacks through EOF, even for a line without a trailing LF.
        DispatchQueue.global(qos: .utility).async { [self] in
            let reader = outPipe.fileHandleForReading
            while true {
                let data = reader.availableData
                if data.isEmpty { break }
                ingest(data)
            }
            if !buffer.isEmpty { ingest(Data([0x0A])) }
            process.waitUntilExit()
            let code = process.terminationStatus
            sent.notify(queue: .main) {
                if self.inputFailed && code == 0 {
                    self.onEvent?(.status("The embed tool closed before receiving the comparison. Try again."))
                    self.onExit?(1)
                } else { self.onExit?(code) }
            }
        }
    }

    private func ingest(_ data: Data) {
        buffer.append(data)
        let newline: UInt8 = 0x0A
        while let nl = buffer.firstIndex(of: newline) {
            let lineData = buffer.subdata(in: buffer.startIndex..<nl)
            buffer.removeSubrange(buffer.startIndex...nl)
            guard let text = String(data: lineData, encoding: .utf8),
                  let event = LatticeEventParser.parse(line: text, quant: quant) else { continue }
            DispatchQueue.main.async { [weak self] in self?.onEvent?(event) }
        }
    }

    /// Write a line to the child's stdin (for `lattice chat` / `chat_metal`).
    func send(line text: String) throws {
        try inPipe.fileHandleForWriting.write(contentsOf: Data((text + "\n").utf8))
    }

    func closeInput() {
        try? inPipe.fileHandleForWriting.close()
    }

    func pause() {
        guard process.isRunning else { return }
        if kill(process.processIdentifier, SIGSTOP) == 0 { isPaused = true }
    }
    func resume() {
        guard process.isRunning else { return }
        if kill(process.processIdentifier, SIGCONT) == 0 { isPaused = false }
    }
    func stop() {
        guard process.isRunning else { return }
        stopped = true
        if isPaused { resume() }
        process.terminate()
    }
}
