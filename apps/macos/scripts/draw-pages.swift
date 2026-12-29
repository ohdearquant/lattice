// Draws the app's pages with sample data. draw-pages.sh beside this file builds and runs it.
import AppKit
import SwiftUI

@main
@MainActor
struct DrawPages {
    struct Failure: Error { let message: String }

    static let window = NSSize(width: 1280, height: 800)
    static let sheet = NSSize(width: 760, height: 620)
    static let folder = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)

    static func main() throws {
        let out = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        _ = NSApplication.shared
        for page in try pages() {
            for (look, name) in [("light", NSAppearance.Name.aqua), ("dark", .darkAqua)] {
                let file = out.appendingPathComponent("\(page.name)-\(look).png")
                try draw(page.view, page.size, NSAppearance(named: name)).write(to: file)
                print(file.lastPathComponent)
            }
        }
    }

    /// A view needs a window for its appearance and its controls. The window never goes on screen.
    static func draw(_ view: AnyView, _ size: NSSize, _ appearance: NSAppearance?) throws -> Data {
        let host = NSHostingView(rootView: view.frame(width: size.width, height: size.height))
        host.frame = NSRect(origin: .zero, size: size)
        let frame = NSWindow(contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: true)
        frame.appearance = appearance
        frame.contentView = host
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.5))
        host.layoutSubtreeIfNeeded()
        guard let bitmap = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: Int(size.width) * 2, pixelsHigh: Int(size.height) * 2,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
        ) else { throw Failure(message: "no bitmap") }
        bitmap.size = size
        host.cacheDisplay(in: host.bounds, to: bitmap)
        guard let data = bitmap.representation(using: .png, properties: [:]) else { throw Failure(message: "no PNG") }
        return data
    }

    // MARK: Sample data

    /// A model folder the library scan accepts. The weights file holds one value; `size` is only shown.
    static func model(_ name: String, _ config: String, weights: String = "model.safetensors", size: Int64) throws -> ModelInfo {
        let dir = folder.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let header = Data(#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
        let tensor = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + Data(count: 2)
        for (file, data) in [("config.json", Data(config.utf8)), ("tokenizer.json", Data("{}".utf8)),
                             ("vocab.txt", Data("[UNK]".utf8)), (weights, tensor)] {
            try data.write(to: dir.appendingPathComponent(file))
        }
        guard var model = LatticeBridge.inspectModelDir(dir) else { throw Failure(message: "\(name) is not a model") }
        model.sizeBytes = size
        return model
    }

    static let stripe = Array(repeating: #""linear_attention","linear_attention","linear_attention","full_attention""#, count: 6)
        .joined(separator: ",")
    static let qwen = #"""
    {"model_type":"qwen3_5","image_token_id":248056,"vision_start_token_id":248053,"vision_end_token_id":248054,
     "vision_config":{"patch_size":16,"spatial_merge_size":2},
     "text_config":{"model_type":"qwen3_5_text","dtype":"bfloat16","num_hidden_layers":24,"hidden_size":1024,
      "intermediate_size":3584,"vocab_size":248320,"max_position_embeddings":262144,"num_attention_heads":8,
      "num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":16,
      "layer_types":[\#(stripe)]}}
    """#
    static let bert = #"{"model_type":"bert","num_hidden_layers":6,"hidden_size":384,"vocab_size":30522,"max_position_embeddings":512,"num_attention_heads":12,"intermediate_size":1536}"#
    static let inkling = #"""
    {"model_type":"inkling2_loop","text_config":{"model_type":"inkling2_loop_text","num_hidden_layers":24,
     "n_layers_per_attn_res_block":6,"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"is_varloop":false}}}
    """#

    static func pages() throws -> [(name: String, view: AnyView, size: NSSize)] {
        let chat = try model("qwen3.5-0.8b", qwen, size: 1_759_753_489)
        let small = try model("qwen3.5-0.8b-q4", qwen, weights: "weights.q4", size: 565_182_464)
        let encoder = try model("all-minilm-l6-v2", bert, size: 90_871_712)
        let loop = try model("inkling-2-mini", inkling, size: 20_160_000_000)

        func store(_ screen: Screen, _ models: [ModelInfo], _ change: (AppStore) -> Void = { _ in }) -> AppStore {
            let store = AppStore(restoringSession: false)
            // The Serve page is drawn stopped, and nothing here may start a server.
            store.serve = ServeController(environment: [:], launch: { _ in nil })
            store.models = models
            store.searchedForModels = true
            if let first = models.first { store.selectSidebarModel(first) }
            store.embedImageMode = false
            store.embedText = "A boat enters the harbor.\nA sailboat arrives in port.\nFresh bread from the oven."
            store.selection = screen
            change(store)
            return store
        }
        func shell(_ name: String, _ store: AppStore) -> (name: String, view: AnyView, size: NSSize) {
            (name, AnyView(ContentView(store: store)), window)
        }
        func library(_ name: String, _ store: AppStore) -> (name: String, view: AnyView, size: NSSize) {
            (name, AnyView(GetModelsSheet(store: store)), sheet)
        }

        let models = [chat, encoder, loop]
        var pages = Screen.allCases.map { shell($0.rawValue, store($0, models)) }
        pages.append(shell("first-start", store(.chat, [])))
        pages.append(shell("chat-window", store(.chat, [small]) {
            $0.chatUseGPU = true
            $0.chatWindow = 16_384
        }))
        pages.append(shell("chat-answer", store(.chat, models) { store in
            var answer = ChatTurn(prompt: "Name three uses for a paper clip.", modelName: chat.name)
            answer.responseText = "Three uses:\n\n1. **Bookmark** for a page you want to find again.\n2. **Zipper pull** when the tab has broken off.\n3. **Reset tool** for the small button on a router."
            answer.thinkingText = "The user wants three uses. Keep it short."
            answer.status = .done
            answer.tokensPerSecond = 41.2
            answer.promptTokens = 19
            answer.reasoningTokens = 11
            answer.responseTokens = 46
            answer.totalMs = 1_384
            answer.inferenceLabel = "CPU bf16"
            var failed = ChatTurn(prompt: "And for a rubber band?", modelName: chat.name)
            failed.status = .failed
            failed.errorMessage = "The model folder moved while the answer was being written."
            failed.inferenceLabel = "CPU bf16"
            store.chatTurns = [answer, failed]
        }))
        pages.append(shell("quantize-saved", store(.quantize, [chat, small, encoder]) { store in
            let run = LiveRun(kind: .quantizeQ4, modelName: chat.name)
            run.quant = QuantConfig(modelDir: chat.path, method: .q4)
            run.inputBytes = 1_746_942_600
            run.outputBytes = 552_374_482
            run.status = .done
            store.lastQuant = run
        }))
        pages.append(shell("train-saved", store(.train, models) { store in
            var config = TrainConfig().microLoRA
            config.hasValidation = true
            let run = LiveRun(kind: .train, modelName: chat.name)
            run.train = config
            run.points = [(4.81, 5.02), (3.37, 4.11), (2.05, 3.26), (1.18, 2.74), (0.63, 2.51), (0.34, 2.46)].enumerated()
                .map { TrainPoint(step: $0.offset, loss: $0.element.0, valLoss: $0.element.1) }
            run.trainingStart = run.points.first
            run.savedAdapterPath = folder.appendingPathComponent("desk-labels.safetensors").path
            run.status = .done
            store.lastTrain = run
        }))
        pages.append(shell("inspect-loop", store(.inspect, [loop, chat, encoder])))
        let line = #"@@lattice {"ev":"embed_done","model":"all-minilm-l6-v2","dims":384,"count":3,"ms":21,"# +
            #""cosine":[[1,0.71,0.04],[0.71,1,0.02],[0.04,0.02,1]],"# +
            #""preview":[[0.02,-0.05,0.07,0.01,-0.03,0.04,0.06,-0.01],[0.03,-0.04,0.08,0.02,-0.02,0.05,0.05,0.01],[-0.06,0.02,0.01,-0.07,0.04,-0.01,0.03,0.05]]}"#
        guard case .embedDone(let result)? = LatticeEventParser.parse(line: line) else { throw Failure(message: "no embeddings") }
        pages.append(shell("embed-compared", store(.embed, models) { store in
            let run = LiveRun(kind: .embed, modelName: encoder.name)
            run.embedConfig = store.embedRequest
            run.embed = result
            run.status = .done
            store.lastEmbed = run
        }))
        pages.append(shell("embed-images", store(.embed, models) { $0.embedImageMode = true }))
        pages.append(shell("command-bar", store(.chat, models) { $0.commandBarOpen = true }))
        pages.append(library("library", store(.chat, models)))
        pages.append(library("library-first-start", store(.chat, [])))
        return pages
    }
}
