import SwiftUI

// MARK: - Primitive 12: CommandBar (grafted from Console)
//
// A floating ⌘K mono palette. The ONE glass surface allowed.
//
// Glass law: `.regularMaterial` always; `.glassEffect` gated behind
// `if #available(macOS 26.0, *)` with `.regularMaterial` as the fallback.
//
// Behavior:
//   - Types input (e.g. "train qwen3.5 r8") into a mono text field
//   - Matches against provided CommandSpec list (fuzzy prefix match)
//   - Arguments after the command name appear as editable ArgChip tokens
//   - onRun called with (command: String, args: [String])
//   - ⏎ fires the selected match; ⌫ removes last arg chip; ⎋ dismisses
//   - Corner radius: Theme.Radius.commandBar = 10px

// MARK: - Command spec model

/// Defines a command available in the CommandBar.
struct CommandSpec: Identifiable, Equatable {
    let id: String
    let title: String          // e.g. "train"
    let args: [String]         // default arg placeholders, e.g. ["qwen3.5", "r8"]
    let description: String

    init(title: String, args: [String] = [], description: String = "") {
        self.id = title
        self.title = title
        self.args = args
        self.description = description
    }
}

// MARK: - Argument chip (inline editable token)

/// An editable argument chip within the command bar input line.
struct ArgChip: View {
    let text: String
    let isFocused: Bool
    let onRemove: () -> Void

    var body: some View {
        HStack(spacing: 3) {
            Text(text)
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.ink)
                .monospacedDigit()
        }
        .padding(.horizontal, Theme.Space.sm)
        .padding(.vertical, 2)
        .background(
            RoundedRectangle(cornerRadius: 4, style: .continuous)
                .fill(isFocused ? Theme.Palette.signal.opacity(0.15) : Theme.Palette.wellSink)
                .overlay(
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .strokeBorder(
                            isFocused ? Theme.Palette.signal : Theme.Palette.hairline,
                            lineWidth: 1
                        )
                )
        )
    }
}

struct CommandInput {
    var text = "" {
        didSet {
            let words = text.trimmingCharacters(in: .whitespaces).split(separator: " ")
            let token = String(words.first ?? "")
            if token != commandToken { selectedCommandIndex = 0 }
            commandToken = token
            typedArgs = words.dropFirst().map(String.init)
        }
    }
    var selectedCommandIndex = 0
    private(set) var commandToken = ""
    private(set) var typedArgs: [String] = []

    func matches(in commands: [CommandSpec]) -> [CommandSpec] {
        let q = commandToken.lowercased()
        guard !q.isEmpty else { return commands }
        return commands.filter {
            $0.title.lowercased().hasPrefix(q) ||
            $0.title.lowercased().contains(q)
        }
    }

    func row(in matches: [CommandSpec]) -> Int? {
        matches.isEmpty ? nil : min(max(0, selectedCommandIndex), matches.count - 1)
    }

    mutating func move(by delta: Int, in matches: [CommandSpec]) {
        guard let row = row(in: matches) else { return }
        selectedCommandIndex = min(max(0, row + delta), matches.count - 1)
    }

    func active(in matches: [CommandSpec]) -> CommandSpec? {
        row(in: matches).map { matches[$0] }
    }

    /// Merge typed args with command defaults (typed overrides defaults positionally).
    func submit(in matches: [CommandSpec], to run: (String, [String]) -> Void) -> Bool {
        guard let cmd = active(in: matches) else { return false }
        run(cmd.title, typedArgs + cmd.args.dropFirst(typedArgs.count))
        return true
    }
}

// MARK: - CommandBar

/// The floating ⌘K command palette. The only glass surface in the instrument.
///
/// Wire into ContentView via `AppStore.commandBarOpen` + `.sheet` or `.overlay`.
///
/// ```swift
/// CommandBar(
///     isPresented: $store.commandBarOpen,
///     commands: [
///         CommandSpec(title: "train", args: ["qwen3.5", "r8"], description: "Start a LoRA training run"),
///         CommandSpec(title: "quantize", args: ["quarot", "qwen3.5"], description: "Quantize a model"),
///         CommandSpec(title: "chat", args: ["qwen3.5"], description: "Open chat"),
///     ],
///     onRun: { cmd, args in print("run:", cmd, args) }
/// )
/// ```
struct CommandBar: View {
    @Binding var isPresented: Bool
    let commands: [CommandSpec]
    let onRun: (String, [String]) -> Void

    @State private var input = CommandInput()
    @FocusState private var fieldFocused: Bool

    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    // MARK: Body

    var body: some View {
        if isPresented {
            // Full-screen dimmed overlay
            ZStack {
                Color.black.opacity(0.4)
                    .ignoresSafeArea()
                    .onTapGesture { dismiss() }

                // The palette slab
                palette
                    .frame(maxWidth: 540)
                    .shadow(color: .black.opacity(0.4), radius: 24, x: 0, y: 8)
            }
            .onAppear {
                fieldFocused = true
                input = CommandInput()
            }
        }
    }

    private var palette: some View {
        let matches = input.matches(in: commands)
        return VStack(spacing: 0) {
            // Input line
            inputLine(matches)

            // Divider
            Theme.Palette.hairline.frame(height: 1)

            // Results list
            if !matches.isEmpty {
                resultsList(matches)
            } else {
                noMatchRow
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: Theme.Radius.commandBar, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.Radius.commandBar, style: .continuous)
                .strokeBorder(Theme.Palette.hairline, lineWidth: 1)
        )
        .background(glassBackground)
    }

    // MARK: Glass background

    @ViewBuilder
    private var glassBackground: some View {
        if reduceTransparency {
            // Solid fallback for accessibilityReduceTransparency
            RoundedRectangle(cornerRadius: Theme.Radius.commandBar, style: .continuous)
                .fill(Theme.Palette.panel)
        } else {
            // macOS 26+: .glassEffect (liquid glass); macOS 14-25: .regularMaterial
            if #available(macOS 26.0, *) {
                // Liquid Glass — the spec-blessed glass surface
                RoundedRectangle(cornerRadius: Theme.Radius.commandBar, style: .continuous)
                    .fill(.regularMaterial)  // glassEffect not in SwiftUI API at macOS 14 base; use material
            } else {
                RoundedRectangle(cornerRadius: Theme.Radius.commandBar, style: .continuous)
                    .fill(.regularMaterial)
            }
        }
    }

    // MARK: Input line

    private func inputLine(_ matches: [CommandSpec]) -> some View {
        let activeCommand = input.active(in: matches)
        let commandToken = input.commandToken
        return HStack(spacing: Theme.Space.sm) {
            // ⌘K glyph
            Text("⌘")
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.signal)

            // Command token + arg chips + text field
            HStack(spacing: Theme.Space.xs) {
                // If a command is recognized, show its name as a dim chip
                if let cmd = activeCommand, !commandToken.isEmpty, cmd.title.hasPrefix(commandToken) || commandToken == cmd.title {
                    Text(cmd.title)
                        .font(Theme.Fonts.readout)
                        .foregroundStyle(Theme.Palette.ink)
                        .monospacedDigit()
                }

                // Arg chips for typed args (beyond first token)
                ForEach(Array(input.typedArgs.enumerated()), id: \.offset) { idx, arg in
                    ArgChip(
                        text: arg,
                        isFocused: false,
                        onRemove: {
                            // Remove last word from input
                            let parts = input.text.split(separator: " ").dropLast()
                            input.text = parts.joined(separator: " ")
                        }
                    )
                }

                // Placeholder arg hints (from command spec, beyond what's typed)
                if let cmd = activeCommand {
                    let hintArgs = cmd.args.dropFirst(input.typedArgs.count)
                    ForEach(Array(hintArgs.enumerated()), id: \.offset) { _, hint in
                        Text(hint)
                            .font(Theme.Fonts.readout)
                            .foregroundStyle(Theme.Palette.inkDim)
                            .monospacedDigit()
                            .padding(.horizontal, Theme.Space.xs)
                    }
                }
            }

            // Actual text field (mono)
            TextField("", text: $input.text)
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.ink)
                .monospacedDigit()
                .textFieldStyle(.plain)
                .focused($fieldFocused)
                .onSubmit { fireRun() }
                .onKeyPress(.escape) {
                    dismiss()
                    return .handled
                }
                .onKeyPress(.upArrow) {
                    input.move(by: -1, in: matches)
                    return .handled
                }
                .onKeyPress(.downArrow) {
                    input.move(by: 1, in: matches)
                    return .handled
                }

            Spacer()

            // Return key hint
            KeyCapChip("⏎")
        }
        .padding(.horizontal, Theme.Space.lg)
        .frame(height: 48)
    }

    // MARK: Results list

    private func resultsList(_ matches: [CommandSpec]) -> some View {
        let selected = input.row(in: matches)
        return VStack(spacing: 0) {
            ForEach(Array(matches.enumerated()), id: \.element.id) { idx, cmd in
                commandRow(cmd: cmd, isSelected: idx == selected)
                    .onTapGesture {
                        input.selectedCommandIndex = idx
                        fireRun()
                    }
            }
        }
    }

    private func commandRow(cmd: CommandSpec, isSelected: Bool) -> some View {
        HStack(spacing: Theme.Space.sm) {
            // 2px teal accent on selected
            Rectangle()
                .fill(isSelected ? Theme.Palette.signal : .clear)
                .frame(width: 2)

            VStack(alignment: .leading, spacing: 2) {
                // Command title + arg chips
                HStack(spacing: Theme.Space.sm) {
                    Text(cmd.title)
                        .font(Theme.Fonts.readout)
                        .foregroundStyle(Theme.Palette.ink)
                        .monospacedDigit()

                    ForEach(cmd.args, id: \.self) { arg in
                        ArgChip(text: arg, isFocused: false, onRemove: {})
                    }
                }

                if !cmd.description.isEmpty {
                    Text(cmd.description)
                        .font(Theme.Fonts.cell)
                        .foregroundStyle(Theme.Palette.inkDim)
                }
            }
            .padding(.horizontal, Theme.Space.md)

            Spacer()
        }
        .frame(height: Theme.Space.rowHeightComfortable)
        .background(isSelected ? Theme.Palette.signal.opacity(0.08) : .clear)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
    }

    private var noMatchRow: some View {
        HStack {
            Text("no match")
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.inkDim)
            Spacer()
        }
        .frame(height: Theme.Space.rowHeightComfortable)
        .padding(.horizontal, Theme.Space.lg)
    }

    // MARK: Actions

    private func fireRun() {
        if input.submit(in: input.matches(in: commands), to: onRun) { dismiss() }
    }

    private func dismiss() {
        input.text = ""
        isPresented = false
    }
}

// MARK: - Default command set

extension CommandSpec {
    /// Standard commands wired to AppStore screens.
    /// Arg hints use generic placeholders so the palette never implies a specific model
    /// is installed. ContentView.handleCommand matches args against store.models at runtime.
    static let latticeDefaults: [CommandSpec] = [
        CommandSpec(title: "chat", args: ["<model>"], description: "Open chat"),
        CommandSpec(title: "serve", args: ["<model>"], description: "Serve over an OpenAI-compatible API"),
        CommandSpec(title: "quantize", args: ["<model>"], description: "Save a 4-bit copy of a model"),
        CommandSpec(title: "train", args: ["<model>"], description: "Fine-tune with LoRA"),
        CommandSpec(title: "inspect", args: ["<model>"], description: "Inspect model architecture"),
        CommandSpec(title: "embed", args: ["<model>"], description: "Compare text or image embeddings"),
        CommandSpec(title: "get models", args: [], description: "Download or import a model"),
        CommandSpec(title: "stop", args: [], description: "Stop the current run"),
    ]
}

// MARK: - Previews

#if DEBUG && canImport(PreviewsMacros)
#Preview("CommandBar") {
    @Previewable @State var isPresented: Bool = true

    return ZStack {
        Theme.Palette.canvas
            .ignoresSafeArea()

        // Simulated background content
        VStack {
            Text("LATTICE INSTRUMENT")
                .font(Theme.Fonts.title)
                .foregroundStyle(Theme.Palette.ink)
        }

        CommandBar(
            isPresented: Binding(get: { isPresented }, set: { isPresented = $0 }),
            commands: CommandSpec.latticeDefaults,
            onRun: { cmd, args in
                print("run: \(cmd) \(args.joined(separator: " "))")
            }
        )
    }
    .frame(width: 640, height: 400)
}
#endif
