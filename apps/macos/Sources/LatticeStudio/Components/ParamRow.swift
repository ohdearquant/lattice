import SwiftUI

// MARK: - Primitive 8: ParamRow
//
// Label (left, dim) + control (right) on one hairline-ruled line.
// Forms are stacks of ParamRows — never boxed, never cardd.
//
// Variants:
//   - Text/label only (read-only)
//   - TextField (editable string)
//   - Slider (with live mono readout showing current value in the track)
//   - Menu (for a choice of model)
//   - Toggle

// MARK: Text ParamRow

/// A read-only label + value display on a hairline-ruled line.
///
/// ```swift
/// ParamRow(label: "MODEL", value: "qwen3.5-0.8b")
/// ```
struct ParamRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack {
            Text(label)
                .instrumentLabel()
            Spacer()
            Text(value)
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.ink)
                .monospacedDigit()
                .lineLimit(1).truncationMode(.middle)
        }
        .frame(height: Theme.Space.rowHeight)
        .padding(.horizontal, Theme.Space.lg)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
    }
}

// MARK: TextField ParamRow

/// An editable label + TextField on a hairline-ruled line.
///
/// ```swift
/// ParamRowField(label: "DATASET", text: $datasetPath, placeholder: "path/to/data.jsonl")
/// ```
struct ParamRowField: View {
    let label: String
    @Binding var text: String
    var placeholder: String = ""

    @FocusState private var focused: Bool

    var body: some View {
        HStack {
            Text(label)
                .instrumentLabel()
            Spacer()
            // Recessed input well: a fill + border distinguish an editable field from a
            // read-only readout (which is a bare Text on the same hairline row). The border
            // brightens to the signal accent on focus so the edit target is unmistakable.
            TextField(placeholder, text: $text).accessibilityLabel(Text(label))
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.ink)
                .monospacedDigit()
                .multilineTextAlignment(.trailing)
                .textFieldStyle(.plain)
                .focused($focused)
                .frame(maxWidth: 200)
                .padding(.horizontal, Theme.Space.sm)
                .padding(.vertical, Theme.Space.xs)
                .background(
                    RoundedRectangle(cornerRadius: Theme.Radius.control, style: .continuous)
                        .fill(Theme.Palette.wellSink)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: Theme.Radius.control, style: .continuous)
                        .strokeBorder(
                            focused ? Theme.Palette.signal : Theme.Palette.hairline,
                            lineWidth: focused ? 1.5 : 1
                        )
                )
        }
        .frame(height: Theme.Space.rowHeightComfortable)
        .padding(.horizontal, Theme.Space.lg)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
    }
}

// MARK: Slider ParamRow

/// A label + Slider row where the current value appears as a live mono readout beside the track.
///
/// ```swift
/// ParamRowSlider(label: "RANK", value: $rank, range: 1...64, step: 1, format: "%.0f")
/// ParamRowSlider(label: "LR", value: $lr, range: 1e-5...1e-2, format: "%.2e")
/// ```
struct ParamRowSlider: View {
    let label: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    var step: Double = 0
    var format: String = "%.4g"
    var unit: String = ""

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var formattedValue: String {
        String(format: format, value) + (unit.isEmpty ? "" : " \(unit)")
    }

    var body: some View {
        HStack(spacing: Theme.Space.sm) {
            Text(label)
                .instrumentLabel()
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .frame(width: 80, alignment: .leading)

            // Slider with live mono readout
            HStack(spacing: Theme.Space.sm) {
                if step > 0 {
                    Slider(value: $value, in: range, step: step)
                } else {
                    Slider(value: $value, in: range)
                }

                // Live mono readout in the track
                Text(formattedValue)
                    .font(Theme.Fonts.readout)
                    .foregroundStyle(Theme.Palette.ink)
                    .monospacedDigit()
                    .frame(width: 72, alignment: .trailing)
                    .contentTransition(reduceMotion ? .identity : .numericText())
                    .animation(
                        reduceMotion ? nil : .easeOut(duration: Theme.Motion.tick),
                        value: formattedValue
                    )
            }
        }
        .frame(height: Theme.Space.rowHeightComfortable)
        .padding(.horizontal, Theme.Space.lg)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
    }
}

// MARK: Stepper ParamRow

/// A label + typed numeric entry with optional native Stepper buttons on a hairline-ruled line.
///
/// When `step > 0`, a native Stepper appears to the right of the field. When `step == 0`,
/// only the typed field is shown — correct for free-range values like learning rate.
///
/// ```swift
/// ParamRowStepper(label: "STEPS", value: $steps, range: 1...500, step: 1, format: "%.0f")
/// ParamRowStepper(label: "LR", value: $lr, range: 1e-5...5e-3, format: "%.1e")
/// ParamRowStepper(label: "FIRST LAYER", value: $firstLayer, range: 0...23, step: 1,
///                 format: "%.0f", caption: "adapts layers 19–23 · 5 layers")
/// ```
struct ParamRowStepper: View {
    let label: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    var step: Double = 0
    var format: String = "%.0f"
    var unit: String = ""
    var caption: String? = nil

    @State private var text: String = ""
    @FocusState private var focused: Bool

    private func commit() {
        guard let parsed = Double(text.trimmingCharacters(in: .whitespaces)) else {
            text = String(format: format, value)
            return
        }
        let clamped = min(max(parsed, range.lowerBound), range.upperBound)
        value = clamped
        text = String(format: format, clamped)
    }

    private var primaryRow: some View {
        HStack(spacing: Theme.Space.sm) {
            Text(label)
                .instrumentLabel()
            Spacer()
            TextField("", text: $text).accessibilityLabel(Text(label))
                .font(Theme.Fonts.readout)
                .foregroundStyle(Theme.Palette.ink)
                .monospacedDigit()
                .multilineTextAlignment(.trailing)
                .textFieldStyle(.plain)
                .frame(width: 88)
                .focused($focused)
                .onSubmit { commit() }
                .onChange(of: focused) { _, isFocused in
                    if !isFocused { commit() }
                }
                .onChange(of: value) { _, newVal in
                    if !focused { text = String(format: format, newVal) }
                }
            if !unit.isEmpty {
                Text(unit)
                    .font(Theme.Fonts.cell)
                    .foregroundStyle(Theme.Palette.inkDim)
            }
            if step > 0 {
                Stepper("", value: $value, in: range, step: step).accessibilityLabel(Text(label))
                    .labelsHidden()
            }
        }
        .frame(height: Theme.Space.rowHeightComfortable)
    }

    var body: some View {
        Group {
            if let caption {
                VStack(alignment: .leading, spacing: 2) {
                    primaryRow
                    Text(caption)
                        .font(Theme.Fonts.cell)
                        .foregroundStyle(Theme.Palette.inkDim)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.bottom, Theme.Space.xs)
                }
            } else {
                primaryRow
            }
        }
        .padding(.horizontal, Theme.Space.lg)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
        .onAppear {
            text = String(format: format, value)
        }
    }
}

// MARK: Menu ParamRow

/// A label + dropdown menu picker on a hairline-ruled line.
///
/// Use this for selections with many or long options — e.g. MODEL — where a segmented control
/// would overflow the panel. The dropdown stays a fixed-width button showing the current
/// selection and never grows with the option count.
///
/// ```swift
/// ParamRowMenu(label: "MODEL", options: modelNames, selection: $selectedModelName)
/// ```
struct ParamRowMenu: View {
    let label: String
    let options: [String]
    @Binding var selection: String
    /// What the menu shows for an option.
    var title: (String) -> String = { $0 }

    var body: some View {
        HStack {
            Text(label)
                .instrumentLabel()
            Spacer()
            // The same well as an editable field, plus a chevron: this value can be changed.
            Menu {
                Picker(label, selection: $selection) {
                    ForEach(options, id: \.self) { opt in
                        Text(title(opt)).tag(opt)
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
            } label: {
                HStack(spacing: Theme.Space.sm) {
                    Text(title(selection))
                        .font(Theme.Fonts.readout)
                        .foregroundStyle(Theme.Palette.ink)
                        .monospacedDigit()
                        .lineLimit(1)
                    Image(systemName: "chevron.up.chevron.down")
                        .font(Theme.Fonts.micro)
                        .foregroundStyle(Theme.Palette.inkDim)
                }
                .padding(.horizontal, Theme.Space.sm)
                .padding(.vertical, Theme.Space.xs)
                .background(
                    RoundedRectangle(cornerRadius: Theme.Radius.control, style: .continuous)
                        .fill(Theme.Palette.wellSink)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: Theme.Radius.control, style: .continuous)
                        .strokeBorder(Theme.Palette.borderStrong, lineWidth: 1)
                )
                .contentShape(Rectangle())
            }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden).accessibilityLabel(Text(label))
            .accessibilityValue(Text(title(selection)))
            .fixedSize()
        }
        .frame(height: Theme.Space.rowHeightComfortable)
        .padding(.horizontal, Theme.Space.lg)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
    }
}

// MARK: Toggle ParamRow

/// A label + toggle on a hairline-ruled line.
///
/// ```swift
/// ParamRowToggle(label: "COMFORTABLE ROWS", isOn: $comfortable)
/// ```
struct ParamRowToggle: View {
    let label: String
    @Binding var isOn: Bool

    var body: some View {
        HStack {
            Text(label)
                .instrumentLabel()
            Spacer()
            Toggle("", isOn: $isOn)
                .toggleStyle(.switch)
                .labelsHidden()
        }
        .frame(height: Theme.Space.rowHeight)
        .padding(.horizontal, Theme.Space.lg)
        .overlay(alignment: .bottom) {
            Theme.Palette.hairline.frame(height: 1)
        }
    }
}

// MARK: - Previews

#if DEBUG && canImport(PreviewsMacros)
#Preview("ParamRow") {
    @Previewable @State var rank: Double = 8
    @Previewable @State var lr: Double = 2e-4
    @Previewable @State var steps: Double = 25
    @Previewable @State var firstLayer: Double = 19
    @Previewable @State var dataset: String = "claude-lora.jsonl"
    @Previewable @State var comfortable: Bool = false

    return VStack(spacing: 0) {
        ParamRow(label: "MODEL", value: "qwen3.5-0.8b")
        ParamRow(label: "LAYERS", value: "18 linear · 6 full attention")
        ParamRowSlider(label: "RANK", value: $rank, range: 1...64, step: 1, format: "%.0f")
        ParamRowSlider(label: "LR", value: $lr, range: 1e-5...1e-2, format: "%.2e")
        ParamRowStepper(label: "STEPS", value: $steps, range: 1...500, step: 1, format: "%.0f",
                        caption: "stepper with caption · \(Int(steps)) steps")
        ParamRowStepper(label: "LR (TYPED)", value: $lr, range: 1e-5...5e-3, format: "%.1e")
        ParamRowField(label: "DATASET", text: $dataset, placeholder: "path/to/data.jsonl")
        ParamRowToggle(label: "COMFORTABLE ROWS", isOn: $comfortable)
    }
    .instrumentPanel()
    .background(Theme.Palette.canvas)
    .frame(width: 400)
}
#endif
