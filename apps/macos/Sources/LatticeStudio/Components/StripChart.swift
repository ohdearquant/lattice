import SwiftUI
import Charts

// MARK: - Primitive 4: StripChart (Oscilloscope)
//
// The live training oscilloscope.
//
// Visual spec:
//   - PointMark: one dot per individual training example score
//   - LineMark: 1.5px Theme.Palette.signal stroke
//   - AreaMark: Theme.Palette.signalGlow gradient beneath the line
//   - RuleMark: 1px teal now-cursor at the latest step (or scrub position)
//   - Ghost baseline series: dashed inkDim line (optional, for base PPL / comparison)
//   - Mono axis ticks, hairline grid, NO legend
//   - Draggable scrub line: reports hovered step via scrubStep binding
//   - Throttle: caller is responsible for throttling updates to ~20Hz (chartCommitHz)
//   - Respects accessibilityReduceMotion: instant updates (no chart animation)

/// Which value series to plot on the primary axis.
enum StripSeries {
    case loss
    case valLoss
    case gradNorm

    var label: String {
        switch self {
        case .loss: "LOSS"
        case .valLoss: "VAL LOSS"
        case .gradNorm: "GRAD NORM"
        }
    }

    enum Mark: Equatable {
        case dot(sample: Int, value: Double)
        case curve(Double)
    }

    func mark(for point: TrainPoint) -> Mark? {
        switch self {
        case .loss:
            guard let loss = point.loss else { return nil }
            if let index = point.sample { return .dot(sample: index, value: loss) }
            return .curve(loss)
        case .valLoss: return point.valLoss.map(Mark.curve)
        case .gradNorm: return point.gradNorm.map(Mark.curve)
        }
    }
}

/// The oscilloscope strip chart for training metrics.
///
/// ```swift
/// StripChart(
///     points: store.liveRun?.points ?? [],
///     series: .loss,
///     scrubStep: $scrubStep
/// )
///
/// // With ghost baseline (quantize PPL ghost)
/// StripChart(
///     points: points,
///     series: .valLoss,
///     ghostBaseline: 15.86,
///     ghostLabel: "base PPL",
///     scrubStep: $scrubStep
/// )
/// ```
struct StripChart: View {
    let points: [TrainPoint]
    var series: StripSeries = .loss
    var ghostBaseline: Double? = nil
    var ghostLabel: String = "base"
    @Binding var scrubStep: Int?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isDragging = false

    var body: some View {
        let hasDots = series == .loss && points.contains { $0.sample != nil && $0.loss != nil }
        Chart {
            // Ghost baseline (dashed inkDim) — e.g., base PPL on quantize screen
            if let baseline = ghostBaseline {
                RuleMark(y: .value("Ghost", baseline))
                    .foregroundStyle(Theme.Palette.inkDim.opacity(0.6))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
                    .annotation(position: .trailing, alignment: .leading) {
                        Text(ghostLabel)
                            .font(Theme.Fonts.cell)
                            .foregroundStyle(Theme.Palette.inkDim)
                    }
            }

            ForEach(points) { point in marks(for: point) }

            // Now-cursor (1px teal RuleMark at current/scrub step)
            if let nowStep = nowCursorStep {
                RuleMark(x: .value("Now", nowStep))
                    .foregroundStyle(Theme.Palette.signal.opacity(0.8))
                    .lineStyle(StrokeStyle(lineWidth: 1))
            }
        }
        .chartXScale(range: hasDots ? .plotDimension(padding: 6) : .plotDimension)
        // Axis styling: mono ticks, hairline grid, no legend
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5))
                    .foregroundStyle(Theme.Palette.hairline)
                AxisTick(stroke: StrokeStyle(lineWidth: 0.5))
                    .foregroundStyle(Theme.Palette.hairline)
                AxisValueLabel()
                    .font(Theme.Fonts.cell)
                    .foregroundStyle(Theme.Palette.inkDim)
            }
        }
        .chartYAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5))
                    .foregroundStyle(Theme.Palette.hairline)
                AxisTick(stroke: StrokeStyle(lineWidth: 0.5))
                    .foregroundStyle(Theme.Palette.hairline)
                AxisValueLabel()
                    .font(Theme.Fonts.cell)
                    .foregroundStyle(Theme.Palette.inkDim)
            }
        }
        .chartLegend(.hidden)
        .chartBackground { _ in
            Theme.Palette.panel
        }
        // Scrub-to-freeze: drag gesture on the chart overlay
        .chartOverlay { proxy in
            GeometryReader { geo in
                Rectangle()
                    .fill(.clear)
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { value in
                                isDragging = true
                                if let frame = proxy.plotFrame,
                                   let x: Double = proxy.value(atX: value.location.x - geo[frame].minX) {
                                    // Clamp to available range
                                    scrubStep = points.min { abs(Double($0.step) - x) < abs(Double($1.step) - x) }?.step
                                }
                            }
                            .onEnded { _ in
                                isDragging = false
                                // Release scrub — caller can decide to keep or clear
                            }
                    )
            }
        }
        .animation(reduceMotion ? nil : .easeOut(duration: 1.0 / Theme.Motion.chartCommitHz), value: points.count)
    }

    @ChartContentBuilder
    private func marks(for point: TrainPoint) -> some ChartContent {
        let x = PlottableValue.value("Step", point.step)
        if let mark = series.mark(for: point) {
            switch mark {
            case let .dot(index, loss):
                PointMark(x: x, y: .value("Loss on one example", loss))
                    .symbolSize(36)
                    .zIndex(1)
                    .foregroundStyle(Theme.Palette.signal)
                    .accessibilityLabel("Step \(point.step), sample \(index), before update")
                    .accessibilityValue(Text("Loss \(loss, specifier: "%.4f")"))
            case let .curve(value):
                let y = PlottableValue.value(series.label, value)
                AreaMark(x: x, y: y)
                    .foregroundStyle(LinearGradient(
                        colors: [Theme.Palette.signalGlow, .clear],
                        startPoint: .top, endPoint: .bottom
                    ))
                LineMark(x: x, y: y, series: .value("Metric", series.label))
                    .foregroundStyle(Theme.Palette.signal)
                    .lineStyle(StrokeStyle(lineWidth: 1.5))
            }
        }
        if series == .loss, let held = point.valLoss {
            LineMark(x: x, y: .value("VAL", held), series: .value("Metric", "Held-out"))
                .foregroundStyle(Theme.Palette.inkDim.opacity(0.7))
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
        }
    }

    private var nowCursorStep: Int? {
        scrubStep ?? points.last { series.mark(for: $0) != nil }?.step
    }
}

// MARK: - Previews

#if DEBUG && canImport(PreviewsMacros)
#Preview("StripChart") {
    @Previewable @State var scrubStep: Int? = nil

    let samplePoints: [TrainPoint] = (0..<60).map { i in
        let t = Double(i) / 60.0
        return TrainPoint(
            step: i * 10,
            loss: 2.5 * exp(-t * 2.5) + 0.5 + Double.random(in: -0.02...0.02),
            valLoss: 2.4 * exp(-t * 2.3) + 0.55 + Double.random(in: -0.015...0.015),
            gradNorm: 1.2 * exp(-t) + 0.3,
            lr: 2e-4 * (1.0 - t * 0.5),
            tokS: 1800 + Double.random(in: -50...50)
        )
    }

    return VStack(alignment: .leading, spacing: 0) {
        Text("STRIP CHART — LOSS + VAL LOSS")
            .instrumentLabel()
            .padding(.horizontal, Theme.Space.lg)
            .padding(.top, Theme.Space.lg)

        StripChart(
            points: samplePoints,
            series: .loss,
            scrubStep: Binding(
                get: { scrubStep },
                set: { scrubStep = $0 }
            )
        )
        .frame(height: 180)
        .padding(Theme.Space.lg)

        if let s = scrubStep {
            Text("Scrub: step \(s)")
                .font(Theme.Fonts.cell)
                .foregroundStyle(Theme.Palette.inkDim)
                .padding(.horizontal, Theme.Space.lg)
                .padding(.bottom, Theme.Space.sm)
        }
    }
    .instrumentPanel()
    .background(Theme.Palette.canvas)
    .frame(width: 520)
}
#endif
