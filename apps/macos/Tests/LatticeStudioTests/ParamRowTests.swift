// Checks the Swift source text. It cannot verify what VoiceOver reads. See #3313.
import XCTest

final class ParamRowTests: XCTestCase {
    private func check(_ row: String, _ control: String, file: StaticString = #filePath, line: UInt = #line) throws {
        let package = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let source = package.appendingPathComponent("Sources/LatticeStudio/Components/ParamRow.swift")
        let lines = try String(contentsOf: source, encoding: .utf8).components(separatedBy: "\n")
        let start = try XCTUnwrap(lines.firstIndex(of: "struct \(row): View {"), file: file, line: line)
        let body = lines.dropFirst(start + 1).prefix { $0 != "}" }
        let expected = control + ".accessibilityLabel(Text(label))"
        let matches = body.filter { $0.trimmingCharacters(in: .whitespaces) == expected }
        XCTAssertEqual(matches.count, 1, "\(row) needs \(expected)", file: file, line: line)
    }

    func testTemperatureFieldName() throws {
        try check("ParamRowField", "TextField(placeholder, text: $text)")
    }

    func testTokenBudgetFieldName() throws {
        try check("ParamRowStepper", #"TextField("", text: $text)"#)
    }

    func testTokenBudgetStepperName() throws {
        try check("ParamRowStepper", #"Stepper("", value: $value, in: range, step: step)"#)
    }

    func testBackendPickerName() throws {
        try check("ParamRowPicker", ".pickerStyle(.segmented)")
    }

    func testModelMenuName() throws {
        try check("ParamRowMenu", ".pickerStyle(.menu)")
    }
}
