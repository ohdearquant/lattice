import AppKit
import SwiftUI
import XCTest
@testable import Lattice

@MainActor final class ParamRowTests: XCTestCase {
    private func check(_ row: some View, _ name: String, roles: [NSAccessibility.Role],
                       file: StaticString = #filePath, line: UInt = #line) {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 480, height: 64),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        defer { window.close() }
        let host = NSHostingView(rootView: row)
        window.contentView = host
        host.layoutSubtreeIfNeeded()

        var pending = host.accessibilityChildren() ?? []
        var seen = Set<ObjectIdentifier>()
        var tree: [String] = []
        var names: [String?] = []
        while let item = pending.popLast() {
            guard let node = item as? NSAccessibilityProtocol else {
                tree.append(String(describing: type(of: item)))
                continue
            }
            guard seen.insert(ObjectIdentifier(node)).inserted else { continue }
            let role = node.accessibilityRole()
            let label = node.accessibilityLabel()
            tree.append("\(role?.rawValue ?? "?")(\(label ?? "nil"))")
            if let role, roles.contains(role) { names.append(label) }
            pending += node.accessibilityChildren() ?? []
        }
        XCTAssertEqual(names, [name], "Expected \(roles) in \(tree)", file: file, line: line)
    }

    func testTemperatureFieldName() {
        let row = ParamRowField(label: "Temperature", text: .constant(""), placeholder: "0.7")
        check(row, row.label, roles: [.textField])
    }

    private var budget: ParamRowStepper {
        ParamRowStepper(label: "Token budget", value: .constant(1024), range: 0...8192, step: 128)
    }

    func testTokenBudgetFieldName() {
        check(budget, budget.label, roles: [.textField])
    }

    func testTokenBudgetStepperName() {
        check(budget, budget.label, roles: [.incrementor])
    }

    func testBackendPickerName() {
        let row = ParamRowPicker(label: "Backend", options: ["CPU bf16", "GPU Metal"],
                                 selection: .constant("GPU Metal"))
        check(row, row.label, roles: [.radioGroup, .tabGroup])
    }

    func testModelMenuName() {
        let row = ParamRowMenu(label: "Model", options: ["Qwen", "Gemma"], selection: .constant("Qwen"))
        check(row, row.label, roles: [.popUpButton])
    }
}
