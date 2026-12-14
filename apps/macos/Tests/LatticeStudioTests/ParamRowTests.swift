import AppKit
import SwiftUI
import XCTest
@testable import Lattice

@MainActor final class ParamRowTests: XCTestCase {
    private func check(_ row: some View, _ name: String, roles: [NSAccessibility.Role],
                       file: StaticString = #filePath, line: UInt = #line) async throws {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 480, height: 64),
                              styleMask: .titled, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        defer { window.close() }
        let host = NSHostingView(rootView: row)
        window.contentView = host
        window.center()
        window.orderFrontRegardless()

        var tree: [String] = []
        var names: [String?] = []
        for _ in 0..<40 {
            try await Task.sleep(for: .milliseconds(25))
            host.layoutSubtreeIfNeeded()
            window.displayIfNeeded()
            tree.removeAll()
            names.removeAll()
            var pending = NSAccessibility.unignoredChildren(from: window.accessibilityChildren() ?? [])
            pending.append(host)
            var seen = Set<ObjectIdentifier>()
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
                pending += NSAccessibility.unignoredChildren(from: node.accessibilityChildren() ?? [])
            }
            if !names.isEmpty { break }
        }
        print("ParamRow \(name), visible=\(window.isVisible), tree=\(tree)")
        XCTAssertEqual(names, [name], "Expected \(roles) in \(tree)", file: file, line: line)
    }

    func testTemperatureFieldName() async throws {
        let row = ParamRowField(label: "Temperature", text: .constant(""), placeholder: "0.7")
        try await check(row, row.label, roles: [.textField])
    }

    private var budget: ParamRowStepper {
        ParamRowStepper(label: "Token budget", value: .constant(1024), range: 0...8192, step: 128)
    }

    func testTokenBudgetFieldName() async throws {
        try await check(budget, budget.label, roles: [.textField])
    }

    func testTokenBudgetStepperName() async throws {
        try await check(budget, budget.label, roles: [.incrementor])
    }

    func testBackendPickerName() async throws {
        let row = ParamRowPicker(label: "Backend", options: ["CPU bf16", "GPU Metal"],
                                 selection: .constant("GPU Metal"))
        try await check(row, row.label, roles: [.radioGroup, .tabGroup])
    }

    func testModelMenuName() async throws {
        let row = ParamRowMenu(label: "Model", options: ["Qwen", "Gemma"], selection: .constant("Qwen"))
        try await check(row, row.label, roles: [.popUpButton])
    }
}
