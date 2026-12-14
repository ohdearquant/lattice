import XCTest
@testable import Lattice

final class CommandBarTests: XCTestCase {
    private let commands = CommandSpec.latticeDefaults

    func testDownOnNoMatchesThenCorrectToOneMatch() {
        var input = CommandInput()
        input.text = "trainx"
        let empty = input.matches(in: commands)
        XCTAssertTrue(empty.isEmpty)
        input.move(by: 1, in: empty)
        XCTAssertNil(input.row(in: empty))
        XCTAssertFalse(input.submit(in: empty) { _, _ in XCTFail("Ran with no matches") })

        input.text = "train"
        let one = input.matches(in: commands)
        XCTAssertEqual(one.map(\.title), ["train"])
        // Check the index before subscripting so the old -1 reports a test failure.
        XCTAssertEqual(input.row(in: one), 0, "Down on no matches must not leave a negative row")
    }

    func testDownThenNarrowAndSubmitHighlightedCommand() {
        var input = CommandInput()
        input.move(by: 1, in: commands)
        XCTAssertEqual(input.row(in: commands), 1)
        input.text = "e"
        let matches = input.matches(in: commands)
        XCTAssertEqual(matches.map(\.title), ["serve", "quantize", "inspect", "embed", "get models"])
        XCTAssertEqual(input.row(in: matches), 0)
        XCTAssertEqual(input.active(in: matches)?.title, "serve")
        XCTAssertTrue(input.submit(in: matches) { title, args in
            XCTAssertEqual(title, "serve")
            XCTAssertEqual(args, ["<model>"])
        })

        input.move(by: 1, in: matches)
        XCTAssertEqual(input.active(in: matches)?.title, "quantize")
        input.text = "e model"
        XCTAssertEqual(input.row(in: matches), 1)
        XCTAssertEqual(input.active(in: matches)?.title, "quantize")
        XCTAssertTrue(input.submit(in: matches) { title, args in
            XCTAssertEqual(title, "quantize")
            XCTAssertEqual(args, ["model"])
        })
        input.text = "e"
        XCTAssertEqual(input.row(in: matches), 1)

        input.text = "em BGE"
        let one = input.matches(in: commands)
        XCTAssertEqual(input.selectedCommandIndex, 0)
        XCTAssertEqual(input.row(in: one), 0)
        XCTAssertTrue(input.submit(in: one) { title, args in
            XCTAssertEqual(title, "embed")
            XCTAssertEqual(args, ["BGE"])
        })
    }

    func testChangingTheCommandTokenAfterDownResetsSelection() {
        var input = CommandInput()
        input.text = "e"
        let rows = input.matches(in: commands)
        input.move(by: 1, in: rows)
        XCTAssertEqual(input.row(in: rows), 1)
        input.text = "em"
        let one = input.matches(in: commands)
        XCTAssertEqual(input.selectedCommandIndex, 0)
        XCTAssertEqual(input.active(in: one)?.title, "embed")
    }

    func testArrowsStopAtEdgesAndReadIsBounded() {
        var input = CommandInput()
        input.move(by: -1, in: commands)
        XCTAssertEqual(input.selectedCommandIndex, 0)
        input.move(by: 1, in: [])
        XCTAssertEqual(input.selectedCommandIndex, 0)
        input.move(by: -1, in: [])
        XCTAssertEqual(input.selectedCommandIndex, 0)
        input.selectedCommandIndex = commands.count - 1
        input.move(by: 1, in: commands)
        XCTAssertEqual(input.selectedCommandIndex, commands.count - 1)
        input.move(by: -1, in: commands)
        XCTAssertEqual(input.row(in: commands), commands.count - 2)
        input.selectedCommandIndex = Int.max
        XCTAssertEqual(input.row(in: commands), commands.count - 1)
        input.selectedCommandIndex = Int.min
        XCTAssertEqual(input.row(in: commands), 0)
    }

    func testEveryCommandWithZeroOneAndExtraArguments() {
        XCTAssertEqual(commands.map(\.title), [
            "chat", "serve", "quantize", "train", "inspect", "embed", "get models", "stop",
        ])
        let samples: [[String]] = [[], ["BGE"], ["MiniLM", "q4", "Extra"]]
        for command in commands {
            let key = command.title.prefix { $0 != " " }.uppercased()
            for typed in samples {
                var input = CommandInput()
                input.text = "  \(key)  " + typed.joined(separator: "   ") + "  "
                let rows = input.matches(in: commands)
                XCTAssertEqual(rows, [command])
                var result: (String, [String])?
                XCTAssertTrue(input.submit(in: rows) { result = ($0, $1) })
                XCTAssertEqual(result?.0, command.title, input.text)
                XCTAssertEqual(result?.1, typed.isEmpty ? command.args : typed, input.text)
            }
        }
    }

    func testTypedArgumentReplacesOnlyItsPosition() {
        var input = CommandInput()
        input.text = "train custom"
        let rows = [CommandSpec(title: "train", args: ["base", "r8"])]
        XCTAssertTrue(input.submit(in: rows) { title, args in
            XCTAssertEqual(title, "train")
            XCTAssertEqual(args, ["custom", "r8"])
        })
    }
}
