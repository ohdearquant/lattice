import XCTest
@testable import Lattice

final class TrainReadoutTests: XCTestCase {
    func testSelectionFollowsTheLatestStepOnceItLeavesTheWindow() {
        var points = (0..<512).map { TrainPoint(step: $0, loss: Double($0)) }
        XCTAssertEqual(TrainTab.readout(points, selected: nil).step, nil)
        XCTAssertEqual(TrainTab.readout(points, selected: nil).point?.step, 511)

        let held = TrainTab.readout(points, selected: 3)
        XCTAssertEqual(held.step, 3)
        XCTAssertEqual(held.point?.step, 3)

        for step in 512..<516 {
            points.append(TrainPoint(step: step, loss: Double(step)))
            points.removeFirst()
        }
        XCTAssertEqual(points.first?.step, 4)
        let dropped = TrainTab.readout(points, selected: 3)
        XCTAssertNil(dropped.step)
        XCTAssertEqual(dropped.point?.step, 515)
        XCTAssertEqual(TrainTab.readout(points, selected: 4).step, 4)
        XCTAssertNil(TrainTab.readout([], selected: 3).point)
    }
}
