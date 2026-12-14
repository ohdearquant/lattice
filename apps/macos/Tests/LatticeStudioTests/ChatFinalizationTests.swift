import XCTest
@testable import Lattice

final class ChatFinalizationTests: XCTestCase {

    // MARK: - finalize: prefill-aware (the history-poisoning fix)

    /// Thinking-on prefills "<think>\n" into the PROMPT, so a truncated reasoning stream is
    /// tagless in genText. It must be treated as unfinished reasoning, NOT the answer — an empty
    /// response is the signal that renderChatML skips this turn from history (history gates on a
    /// non-empty responseText). This is the exact regression fixed in PR #428.
    func testThinkingOnTruncatedTaglessReasoningIsNotAnswer() {
        let (thinking, response) = ChatFinalization.finalize(
            "partial reasoning", prefilledOpenThink: true)
        XCTAssertEqual(thinking, "partial reasoning")
        XCTAssertEqual(response, "", "tagless reasoning must not become the answer (history poisoning)")
    }

    /// Thinking-on, complete stream: model emits reasoning then closes with </think> before the
    /// answer. No leading <think> in genText (it was prefilled into the prompt), so the splitter
    /// keys on </think> alone.
    func testThinkingOnCompleteSplitsOnCloseTag() {
        let (thinking, response) = ChatFinalization.finalize(
            "reasoning here</think>the answer", prefilledOpenThink: true)
        XCTAssertEqual(thinking, "reasoning here")
        XCTAssertEqual(response, "the answer")
    }

    /// Thinking-on, closed reasoning but no answer text after </think> (max tokens / stop right
    /// at the boundary). Reasoning is kept; response empty so the turn is skipped from history.
    func testThinkingOnClosedButEmptyAnswer() {
        let (thinking, response) = ChatFinalization.finalize(
            "reasoning here</think>", prefilledOpenThink: true)
        XCTAssertEqual(thinking, "reasoning here")
        XCTAssertEqual(response, "")
    }

    /// Thinking-off: prompt prefills a CLOSED empty block, model answers directly with no tags.
    /// The raw stream IS the answer (prefilledOpenThink is false on this path).
    func testThinkingOffTaglessIsAnswer() {
        let (thinking, response) = ChatFinalization.finalize(
            "the direct answer", prefilledOpenThink: false)
        XCTAssertEqual(thinking, "")
        XCTAssertEqual(response, "the direct answer")
    }

    /// In-stream open <think> that never closes (model re-emitted the tag and was truncated):
    /// everything after the open tag is reasoning, response empty — regardless of prefill flag.
    func testInStreamOpenTagNeverClosedIsReasoning() {
        let (thinking, response) = ChatFinalization.finalize(
            "<think>\nstill reasoning", prefilledOpenThink: false)
        XCTAssertEqual(thinking, "still reasoning")
        XCTAssertEqual(response, "")
    }

    // MARK: - split: pure tag splitter

    func testSplitClosedBlock() {
        let (thinking, response) = ChatFinalization.split("<think>reasons</think>answer")
        XCTAssertEqual(thinking, "reasons")
        XCTAssertEqual(response, "answer")
    }

    func testSplitNoTags() {
        let (thinking, response) = ChatFinalization.split("just text")
        XCTAssertEqual(thinking, "")
        XCTAssertEqual(response, "just text")
    }

    private func checkLivePrefix(_ raw: String) {
        let closed = raw.components(separatedBy: "</think>")
        let opened = closed[0].components(separatedBy: "<think>")
        let body = opened.dropFirst(opened.count > 1 ? 1 : 0).joined(separator: "<think>")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let answer = closed.dropFirst().joined(separator: "</think>").trimmingCharacters(in: .whitespacesAndNewlines)
        for prefill in [false, true] {
            let marked = prefill || closed.count > 1 || opened.count > 1
            let live = ChatFinalization.finalize(raw, prefilledOpenThink: prefill)
            XCTAssertEqual(live.thinking, marked ? body : "", raw)
            XCTAssertEqual(live.response, marked ? answer : body, raw)
        }
    }

    @MainActor
    func testEveryUTF8SplitCountsTheClosingTokenOnce() {
        let store = AppStore(restoringSession: false)
        let cases = [
            ("", "", "", "", ""),
            (" hello ", "", "hello", "hello", ""),
            ("<think>open", "open", "", "open", ""),
            (" prefix<think>still ", "still", "", "still", ""),
            ("  A</think> B", "A", "B", "A", "B"),
            ("early</think><think>late", "early", "<think>late", "early", "<think>late"),
            ("</think> ", "", "", "", ""),
            ("<think>one<think>two</think>3", "one<think>two", "3", "one<think>two", "3"),
            ("✈️\n<think> 🧑🏽‍💻€e\u{301} </think> OK", "🧑🏽‍💻€e\u{301}", "OK", "🧑🏽‍💻€e\u{301}", "OK"),
            ("A💡</think>B <think>C</think> D", "A💡", "B <think>C</think> D", "A💡", "B <think>C</think> D"),
            ("partial</thin", "", "partial</thin", "partial</thin", ""),
            ("🤟🏽</thi\nnk>", "", "🤟🏽</thi\nnk>", "🤟🏽</thi\nnk>", "")
        ]
        for (raw, thinking, answer, prefillThinking, prefillAnswer) in cases {
            let bytes = Array(raw.utf8)
            var tested = 0
            for cut in 0...bytes.count {
                guard let first = String(bytes: bytes[..<cut], encoding: .utf8),
                      let last = String(bytes: bytes[cut...], encoding: .utf8) else { continue }
                tested += 1
                let run = LiveRun(kind: .chat, modelName: "fixture")
                var counted = 0
                for delta in [first, "", last] {
                    if !run.genText.contains("</think>") && !delta.isEmpty { counted += 1 }
                    store.consume(.genToken(.init(token: delta)), into: run)
                    checkLivePrefix(run.genText)
                    XCTAssertEqual(run.sawThinkClose, run.genText.contains("</think>"), "byte \(cut) of \(raw)")
                    XCTAssertEqual(run.genReasoningTokens, counted)
                }
                let live = ChatFinalization.split(run.genText)
                XCTAssertEqual(live.thinking, thinking)
                XCTAssertEqual(live.response, answer)
                store.consume(.genToken(.init(token: "", done: true)), into: run)
                XCTAssertEqual(run.genText, raw)
                XCTAssertEqual(run.genReasoningTokens, counted)
                let completed = ChatFinalization.finalize(run.genText, prefilledOpenThink: true)
                XCTAssertEqual(completed.thinking, prefillThinking)
                XCTAssertEqual(completed.response, prefillAnswer)
            }
            XCTAssertEqual(tested, raw.unicodeScalars.count + 1)
        }
    }

    @MainActor
    func testLongPrefixAndLateTokenAfterDone() {
        let store = AppStore(restoringSession: false)
        let run = LiveRun(kind: .chat, modelName: "fixture")
        let prefix = String(repeating: "€", count: 8192)
        store.consume(.genToken(.init(token: prefix + "</think")), into: run)
        XCTAssertFalse(run.sawThinkClose)
        XCTAssertEqual(ChatFinalization.finalize(run.genText, prefilledOpenThink: true).response, "")
        store.consume(.genToken(.init(token: "> answer <think>", done: true)), into: run)
        XCTAssertTrue(run.genDone)
        XCTAssertFalse(run.sawThinkClose)
        XCTAssertEqual(run.genReasoningTokens, 1)
        store.consume(.genToken(.init(token: " late")), into: run)
        XCTAssertTrue(run.sawThinkClose)
        XCTAssertEqual(run.genReasoningTokens, 2)
        store.consume(.genToken(.init(token: "</think>")), into: run)
        XCTAssertEqual(run.genReasoningTokens, 2)
        let parsed = ChatFinalization.split(run.genText)
        XCTAssertEqual(parsed.thinking, prefix)
        XCTAssertEqual(parsed.response, "answer <think> late</think>")
    }
}
