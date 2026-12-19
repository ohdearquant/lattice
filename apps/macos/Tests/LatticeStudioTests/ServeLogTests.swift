import XCTest
@testable import Lattice

final class ServeLogTests: XCTestCase {
    private func entry(_ route: String, status: Int = 200, tokens: Int? = nil, prompt: Int? = nil) -> ServeLogEntry {
        ServeLogEntry(id: UUID(), clock: "00:00:00", method: "POST", route: route, status: status,
                      tokens: tokens, promptTokens: prompt, durMs: 1, stream: false)
    }

    func testEmbeddingsRowsShowTheirInputTokens() {
        let embed = entry("/v1/embeddings", prompt: 42)
        XCTAssertEqual(embed.tokenText, "42")
        XCTAssertEqual(embed.tokenAccessibilityLabel, "42 input tokens")
        XCTAssertEqual(entry("/v1/embeddings", prompt: 1).tokenAccessibilityLabel, "1 input token")
        for refused in [400, 415, 500, 503] {
            let row = entry("/v1/embeddings", status: refused, prompt: 42)
            XCTAssertEqual(row.tokenText, "\u{2014}")
            XCTAssertEqual(row.tokenAccessibilityLabel, "No token count")
        }
        XCTAssertEqual(entry("/v1/embeddings").tokenText, "\u{2014}")
    }

    func testRepliesKeepTheirOutputTokensAndOtherRoutesKeepTheDash() {
        let chat = entry("/v1/chat/completions", tokens: 926, prompt: 38)
        XCTAssertEqual(chat.tokenText, "926")
        XCTAssertEqual(chat.tokenAccessibilityLabel, "926 output tokens")
        XCTAssertEqual(entry("/v1/messages", tokens: 5, prompt: 9).tokenText, "5")
        XCTAssertEqual(entry("/v1/chat/completions", prompt: 38).tokenText, "\u{2014}")
        XCTAssertEqual(entry("/v1/models", prompt: 3).tokenText, "\u{2014}")
        XCTAssertEqual(entry("/health").tokenAccessibilityLabel, "No token count")
    }

    func testRequestEventsCarryTheInputCount() {
        let embed = #"@@lattice {"ev":"http_request","method":"POST","route":"/v1/embeddings","status":200,"tokens":null,"prompt_tokens":17,"dur_ms":3.5,"stream":false}"#
        guard case .httpRequest(let request)? = LatticeEventParser.parse(line: embed) else {
            return XCTFail("an embeddings request event did not decode")
        }
        XCTAssertEqual(request.prompt_tokens, 17)
        XCTAssertNil(request.tokens)
        let health = #"@@lattice {"ev":"http_request","method":"GET","route":"/health","status":200,"tokens":null,"dur_ms":0.2,"stream":false}"#
        guard case .httpRequest(let probe)? = LatticeEventParser.parse(line: health) else {
            return XCTFail("a request event without an input count did not decode")
        }
        XCTAssertNil(probe.prompt_tokens)
    }
}
