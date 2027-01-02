//! [`ScoresSession`] and [`generate_reply`] on a decoder whose tokens are written down in advance.

use std::cell::Cell;

use super::*;
use crate::stop_reason::StopReason;

const VOCAB: usize = 8;
const PROMPT: [u32; 5] = [7, 6, 7, 6, 7];
/// Ends a reply.
const EOS: u32 = 0;
/// Switches a reply from its reasoning to its content, and is in neither.
const SWITCH: u32 = 1;

/// Gives the highest score to `script[n]` after `n` tokens past the prompt, and fails on the call
/// numbered `fail_at`.
struct Scripted<'a> {
    script: &'a [u32],
    evaluated: Vec<u32>,
    calls: usize,
    fail_at: Option<usize>,
}

impl<'a> Scripted<'a> {
    fn new(script: &'a [u32]) -> Self {
        Self {
            script,
            evaluated: Vec::new(),
            calls: 0,
            fail_at: None,
        }
    }
}

impl TokenScores for Scripted<'_> {
    fn run(&mut self, tokens: &[u32]) -> Result<Vec<f32>, InferenceError> {
        assert!(!tokens.is_empty());
        self.calls += 1;
        if self.fail_at == Some(self.calls) {
            return Err(InferenceError::Inference("scripted failure".into()));
        }
        self.evaluated.extend(tokens);
        let mut scores = vec![0.0; VOCAB];
        let generated = self.evaluated.len().saturating_sub(PROMPT.len());
        scores[self.script[generated.min(self.script.len() - 1)] as usize] = 9.0;
        Ok(scores)
    }
}

fn request(max_new_tokens: usize) -> SessionRequest {
    let config = GenerateConfig {
        max_new_tokens,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: Vec::new(),
        enable_thinking: false,
        seed: Some(7),
        ..GenerateConfig::default()
    };
    SessionRequest::new(PROMPT.to_vec(), config, EOS)
}

fn assert_invalid(result: Result<impl Sized, InferenceError>, expected: &str) {
    match result {
        Err(InferenceError::InvalidInput(message)) => {
            assert!(message.contains(expected), "{message}")
        }
        Err(other) => panic!("expected InvalidInput containing {expected:?}, got {other}"),
        Ok(_) => panic!("expected InvalidInput containing {expected:?}, got success"),
    }
}

#[test]
fn a_cancellation_between_prefill_chunks_breaks_the_session() {
    let request = request(4);
    let selection = SelectionRequest::new(request.config(), &PROMPT);
    let mut session = ScoresSession::new(Scripted::new(&[5]), &request, 2).expect("session");
    // Polled before the prefill, then before the second and third of the three chunks.
    let polls = Cell::new(0);
    let cancel_at_third_poll = || {
        polls.set(polls.get() + 1);
        polls.get() >= 3
    };
    assert_eq!(
        session
            .prefill_interruptible(&cancel_at_third_poll)
            .expect("an interrupted prefill is not an error"),
        None
    );
    assert_eq!(polls.get(), 3);
    assert_eq!(session.position(), 4);
    assert_invalid(session.select(&selection), "broken");
    assert_invalid(session.prefill(&|| false), "broken");
    session
        .finish(FinishDisposition::Poisoned)
        .expect("a broken session finishes");

    let mut session = ScoresSession::new(Scripted::new(&[5]), &request, 2).expect("session");
    assert!(matches!(
        session.prefill(&|| true),
        Err(InferenceError::Inference(message)) if message.contains("before prefill")
    ));
    assert_eq!(session.position(), 0);
    session
        .prefill(&|| false)
        .expect("a cancellation before the first chunk changes nothing");
}

#[test]
fn a_failed_evaluation_is_an_error_and_breaks_the_session() {
    let request = request(4);
    let mut decoder = Scripted::new(&[5]);
    decoder.fail_at = Some(2);
    let mut session = ScoresSession::new(decoder, &request, 2).expect("session");
    assert!(matches!(
        session.prefill_interruptible(&|| false),
        Err(InferenceError::Inference(message)) if message == "scripted failure"
    ));
    assert_invalid(
        session.select(&SelectionRequest::new(request.config(), &PROMPT)),
        "broken",
    );
}

#[test]
fn the_session_refuses_calls_out_of_order_and_after_finish() {
    let request = request(4);
    let selection = SelectionRequest::new(request.config(), &PROMPT);
    let mut session = ScoresSession::new(Scripted::new(&[5, 4]), &request, 64).expect("session");

    assert_invalid(session.select(&selection), "not prefilled");
    session.prefill(&|| false).expect("prefill");
    assert_invalid(session.prefill(&|| false), "prefill is out of order");

    let SelectOutcome::Candidate(first) = session.select(&selection).expect("select") else {
        panic!("selection without a grammar yields a candidate");
    };
    assert_eq!(first.candidate_id, 5);
    let top = MetadataRequest::with_top_logprobs(2);
    assert_invalid(
        session.metadata(first.prediction, 5, &MetadataRequest::disabled()),
        "disabled",
    );
    let metadata = session
        .metadata(first.prediction, 5, &top)
        .expect("metadata");
    assert_eq!(metadata.final_token_id, 5);
    assert_invalid(
        session.metadata(first.prediction, VOCAB as u32, &top),
        "outside the vocabulary",
    );

    let accepted = AcceptedToken::new(5, first.prediction);
    assert_invalid(
        session.decode(&AcceptedToken::new(VOCAB as u32, first.prediction), &|| {
            false
        }),
        "outside the vocabulary",
    );
    assert!(matches!(
        session.decode(&accepted, &|| true),
        Err(InferenceError::Inference(message)) if message.contains("before decode")
    ));
    assert_eq!(session.position(), PROMPT.len());
    let stamp = session
        .decode(&accepted, &|| false)
        .expect("the refusals left the prediction live");
    assert_eq!(stamp.evaluated_len, PROMPT.len() + 1);
    assert!(
        session.decode(&accepted, &|| false).is_err(),
        "a consumed prediction is refused"
    );
    assert_eq!(session.position(), PROMPT.len() + 1);

    let mask = |_: &mut [f32]| -> Result<(), InferenceError> { Ok(()) };
    assert_invalid(
        session.select(&selection.with_grammar_mask(&mask)),
        "grammar",
    );

    session.finish(FinishDisposition::Reusable).expect("finish");
    assert_invalid(session.finish(FinishDisposition::Reusable), "finished");
    assert_invalid(session.select(&selection), "finished");
    assert_invalid(session.prefill(&|| false), "finished");
}

/// Ids 2 and 3 are the letters `a` and `b`; ids 4 and 5 are the two bytes of `é`.
struct Bytes;

struct ByteStream(Vec<u8>);

fn byte(id: u32) -> u8 {
    match id {
        2 => b'a',
        3 => b'b',
        4 => 0xC3,
        5 => 0xA9,
        _ => panic!("token {id} has no text"),
    }
}

impl TextDecoder for Bytes {
    fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().map(|&id| byte(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn stream(&self) -> Box<dyn TextStream + '_> {
        Box::new(ByteStream(Vec::new()))
    }
}

impl TextStream for ByteStream {
    fn push_into(&mut self, id: u32, out: &mut String) {
        self.0.push(byte(id));
        if let Ok(text) = std::str::from_utf8(&self.0) {
            out.push_str(text);
            self.0.clear();
        }
    }

    fn finish(&mut self) -> String {
        let tail = String::from_utf8_lossy(&self.0).into_owned();
        self.0.clear();
        tail
    }
}

/// The pieces a reply passed, in order: `(is_reasoning, piece)`.
type Pieces = Vec<(bool, String)>;

fn reply(script: &[u32], max_new_tokens: usize, stop_after: Option<usize>) -> (Reply, Pieces) {
    let request = request(max_new_tokens);
    let mut session = ScoresSession::new(Scripted::new(script), &request, 2).expect("session");
    let pieces = std::cell::RefCell::new(Pieces::new());
    let take = |reasoning: bool, piece: &str| {
        let mut pieces = pieces.borrow_mut();
        pieces.push((reasoning, piece.to_owned()));
        stop_after != Some(pieces.len())
    };
    let mut field = ReplyField::Reasoning;
    let reply = generate_reply(
        &mut session,
        &request,
        &Bytes,
        |id| {
            if id == SWITCH {
                field = ReplyField::Content;
                return None;
            }
            Some(field)
        },
        |piece| take(false, piece),
        |piece| take(true, piece),
        || false,
    )
    .expect("reply");
    (reply, pieces.into_inner())
}

fn pieces(expected: &[(bool, &str)]) -> Pieces {
    expected
        .iter()
        .map(|&(reasoning, piece)| (reasoning, piece.to_owned()))
        .collect()
}

#[test]
fn a_reply_passes_its_reasoning_and_then_its_content_each_to_its_own_sink() {
    // The reasoning ends with the first byte of a character, and the content starts with the
    // second: the two never join, and the reasoning is whole before any content.
    let (reply, passed) = reply(&[2, 4, SWITCH, 5, 3, 4, 5, EOS], 32, None);
    assert_eq!(reply.reasoning, "a\u{fffd}");
    assert_eq!(reply.output.token_ids, [2, 4, SWITCH, 5, 3, 4, 5]);
    assert_eq!(reply.output.generated_tokens, 7);
    assert_eq!(reply.output.prompt_tokens, PROMPT.len());
    assert_eq!(reply.output.stop_reason, Some(StopReason::Eos));
    assert_eq!(reply.output.text, "\u{fffd}b\u{e9}");
    assert_eq!(passed[..2], pieces(&[(true, "a"), (true, "\u{fffd}")]));
    assert!(passed[2..].iter().all(|(reasoning, _)| !reasoning));
    let content: String = passed[2..]
        .iter()
        .map(|(_, piece)| piece.as_str())
        .collect();
    assert_eq!(content, reply.output.text);
}

#[test]
fn a_reply_that_reaches_its_limit_inside_its_reasoning_has_no_text() {
    let (reply, passed) = reply(&[2, 3, 4], 3, None);
    assert_eq!(reply.output.stop_reason, Some(StopReason::Length));
    assert_eq!(reply.output.text, "");
    assert_eq!(reply.reasoning, "ab\u{fffd}");
    assert_eq!(
        passed,
        pieces(&[(true, "a"), (true, "b"), (true, "\u{fffd}")])
    );
}

#[test]
fn either_sink_ends_the_reply() {
    let script = [2, 3, SWITCH, 2, 3, 2, EOS];
    let (reply, passed) = reply(&script, 32, Some(1));
    assert_eq!(reply.output.stop_reason, Some(StopReason::Interrupt));
    assert_eq!(passed, pieces(&[(true, "a")]));

    let (reply, passed) = self::reply(&script, 32, Some(3));
    assert_eq!(reply.output.stop_reason, Some(StopReason::Interrupt));
    assert_eq!(passed, pieces(&[(true, "a"), (true, "b"), (false, "a")]));
}

#[test]
fn a_reply_of_no_tokens_evaluates_nothing() {
    let (reply, passed) = reply(&[2], 0, None);
    assert_eq!(reply.output.stop_reason, Some(StopReason::Length));
    assert!(reply.output.token_ids.is_empty());
    assert_eq!(reply.trace.opened, 0);
    assert!(passed.is_empty());
}
