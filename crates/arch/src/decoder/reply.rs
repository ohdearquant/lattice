//! One chat reply: a session run by the driver, with its generated tokens split into the text and
//! the reasoning.

use std::cell::RefCell;

use super::driver::{self, DriverTrace};
use super::{Cancellation, DecoderSession, SessionRequest, TextDecoder, TextStream};
use crate::error::InferenceError;
use crate::generation::GenerateOutput;

/// The field of a reply that a generated token belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyField {
    /// The model's reasoning before or between parts of its answer.
    Reasoning,
    /// The answer.
    Content,
}

/// A reply from [`generate_reply`].
#[non_exhaustive]
pub struct Reply {
    /// The generation output. `text` holds the content only; the token ids, the counts and the
    /// stop reason cover every generated token.
    pub output: GenerateOutput,
    /// The reasoning, joined with no separator. Empty when the reply has none.
    pub reasoning: String,
    /// Predictions the driver opened and consumed.
    pub trace: DriverTrace,
}

/// Generates a reply to `request` on `session`, which was opened for that request.
///
/// `field` is called once per generated token, in order, and names the field the token belongs
/// to; a token it gives `None`, such as a marker, is in neither text. Each field is decoded by a
/// stream of its own, so a character never joins bytes of both. `on_content` receives each piece
/// of content and `on_reasoning` each piece of reasoning as soon as it is decoded, never an empty
/// piece. Either returning `false`, or `should_cancel` returning `true`, ends generation with
/// [`crate::stop_reason::StopReason::Interrupt`] before the next decode step.
///
/// # Errors
///
/// Those of [`driver::run_into`].
pub fn generate_reply(
    session: &mut dyn DecoderSession,
    request: &SessionRequest,
    text: &dyn TextDecoder,
    mut field: impl FnMut(u32) -> Option<ReplyField>,
    mut on_content: impl FnMut(&str) -> bool,
    mut on_reasoning: impl FnMut(&str) -> bool,
    mut should_cancel: impl FnMut() -> bool,
) -> Result<Reply, InferenceError> {
    let reasoning = RefCell::new(Reasoning {
        stream: text.stream(),
        text: String::new(),
        open: false,
        stop: false,
    });
    let polled = RefCell::new(|| reasoning.borrow().stop || should_cancel());
    let stream = RefCell::new(text.stream());
    let mut content = String::new();
    let mut token_logprob_end_offsets = Vec::new();
    let result = driver::run_into(
        session,
        request,
        true,
        &Polled(&polled),
        |_| {},
        |id, out| {
            let field = field(id);
            reasoning.borrow_mut().push(
                id,
                field == Some(ReplyField::Reasoning),
                &mut on_reasoning,
            );
            if field == Some(ReplyField::Content) {
                stream.borrow_mut().push_into(id, out);
            }
        },
        &mut content,
        &mut token_logprob_end_offsets,
        |piece, _| piece.is_empty() || on_content(piece),
        || {},
        || stream.borrow_mut().finish(),
    )?;
    let mut reasoning = reasoning.into_inner();
    reasoning.close(&mut on_reasoning);
    Ok(Reply {
        output: GenerateOutput {
            text: content,
            generated_tokens: result.generated_ids.len(),
            token_ids: result.generated_ids,
            prompt_tokens: request.prompt_ids().len(),
            stopped: result.stopped,
            stop_reason: Some(result.stop_reason),
            token_logprobs: result.token_logprobs,
        },
        reasoning: reasoning.text,
        trace: result.trace,
    })
}

/// Adapts a polled `FnMut() -> bool` to [`Cancellation`], whose blanket implementation covers
/// only `Fn` closures.
struct Polled<'a, F: FnMut() -> bool>(&'a RefCell<F>);

impl<F: FnMut() -> bool> Cancellation for Polled<'_, F> {
    fn is_cancelled(&self) -> bool {
        (self.0.borrow_mut())()
    }
}

/// The reasoning of a reply as it is generated.
struct Reasoning<'t> {
    stream: Box<dyn TextStream + 't>,
    text: String,
    /// The last token was a reasoning token, so the stream may hold the start of a character.
    open: bool,
    /// The sink declined a piece; generation stops before the next decode step.
    stop: bool,
}

impl Reasoning<'_> {
    /// Takes the next generated id. A reasoning id is decoded and its text passed to `sink`.
    /// The first id after reasoning flushes the stream, so its last character reaches `sink`
    /// before anything generated after it.
    fn push(&mut self, id: u32, reasoning: bool, sink: &mut impl FnMut(&str) -> bool) {
        if reasoning {
            let start = self.text.len();
            self.stream.push_into(id, &mut self.text);
            self.open = true;
            self.emit(start, sink);
        } else {
            self.close(sink);
        }
    }

    /// Flushes the bytes the stream holds back at the end of a run of reasoning tokens.
    fn close(&mut self, sink: &mut impl FnMut(&str) -> bool) {
        if self.open {
            let start = self.text.len();
            let tail = self.stream.finish();
            self.text.push_str(&tail);
            self.open = false;
            self.emit(start, sink);
        }
    }

    fn emit(&mut self, start: usize, sink: &mut impl FnMut(&str) -> bool) {
        if self.text.len() > start && !sink(&self.text[start..]) {
            self.stop = true;
        }
    }
}
