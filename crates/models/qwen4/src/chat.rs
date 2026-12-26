//! The Qwen4 conversation format: messages and tools to prompt pieces, and pieces to token ids.
//!
//! The format is a list of pieces and not one string. Only the format itself writes a
//! [`ControlToken`]. Everything a message or a tool carries is a [`Piece::Text`], so the spelling
//! of a control token inside a message is encoded as the characters it is made of. Every text piece
//! is encoded alone, because joining two pieces can change the ids where they meet.

use std::collections::HashMap;

use lattice_inference_core::InferenceError;
use lattice_tokenizer::bpe::BpeTokenizer;
use serde_json::value::RawValue;

use crate::json::{self, Members};

/// How long the model is asked to reason before it answers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// The longest reasoning.
    XHigh,
    /// The level of a request that names none.
    #[default]
    High,
    /// Short reasoning.
    Low,
    /// No reasoning: the prompt closes the reasoning block it opens.
    Off,
}

impl ReasoningEffort {
    /// The effort of a request that can switch reasoning on or off, name a level, or do both.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidInput`] when the switch and the level contradict each
    /// other.
    pub fn from_request(
        enabled: Option<bool>,
        level: Option<Self>,
    ) -> Result<Self, InferenceError> {
        match (enabled, level) {
            (None | Some(true), None) => Ok(Self::High),
            (Some(false), None) => Ok(Self::Off),
            (Some(enabled), Some(level)) if enabled == (level == Self::Off) => {
                Err(InferenceError::InvalidInput(format!(
                    "reasoning is switched {} but its effort is {}",
                    if enabled { "on" } else { "off" },
                    level.name()
                )))
            }
            (_, Some(level)) => Ok(level),
        }
    }

    /// The level as the prompt and a request spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

/// One part of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentPart<'a> {
    /// Text, encoded as ordinary text.
    Text(&'a str),
    /// The place of an image.
    Image,
    /// The place of a video.
    Video,
}

/// A function call an earlier assistant turn made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolCall<'a> {
    /// The id a tool result refers to.
    pub id: Option<&'a str>,
    /// The function's name.
    pub name: &'a str,
    /// The arguments as JSON text: an object, a list of objects, or nothing.
    pub arguments: &'a str,
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message<'a> {
    /// Instructions from the application.
    System(Vec<ContentPart<'a>>),
    /// A turn of the user.
    User(Vec<ContentPart<'a>>),
    /// An earlier turn of the model.
    Assistant {
        /// The text inside the reasoning block, without its delimiters.
        reasoning: &'a str,
        /// The answer.
        content: Vec<ContentPart<'a>>,
        /// The calls that follow the answer.
        tool_calls: Vec<ToolCall<'a>>,
    },
    /// The result of a function call.
    Tool {
        /// The id of the call this answers.
        call_id: Option<&'a str>,
        /// The result.
        content: Vec<ContentPart<'a>>,
    },
}

/// How a conversation is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatOptions {
    /// The effort the first system turn asks for.
    pub effort: ReasoningEffort,
    /// Keep the reasoning of assistant turns before the last user turn. Without it those turns
    /// have an empty reasoning block.
    pub keep_past_reasoning: bool,
    /// End with an open assistant turn for the model to continue.
    pub open_answer: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            effort: ReasoningEffort::default(),
            keep_past_reasoning: true,
            open_answer: true,
        }
    }
}

/// A token only the format writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlToken {
    /// Opens a turn.
    TurnOpen,
    /// Closes a turn.
    TurnClose,
    /// Opens a reasoning block.
    ReasoningOpen,
    /// Closes a reasoning block.
    ReasoningClose,
    /// Opens a function call.
    CallOpen,
    /// Closes a function call.
    CallClose,
    /// Opens an image or a video.
    VisionOpen,
    /// Closes an image or a video.
    VisionClose,
    /// Stands for the features of an image.
    Image,
    /// Stands for the features of a video.
    Video,
}

impl ControlToken {
    /// The token as the vocabulary spells it.
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::TurnOpen => "<|im_start|>",
            Self::TurnClose => "<|im_end|>",
            Self::ReasoningOpen => "<think>",
            Self::ReasoningClose => "</think>",
            Self::CallOpen => "<tool_call>",
            Self::CallClose => "</tool_call>",
            Self::VisionOpen => "<|vision_start|>",
            Self::VisionClose => "<|vision_end|>",
            Self::Image => "<|image_pad|>",
            Self::Video => "<|video_pad|>",
        }
    }
}

/// One piece of a rendered conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// A token of the format.
    Control(ControlToken),
    /// Text that is encoded alone and matches no control token.
    Text(String),
}

/// The conversation `messages` as pieces, with `tools` on offer.
///
/// Each tool is the JSON text of a function schema, alone or inside
/// `{"type": "function", "function": ...}`. The first turn is always a system turn that names the
/// reasoning effort and holds the tools. Consecutive tool results are put in the order of the
/// calls they answer when every one of them names a call of the last assistant turn.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidInput`] when a tool is not a JSON object, or when a call's
/// arguments are neither empty nor a JSON object nor a list of JSON objects.
pub fn render(
    messages: &[Message<'_>],
    tools: &[&str],
    options: &ChatOptions,
) -> Result<Vec<Piece>, InferenceError> {
    let last_user = messages
        .iter()
        .rposition(|message| matches!(message, Message::User(_)))
        .filter(|_| !options.keep_past_reasoning);
    let mut prompt = Prompt::default();

    prompt.open_turn("system");
    prompt.text(&format!(
        "Reasoning effort is set to {}.",
        options.effort.name()
    ));
    if !tools.is_empty() {
        prompt.text("\n\n");
        prompt.tools(tools)?;
    }
    prompt.close_turn();

    for index in reading_order(messages) {
        match &messages[index] {
            Message::System(content) => {
                prompt.open_turn("system");
                prompt.content(content);
            }
            Message::User(content) => {
                prompt.open_turn("user");
                prompt.content(content);
            }
            Message::Assistant {
                reasoning,
                content,
                tool_calls,
            } => {
                prompt.open_turn("assistant");
                prompt.control(ControlToken::ReasoningOpen);
                if last_user.is_none_or(|last| index > last) {
                    prompt.text(reasoning.trim_matches(is_python_space));
                }
                prompt.control(ControlToken::ReasoningClose);
                prompt.content(&trimmed(content));
                for call in tool_calls {
                    prompt.call(call)?;
                }
            }
            Message::Tool { content, .. } => {
                prompt.open_turn("tool");
                prompt.content(content);
                prompt.text("\n");
            }
        }
        prompt.close_turn();
    }

    if options.open_answer {
        prompt.open_turn("assistant");
        prompt.control(ControlToken::ReasoningOpen);
        if options.effort == ReasoningEffort::Off {
            prompt.control(ControlToken::ReasoningClose);
        }
    }
    Ok(prompt.pieces)
}

/// The token ids of `pieces`.
///
/// # Errors
///
/// Returns an error when `tokenizer` has no id for a control token of the format, or when it does
/// not reproduce a text piece byte for byte.
pub fn encode(pieces: &[Piece], tokenizer: &BpeTokenizer) -> Result<Vec<u32>, InferenceError> {
    let mut ids = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Control(token) => {
                let spelling = token.spelling();
                ids.push(tokenizer.special_token_id(spelling).ok_or_else(|| {
                    InferenceError::Tokenizer(format!("the vocabulary has no token {spelling}"))
                })?);
            }
            Piece::Text(text) => ids.extend(tokenizer.encode_ordinary(text)?),
        }
    }
    Ok(ids)
}

#[derive(Default)]
struct Prompt {
    pieces: Vec<Piece>,
}

impl Prompt {
    fn control(&mut self, token: ControlToken) {
        self.pieces.push(Piece::Control(token));
    }

    fn text(&mut self, text: &str) {
        if !text.is_empty() {
            self.pieces.push(Piece::Text(text.to_owned()));
        }
    }

    fn open_turn(&mut self, role: &str) {
        self.control(ControlToken::TurnOpen);
        self.text(&format!("{role}\n"));
    }

    fn close_turn(&mut self) {
        self.control(ControlToken::TurnClose);
        self.text("\n");
    }

    fn content(&mut self, content: &[ContentPart<'_>]) {
        for part in content {
            let place = match part {
                ContentPart::Text(text) => {
                    self.text(text);
                    continue;
                }
                ContentPart::Image => ControlToken::Image,
                ContentPart::Video => ControlToken::Video,
            };
            self.control(ControlToken::VisionOpen);
            self.control(place);
            self.control(ControlToken::VisionClose);
        }
    }

    fn tools(&mut self, tools: &[&str]) -> Result<(), InferenceError> {
        self.text(
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
        );
        for tool in tools {
            self.text(&tool_schema(tool)?);
            self.text("\n");
        }
        self.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.control(ControlToken::CallOpen);
        self.text("\n");
        self.text(
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n",
        );
        self.control(ControlToken::CallClose);
        Ok(())
    }

    fn call(&mut self, call: &ToolCall<'_>) -> Result<(), InferenceError> {
        let mut body = format!("<function={}>\n", call.name);
        for (name, value) in arguments(call.arguments)? {
            body.push_str(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
        }
        body.push_str("</function>\n");
        self.control(ControlToken::CallOpen);
        self.text("\n");
        self.text(&body);
        self.control(ControlToken::CallClose);
        Ok(())
    }
}

/// The JSON of one tool, with the `function` wrapper added when it is missing.
fn tool_schema(tool: &str) -> Result<String, InferenceError> {
    let Members(members) = json::parse(tool)?;
    let member = |name: &str| members.iter().find(|(key, _)| key == name);
    let Some((_, function)) = member("function") else {
        return Ok(wrapped(&json::dumps(tool)?));
    };
    match member("type") {
        Some((_, kind)) if json::dumps(kind.get())? == "\"function\"" => json::dumps(tool),
        _ => Ok(wrapped(&json::dumps(function.get())?)),
    }
}

fn wrapped(function: &str) -> String {
    format!("{{\"type\": \"function\", \"function\": {function}}}")
}

/// The arguments of a call in order, each value as the prompt writes it: a string as it is, any
/// other value as JSON.
fn arguments(text: &str) -> Result<Vec<(String, String)>, InferenceError> {
    let text = text.trim_matches(is_python_space);
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let objects: Vec<Members<'_>> = if text.starts_with('[') {
        json::parse(text)?
    } else {
        vec![json::parse(text)?]
    };
    objects
        .into_iter()
        .flat_map(|Members(members)| members)
        .map(|(name, value)| Ok((name, argument(value)?)))
        .collect()
}

fn argument(value: &RawValue) -> Result<String, InferenceError> {
    if value.get().starts_with('"') {
        json::parse(value.get())
    } else {
        json::dumps(value.get())
    }
}

/// The order in which `messages` are written. A run of tool results follows the calls of the last
/// assistant turn before it, unless one of the results names no call of that turn.
fn reading_order(messages: &[Message<'_>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..messages.len()).collect();
    let mut calls: HashMap<&str, usize> = HashMap::new();
    let mut index = 0;
    while index < messages.len() {
        let start = index;
        index += 1;
        match &messages[start] {
            Message::Assistant { tool_calls, .. } => {
                calls.clear();
                for (place, call) in tool_calls.iter().enumerate() {
                    if let Some(id) = call.id {
                        calls.entry(id).or_insert(place);
                    }
                }
            }
            Message::Tool { .. } => {
                let mut places = Vec::new();
                for message in &messages[start..] {
                    let Message::Tool { call_id, .. } = message else {
                        break;
                    };
                    places.push(call_id.and_then(|id| calls.get(id).copied()));
                }
                index = start + places.len();
                if places.iter().all(Option::is_some) {
                    order[start..index].sort_by_key(|&result| places[result - start]);
                }
            }
            Message::System(_) | Message::User(_) => {}
        }
    }
    order
}

/// `content` without the white space at its two ends. An image or a video ends the trimming.
fn trimmed<'a>(content: &[ContentPart<'a>]) -> Vec<ContentPart<'a>> {
    fn trim<'a, 'p>(
        parts: impl Iterator<Item = &'p mut ContentPart<'a>>,
        cut: impl Fn(&'a str) -> &'a str,
    ) where
        'a: 'p,
    {
        for part in parts {
            let ContentPart::Text(text) = part else {
                return;
            };
            *text = cut(text);
            if !text.is_empty() {
                return;
            }
        }
    }
    let mut parts = content.to_vec();
    trim(parts.iter_mut(), |text| {
        text.trim_start_matches(is_python_space)
    });
    trim(parts.iter_mut().rev(), |text| {
        text.trim_end_matches(is_python_space)
    });
    parts
}

/// Whether Python's `str.strip()` removes `c`.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
