//! The conversation format of the `chat_template.jinja` published with Nemotron Cascade 3.
//!
//! [`render`] gives the pieces of a prompt and [`encode`] their token ids. The text of a system, a
//! user or a tool message never becomes a control token. In an assistant turn the two delimiters
//! of a reasoning block do, as in the published template, because an application can send back
//! the text of an earlier answer with its reasoning still inside.

use lattice_inference_core::InferenceError;
use lattice_tokenizer::prompt::is_python_space;
use lattice_tokenizer::prompt::json::{self, Members};
pub use lattice_tokenizer::prompt::{Piece, encode};
use serde_json::value::RawValue;

const TURN_OPEN: &str = "<|im_start|>";
const TURN_CLOSE: &str = "<|im_end|>";
const REASONING_OPEN: &str = "<think>";
const REASONING_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const RESULT_OPEN: &str = "<tool_response>";
const RESULT_CLOSE: &str = "</tool_response>";

/// A function call an earlier assistant turn made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolCall<'a> {
    /// The function's name.
    pub name: &'a str,
    /// The arguments as the JSON text of an object, or nothing.
    pub arguments: &'a str,
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message<'a> {
    /// Instructions from the application.
    System(&'a str),
    /// A turn of the user.
    User(&'a str),
    /// An earlier turn of the model.
    Assistant {
        /// The text inside the reasoning block, without its delimiters.
        reasoning: &'a str,
        /// The answer.
        content: &'a str,
        /// The calls that follow the answer.
        tool_calls: Vec<ToolCall<'a>>,
    },
    /// The result of a function call.
    Tool(&'a str),
}

/// How a conversation is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatOptions {
    /// Leave the reasoning block of the answer open. Without it the block is closed at once.
    pub reasoning: bool,
    /// Keep the reasoning of assistant turns before the last user turn. Without it those turns
    /// have an empty reasoning block.
    pub keep_past_reasoning: bool,
    /// Write tool results as turns of the user.
    pub tool_results_as_user: bool,
    /// End with an open assistant turn for the model to continue.
    pub open_answer: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            reasoning: true,
            keep_past_reasoning: true,
            tool_results_as_user: false,
            open_answer: true,
        }
    }
}

/// The conversation `messages` as pieces, with `tools` on offer.
///
/// Each tool is the JSON text of a function schema, alone or inside
/// `{"type": "function", "function": ...}`. The format writes the names and descriptions of a
/// tool as they are, without escaping, so schemas have to come from the application and not from a
/// user. The first turn is always a system turn, empty when there is nothing to say in it.
/// Consecutive tool results share one turn.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidInput`] when a tool result has no turn before it, when a tool
/// is not a JSON object with a name, when a value of a tool has no spelling in the format, or when
/// the arguments of a call are neither empty nor a JSON object.
pub fn render(
    messages: &[Message<'_>],
    tools: &[&str],
    options: &ChatOptions,
) -> Result<Vec<Piece>, InferenceError> {
    let (system, messages) = match messages {
        [Message::System(system), rest @ ..] => (*system, rest),
        _ => ("", messages),
    };
    let last_user = messages
        .iter()
        .rposition(|message| matches!(message, Message::User(_)))
        .filter(|_| !options.keep_past_reasoning);
    let mut prompt = Prompt::default();

    prompt.open_turn("system");
    prompt.text(system);
    if !tools.is_empty() {
        if !system.is_empty() {
            prompt.text("\n\n");
        }
        prompt.tools(tools)?;
    }
    prompt.close_turn();

    let is_result = |message: Option<&Message<'_>>| matches!(message, Some(Message::Tool(_)));
    for (index, message) in messages.iter().enumerate() {
        match message {
            Message::System(content) => prompt.turn("system", content),
            Message::User(content) => prompt.turn("user", content),
            Message::Assistant {
                reasoning,
                content,
                tool_calls,
            } => {
                let past = last_user.is_some_and(|last| index < last);
                prompt.open_turn("assistant");
                prompt.answer(&answer(reasoning, content, !tool_calls.is_empty(), past));
                if !tool_calls.is_empty() {
                    prompt.text("\n");
                }
                for call in tool_calls {
                    prompt.call(call)?;
                }
                prompt.close_turn();
            }
            Message::Tool(content) => {
                if index == 0 {
                    return Err(invalid("a tool result has no turn before it"));
                }
                if !is_result(messages.get(index - 1)) {
                    let as_user = options.tool_results_as_user;
                    prompt.open_turn(if as_user { "user" } else { "tool" });
                }
                prompt.control(RESULT_OPEN);
                prompt.text("\n");
                prompt.text(content);
                prompt.text("\n");
                prompt.control(RESULT_CLOSE);
                prompt.text("\n");
                if !is_result(messages.get(index + 1)) {
                    prompt.close_turn();
                }
            }
        }
    }

    if options.open_answer {
        prompt.open_turn("assistant");
        prompt.control(REASONING_OPEN);
        if !options.reasoning {
            prompt.control(REASONING_CLOSE);
        }
    }
    Ok(prompt.pieces)
}

/// The text of an earlier answer with the delimiters of its reasoning, in the published wording.
/// `past` asks for an empty reasoning block.
fn answer(reasoning: &str, content: &str, has_calls: bool, past: bool) -> String {
    let trim = |text: &str| text.trim_matches(is_python_space).to_owned();
    let reasoning = trim(reasoning);
    let content = if !reasoning.is_empty() {
        format!(
            "{REASONING_OPEN}{reasoning}{REASONING_CLOSE}{}",
            trim(content)
        )
    } else if content.contains(REASONING_OPEN) || content.contains(REASONING_CLOSE) {
        content.to_owned()
    } else {
        format!("{REASONING_OPEN}{REASONING_CLOSE}{content}")
    };
    if !past {
        return trim(&content);
    }
    let after = content.rsplit_once(REASONING_CLOSE).map(|(_, after)| after);
    if has_calls {
        // A block that was opened and never closed is dropped with everything in it.
        let before = content.split(REASONING_OPEN).next().unwrap_or_default();
        let kept = trim(after.unwrap_or(before));
        return format!("{REASONING_OPEN}{REASONING_CLOSE}{kept}");
    }
    match after {
        Some(after) if content.contains(REASONING_OPEN) => {
            trim(&format!("{REASONING_OPEN}{REASONING_CLOSE}{after}"))
        }
        _ => trim(&content),
    }
}

#[derive(Default)]
struct Prompt {
    pieces: Vec<Piece>,
}

impl Prompt {
    fn control(&mut self, spelling: &'static str) {
        self.pieces.push(Piece::Control(spelling));
    }

    /// Text between two control tokens is one piece, because its ids depend on all of it.
    fn text(&mut self, text: &str) {
        if let Some(Piece::Text(open)) = self.pieces.last_mut() {
            open.push_str(text);
        } else if !text.is_empty() {
            self.pieces.push(Piece::Text(text.to_owned()));
        }
    }

    fn open_turn(&mut self, role: &str) {
        self.control(TURN_OPEN);
        self.text(role);
        self.text("\n");
    }

    fn close_turn(&mut self) {
        self.control(TURN_CLOSE);
        self.text("\n");
    }

    fn turn(&mut self, role: &str, content: &str) {
        self.open_turn(role);
        self.text(content);
        self.close_turn();
    }

    /// Text in which the delimiters of a reasoning block are control tokens.
    fn answer(&mut self, text: &str) {
        let mut written = 0;
        for (place, _) in text.match_indices('<') {
            for spelling in [REASONING_OPEN, REASONING_CLOSE] {
                if text[place..].starts_with(spelling) {
                    self.text(&text[written..place]);
                    self.control(spelling);
                    written = place + spelling.len();
                }
            }
        }
        self.text(&text[written..]);
    }

    fn tools(&mut self, tools: &[&str]) -> Result<(), InferenceError> {
        self.text("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            self.text(&function(tool)?);
        }
        self.text(
            "\n</tools>\n\n\
             If you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
        );
        self.control(CALL_OPEN);
        self.text(
            "\n<function=example_function_name>\n\
             <parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
             <parameter=example_parameter_2>\n\
             This is the value for the second parameter\nthat can span\nmultiple lines\n\
             </parameter>\n</function>\n",
        );
        self.control(CALL_CLOSE);
        self.text(
            "\n\n<IMPORTANT>\nReminder:\n\
             - Function calls MUST follow the specified format: \
             an inner <function=...></function> block must be nested within ",
        );
        self.control(CALL_OPEN);
        self.control(CALL_CLOSE);
        self.text(
            " XML tags\n\
             - Required parameters MUST be specified\n\
             - You may provide optional reasoning for your function call in natural language \
             BEFORE the function call, but NOT after\n\
             - If there is no function call available, answer the question like normal with your \
             current knowledge and do not tell the user about function calls\n</IMPORTANT>",
        );
        Ok(())
    }

    fn call(&mut self, call: &ToolCall<'_>) -> Result<(), InferenceError> {
        self.control(CALL_OPEN);
        self.text(&format!("\n<function={}>\n", call.name));
        if !call.arguments.trim_matches(is_python_space).is_empty() {
            let Members(arguments) = json::parse(call.arguments)?;
            for (name, value) in arguments {
                let value = argument(value)?;
                self.text(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
            }
        }
        self.text("</function>\n");
        self.control(CALL_CLOSE);
        self.text("\n");
        Ok(())
    }
}

fn member<'a>(members: &Members<'a>, name: &str) -> Option<&'a RawValue> {
    let mut members = members.0.iter();
    members
        .find(|(key, _)| key == name)
        .map(|(_, value)| *value)
}

/// The members of an object. Any other value has none.
fn members(value: Option<&RawValue>) -> Result<Members<'_>, InferenceError> {
    match value {
        Some(value) if value.get().starts_with('{') => json::parse(value.get()),
        _ => Ok(Members(Vec::new())),
    }
}

/// One tool in the element form of the format.
fn function(tool: &str) -> Result<String, InferenceError> {
    let mut tool: Members<'_> = json::parse(tool)?;
    if let Some(function) = member(&tool, "function") {
        tool = json::parse(function.get())?;
    }
    let name = member(&tool, "name").filter(|name| name.get().starts_with('"'));
    let name = name.ok_or_else(|| invalid("a tool has no name"))?;
    let mut out = format!("\n<function>\n<name>{}</name>", spelled(name)?);
    description(&tool, &mut out)?;
    out.push_str("\n<parameters>");
    let parameters = members(member(&tool, "parameters"))?;
    for (name, fields) in members(member(&parameters, "properties"))?.0 {
        out.push_str(&format!("\n<parameter>\n<name>{name}</name>"));
        let fields = members(Some(fields))?;
        if let Some(kind) = member(&fields, "type") {
            out.push_str(&format!("\n<type>{}</type>", spelled(kind)?));
        }
        description(&fields, &mut out)?;
        if let Some(values) = member(&fields, "enum") {
            out.push_str(&format!("\n<enum>{}</enum>", json::dumps(values.get())?));
        }
        others(&fields, &["name", "type", "description", "enum"], &mut out)?;
        out.push_str("\n</parameter>");
    }
    others(&parameters, &["type", "properties", "required"], &mut out)?;
    if let Some(required) = member(&parameters, "required") {
        let required = json::dumps(required.get())?;
        out.push_str(&format!("\n<required>{required}</required>"));
    }
    out.push_str("\n</parameters>");
    others(
        &tool,
        &["type", "name", "description", "parameters"],
        &mut out,
    )?;
    out.push_str("\n</function>");
    Ok(out)
}

fn description(object: &Members<'_>, out: &mut String) -> Result<(), InferenceError> {
    if let Some(text) = member(object, "description") {
        let text = spelled(text)?;
        let text = text.trim_matches(is_python_space);
        out.push_str(&format!("\n<description>{text}</description>"));
    }
    Ok(())
}

/// The members the format has no element of its own for.
fn others(object: &Members<'_>, known: &[&str], out: &mut String) -> Result<(), InferenceError> {
    for (name, value) in &object.0 {
        if !known.contains(&name.as_str()) {
            out.push_str(&format!("\n<{name}>{}</{name}>", argument(value)?));
        }
    }
    Ok(())
}

/// A value as JSON when it is a list or an object, and as Python's `str()` otherwise.
fn argument(value: &RawValue) -> Result<String, InferenceError> {
    if value.get().starts_with(['[', '{']) {
        json::dumps(value.get())
    } else {
        spelled(value)
    }
}

/// A value as Python's `str()` writes it. Of the lists only one of plain names has a spelling,
/// which a schema needs for more than one type, and an object has none.
fn spelled(value: &RawValue) -> Result<String, InferenceError> {
    let text = value.get();
    match text.as_bytes().first() {
        Some(b'"') => json::parse(text),
        Some(b't') => Ok("True".to_owned()),
        Some(b'f') => Ok("False".to_owned()),
        Some(b'n') => Ok("None".to_owned()),
        Some(b'[') => {
            let names: Vec<String> = json::parse(text)?;
            let plain = |c: char| c.is_ascii_alphanumeric() || "_- ".contains(c);
            if !names.iter().all(|name| name.chars().all(plain)) {
                return Err(invalid(
                    "a list of names holds more than letters and digits",
                ));
            }
            let names: Vec<_> = names.iter().map(|name| format!("'{name}'")).collect();
            Ok(format!("[{}]", names.join(", ")))
        }
        Some(b'{') => Err(invalid("an object stands where the format takes a word")),
        _ => Ok(json::dumps(text)?.replace("Infinity", "inf")),
    }
}

fn invalid(reason: &str) -> InferenceError {
    InferenceError::InvalidInput(format!("conversation: {reason}"))
}
