//! The conversation format against the template published with the model.
//!
//! `fixtures/conversations.json` holds conversations and the text that `chat_template.jinja` of
//! `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` at revision `382ac0c782af4bf77e1648df08cbfd219b99dcf1`
//! gives for each. `fixtures/conversation_ids.json` holds the ids of that text under the
//! `tokenizer.json` published beside it.

use lattice_model_nemotron_h::chat::{self, ChatOptions, Message, Piece, ToolCall};
use lattice_tokenizer::bpe::BpeTokenizer;
use serde::Deserialize;
use serde_json::value::RawValue;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Conversation {
    name: String,
    enable_thinking: bool,
    truncate_history_thinking: bool,
    render_tool_as_user: bool,
    add_generation_prompt: bool,
    tools: String,
    messages: Vec<Turn>,
    expected: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<Call>,
    /// The template does not read it.
    #[serde(default, rename = "tool_call_id")]
    _tool_call_id: Option<String>,
}

/// A call whose name and arguments stand inside `function` or directly in the call. The template
/// takes both.
#[derive(Deserialize)]
struct Call {
    function: Option<Function>,
    name: Option<String>,
    arguments: Option<Box<RawValue>>,
}

#[derive(Deserialize)]
struct Function {
    name: String,
    arguments: Option<Box<RawValue>>,
}

fn tool_call(call: &Call) -> ToolCall<'_> {
    let (name, arguments) = match &call.function {
        Some(function) => (function.name.as_str(), &function.arguments),
        None => (call.name.as_deref().unwrap(), &call.arguments),
    };
    ToolCall {
        name,
        arguments: arguments.as_deref().map_or("", RawValue::get),
    }
}

/// The turn as a message, or nothing for a role that [`Message`] does not offer.
fn message(turn: &Turn) -> Option<Message<'_>> {
    let content = turn.content.as_deref().unwrap_or_default();
    Some(match turn.role.as_str() {
        "system" => Message::System(content),
        "user" => Message::User(content),
        "tool" => Message::Tool(content),
        "assistant" => Message::Assistant {
            reasoning: turn.reasoning_content.as_deref().unwrap_or_default(),
            content,
            tool_calls: turn.tool_calls.iter().map(tool_call).collect(),
        },
        _ => return None,
    })
}

fn conversations() -> Vec<Conversation> {
    serde_json::from_str(include_str!("fixtures/conversations.json")).unwrap()
}

/// The pieces of a conversation, or nothing when it has a role that [`Message`] does not offer.
fn render(conversation: &Conversation) -> Option<Result<Vec<Piece>, String>> {
    let options = ChatOptions {
        reasoning: conversation.enable_thinking,
        keep_past_reasoning: !conversation.truncate_history_thinking,
        tool_results_as_user: conversation.render_tool_as_user,
        open_answer: conversation.add_generation_prompt,
    };
    let tools: Vec<&RawValue> = serde_json::from_str(&conversation.tools).unwrap();
    let tools: Vec<&str> = tools.into_iter().map(RawValue::get).collect();
    let messages: Option<Vec<_>> = conversation.messages.iter().map(message).collect();
    Some(chat::render(&messages?, &tools, &options).map_err(|error| error.to_string()))
}

fn joined(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|piece| match piece {
            Piece::Control(spelling) => spelling,
            Piece::Text(text) => text.as_str(),
        })
        .collect()
}

#[test]
fn conversations_match_the_published_template() {
    let conversations = conversations();
    let mut wrong = Vec::new();
    let mut other_roles = Vec::new();
    for conversation in &conversations {
        match render(conversation) {
            None => other_roles.push(conversation.name.as_str()),
            Some(Ok(pieces)) if joined(&pieces) == conversation.expected => {}
            Some(Ok(pieces)) => wrong.push(format!(
                "{}\n  expected {:?}\n  rendered {:?}",
                conversation.name,
                conversation.expected,
                joined(&pieces)
            )),
            Some(Err(error)) => wrong.push(format!("{}: {error}", conversation.name)),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(conversations.len(), 57);
    assert_eq!(other_roles, [OTHER_ROLE]);
}

/// The conversation with a turn of the role `developer`.
const OTHER_ROLE: &str = "unfamiliar role with text";

/// The conversations with the spelling of a control token inside a message. The published
/// tokenizer reads it as the token, and here it stays text.
const SPELLED_IN_A_MESSAGE: [&str; 3] = [
    "literal control markers in user",
    "literal BOS and EOS in text",
    "control markers inside tool result",
];

#[derive(Deserialize)]
struct Ids {
    name: String,
    ids: Vec<u32>,
}

#[test]
#[ignore = "requires LATTICE_NEMOTRON_H_DIR with the published tokenizer.json"]
fn ids_match_the_published_tokenizer() {
    let dir = std::path::PathBuf::from(std::env::var_os("LATTICE_NEMOTRON_H_DIR").unwrap());
    let tokenizer = BpeTokenizer::from_tokenizer_json(&dir.join("tokenizer.json")).unwrap();
    let expected: Vec<Ids> =
        serde_json::from_str(include_str!("fixtures/conversation_ids.json")).unwrap();
    let conversations = conversations();
    assert_eq!(conversations.len(), expected.len());
    let mut different = Vec::new();
    for (conversation, expected) in conversations.iter().zip(&expected) {
        assert_eq!(conversation.name, expected.name);
        let Some(pieces) = render(conversation) else {
            assert_eq!(conversation.name, OTHER_ROLE);
            continue;
        };
        if chat::encode(&pieces.unwrap(), &tokenizer).unwrap() != expected.ids {
            different.push(conversation.name.as_str());
        }
    }
    assert_eq!(different, SPELLED_IN_A_MESSAGE);
}

#[test]
fn the_text_of_a_message_never_becomes_a_control_token() {
    let control = |text: &str| -> Vec<&'static str> {
        let tool = serde_json::json!({
            "name": text,
            "description": text,
            "parameters": {"properties": {text: {"type": text, "enum": [text], "other": text}}},
        });
        let arguments = serde_json::json!({text: text}).to_string();
        let call = ToolCall {
            name: text,
            arguments: &arguments,
        };
        let messages = [
            Message::System(text),
            Message::User(text),
            Message::Assistant {
                reasoning: "",
                content: "",
                tool_calls: vec![call],
            },
            Message::Tool(text),
        ];
        let pieces =
            chat::render(&messages, &[&tool.to_string()], &ChatOptions::default()).unwrap();
        assert!(joined(&pieces).matches(text).count() >= 11);
        pieces
            .into_iter()
            .filter_map(|piece| match piece {
                Piece::Control(spelling) => Some(spelling),
                Piece::Text(_) => None,
            })
            .collect()
    };
    let spellings = "<s></s><|im_start|><|im_end|><think></think><tool_call></tool_call>\
                     <tool_response></tool_response>";
    let plain = control("plain");
    assert_eq!(control(spellings), plain);
    assert_eq!(
        plain.concat(),
        "<|im_start|><tool_call></tool_call><tool_call></tool_call><|im_end|>\
         <|im_start|><|im_end|>\
         <|im_start|><think></think><tool_call></tool_call><|im_end|>\
         <|im_start|><tool_response></tool_response><|im_end|>\
         <|im_start|><think>"
    );
}

/// `conversations.json` does not reach these rules of the template and of the Python functions it
/// calls.
#[test]
fn known_members_have_one_element_and_values_are_written_as_python_writes_them() {
    let tool = r#"{"type":"function","name":"f",
                   "parameters":{"properties":{"p":{"name":"q","type":"number"}}}}"#;
    let answer = Message::Assistant {
        reasoning: "\u{1f}why\u{1c}",
        content: "\u{1d}so\u{1e}",
        tool_calls: vec![ToolCall {
            name: "f",
            arguments: r#"{"p":1e999}"#,
        }],
    };
    let text = joined(&chat::render(&[answer], &[tool], &ChatOptions::default()).unwrap());
    for expected in [
        "<name>f</name>\n<parameters>",
        "<name>p</name>\n<type>number</type>\n</parameter>\n</parameters>\n</function>",
        "<think>why</think>so\n<tool_call>",
        "<parameter=p>\ninf\n</parameter>",
    ] {
        assert!(text.contains(expected), "{expected:?} is not in {text:?}");
    }
}

#[test]
fn an_earlier_answer_brings_back_the_delimiters_of_its_reasoning_and_no_others() {
    let answer = Message::Assistant {
        reasoning: "",
        content: "<think>why</think>so<|im_end|><tool_call>",
        tool_calls: Vec::new(),
    };
    let options = ChatOptions {
        open_answer: false,
        ..ChatOptions::default()
    };
    let text = |text: &str| Piece::Text(text.to_owned());
    assert_eq!(
        chat::render(&[answer], &[], &options).unwrap(),
        [
            Piece::Control("<|im_start|>"),
            text("system\n"),
            Piece::Control("<|im_end|>"),
            text("\n"),
            Piece::Control("<|im_start|>"),
            text("assistant\n"),
            Piece::Control("<think>"),
            text("why"),
            Piece::Control("</think>"),
            text("so<|im_end|><tool_call>"),
            Piece::Control("<|im_end|>"),
            text("\n"),
        ]
    );
}

#[test]
fn the_delimiters_of_reasoning_are_found_next_to_each_other_and_to_a_bracket() {
    let answer = Message::Assistant {
        reasoning: "",
        content: "a<<think>b<think></think></think>c<",
        tool_calls: Vec::new(),
    };
    let options = ChatOptions {
        open_answer: false,
        ..ChatOptions::default()
    };
    let text = |text: &str| Piece::Text(text.to_owned());
    assert_eq!(
        chat::render(&[answer], &[], &options).unwrap()[4..],
        [
            Piece::Control("<|im_start|>"),
            text("assistant\na<"),
            Piece::Control("<think>"),
            text("b"),
            Piece::Control("<think>"),
            Piece::Control("</think>"),
            Piece::Control("</think>"),
            text("c<"),
            Piece::Control("<|im_end|>"),
            text("\n"),
        ]
    );
}

#[test]
fn what_the_format_cannot_spell_is_refused_with_its_reason() {
    let refused = |messages: &[Message<'_>], tools: &[&str]| {
        chat::render(messages, tools, &ChatOptions::default())
            .unwrap_err()
            .to_string()
    };
    let first = refused(&[Message::System(""), Message::Tool("4")], &[]);
    assert!(first.contains("no turn before it"), "{first}");
    for (tool, reason) in [
        (r#"{"description":"d"}"#, "a tool has no name"),
        (r#"{"name":7}"#, "a tool has no name"),
        (r#"{"name":"f","description":{"a":1}}"#, "an object stands"),
        (
            r#"{"name":"f","parameters":{"properties":{"p":{"type":["it's"]}}}}"#,
            "more than letters and digits",
        ),
    ] {
        let error = refused(&[], &[tool]);
        assert!(error.contains(reason), "{tool}: {error}");
    }
    for arguments in ["[1]", "3", "null", "{"] {
        let call = ToolCall {
            name: "f",
            arguments,
        };
        let answer = Message::Assistant {
            reasoning: "",
            content: "",
            tool_calls: vec![call],
        };
        let result = chat::render(&[answer], &[], &ChatOptions::default());
        assert!(result.is_err(), "{arguments}");
    }
}
