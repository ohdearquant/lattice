use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use lattice_inference::{GenerateConfig, GenerateOutput, StopReason};
use lattice_serve::serve::contract::validate_context_window_with_budget;
use lattice_serve::serving_cpu::{GemmaCpuServing, QwenCpuText};

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    /// Local Gemma 4 E2B or Qwen3.5 safetensors checkpoint directory
    #[arg(long, value_name = "DIR")]
    pub(super) model: PathBuf,
    /// File holding the prompt, read as UTF-8. Use - for stdin. --raw passes it
    /// on unchanged; the Gemma 4 chat template trims leading and trailing
    /// white space.
    #[arg(long, value_name = "PATH")]
    pub(super) prompt_file: PathBuf,
    /// Maximum tokens to generate
    #[arg(long, value_name = "N")]
    pub(super) max_tokens: usize,
    /// Sampling temperature. 0, the default, decodes greedily.
    #[arg(long, value_name = "T", default_value_t = 0.0)]
    pub(super) temperature: f32,
    /// Sampling seed, required when --temperature is above 0
    #[arg(long, value_name = "U64")]
    pub(super) seed: Option<u64>,
    /// Use the prompt as given instead of wrapping it in the checkpoint's chat
    /// template as one user turn. Required for Qwen3.5 checkpoints. A Gemma 4
    /// instruct checkpoint given an untemplated prompt may answer nothing, and
    /// a Gemma 4 prompt is tokenized as plain text, so a turn marker written
    /// in it stays text; a Qwen3.5 prompt's added-token spellings become
    /// their tokens.
    #[arg(long)]
    pub(super) raw: bool,
    /// Read the prompt file as JSON lines, one {"prompt": "..."} object per
    /// line, and write one JSON object per input line to stdout. The model
    /// loads once for all of them.
    #[arg(long)]
    pub(super) jsonl: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Family {
    Gemma4,
    Qwen35,
}

pub(super) fn run(args: &Args) -> Result<(), String> {
    validate(args)?;
    let family = family(&args.model)?;
    if family == Family::Qwen35 && !args.raw {
        return Err(
            "Qwen3.5 checkpoints need --raw: generate applies a chat template to Gemma 4 only"
                .into(),
        );
    }
    if args.jsonl {
        return run_jsonl(args, family);
    }
    let prompt = read_prompt(&args.prompt_file, io::stdin().lock())?;
    let engine = Engine::load(family, args)?;
    let output = engine.generate(&prompt)?;
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    write_text(&output.text, &mut stdout)?;
    eprintln!("{}", summary_line(&output));
    Ok(())
}

fn run_jsonl(args: &Args, family: Family) -> Result<(), String> {
    let input: Box<dyn BufRead> = if args.prompt_file == Path::new("-") {
        Box::new(io::stdin().lock())
    } else {
        let file = std::fs::File::open(&args.prompt_file)
            .map_err(|error| format!("failed to read {}: {error}", args.prompt_file.display()))?;
        Box::new(BufReader::new(file))
    };
    let engine = Engine::load(family, args)?;
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    let tally = generate_lines(input, &mut stdout, |prompt| engine.generate(prompt))?;
    eprintln!("{}", tally_line(&tally));
    jsonl_status(&tally, &args.prompt_file)
}

/// The tally a script reads from stderr: the line starting `generate:`.
fn tally_line(tally: &Tally) -> String {
    format!(
        "generate: prompts={} failed={}",
        tally.prompts, tally.failed
    )
}

/// The outcome of a `--jsonl` run: an error when the input held no lines or
/// any line failed, so the exit status is nonzero.
fn jsonl_status(tally: &Tally, source: &Path) -> Result<(), String> {
    if tally.prompts == 0 {
        return Err(format!("{} holds no prompt lines", source.display()));
    }
    if tally.failed > 0 {
        return Err(format!(
            "{} of {} prompts failed; each has an error line on stdout",
            tally.failed, tally.prompts
        ));
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct Tally {
    prompts: usize,
    failed: usize,
}

/// Generate for each line of `input` and write exactly one JSON line per input
/// line to `output`, in order, flushing after each. A line that is not a valid
/// request, or whose generation fails, gets an `error` object and the lines
/// after it still run.
fn generate_lines(
    mut input: impl BufRead,
    output: &mut impl Write,
    mut generate: impl FnMut(&str) -> Result<GenerateOutput, String>,
) -> Result<Tally, String> {
    let mut tally = Tally {
        prompts: 0,
        failed: 0,
    };
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = input
            .read_until(b'\n', &mut line)
            .map_err(|error| format!("failed to read the prompt lines: {error}"))?;
        if read == 0 {
            return Ok(tally);
        }
        tally.prompts += 1;
        let number = tally.prompts;
        let value = match parse_request(&line).and_then(|prompt| generate(&prompt)) {
            Ok(result) => serde_json::json!({
                "line": number,
                "text": result.text,
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generated_tokens,
                "stop_reason": stop_reason_name(result.stop_reason),
            }),
            Err(error) => {
                tally.failed += 1;
                serde_json::json!({ "line": number, "error": error })
            }
        };
        let mut encoded = value.to_string().into_bytes();
        encoded.push(b'\n');
        output
            .write_all(&encoded)
            .map_err(|error| format!("failed to write result line {number}: {error}"))?;
        output
            .flush()
            .map_err(|error| format!("failed to flush result line {number}: {error}"))?;
    }
}

/// The prompt of one request line: a JSON object whose only field is a
/// non-empty string `prompt`.
fn parse_request(line: &[u8]) -> Result<String, String> {
    let value: serde_json::Value =
        serde_json::from_slice(line).map_err(|error| format!("not a JSON object: {error}"))?;
    let serde_json::Value::Object(mut fields) = value else {
        return Err("not a JSON object".into());
    };
    let prompt = match fields.remove("prompt") {
        Some(serde_json::Value::String(prompt)) => prompt,
        Some(_) => return Err("field `prompt` is not a string".into()),
        None => return Err("missing field `prompt`".into()),
    };
    if let Some(name) = fields.keys().next() {
        return Err(format!(
            "unknown field {name:?}: a request line holds only `prompt`"
        ));
    }
    if prompt.is_empty() {
        return Err("field `prompt` is empty".into());
    }
    Ok(prompt)
}

fn stop_reason_name(stop_reason: Option<StopReason>) -> &'static str {
    match stop_reason {
        Some(StopReason::Eos) => "eos",
        Some(StopReason::Length) => "length",
        Some(StopReason::Grammar) => "grammar",
        Some(StopReason::KvFull) => "kv_full",
        Some(StopReason::Interrupt) => "interrupt",
        Some(_) => "other",
        None => "none",
    }
}

/// One stderr line a script can split on spaces and `=`.
fn summary_line(output: &GenerateOutput) -> String {
    format!(
        "generate: prompt_tokens={} generated_tokens={} stop_reason={}",
        output.prompt_tokens,
        output.generated_tokens,
        stop_reason_name(output.stop_reason)
    )
}

fn validate(args: &Args) -> Result<(), String> {
    if args.max_tokens == 0 {
        return Err("--max-tokens must be at least 1".into());
    }
    if !args.temperature.is_finite() || args.temperature < 0.0 {
        return Err("--temperature must be a finite number of at least 0".into());
    }
    if args.temperature > 0.0 && args.seed.is_none() {
        return Err("--temperature above 0 needs --seed so the output is reproducible".into());
    }
    Ok(())
}

pub(super) fn family(model: &Path) -> Result<Family, String> {
    let path = model.join("config.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    family_from_config(&text).map_err(|error| format!("{}: {error}", path.display()))
}

fn family_from_config(text: &str) -> Result<Family, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|error| format!("not valid JSON: {error}"))?;
    match value.get("model_type").and_then(serde_json::Value::as_str) {
        Some("gemma4") => Ok(Family::Gemma4),
        Some("qwen3_5") => Ok(Family::Qwen35),
        Some(other) => Err(format!(
            "model_type {other:?} is not supported; generate and score run gemma4 and qwen3_5 checkpoints"
        )),
        None => Err("no model_type field".into()),
    }
}

fn read_prompt(path: &Path, mut stdin: impl Read) -> Result<String, String> {
    let mut bytes = Vec::new();
    if path == Path::new("-") {
        stdin
            .read_to_end(&mut bytes)
            .map_err(|error| format!("failed to read the prompt from stdin: {error}"))?;
    } else {
        bytes = std::fs::read(path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    }
    let prompt = String::from_utf8(bytes)
        .map_err(|_| format!("the prompt in {} is not UTF-8", path.display()))?;
    if prompt.is_empty() {
        return Err(format!("the prompt in {} is empty", path.display()));
    }
    Ok(prompt)
}

/// Overlay the command's decoding choices on `cfg`, keeping its stop ids.
/// Every filter that could change the argmax is off, so temperature 0 picks
/// the highest logit at each step.
#[allow(clippy::field_reassign_with_default)]
fn decoding(mut cfg: GenerateConfig, args: &Args) -> GenerateConfig {
    cfg.max_new_tokens = args.max_tokens;
    cfg.temperature = args.temperature;
    cfg.seed = args.seed;
    cfg.top_k = 0;
    cfg.top_p = 1.0;
    cfg.min_p = 0.0;
    cfg.repetition_penalty = 1.0;
    cfg.enable_thinking = false;
    cfg.reasoning_budget = None;
    cfg.enable_mtp = Some(false);
    cfg
}

/// A loaded checkpoint with the command's decoding settings, reused for every
/// prompt.
enum Engine {
    Gemma {
        serving: GemmaCpuServing,
        cfg: GenerateConfig,
        raw: bool,
    },
    Qwen {
        model: QwenCpuText,
        cfg: GenerateConfig,
    },
}

impl Engine {
    fn load(family: Family, args: &Args) -> Result<Self, String> {
        match family {
            Family::Gemma4 => {
                let serving = GemmaCpuServing::load(&args.model)
                    .map_err(|error| format!("failed to load model: {error}"))?;
                let base = serving.lattice_generate_config(
                    args.max_tokens,
                    args.temperature,
                    1.0,
                    args.seed,
                    Vec::new(),
                    None,
                    None,
                );
                let cfg = decoding(base, args);
                Ok(Self::Gemma {
                    serving,
                    cfg,
                    raw: args.raw,
                })
            }
            Family::Qwen35 => {
                let model = QwenCpuText::load(&args.model)
                    .map_err(|error| format!("failed to load model: {error}"))?;
                Ok(Self::Qwen {
                    model,
                    cfg: decoding(GenerateConfig::default(), args),
                })
            }
        }
    }

    /// Check `prompt` against the context window, then generate. Nothing is
    /// truncated: a prompt that does not fit with the token budget is refused.
    fn generate(&self, prompt: &str) -> Result<GenerateOutput, String> {
        match self {
            Self::Gemma { serving, cfg, raw } => {
                let prompt = if *raw {
                    validate_context_window_with_budget(
                        serving.tokenize_len(prompt),
                        cfg.max_new_tokens,
                        None,
                        serving.max_context(),
                    )
                    .map_err(|error| error.message().to_owned())?;
                    prompt.to_owned()
                } else {
                    serving
                        .render_user_within_window(prompt, cfg)
                        .map_err(|error| error.message().to_owned())?
                        .0
                };
                let (output, _evidence) = serving
                    .generate(&prompt, cfg)
                    .map_err(|error| format!("generation failed: {error}"))?;
                Ok(output)
            }
            Self::Qwen { model, cfg } => {
                validate_context_window_with_budget(
                    model.prompt_len(prompt),
                    cfg.max_new_tokens,
                    None,
                    model.max_context(),
                )
                .map_err(|error| error.message().to_owned())?;
                model
                    .generate(prompt, cfg)
                    .map_err(|error| format!("generation failed: {error}"))
            }
        }
    }
}

fn write_text(text: &str, output: &mut impl Write) -> Result<(), String> {
    output
        .write_all(text.as_bytes())
        .map_err(|error| format!("failed to write generated text: {error}"))?;
    output
        .write_all(b"\n")
        .map_err(|error| format!("failed to finish generated text: {error}"))?;
    output
        .flush()
        .map_err(|error| format!("failed to flush generated text: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::{Parser, error::ErrorKind};

    fn parse(extra: &[&str]) -> Args {
        let mut arguments = vec![
            "lattice",
            "generate",
            "--model",
            "/models/gemma-4-e2b-it",
            "--prompt-file",
            "-",
            "--max-tokens",
            "64",
        ];
        arguments.extend_from_slice(extra);
        let cli = Cli::try_parse_from(arguments).expect("generate arguments should parse");
        let Command::Generate { args } = cli.command else {
            panic!("expected the generate command");
        };
        args
    }

    #[test]
    fn parser_defaults_to_greedy_templated_decoding() {
        let args = parse(&[]);
        assert_eq!(args.model, PathBuf::from("/models/gemma-4-e2b-it"));
        assert_eq!(args.prompt_file, PathBuf::from("-"));
        assert_eq!(args.max_tokens, 64);
        assert_eq!(args.temperature.to_bits(), 0.0_f32.to_bits());
        assert_eq!(args.seed, None);
        assert!(!args.raw);
        assert!(!args.jsonl);
    }

    #[test]
    fn parser_reads_sampling_and_raw_flags() {
        let args = parse(&["--temperature", "0.8", "--seed", "7", "--raw", "--jsonl"]);
        assert_eq!(args.temperature.to_bits(), 0.8_f32.to_bits());
        assert_eq!(args.seed, Some(7));
        assert!(args.raw);
        assert!(args.jsonl);
    }

    #[test]
    fn parser_requires_model_prompt_file_and_max_tokens() {
        for arguments in [
            vec![
                "lattice",
                "generate",
                "--prompt-file",
                "-",
                "--max-tokens",
                "8",
            ],
            vec!["lattice", "generate", "--model", "/m", "--max-tokens", "8"],
            vec!["lattice", "generate", "--model", "/m", "--prompt-file", "-"],
        ] {
            let error = Cli::try_parse_from(arguments)
                .err()
                .expect("missing required arguments should fail");
            assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument);
        }
    }

    #[test]
    fn validate_accepts_greedy_and_seeded_sampling() {
        validate(&parse(&[])).expect("greedy decoding is valid");
        validate(&parse(&["--seed", "3"])).expect("a seed beside greedy decoding is valid");
        validate(&parse(&["--temperature", "0.5", "--seed", "3"]))
            .expect("seeded sampling is valid");
    }

    #[test]
    fn validate_refuses_unseeded_sampling() {
        let error = validate(&parse(&["--temperature", "0.5"])).expect_err("no seed");
        assert!(error.contains("--seed"));
    }

    #[test]
    fn validate_refuses_negative_and_non_finite_temperatures() {
        for value in ["-0.1", "NaN", "inf"] {
            let mut args = parse(&["--seed", "1"]);
            args.temperature = value.parse().expect("float literal");
            let error = validate(&args).expect_err("bad temperature");
            assert!(error.contains("--temperature"), "{value}: {error}");
        }
    }

    #[test]
    fn validate_refuses_a_zero_token_budget() {
        let mut args = parse(&[]);
        args.max_tokens = 0;
        let error = validate(&args).expect_err("zero budget");
        assert!(error.contains("--max-tokens"));
    }

    #[test]
    fn jsonl_tally_line_and_exit_status_follow_the_counts() {
        let source = Path::new("prompts.jsonl");
        let clean = Tally {
            prompts: 3,
            failed: 0,
        };
        assert_eq!(tally_line(&clean), "generate: prompts=3 failed=0");
        assert_eq!(jsonl_status(&clean, source), Ok(()));
        let failed = Tally {
            prompts: 3,
            failed: 2,
        };
        assert_eq!(tally_line(&failed), "generate: prompts=3 failed=2");
        let error = jsonl_status(&failed, source).expect_err("a failed line fails the run");
        assert!(error.contains("2 of 3 prompts failed"), "{error}");
        let empty = Tally {
            prompts: 0,
            failed: 0,
        };
        let error = jsonl_status(&empty, source).expect_err("no lines fails the run");
        assert!(
            error.contains("prompts.jsonl holds no prompt lines"),
            "{error}"
        );
    }

    #[test]
    fn decoding_turns_off_every_filter_and_keeps_stop_ids() {
        let mut base = GenerateConfig::default();
        base.stop_token_ids = vec![1, 106];
        base.reasoning_budget = Some(32);
        base.top_k = 40;
        base.top_p = 0.9;
        base.min_p = 0.05;
        base.repetition_penalty = 1.1;
        base.enable_thinking = true;
        base.enable_mtp = Some(true);
        let cfg = decoding(base, &parse(&["--seed", "9"]));
        assert_eq!(cfg.max_new_tokens, 64);
        assert_eq!(cfg.temperature.to_bits(), 0.0_f32.to_bits());
        assert_eq!(cfg.seed, Some(9));
        assert_eq!(cfg.top_k, 0);
        assert_eq!(cfg.top_p.to_bits(), 1.0_f32.to_bits());
        assert_eq!(cfg.min_p.to_bits(), 0.0_f32.to_bits());
        assert_eq!(cfg.repetition_penalty.to_bits(), 1.0_f32.to_bits());
        assert!(!cfg.enable_thinking);
        assert_eq!(cfg.reasoning_budget, None);
        assert_eq!(cfg.enable_mtp, Some(false));
        assert_eq!(cfg.stop_token_ids, vec![1, 106]);
    }

    #[test]
    fn family_reads_the_top_level_model_type() {
        assert_eq!(
            family_from_config(
                r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text"}}"#
            ),
            Ok(Family::Gemma4)
        );
        assert_eq!(
            family_from_config(r#"{"model_type":"qwen3_5"}"#),
            Ok(Family::Qwen35)
        );
        for text in [
            r#"{"model_type":"qwen3_5_moe"}"#,
            r#"{"model_type":"llama"}"#,
            r#"{"text_config":{"model_type":"gemma4_text"}}"#,
            "not json",
        ] {
            assert!(family_from_config(text).is_err(), "{text}");
        }
    }

    #[test]
    fn prompt_from_stdin_is_kept_byte_for_byte() {
        let text = "  line one\n\tline two\n\n";
        let prompt = read_prompt(Path::new("-"), text.as_bytes()).expect("stdin prompt");
        assert_eq!(prompt, text);
    }

    #[test]
    fn prompt_from_a_file_is_kept_byte_for_byte_and_stdin_is_not_read() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("prompt.txt");
        let text = "Summarize:\r\n  indented\n";
        std::fs::write(&path, text).expect("write prompt");
        let prompt = read_prompt(&path, "stdin text".as_bytes()).expect("file prompt");
        assert_eq!(prompt, text);
    }

    #[test]
    fn prompt_must_be_non_empty_utf8() {
        let error = read_prompt(Path::new("-"), &b""[..]).expect_err("empty prompt");
        assert!(error.contains("empty"));
        let error = read_prompt(Path::new("-"), &b"\xff\xfe"[..]).expect_err("not UTF-8");
        assert!(error.contains("UTF-8"));
    }

    #[test]
    fn qwen_without_raw_is_refused_before_the_prompt_is_read() {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5"}"#,
        )
        .expect("write config");
        let mut args = parse(&[]);
        args.model = dir.path().to_path_buf();
        args.prompt_file = dir.path().join("missing-prompt.txt");
        let error = run(&args).expect_err("qwen needs --raw");
        assert!(error.contains("--raw"), "{error}");
    }

    #[test]
    fn output_is_the_text_and_one_trailing_newline() {
        let mut output = Vec::new();
        write_text("answer\nwith lines ", &mut output).expect("output should write");
        assert_eq!(output, b"answer\nwith lines \n");
    }

    fn finished(stop_reason: Option<StopReason>) -> GenerateOutput {
        GenerateOutput {
            text: "answer".into(),
            token_ids: vec![5, 6, 7],
            prompt_tokens: 1234,
            generated_tokens: 3,
            stopped: true,
            stop_reason,
            token_logprobs: Vec::new(),
        }
    }

    #[test]
    fn summary_line_names_counts_and_stop_reason() {
        for (reason, name) in [
            (Some(StopReason::Eos), "eos"),
            (Some(StopReason::Length), "length"),
            (Some(StopReason::Grammar), "grammar"),
            (Some(StopReason::KvFull), "kv_full"),
            (Some(StopReason::Interrupt), "interrupt"),
            (None, "none"),
        ] {
            assert_eq!(
                summary_line(&finished(reason)),
                format!("generate: prompt_tokens=1234 generated_tokens=3 stop_reason={name}")
            );
        }
    }

    fn echo(prompt: &str) -> Result<GenerateOutput, String> {
        let mut output = finished(Some(StopReason::Eos));
        output.text = format!("<{prompt}>");
        output.prompt_tokens = prompt.len();
        Ok(output)
    }

    fn result_lines(output: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(output)
            .expect("result lines are UTF-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("each result line is JSON"))
            .collect()
    }

    #[test]
    fn jsonl_writes_one_result_line_per_prompt_in_order() {
        let input = concat!(
            r#"{"prompt":"first"}"#,
            "\r\n",
            r#"{"prompt":" two\nlines "}"#,
            "\n",
            r#"{"prompt":"third"}"#,
        );
        let mut seen = Vec::new();
        let mut output = Vec::new();
        let tally = generate_lines(input.as_bytes(), &mut output, |prompt| {
            seen.push(prompt.to_owned());
            echo(prompt)
        })
        .expect("lines should run");
        assert_eq!(
            tally,
            Tally {
                prompts: 3,
                failed: 0
            }
        );
        assert_eq!(seen, ["first", " two\nlines ", "third"]);
        let lines = result_lines(&output);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["line"], 1);
        assert_eq!(
            lines[1],
            serde_json::json!({
                "line": 2,
                "text": "< two\nlines >",
                "prompt_tokens": 11,
                "generated_tokens": 3,
                "stop_reason": "eos",
            })
        );
        assert_eq!(lines[2]["text"], "<third>");
    }

    #[test]
    fn jsonl_answers_each_bad_line_with_an_error_and_keeps_going() {
        let requests: [&[u8]; 9] = [
            b"not json",
            b"",
            br#"["prompt"]"#,
            br#"{"text":"x"}"#,
            br#"{"prompt":7}"#,
            br#"{"prompt":""}"#,
            br#"{"prompt":"x","temperature":1}"#,
            b"{\"prompt\":\"\xff\"}",
            br#"{"prompt":"ok"}"#,
        ];
        let mut input = Vec::new();
        for request in requests {
            input.extend_from_slice(request);
            input.push(b'\n');
        }
        let mut calls = 0;
        let mut output = Vec::new();
        let tally = generate_lines(&input[..], &mut output, |prompt| {
            calls += 1;
            echo(prompt)
        })
        .expect("bad lines are answered, not fatal");
        assert_eq!(
            tally,
            Tally {
                prompts: 9,
                failed: 8
            }
        );
        assert_eq!(calls, 1);
        let lines = result_lines(&output);
        assert_eq!(lines.len(), 9);
        for (index, line) in lines[..8].iter().enumerate() {
            assert_eq!(line["line"], index + 1, "{line}");
            assert!(line["error"].is_string(), "{line}");
            assert!(line.get("text").is_none(), "{line}");
        }
        assert!(
            lines[6]["error"]
                .as_str()
                .is_some_and(|error| error.contains("temperature")),
            "{}",
            lines[6]
        );
        assert_eq!(lines[8]["text"], "<ok>");
    }

    #[test]
    fn jsonl_reports_a_failed_generation_on_its_line_and_continues() {
        let input = concat!(
            r#"{"prompt":"a"}"#,
            "\n",
            r#"{"prompt":"too long"}"#,
            "\n",
            r#"{"prompt":"b"}"#,
            "\n",
        );
        let mut output = Vec::new();
        let tally = generate_lines(input.as_bytes(), &mut output, |prompt| {
            if prompt == "too long" {
                Err("the prompt does not fit the context window".into())
            } else {
                echo(prompt)
            }
        })
        .expect("a failed generation is answered");
        assert_eq!(
            tally,
            Tally {
                prompts: 3,
                failed: 1
            }
        );
        let lines = result_lines(&output);
        assert_eq!(
            lines[1],
            serde_json::json!({ "line": 2, "error": "the prompt does not fit the context window" })
        );
        assert_eq!(lines[2]["text"], "<b>");
    }

    #[test]
    fn jsonl_with_no_lines_runs_nothing() {
        let mut output = Vec::new();
        let tally = generate_lines(
            &b""[..],
            &mut output,
            |_| -> Result<GenerateOutput, String> { panic!("no prompt to generate for") },
        )
        .expect("empty input reads");
        assert_eq!(
            tally,
            Tally {
                prompts: 0,
                failed: 0
            }
        );
        assert!(output.is_empty());
    }

    #[test]
    fn jsonl_stops_at_a_failed_write_or_flush() {
        for (stage, context) in [
            (FailureStage::Text, "write"),
            (FailureStage::Flush, "flush"),
        ] {
            let mut calls = 0;
            let input = concat!(r#"{"prompt":"a"}"#, "\n", r#"{"prompt":"b"}"#, "\n");
            let error = generate_lines(input.as_bytes(), &mut FailingWriter(stage), |prompt| {
                calls += 1;
                echo(prompt)
            })
            .expect_err("a failed output is fatal");
            assert!(error.contains(context), "{error}");
            assert!(error.contains("result line 1"), "{error}");
            assert_eq!(calls, 1);
        }
    }

    #[derive(Clone, Copy)]
    enum FailureStage {
        Text,
        Newline,
        Flush,
    }

    struct FailingWriter(FailureStage);

    impl Write for FailingWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if matches!(self.0, FailureStage::Text)
                || (matches!(self.0, FailureStage::Newline) && buffer == b"\n")
            {
                return Err(io::Error::other("intentional output failure"));
            }
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if matches!(self.0, FailureStage::Flush) {
                return Err(io::Error::other("intentional output failure"));
            }
            Ok(())
        }
    }

    #[test]
    fn output_propagates_text_newline_and_flush_errors() {
        for (stage, context) in [
            (FailureStage::Text, "write"),
            (FailureStage::Newline, "finish"),
            (FailureStage::Flush, "flush"),
        ] {
            let error = write_text("answer", &mut FailingWriter(stage))
                .expect_err("output failure should propagate");
            assert!(error.contains(context));
            assert!(error.contains("intentional output failure"));
        }
    }
}
