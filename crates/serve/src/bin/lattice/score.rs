use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use lattice_serve::serving_cpu::{ChoiceScores, GemmaCpuServing, QwenCpuText};

use super::generate::{Family, family};

/// How many choices one request line may hold.
const CHOICES: std::ops::RangeInclusive<usize> = 2..=16;

#[derive(clap::Args, Debug)]
pub(super) struct Args {
    /// Local Gemma 4 E2B or Qwen3.5 safetensors checkpoint directory
    #[arg(long, value_name = "DIR")]
    pub(super) model: PathBuf,
    /// JSON lines file, one {"prompt": "...", "choices": ["...", ...]} object
    /// per line. Use - for stdin.
    #[arg(long, value_name = "PATH")]
    pub(super) prompt_file: PathBuf,
    /// Use each prompt as given instead of wrapping it in the checkpoint's
    /// chat template as one user turn. Required for Qwen3.5 checkpoints.
    #[arg(long)]
    pub(super) raw: bool,
}

pub(super) fn run(args: &Args) -> Result<(), String> {
    let family = family(&args.model)?;
    if family == Family::Qwen35 && !args.raw {
        return Err(
            "Qwen3.5 checkpoints need --raw: score applies a chat template to Gemma 4 only".into(),
        );
    }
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
    let tally = score_lines(input, &mut stdout, |request| engine.score(request))?;
    eprintln!("{}", tally_line(&tally));
    status(&tally, &args.prompt_file)
}

#[derive(Debug, PartialEq, Eq)]
struct Tally {
    prompts: usize,
    failed: usize,
}

/// The tally a script reads from stderr: the line starting `score:`.
fn tally_line(tally: &Tally) -> String {
    format!("score: prompts={} failed={}", tally.prompts, tally.failed)
}

/// The outcome of a run: an error when the input held no lines or any line
/// failed, so the exit status is nonzero.
fn status(tally: &Tally, source: &Path) -> Result<(), String> {
    if tally.prompts == 0 {
        return Err(format!("{} holds no request lines", source.display()));
    }
    if tally.failed > 0 {
        return Err(format!(
            "{} of {} requests failed; each has an error line on stdout",
            tally.failed, tally.prompts
        ));
    }
    Ok(())
}

/// One request line: the prompt and the choices that may follow it.
#[derive(Debug, PartialEq)]
struct Request {
    prompt: String,
    choices: Vec<String>,
}

/// Score each line of `input` and write exactly one JSON line per input line
/// to `output`, in order, flushing after each. A line that is not a valid
/// request, or whose scoring fails, gets an `error` object and the lines
/// after it still run.
fn score_lines(
    mut input: impl BufRead,
    output: &mut impl Write,
    mut score: impl FnMut(&Request) -> Result<ChoiceScores, String>,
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
            .map_err(|error| format!("failed to read the request lines: {error}"))?;
        if read == 0 {
            return Ok(tally);
        }
        tally.prompts += 1;
        let number = tally.prompts;
        let value = match parse_request(&line).and_then(|request| score(&request)) {
            Ok(result) => serde_json::json!({
                "line": number,
                "prompt_tokens": result.prompt_tokens,
                "scores": result.scores,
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

/// A request line: a JSON object holding a non-empty string `prompt` and an
/// array `choices` of 2 to 16 non-empty strings, and nothing else.
fn parse_request(line: &[u8]) -> Result<Request, String> {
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
    let choices = match fields.remove("choices") {
        Some(serde_json::Value::Array(items)) => items
            .into_iter()
            .enumerate()
            .map(|(index, item)| match item {
                serde_json::Value::String(choice) if !choice.is_empty() => Ok(choice),
                serde_json::Value::String(_) => Err(format!("choice {index} is empty")),
                _ => Err(format!("choice {index} is not a string")),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("field `choices` is not an array".into()),
        None => return Err("missing field `choices`".into()),
    };
    if let Some(name) = fields.keys().next() {
        return Err(format!(
            "unknown field {name:?}: a request line holds only `prompt` and `choices`"
        ));
    }
    if prompt.is_empty() {
        return Err("field `prompt` is empty".into());
    }
    if !CHOICES.contains(&choices.len()) {
        return Err(format!(
            "field `choices` holds {} entries; a request needs {} to {}",
            choices.len(),
            CHOICES.start(),
            CHOICES.end()
        ));
    }
    Ok(Request { prompt, choices })
}

/// A loaded checkpoint, reused for every request line.
enum Engine {
    Gemma { serving: GemmaCpuServing, raw: bool },
    Qwen(QwenCpuText),
}

impl Engine {
    fn load(family: Family, args: &Args) -> Result<Self, String> {
        match family {
            Family::Gemma4 => Ok(Self::Gemma {
                serving: GemmaCpuServing::load(&args.model)
                    .map_err(|error| format!("failed to load model: {error}"))?,
                raw: args.raw,
            }),
            Family::Qwen35 => Ok(Self::Qwen(
                QwenCpuText::load(&args.model)
                    .map_err(|error| format!("failed to load model: {error}"))?,
            )),
        }
    }

    /// Score one request. Nothing is truncated: a prompt and choice that do
    /// not fit the context window are refused.
    fn score(&self, request: &Request) -> Result<ChoiceScores, String> {
        match self {
            Self::Gemma { serving, raw } => {
                let rendered;
                let prompt = if *raw {
                    request.prompt.as_str()
                } else {
                    rendered = serving
                        .render_user(&request.prompt)
                        .map_err(|error| error.message().to_owned())?;
                    rendered.as_str()
                };
                serving
                    .score_choices(prompt, &request.choices)
                    .map_err(|error| format!("scoring failed: {error}"))
            }
            Self::Qwen(model) => model
                .score_choices(&request.prompt, &request.choices)
                .map_err(|error| format!("scoring failed: {error}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;

    fn parse(extra: &[&str]) -> Args {
        let mut arguments = vec![
            "lattice",
            "score",
            "--model",
            "/models/gemma-4-e2b-it",
            "--prompt-file",
            "-",
        ];
        arguments.extend_from_slice(extra);
        let cli = Cli::try_parse_from(arguments).expect("score arguments should parse");
        let Command::Score { args } = cli.command else {
            panic!("expected the score command");
        };
        args
    }

    #[test]
    fn parser_reads_model_prompt_file_and_raw() {
        let args = parse(&[]);
        assert_eq!(args.model, PathBuf::from("/models/gemma-4-e2b-it"));
        assert_eq!(args.prompt_file, PathBuf::from("-"));
        assert!(!args.raw);
        assert!(parse(&["--raw"]).raw);
    }

    #[test]
    fn request_holds_a_prompt_and_two_to_sixteen_choices() {
        let request =
            parse_request(br#"{"prompt":"Capital of France?","choices":["Paris"," Lyon"]}"#)
                .expect("valid request");
        assert_eq!(
            request,
            Request {
                prompt: "Capital of France?".into(),
                choices: vec!["Paris".into(), " Lyon".into()],
            }
        );
        let sixteen: Vec<String> = (0..16).map(|i| format!("\"{i}\"")).collect();
        let line = format!(r#"{{"prompt":"p","choices":[{}]}}"#, sixteen.join(","));
        assert_eq!(parse_request(line.as_bytes()).unwrap().choices.len(), 16);
    }

    #[test]
    fn malformed_requests_are_refused_with_the_reason() {
        let seventeen: Vec<String> = (0..17).map(|i| format!("\"{i}\"")).collect();
        let too_many = format!(r#"{{"prompt":"p","choices":[{}]}}"#, seventeen.join(","));
        for (line, needle) in [
            (r#"["p"]"#, "not a JSON object"),
            ("not json", "not a JSON object"),
            (r#"{"choices":["a","b"]}"#, "missing field `prompt`"),
            (
                r#"{"prompt":7,"choices":["a","b"]}"#,
                "`prompt` is not a string",
            ),
            (r#"{"prompt":"","choices":["a","b"]}"#, "`prompt` is empty"),
            (r#"{"prompt":"p"}"#, "missing field `choices`"),
            (
                r#"{"prompt":"p","choices":"a"}"#,
                "`choices` is not an array",
            ),
            (r#"{"prompt":"p","choices":["a"]}"#, "holds 1 entries"),
            (r#"{"prompt":"p","choices":["a",""]}"#, "choice 1 is empty"),
            (
                r#"{"prompt":"p","choices":["a",2]}"#,
                "choice 1 is not a string",
            ),
            (
                r#"{"prompt":"p","choices":["a","b"],"max_tokens":4}"#,
                "unknown field \"max_tokens\"",
            ),
            (too_many.as_str(), "holds 17 entries"),
        ] {
            let error = parse_request(line.as_bytes()).expect_err(line);
            assert!(error.contains(needle), "{line}: {error}");
        }
    }

    fn result_lines(output: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(output)
            .expect("result lines are UTF-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("each result line is JSON"))
            .collect()
    }

    #[test]
    fn each_line_gets_one_result_in_order_and_failures_do_not_stop_the_run() {
        let input = concat!(
            r#"{"prompt":"first","choices":["a","bb"]}"#,
            "\n",
            r#"{"prompt":"second"}"#,
            "\r\n",
            r#"{"prompt":"refused","choices":["a","b"]}"#,
            "\n",
            r#"{"prompt":"fourth","choices":["x","y","zzz"]}"#,
        );
        let mut seen = Vec::new();
        let mut output = Vec::new();
        let tally = score_lines(input.as_bytes(), &mut output, |request| {
            seen.push(request.prompt.clone());
            if request.prompt == "refused" {
                return Err("scoring failed: too long".into());
            }
            Ok(ChoiceScores {
                prompt_tokens: request.prompt.len(),
                scores: request
                    .choices
                    .iter()
                    .map(|choice| -(choice.len() as f64) - 0.25)
                    .collect(),
            })
        })
        .expect("lines should run");
        assert_eq!(
            tally,
            Tally {
                prompts: 4,
                failed: 2
            }
        );
        assert_eq!(seen, ["first", "refused", "fourth"]);
        let lines = result_lines(&output);
        assert_eq!(lines.len(), 4);
        assert_eq!(
            lines[0],
            serde_json::json!({"line": 1, "prompt_tokens": 5, "scores": [-1.25, -2.25]})
        );
        assert_eq!(lines[1]["line"], 2);
        assert!(
            lines[1]["error"]
                .as_str()
                .unwrap()
                .contains("missing field `choices`")
        );
        assert_eq!(
            lines[2],
            serde_json::json!({"line": 3, "error": "scoring failed: too long"})
        );
        assert_eq!(
            lines[3],
            serde_json::json!({"line": 4, "prompt_tokens": 6, "scores": [-1.25, -1.25, -3.25]})
        );
    }

    #[test]
    fn tally_line_and_exit_rules() {
        let clean = Tally {
            prompts: 3,
            failed: 0,
        };
        assert_eq!(tally_line(&clean), "score: prompts=3 failed=0");
        assert!(status(&clean, Path::new("q.jsonl")).is_ok());
        let failed = Tally {
            prompts: 3,
            failed: 1,
        };
        assert_eq!(tally_line(&failed), "score: prompts=3 failed=1");
        let error = status(&failed, Path::new("q.jsonl")).expect_err("a failed line");
        assert!(error.contains("1 of 3 requests failed"), "{error}");
        let empty = Tally {
            prompts: 0,
            failed: 0,
        };
        let error = status(&empty, Path::new("q.jsonl")).expect_err("no lines");
        assert!(error.contains("holds no request lines"), "{error}");
    }

    #[test]
    fn a_blank_line_is_a_failed_request() {
        let mut output = Vec::new();
        let tally = score_lines("\n".as_bytes(), &mut output, |_| {
            panic!("a blank line is never scored")
        })
        .expect("lines should run");
        assert_eq!(
            tally,
            Tally {
                prompts: 1,
                failed: 1
            }
        );
        let lines = result_lines(&output);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["line"], 1);
        assert!(
            lines[0]["error"]
                .as_str()
                .unwrap()
                .contains("not a JSON object")
        );
    }

    fn tiny_qwen_engine() -> Engine {
        Engine::Qwen(QwenCpuText::from_model(
            lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context(64),
        ))
    }

    #[test]
    fn engine_scores_a_request_and_maps_a_refusal_to_its_reason() {
        // Zero weights give zero logits over the 97-id vocabulary, so every
        // token scores -ln(97) and a choice scores that times its length.
        let engine = tiny_qwen_engine();
        let per_token = -(97_f64.ln());
        let request = Request {
            prompt: "ab".into(),
            choices: vec!["c".into(), "dde".into()],
        };
        let result = engine.score(&request).expect("valid request");
        assert_eq!(result.prompt_tokens, 2);
        assert_eq!(result.scores.len(), 2);
        assert!(
            (result.scores[0] - per_token).abs() < 1e-9,
            "{:?}",
            result.scores
        );
        assert!(
            (result.scores[1] - 3.0 * per_token).abs() < 1e-9,
            "{:?}",
            result.scores
        );
        let too_long = Request {
            prompt: "a".repeat(60),
            choices: vec!["b".into(), "c".repeat(8)],
        };
        let error = engine
            .score(&too_long)
            .expect_err("over the context window");
        assert!(error.starts_with("scoring failed: "), "{error}");
        assert!(error.contains("exceed"), "{error}");
    }

    #[test]
    fn qwen_without_raw_is_refused_before_the_request_file_is_read() {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5"}"#,
        )
        .expect("write config");
        let mut args = parse(&[]);
        args.model = dir.path().to_path_buf();
        args.prompt_file = dir.path().join("missing-requests.jsonl");
        let error = run(&args).expect_err("qwen needs --raw");
        assert!(error.contains("--raw"), "{error}");
    }
}
