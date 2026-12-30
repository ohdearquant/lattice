//! HTTP serving cost against a real `lattice serve` process, or against the
//! standalone `lattice_serve` binary when `BENCH_BIN` names it.
//!
//! Spawns the `lattice` binary as `lattice serve` on an ephemeral loopback
//! port, waits for its `Listening on` line, then drives
//! `POST /v1/chat/completions` with a short and a long prompt, streaming and
//! non-streaming. Nothing here links the serving code: the process under
//! measurement is the shipped binary, so the same source measures both sides of
//! a change to the request path, including the handler composition that the
//! in-process `bench_serve_prepare` example never reaches.
//!
//! The binary is not built by this example. Build it first
//! (`cargo build --release -p lattice-serve --bin lattice`), then run this
//! example from the same profile; `BENCH_BIN` names a binary explicitly. The
//! sha256 of the binary that served the run is printed, so two arms that ran
//! the same executable are visible as such.
//!
//! A `BENCH_BIN` whose file name is `lattice_serve` is the standalone server
//! (`cargo build --release -p lattice-serve --bin lattice_serve --features
//! f16,metal-gpu,serve`). It takes no `serve` subcommand and no `--model-id`,
//! announces its address on its `OpenAI-compatible API on` line, and names the
//! model after the checkpoint directory, so that is the name the requests carry.
//! Everything else, the requests and the certification, is the same.
//!
//! Certification. A run is refused (nonzero exit) rather than reported when
//! the model directory holds no checkpoint, when the server exits before it
//! listens (whatever its status), when the address it announces is not the
//! port this run selected, when a request fails, when a non-streaming response
//! reports zero `usage.completion_tokens`, an empty `choices[0].message.content`
//! or an empty `finish_reason`, when `usage.completion_tokens` exceeds the
//! request's `max_tokens`, when a `finish_reason` is not one `lattice serve`
//! emits (`stop`, `length`), and when a stream carries an error event, an event
//! whose data is empty or not JSON, no content delta, more content deltas than
//! `max_tokens`, no (or an empty) finish reason, no `[DONE]` terminator, or any
//! event after `[DONE]`. A response body, including the body of a non-2xx
//! reply, is read to its end, so a body that keeps arriving past the request
//! deadline (a server that leaves a stream open after `[DONE]`, or trickles
//! bytes) is refused at the first read that returns after that deadline: the
//! deadline is checked between reads. A read already blocked when the deadline
//! passes is bounded by the HTTP client's own whole-request timeout, which
//! `ureq` 3 applies to body reads as well as to the headers, and which is set
//! 2 s after this deadline, so that read fails about 2 s later. Streaming
//! chunks carry no `usage` object, so a stream is certified by its content
//! deltas and reports `completion_tokens=na`.
//!
//! Env:
//!   LATTICE_MODEL_DIR          checkpoint directory (default
//!                              $HOME/.lattice/models/qwen3.5-0.8b; HOME must
//!                              be set when LATTICE_MODEL_DIR is not)
//!   BENCH_BIN                  `lattice` binary (default: next to this
//!                              example's profile directory), or the
//!                              `lattice_serve` binary
//!   BENCH_RUNS                 measured runs per case and mode, after one
//!                              untimed warmup (default 5)
//!   BENCH_MAX_TOKENS           `max_tokens` per request, 1..=4096 (default 32)
//!   BENCH_LONG_REPEATS         repetitions of the long-prompt paragraph
//!                              (default 100); `prompt_tokens` reports what
//!                              that came to
//!   BENCH_STARTUP_TIMEOUT_SECS wait for `Listening on` (default 900)
//!   BENCH_REQUEST_TIMEOUT_SECS total wall clock per request, from the start of
//!                              the request to the end of the response body
//!                              (default 900); a body that keeps arriving is
//!                              refused at the first read that returns after
//!                              this deadline, a read already blocked then ends
//!                              at the client timeout, about 2 s later; the
//!                              connect itself is capped at 10 s or this
//!                              value, whichever is smaller
//!   BENCH_STDERR_MARKER        substring to count in the server's stderr;
//!                              both servers write one `[route] served ...`
//!                              line for each Qwen Metal or Gemma CPU request;
//!                              `lattice serve` also writes one for each Qwen
//!                              CPU request,
//!                              naming the family, backend, mode and the
//!                              shared decoder driver's counters, so a pattern
//!                              such as `driver=shared` counts the requests
//!                              that went through the driver
//!   BENCH_EMBEDDING_MODEL      embedding checkpoint directory; when set the
//!                              server is started with `--embedding-model DIR`
//!                              and `POST /v1/embeddings` is measured with one
//!                              text and with a batch of texts. `lattice serve`
//!                              takes a pooled vision-language checkpoint there,
//!                              `lattice_serve` a BERT-family text encoder
//!   BENCH_CHAT                 `1` (default) measures the chat cases, `0`
//!                              skips them; `0` needs BENCH_EMBEDDING_MODEL
//!
//! Output:
//!   ROUTE binary=<path> binary_bytes=<n> binary_sha256=<hex> model_dir=<dir>
//!     format=<safetensors|q4> family=<qwen35|gemma4> embedding_model=<dir|none>
//!   STARTUP startup_ms=<f>
//!   RESULT case=<short|long> mode=<nonstream|stream> run=<n>
//!     prompt_tokens=<n|na> completion_tokens=<n|na> deltas=<n|na>
//!     first_event_ms=<f|na> first_delta_ms=<f|na> total_ms=<f> finish=<reason>
//!   RESULT case=<embed_one|embed_batch> mode=embedding run=<n> items=<n>
//!     dimensions=<n> prompt_tokens=<n> total_ms=<f>
//!                          (only with BENCH_EMBEDDING_MODEL)
//!   MARKER pattern=<p> count=<n> requests=<n>   (only with BENCH_STDERR_MARKER)
//!   SERVER_STDERR <line>
//!   SKIP reason=<...>      (exit status 2: nothing was measured)
//!   REFUSED reason=<...>   (exit status 1)
//!
//! `total_ms` starts before the request is serialized and ends when the whole
//! response body has been read: the complete JSON body for `nonstream`, the end
//! of the chunked body (after `[DONE]`) for `stream`. Certification happens
//! after the clock stops. `first_event_ms` is the first SSE event (the role
//! chunk) and `first_delta_ms` is the first event carrying text, each taken when
//! the event's closing blank line has been read, on the same clock as
//! `total_ms`. Neither this example nor the `lattice serve` process it spawns
//! calls `gpu_test_lock()`, so on a Metal host the machine-wide GPU lock is the
//! caller's to hold for the whole window: `scripts/bench-command.sh --durable`
//! takes it. On macOS this example requires the supervisor's
//! `LATTICE_BENCH_LOCK_STATUS` receipt before starting the server. The explicit
//! `--unsupervised` flag permits a run without that receipt and labels its
//! numbers uncertified. A receipt is a cooperative status report, not proof
//! against a stale or forged file.

use lattice_weights::model_format::{ModelFormat, detect_family, detect_format};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MODEL_ID: &str = "bench-model";
const LISTENING_PREFIX: &str = "Listening on ";
// The standalone server's own announcement, `<prefix>ADDR/v1`.
const STANDALONE_LISTENING_PREFIX: &str = "[lattice_serve] OpenAI-compatible API on http://";
const STANDALONE_BINARY: &str = "lattice_serve";
const SERVER_MAX_TOKENS_CAP: usize = 4096;
const STDERR_TAIL_LINES: usize = 20;
const POLL: Duration = Duration::from_millis(25);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const SPAWN_ATTEMPTS: usize = 10;
const SPAWN_RETRY_PAUSE: Duration = Duration::from_millis(10);
// The HTTP client's own whole-request deadline, set this much after the one this
// example enforces. It only bounds a read that is already blocked when the
// example's deadline passes (waiting for response headers, or a silent stall),
// where no application code is running to notice.
const TRANSPORT_GRACE: Duration = Duration::from_secs(2);
// The finish reasons `lattice serve` emits: it maps the engine's `stopped` flag
// to `stop` or `length` and nothing else (`serve::finish_reason`).
const SERVER_FINISH_REASONS: [&str; 2] = ["stop", "length"];
const SHORT_PROMPT: &str = "Name three primary colors and say which one you like best.";
const LONG_PARAGRAPH: &str = "The quick brown fox jumps over the lazy dog while the river keeps running past the old stone bridge.";
const LONG_QUESTION: &str = "Summarize the passage above in one sentence.";
const EMBED_BATCH_ITEMS: usize = 8;
const EMBED_TEXT: &str =
    "A short passage about rivers, bridges and the towns that grew beside them.";

#[derive(Debug)]
enum Refusal {
    BadConfig(String),
    BinaryAbsent(String),
    ModelAbsent(String),
    Spawn(String),
    ServerExited {
        status: String,
        stderr_tail: String,
    },
    NotListening {
        waited_secs: u64,
        stderr_tail: String,
    },
    AnnouncedAddress {
        expected: String,
        announced: String,
    },
    Transport(String),
    HttpStatus {
        status: u16,
        body: String,
    },
    Timeout {
        waited_secs: u64,
    },
    MalformedBody(String),
    ServerError(String),
    ZeroCompletionTokens,
    EmptyContent,
    EmptyFinishReason,
    UnknownFinishReason(String),
    TokensOverBudget {
        reported: u64,
        max_tokens: u64,
    },
    StreamError(String),
    NoContentDelta,
    StreamUnfinished,
    DataAfterDone,
    UnterminatedEvent,
    EmbeddingShape(String),
}

impl Refusal {
    fn exit_code(&self) -> i32 {
        match self {
            Self::BinaryAbsent(_) | Self::ModelAbsent(_) => 2,
            _ => 1,
        }
    }

    fn verdict(&self) -> &'static str {
        if self.exit_code() == 2 {
            "SKIP"
        } else {
            "REFUSED"
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadConfig(why) => write!(f, "bad_config {why}"),
            Self::BinaryAbsent(path) => write!(f, "binary_absent path={path}"),
            Self::ModelAbsent(why) => write!(f, "checkpoint_absent {why}"),
            Self::Spawn(why) => write!(f, "spawn_failed {why}"),
            Self::ServerExited {
                status,
                stderr_tail,
            } => write!(
                f,
                "server_exited_before_listening status={status} stderr_tail={stderr_tail:?}"
            ),
            Self::NotListening {
                waited_secs,
                stderr_tail,
            } => write!(
                f,
                "server_not_listening waited_secs={waited_secs} stderr_tail={stderr_tail:?}"
            ),
            Self::AnnouncedAddress {
                expected,
                announced,
            } => write!(
                f,
                "announced_address_mismatch expected={expected} announced={announced:?}"
            ),
            Self::Transport(why) => write!(f, "transport {why}"),
            Self::HttpStatus { status, body } => write!(f, "http_status={status} body={body:?}"),
            Self::Timeout { waited_secs } => write!(f, "request_timeout waited_secs={waited_secs}"),
            Self::MalformedBody(why) => write!(f, "malformed_response {why}"),
            Self::ServerError(error) => write!(f, "server_error {error}"),
            Self::ZeroCompletionTokens => write!(f, "zero_completion_tokens"),
            Self::EmptyContent => write!(f, "empty_message_content"),
            Self::EmptyFinishReason => write!(f, "empty_finish_reason"),
            Self::UnknownFinishReason(reason) => {
                write!(f, "unknown_finish_reason {reason:?}")
            }
            Self::TokensOverBudget {
                reported,
                max_tokens,
            } => write!(
                f,
                "tokens_over_budget reported={reported} max_tokens={max_tokens}"
            ),
            Self::StreamError(error) => write!(f, "stream_error {error}"),
            Self::NoContentDelta => write!(f, "stream_without_content_delta"),
            Self::StreamUnfinished => write!(f, "stream_without_finish_reason_or_done"),
            Self::DataAfterDone => write!(f, "stream_event_after_done"),
            Self::UnterminatedEvent => write!(f, "stream_ended_inside_an_event"),
            Self::EmbeddingShape(why) => write!(f, "embedding_response {why}"),
        }
    }
}

struct Config {
    bin: PathBuf,
    model_dir: PathBuf,
    runs: usize,
    max_tokens: usize,
    long_repeats: usize,
    startup_timeout: Duration,
    request_timeout: Duration,
    marker: Option<String>,
    embedding_model: Option<PathBuf>,
    chat: bool,
}

fn positive(
    lookup: &dyn Fn(&str) -> Option<String>,
    name: &str,
    default: usize,
) -> Result<usize, Refusal> {
    match lookup(name) {
        None => Ok(default),
        Some(raw) => match raw.trim().parse::<usize>() {
            Ok(value) if value > 0 => Ok(value),
            _ => Err(Refusal::BadConfig(format!(
                "{name}={raw:?} is not a positive integer"
            ))),
        },
    }
}

impl Config {
    fn from_env() -> Result<Self, Refusal> {
        Self::from_lookup(&|name| std::env::var(name).ok())
    }

    fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, Refusal> {
        let model_dir = match lookup("LATTICE_MODEL_DIR") {
            Some(dir) => PathBuf::from(dir),
            None => {
                let home = lookup("HOME").ok_or_else(|| {
                    Refusal::BadConfig("set LATTICE_MODEL_DIR or HOME".to_string())
                })?;
                PathBuf::from(home).join(".lattice/models/qwen3.5-0.8b")
            }
        };
        let bin = match lookup("BENCH_BIN") {
            Some(path) => PathBuf::from(path),
            None => default_binary()?,
        };
        let max_tokens = positive(lookup, "BENCH_MAX_TOKENS", 32)?;
        if max_tokens > SERVER_MAX_TOKENS_CAP {
            return Err(Refusal::BadConfig(format!(
                "BENCH_MAX_TOKENS={max_tokens} exceeds the server cap {SERVER_MAX_TOKENS_CAP}"
            )));
        }
        let marker = match lookup("BENCH_STDERR_MARKER") {
            None => None,
            Some(pattern) if pattern.is_empty() => {
                return Err(Refusal::BadConfig(
                    "BENCH_STDERR_MARKER must not be empty".to_string(),
                ));
            }
            Some(pattern) => Some(pattern),
        };
        let embedding_model = match lookup("BENCH_EMBEDDING_MODEL") {
            None => None,
            Some(dir) if dir.is_empty() => {
                return Err(Refusal::BadConfig(
                    "BENCH_EMBEDDING_MODEL must not be empty".to_string(),
                ));
            }
            Some(dir) => Some(PathBuf::from(dir)),
        };
        let chat = match lookup("BENCH_CHAT").as_deref() {
            None | Some("1") => true,
            Some("0") => false,
            Some(other) => {
                return Err(Refusal::BadConfig(format!(
                    "BENCH_CHAT={other:?} must be 0 or 1"
                )));
            }
        };
        if !chat && embedding_model.is_none() {
            return Err(Refusal::BadConfig(
                "BENCH_CHAT=0 measures nothing without BENCH_EMBEDDING_MODEL".to_string(),
            ));
        }
        Ok(Self {
            bin,
            model_dir,
            runs: positive(lookup, "BENCH_RUNS", 5)?,
            max_tokens,
            long_repeats: positive(lookup, "BENCH_LONG_REPEATS", 100)?,
            startup_timeout: Duration::from_secs(positive(
                lookup,
                "BENCH_STARTUP_TIMEOUT_SECS",
                900,
            )? as u64),
            request_timeout: Duration::from_secs(positive(
                lookup,
                "BENCH_REQUEST_TIMEOUT_SECS",
                900,
            )? as u64),
            marker,
            embedding_model,
            chat,
        })
    }
}

fn default_binary() -> Result<PathBuf, Refusal> {
    let exe = std::env::current_exe().map_err(|e| Refusal::BinaryAbsent(e.to_string()))?;
    let profile_dir = exe
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| Refusal::BinaryAbsent(exe.display().to_string()))?;
    Ok(profile_dir.join(format!("lattice{}", std::env::consts::EXE_SUFFIX)))
}

fn binary_identity(path: &Path) -> Result<(usize, String), Refusal> {
    let bytes = std::fs::read(path)
        .map_err(|e| Refusal::BinaryAbsent(format!("{}: {e}", path.display())))?;
    Ok((
        bytes.len(),
        lattice_inference_core::hex_lower(&Sha256::digest(&bytes)),
    ))
}

fn format_name(format: ModelFormat) -> &'static str {
    match format {
        ModelFormat::Safetensors => "safetensors",
        ModelFormat::Q4 => "q4",
        ModelFormat::MlxQuantized => "mlx-quantized",
        ModelFormat::Gguf => "gguf",
        ModelFormat::Refused => "refused",
        _ => "unknown",
    }
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn tail(lines: &[String]) -> String {
    let from = lines.len().saturating_sub(STDERR_TAIL_LINES);
    lines[from..].join("\n")
}

struct Server {
    child: Child,
    stderr: Arc<Mutex<Vec<String>>>,
    reader: Option<JoinHandle<()>>,
}

impl Server {
    fn stderr_lines(&self) -> Vec<String> {
        self.stderr
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The address a server's stderr line announces, if it is an announcement:
/// `lattice serve` writes `Listening on ADDR  (model: ...)` and `lattice_serve`
/// writes `[lattice_serve] OpenAI-compatible API on http://ADDR/v1`.
fn announced_address(line: &str) -> Option<String> {
    if let Some(rest) = line.strip_prefix(LISTENING_PREFIX) {
        return Some(rest.split_whitespace().next().unwrap_or("").to_string());
    }
    line.strip_prefix(STANDALONE_LISTENING_PREFIX)
        .map(|rest| rest.split('/').next().unwrap_or("").to_string())
}

fn read_stderr(
    stderr: impl Read,
    lines: &Mutex<Vec<String>>,
    listening: &mpsc::Sender<(Instant, String)>,
) {
    let mut reader = BufReader::new(stderr);
    let mut raw = Vec::new();
    let mut announced = false;
    loop {
        raw.clear();
        match reader.read_until(b'\n', &mut raw) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let line = String::from_utf8_lossy(&raw)
            .trim_end_matches(['\r', '\n'])
            .to_string();
        let seen_at = Instant::now();
        let address = if announced {
            None
        } else {
            announced_address(&line)
        };
        lines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(line);
        if let Some(address) = address {
            announced = true;
            let _ = listening.send((seen_at, address));
        }
    }
}

fn spawn_with_text_busy_retry<T>(
    mut spawn: impl FnMut() -> std::io::Result<T>,
    mut pause: impl FnMut(Duration),
) -> std::io::Result<T> {
    let mut attempts = 0;
    loop {
        attempts += 1;
        match spawn() {
            Err(error)
                if cfg!(target_os = "linux")
                    && error.raw_os_error() == Some(26)
                    && attempts < SPAWN_ATTEMPTS =>
            {
                pause(SPAWN_RETRY_PAUSE);
            }
            result => return result,
        }
    }
}

fn start_server(
    mut command: Command,
    timeout: Duration,
    expected_addr: &str,
) -> Result<(Server, f64), Refusal> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let started = Instant::now();
    let child = spawn_with_text_busy_retry(|| command.spawn(), std::thread::sleep)
        .map_err(|e| Refusal::Spawn(e.to_string()))?;
    let mut server = Server {
        child,
        stderr: Arc::new(Mutex::new(Vec::new())),
        reader: None,
    };
    let Some(stderr) = server.child.stderr.take() else {
        return Err(Refusal::Spawn("child stderr was not piped".to_string()));
    };
    let (listening_tx, listening_rx) = mpsc::channel::<(Instant, String)>();
    let lines = Arc::clone(&server.stderr);
    let reader = std::thread::Builder::new()
        .name("serve-stderr".to_string())
        .spawn(move || read_stderr(stderr, &lines, &listening_tx))
        .map_err(|e| Refusal::Spawn(format!("stderr reader thread: {e}")))?;
    server.reader = Some(reader);
    loop {
        match listening_rx.recv_timeout(POLL) {
            Ok((at, announced)) => {
                // Exact match on purpose: a different spelling of the address
                // (`localhost:PORT`) is refused rather than resolved, since a
                // refusal costs a rerun and a wrong accept measures another server.
                if announced != expected_addr {
                    return Err(Refusal::AnnouncedAddress {
                        expected: expected_addr.to_string(),
                        announced,
                    });
                }
                return Ok((server, at.duration_since(started).as_secs_f64() * 1000.0));
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => std::thread::sleep(POLL),
        }
        let exited = server
            .child
            .try_wait()
            .map_err(|e| Refusal::Spawn(e.to_string()))?;
        if let Some(status) = exited {
            let grace = Instant::now();
            while server
                .reader
                .as_ref()
                .is_some_and(|reader| !reader.is_finished())
                && grace.elapsed() < Duration::from_secs(1)
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            return Err(Refusal::ServerExited {
                status: status.to_string(),
                stderr_tail: tail(&server.stderr_lines()),
            });
        }
        if started.elapsed() > timeout {
            return Err(Refusal::NotListening {
                waited_secs: timeout.as_secs(),
                stderr_tail: tail(&server.stderr_lines()),
            });
        }
    }
}

fn free_loopback_port() -> Result<u16, Refusal> {
    let listener =
        std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| Refusal::Spawn(e.to_string()))?;
    listener
        .local_addr()
        .map(|addr| addr.port())
        .map_err(|e| Refusal::Spawn(e.to_string()))
}

fn is_standalone(bin: &Path) -> bool {
    bin.file_stem()
        .is_some_and(|stem| stem == STANDALONE_BINARY)
}

/// The model name a request carries: `lattice serve` is started with
/// `--model-id`, the standalone server names its model after the directory.
fn served_model_name(cfg: &Config) -> String {
    if is_standalone(&cfg.bin) {
        cfg.model_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("lattice")
            .to_string()
    } else {
        MODEL_ID.to_string()
    }
}

fn serve_command(cfg: &Config, port: u16) -> Command {
    let mut command = Command::new(&cfg.bin);
    if is_standalone(&cfg.bin) {
        command
            .arg("--model")
            .arg(&cfg.model_dir)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string());
        if let Some(dir) = &cfg.embedding_model {
            command.arg("--embedding-model").arg(dir);
        }
        return command;
    }
    command
        .arg("serve")
        .arg("--model")
        .arg(&cfg.model_dir)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--model-id")
        .arg(MODEL_ID);
    if let Some(dir) = &cfg.embedding_model {
        command.arg("--embedding-model").arg(dir);
    }
    command
}

#[derive(Debug)]
struct NonStreamStats {
    prompt_tokens: u64,
    completion_tokens: u64,
    finish_reason: String,
}

fn check_finish_reason(reason: &str) -> Result<(), Refusal> {
    if reason.is_empty() {
        return Err(Refusal::EmptyFinishReason);
    }
    if !SERVER_FINISH_REASONS.contains(&reason) {
        return Err(Refusal::UnknownFinishReason(reason.to_string()));
    }
    Ok(())
}

fn certify_nonstream(body: &str, max_tokens: u64) -> Result<NonStreamStats, Refusal> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| Refusal::MalformedBody(e.to_string()))?;
    if let Some(error) = value.get("error") {
        return Err(Refusal::ServerError(error.to_string()));
    }
    let completion_tokens = value["usage"]["completion_tokens"]
        .as_u64()
        .ok_or_else(|| {
            Refusal::MalformedBody(
                "usage.completion_tokens is missing or not an integer".to_string(),
            )
        })?;
    let prompt_tokens = value["usage"]["prompt_tokens"].as_u64().ok_or_else(|| {
        Refusal::MalformedBody("usage.prompt_tokens is missing or not an integer".to_string())
    })?;
    if completion_tokens == 0 {
        return Err(Refusal::ZeroCompletionTokens);
    }
    if completion_tokens > max_tokens {
        return Err(Refusal::TokensOverBudget {
            reported: completion_tokens,
            max_tokens,
        });
    }
    let finish_reason = value["choices"][0]["finish_reason"]
        .as_str()
        .ok_or_else(|| Refusal::MalformedBody("choices[0].finish_reason is missing".to_string()))?
        .to_string();
    check_finish_reason(&finish_reason)?;
    let content = value["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| {
            Refusal::MalformedBody("choices[0].message.content is missing".to_string())
        })?;
    if content.is_empty() {
        return Err(Refusal::EmptyContent);
    }
    Ok(NonStreamStats {
        prompt_tokens,
        completion_tokens,
        finish_reason,
    })
}

fn sse_data(line: &str) -> Option<&str> {
    let line = line.trim_end_matches(['\r', '\n']);
    let data = line.strip_prefix("data:")?;
    Some(data.strip_prefix(' ').unwrap_or(data))
}

/// Collects the `data:` lines of one server-sent event. An event ends at a blank
/// line, and its data is the lines joined with `\n`, so a JSON document split
/// across several `data:` lines is parsed whole.
#[derive(Default)]
struct SseEventBuffer {
    data: Vec<String>,
}

impl SseEventBuffer {
    /// Takes one line of the body. Returns the event's data when this line is the
    /// blank line that completes an event that carried a `data:` field, even when
    /// that data is empty: an empty payload is the caller's to refuse, not ours to
    /// drop.
    fn push_line(&mut self, line: &str) -> Option<String> {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            if self.data.is_empty() {
                return None;
            }
            let event = self.data.join("\n");
            self.data.clear();
            return Some(event);
        }
        if let Some(data) = sse_data(line) {
            self.data.push(data.to_string());
        }
        None
    }

    fn is_pending(&self) -> bool {
        !self.data.is_empty()
    }
}

#[derive(Debug, Default)]
struct StreamTally {
    first_event_ms: Option<f64>,
    first_delta_ms: Option<f64>,
    content_deltas: usize,
    finish_reason: Option<String>,
    error: Option<String>,
    saw_done: bool,
    after_done: bool,
}

impl StreamTally {
    fn feed_data(&mut self, data: &str, elapsed_ms: f64) -> Result<(), Refusal> {
        if self.saw_done {
            self.after_done = true;
            return Ok(());
        }
        if data == "[DONE]" {
            self.saw_done = true;
            return Ok(());
        }
        if data.is_empty() {
            return Err(Refusal::MalformedBody(
                "stream event with an empty data payload".to_string(),
            ));
        }
        let value: Value =
            serde_json::from_str(data).map_err(|e| Refusal::MalformedBody(e.to_string()))?;
        if let Some(error) = value.get("error") {
            self.error = Some(error.to_string());
            return Ok(());
        }
        self.first_event_ms.get_or_insert(elapsed_ms);
        let choice = &value["choices"][0];
        if let Some(text) = choice["delta"]["content"].as_str()
            && !text.is_empty()
        {
            self.content_deltas += 1;
            self.first_delta_ms.get_or_insert(elapsed_ms);
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finish_reason = Some(reason.to_string());
        }
        Ok(())
    }
}

#[derive(Debug)]
struct StreamStats {
    deltas: usize,
    first_event_ms: f64,
    first_delta_ms: f64,
    finish_reason: String,
}

// A delta is sent for at most one generated token, so more content deltas than
// `max_tokens` cannot come from a server that honoured the request.
fn certify_stream(tally: &StreamTally, max_tokens: u64) -> Result<StreamStats, Refusal> {
    if tally.after_done {
        return Err(Refusal::DataAfterDone);
    }
    if let Some(error) = &tally.error {
        return Err(Refusal::StreamError(error.clone()));
    }
    let (Some(first_event_ms), Some(first_delta_ms)) = (tally.first_event_ms, tally.first_delta_ms)
    else {
        return Err(Refusal::NoContentDelta);
    };
    if tally.content_deltas as u64 > max_tokens {
        return Err(Refusal::TokensOverBudget {
            reported: tally.content_deltas as u64,
            max_tokens,
        });
    }
    let Some(finish_reason) = tally.finish_reason.clone() else {
        return Err(Refusal::StreamUnfinished);
    };
    check_finish_reason(&finish_reason)?;
    if !tally.saw_done {
        return Err(Refusal::StreamUnfinished);
    }
    Ok(StreamStats {
        deltas: tally.content_deltas,
        first_event_ms,
        first_delta_ms,
        finish_reason,
    })
}

struct Client {
    agent: ureq::Agent,
    base: String,
    request_timeout: Duration,
}

impl Client {
    fn new(base: String, request_timeout: Duration) -> Self {
        Self {
            agent: ureq::Agent::config_builder()
                .http_status_as_error(false)
                .proxy(None)
                .timeout_connect(Some(CONNECT_TIMEOUT.min(request_timeout)))
                .timeout_global(Some(request_timeout.saturating_add(TRANSPORT_GRACE)))
                .build()
                .into(),
            base,
            request_timeout,
        }
    }

    fn check_health(&self) -> Result<(), Refusal> {
        match self.agent.get(&format!("{}/health", self.base)).call() {
            Ok(response) if response.status() == 200 => Ok(()),
            Ok(response) if response.status().as_u16() < 400 => Err(Refusal::HttpStatus {
                status: response.status().as_u16(),
                body: String::new(),
            }),
            Ok(response) => Err(Refusal::HttpStatus {
                status: response.status().as_u16(),
                body: response.into_body().read_to_string().unwrap_or_default(),
            }),
            Err(e) => Err(self.transport_refusal(&e)),
        }
    }

    fn io_refusal(&self, error: &std::io::Error) -> Refusal {
        let wrapped_timeout = error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<ureq::Error>())
            .is_some_and(|inner| matches!(inner, ureq::Error::Timeout(_)));
        if error.kind() == std::io::ErrorKind::TimedOut || wrapped_timeout {
            Refusal::Timeout {
                waited_secs: self.request_timeout.as_secs(),
            }
        } else {
            Refusal::Transport(error.to_string())
        }
    }

    fn transport_refusal(&self, error: &ureq::Error) -> Refusal {
        match error {
            ureq::Error::Timeout(_) => Refusal::Timeout {
                waited_secs: self.request_timeout.as_secs(),
            },
            ureq::Error::Io(io) => self.io_refusal(io),
            _ => Refusal::Transport(error.to_string()),
        }
    }

    fn post_chat(
        &self,
        body: &Value,
        deadline: Instant,
    ) -> Result<ureq::http::Response<ureq::Body>, Refusal> {
        self.post_json("/v1/chat/completions", body, deadline)
    }

    fn post_json(
        &self,
        path: &str,
        body: &Value,
        deadline: Instant,
    ) -> Result<ureq::http::Response<ureq::Body>, Refusal> {
        let bytes = serde_json::to_vec(body).map_err(|e| Refusal::MalformedBody(e.to_string()))?;
        match self
            .agent
            .post(&format!("{}{path}", self.base))
            .header("content-type", "application/json")
            .send(&bytes[..])
        {
            Ok(response) if response.status().as_u16() < 400 => Ok(response),
            Ok(response) => {
                let status = response.status().as_u16();
                match self.read_body(response.into_body().into_reader(), deadline) {
                    Err(timeout @ Refusal::Timeout { .. }) => Err(timeout),
                    Err(_) => Err(Refusal::HttpStatus {
                        status,
                        body: String::new(),
                    }),
                    Ok(body) => Err(Refusal::HttpStatus { status, body }),
                }
            }
            Err(e) => Err(self.transport_refusal(&e)),
        }
    }

    fn deadline_from(&self, start: Instant) -> Result<Instant, Refusal> {
        start.checked_add(self.request_timeout).ok_or_else(|| {
            Refusal::BadConfig("BENCH_REQUEST_TIMEOUT_SECS overflows the clock".to_string())
        })
    }

    fn check_deadline(&self, deadline: Instant) -> Result<(), Refusal> {
        if Instant::now() >= deadline {
            return Err(Refusal::Timeout {
                waited_secs: self.request_timeout.as_secs(),
            });
        }
        Ok(())
    }

    fn read_body(&self, mut reader: impl Read, deadline: Instant) -> Result<String, Refusal> {
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            self.check_deadline(deadline)?;
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => bytes.extend_from_slice(&chunk[..read]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(self.io_refusal(&e)),
            }
        }
        self.check_deadline(deadline)?;
        String::from_utf8(bytes)
            .map_err(|e| Refusal::MalformedBody(format!("response body is not UTF-8: {e}")))
    }

    fn run_nonstream(&self, body: &Value) -> Result<(NonStreamStats, f64), Refusal> {
        let start = Instant::now();
        let deadline = self.deadline_from(start)?;
        let max_tokens = requested_max_tokens(body)?;
        let response = self.post_chat(body, deadline)?;
        let text = self.read_body(response.into_body().into_reader(), deadline)?;
        let total_ms = ms(start);
        Ok((certify_nonstream(&text, max_tokens)?, total_ms))
    }

    fn run_embeddings(&self, body: &Value) -> Result<(EmbeddingStats, f64), Refusal> {
        let start = Instant::now();
        let deadline = self.deadline_from(start)?;
        let items = requested_items(body)?;
        let response = self.post_json("/v1/embeddings", body, deadline)?;
        let text = self.read_body(response.into_body().into_reader(), deadline)?;
        let total_ms = ms(start);
        Ok((certify_embeddings(&text, items)?, total_ms))
    }

    fn run_stream(&self, body: &Value) -> Result<(StreamStats, f64), Refusal> {
        let start = Instant::now();
        let deadline = self.deadline_from(start)?;
        let max_tokens = requested_max_tokens(body)?;
        let response = self.post_chat(body, deadline)?;
        let mut reader = BufReader::new(response.into_body().into_reader());
        let mut tally = StreamTally::default();
        let mut events = SseEventBuffer::default();
        let mut line = String::new();
        loop {
            self.check_deadline(deadline)?;
            line.clear();
            let read = reader
                .read_line(&mut line)
                .map_err(|e| self.io_refusal(&e))?;
            if read == 0 {
                break;
            }
            if let Some(data) = events.push_line(&line) {
                tally.feed_data(&data, ms(start))?;
            }
        }
        self.check_deadline(deadline)?;
        let total_ms = ms(start);
        if events.is_pending() {
            return Err(Refusal::UnterminatedEvent);
        }
        Ok((certify_stream(&tally, max_tokens)?, total_ms))
    }
}

fn requested_max_tokens(body: &Value) -> Result<u64, Refusal> {
    body["max_tokens"].as_u64().ok_or_else(|| {
        Refusal::BadConfig("the request body carries no integer max_tokens".to_string())
    })
}

#[derive(Debug, PartialEq)]
struct EmbeddingStats {
    dimensions: usize,
    prompt_tokens: u64,
}

fn requested_items(body: &Value) -> Result<usize, Refusal> {
    body["input"]
        .as_array()
        .map(Vec::len)
        .filter(|&items| items > 0)
        .ok_or_else(|| {
            Refusal::BadConfig(
                "the embeddings request carries no non-empty input array".to_string(),
            )
        })
}

/// Certifies a `/v1/embeddings` body: one finite, non-empty vector per input,
/// in input order, all of one width, and a positive `usage.prompt_tokens`.
fn certify_embeddings(body: &str, items: usize) -> Result<EmbeddingStats, Refusal> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| Refusal::MalformedBody(e.to_string()))?;
    if let Some(error) = value.get("error") {
        return Err(Refusal::ServerError(error.to_string()));
    }
    let data = value["data"]
        .as_array()
        .ok_or_else(|| Refusal::EmbeddingShape("data is missing or not an array".to_string()))?;
    if data.len() != items {
        return Err(Refusal::EmbeddingShape(format!(
            "data has {} entries for {items} inputs",
            data.len()
        )));
    }
    let mut dimensions = None;
    for (position, entry) in data.iter().enumerate() {
        if entry["index"].as_u64() != Some(position as u64) {
            return Err(Refusal::EmbeddingShape(format!(
                "data[{position}].index is {}",
                entry["index"]
            )));
        }
        let vector = entry["embedding"].as_array().ok_or_else(|| {
            Refusal::EmbeddingShape(format!("data[{position}].embedding is not an array"))
        })?;
        if vector.is_empty() {
            return Err(Refusal::EmbeddingShape(format!(
                "data[{position}].embedding is empty"
            )));
        }
        if !vector
            .iter()
            .all(|x| x.as_f64().is_some_and(f64::is_finite))
        {
            return Err(Refusal::EmbeddingShape(format!(
                "data[{position}].embedding holds a value that is not a finite number"
            )));
        }
        match dimensions {
            None => dimensions = Some(vector.len()),
            Some(width) if width != vector.len() => {
                return Err(Refusal::EmbeddingShape(format!(
                    "data[{position}].embedding has {} values, data[0] has {width}",
                    vector.len()
                )));
            }
            Some(_) => {}
        }
    }
    let prompt_tokens = value["usage"]["prompt_tokens"].as_u64().ok_or_else(|| {
        Refusal::MalformedBody("usage.prompt_tokens is missing or not an integer".to_string())
    })?;
    if prompt_tokens == 0 {
        return Err(Refusal::EmbeddingShape(
            "usage.prompt_tokens is zero".to_string(),
        ));
    }
    Ok(EmbeddingStats {
        dimensions: dimensions.unwrap_or_default(),
        prompt_tokens,
    })
}

#[derive(Clone, Copy)]
enum EmbedCase {
    One,
    Batch,
}

impl EmbedCase {
    fn name(self) -> &'static str {
        match self {
            Self::One => "embed_one",
            Self::Batch => "embed_batch",
        }
    }

    fn items(self) -> usize {
        match self {
            Self::One => 1,
            Self::Batch => EMBED_BATCH_ITEMS,
        }
    }
}

/// No `model` field: the standalone server refuses a name that is not its
/// embedding model's, and `lattice serve` ignores the field.
fn embeddings_body(case: EmbedCase, run: usize) -> Value {
    let input: Vec<String> = (0..case.items())
        .map(|item| format!("Request {run} item {item}. {EMBED_TEXT}"))
        .collect();
    json!({ "input": input })
}

#[derive(Clone, Copy)]
enum Case {
    Short,
    Long,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Short => "short",
            Self::Long => "long",
        }
    }

    fn prompt(self, cfg: &Config) -> String {
        match self {
            Self::Short => SHORT_PROMPT.to_string(),
            Self::Long => {
                let mut prompt = String::new();
                for paragraph in 0..cfg.long_repeats {
                    prompt.push_str(&format!("Paragraph {paragraph}: {LONG_PARAGRAPH} "));
                }
                prompt.push_str(LONG_QUESTION);
                prompt
            }
        }
    }
}

fn request_body(case: Case, run: usize, stream: bool, cfg: &Config) -> Value {
    json!({
        "model": served_model_name(cfg),
        "messages": [{
            "role": "user",
            "content": format!("Request {run}. {}", case.prompt(cfg)),
        }],
        "max_tokens": cfg.max_tokens,
        "temperature": 0.0,
        "stream": stream,
    })
}

#[derive(Default)]
struct Progress {
    requests: usize,
}

fn measure(client: &Client, cfg: &Config, progress: &mut Progress) -> Result<(), Refusal> {
    client.check_health()?;
    if cfg.chat {
        measure_chat(client, cfg, progress)?;
    }
    if cfg.embedding_model.is_some() {
        measure_embeddings(client, cfg, progress)?;
    }
    Ok(())
}

fn measure_embeddings(
    client: &Client,
    cfg: &Config,
    progress: &mut Progress,
) -> Result<(), Refusal> {
    for case in [EmbedCase::One, EmbedCase::Batch] {
        for run in 0..=cfg.runs {
            let body = embeddings_body(case, run);
            progress.requests += 1;
            let (stats, total_ms) = client.run_embeddings(&body)?;
            if run > 0 {
                println!(
                    "RESULT case={} mode=embedding run={run} items={} dimensions={} \
                     prompt_tokens={} total_ms={total_ms:.1}",
                    case.name(),
                    case.items(),
                    stats.dimensions,
                    stats.prompt_tokens
                );
            }
        }
    }
    Ok(())
}

fn measure_chat(client: &Client, cfg: &Config, progress: &mut Progress) -> Result<(), Refusal> {
    for case in [Case::Short, Case::Long] {
        for stream in [false, true] {
            let mode = if stream { "stream" } else { "nonstream" };
            for run in 0..=cfg.runs {
                let body = request_body(case, run, stream, cfg);
                progress.requests += 1;
                let row = if stream {
                    let (stats, total_ms) = client.run_stream(&body)?;
                    format!(
                        "prompt_tokens=na completion_tokens=na deltas={} first_event_ms={:.1} \
                         first_delta_ms={:.1} total_ms={total_ms:.1} finish={}",
                        stats.deltas,
                        stats.first_event_ms,
                        stats.first_delta_ms,
                        stats.finish_reason
                    )
                } else {
                    let (stats, total_ms) = client.run_nonstream(&body)?;
                    format!(
                        "prompt_tokens={} completion_tokens={} deltas=na first_event_ms=na \
                         first_delta_ms=na total_ms={total_ms:.1} finish={}",
                        stats.prompt_tokens, stats.completion_tokens, stats.finish_reason
                    )
                };
                if run > 0 {
                    println!("RESULT case={} mode={mode} run={run} {row}", case.name());
                }
            }
        }
    }
    Ok(())
}

fn count_marker_lines(lines: &[String], pattern: &str) -> usize {
    lines.iter().filter(|line| line.contains(pattern)).count()
}

fn report_stderr(cfg: &Config, lines: &[String], requests: usize) {
    if let Some(pattern) = &cfg.marker {
        println!(
            "MARKER pattern={pattern:?} count={} requests={requests}",
            count_marker_lines(lines, pattern)
        );
    }
    for line in lines {
        println!("SERVER_STDERR {line}");
    }
}

fn run(cfg: &Config) -> Result<(), Refusal> {
    let format = detect_format(&cfg.model_dir);
    if !cfg.model_dir.is_dir() || !matches!(format, ModelFormat::Safetensors | ModelFormat::Q4) {
        return Err(Refusal::ModelAbsent(format!(
            "model_dir={} format={}",
            cfg.model_dir.display(),
            format_name(format)
        )));
    }
    if let Some(dir) = &cfg.embedding_model
        && !dir.is_dir()
    {
        return Err(Refusal::ModelAbsent(format!(
            "embedding_model={}",
            dir.display()
        )));
    }
    let (binary_bytes, binary_sha256) = binary_identity(&cfg.bin)?;
    println!(
        "ROUTE binary={} binary_bytes={binary_bytes} binary_sha256={binary_sha256} \
         model_dir={} format={} family={} embedding_model={}",
        cfg.bin.display(),
        cfg.model_dir.display(),
        format_name(format),
        detect_family(&cfg.model_dir).name(),
        cfg.embedding_model
            .as_deref()
            .map_or_else(|| "none".to_string(), |dir| dir.display().to_string())
    );
    let port = free_loopback_port()?;
    let addr = format!("127.0.0.1:{port}");
    let (server, startup_ms) = start_server(serve_command(cfg, port), cfg.startup_timeout, &addr)?;
    println!("STARTUP startup_ms={startup_ms:.1}");
    let client = Client::new(format!("http://{addr}"), cfg.request_timeout);
    let mut progress = Progress::default();
    let outcome = measure(&client, cfg, &mut progress);
    report_stderr(cfg, &server.stderr_lines(), progress.requests);
    outcome
}

fn finish(refusal: &Refusal) -> ! {
    println!("{} reason={refusal}", refusal.verdict());
    std::process::exit(refusal.exit_code());
}

const UNSUPERVISED_NOTICE: &str = "CERTIFICATION supervision=uncertified reason=--unsupervised";

fn acquired(disposition: &str) -> bool {
    disposition == "acquired immediately (uncontended)"
        || disposition
            .strip_prefix("acquired after waiting ")
            .and_then(|rest| rest.strip_suffix('s'))
            .is_some_and(|seconds| {
                !seconds.is_empty() && seconds.bytes().all(|b| b.is_ascii_digit())
            })
}

fn valid_lock_receipt(status: &str) -> bool {
    let mut pids = status
        .lines()
        .filter_map(|line| line.strip_prefix("supervisor_pid="));
    let mut gpu_lines = status
        .lines()
        .filter(|line| line.starts_with("lock=Metal GPU"));
    let (Some(pid), Some(gpu)) = (pids.next(), gpu_lines.next()) else {
        return false;
    };
    pids.next().is_none()
        && gpu_lines.next().is_none()
        && pid.parse::<u32>().ok().is_some_and(|pid| pid > 0)
        && gpu
            .strip_prefix("lock=Metal GPU (/tmp/lion-metal-gpu-test.lock): ")
            .is_some_and(acquired)
}

fn supervision_admission(
    macos: bool,
    unsupervised: bool,
    status_path: Option<&Path>,
) -> Result<Option<&'static str>, Refusal> {
    if !macos {
        return Ok(None);
    }
    if unsupervised {
        return Ok(Some(UNSUPERVISED_NOTICE));
    }
    let path = status_path.ok_or_else(|| {
        Refusal::BadConfig("LATTICE_BENCH_LOCK_STATUS is required on macOS; use --unsupervised for uncertified results".into())
    })?;
    let file = std::fs::File::open(path).map_err(|error| {
        Refusal::BadConfig(format!(
            "cannot open supervisor lock receipt {}: {error}",
            path.display()
        ))
    })?;
    let mut status = String::new();
    file.take(65_537)
        .read_to_string(&mut status)
        .map_err(|error| {
            Refusal::BadConfig(format!(
                "cannot read supervisor lock receipt {}: {error}",
                path.display()
            ))
        })?;
    if status.len() > 65_536 || !valid_lock_receipt(&status) {
        return Err(Refusal::BadConfig(
            "invalid supervisor lock receipt: expected one supervisor PID and acquired Metal GPU lock"
                .into(),
        ));
    }
    Ok(None)
}

fn macos_unsupervised_arg(args: impl IntoIterator<Item = std::ffi::OsString>) -> bool {
    args.into_iter().any(|arg| arg == "--unsupervised")
}

fn main() {
    if cfg!(target_os = "macos") {
        let unsupervised = macos_unsupervised_arg(std::env::args_os().skip(1));
        let status = std::env::var_os("LATTICE_BENCH_LOCK_STATUS").map(PathBuf::from);
        match supervision_admission(true, unsupervised, status.as_deref()) {
            Ok(Some(notice)) => println!("{notice}"),
            Ok(None) => {}
            Err(refusal) => finish(&refusal),
        }
    }
    let cfg = match Config::from_env() {
        Ok(cfg) => cfg,
        Err(refusal) => finish(&refusal),
    };
    if let Err(refusal) = run(&cfg) {
        finish(&refusal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};

    const MAX_TOKENS: u64 = 4;
    const GPU_RECEIPT: &str =
        "lock=Metal GPU (/tmp/lion-metal-gpu-test.lock): acquired after waiting 2s";

    fn receipt() -> String {
        format!(
            "supervisor_pid=42\nlock=bench-window (/tmp/lion-bench-window.lock): acquired immediately (uncontended)\n{GPU_RECEIPT}\n"
        )
    }

    #[test]
    fn macos_supervision_refuses_missing_receipt() {
        assert!(matches!(
            supervision_admission(true, false, None),
            Err(Refusal::BadConfig(_))
        ));
    }

    #[test]
    fn macos_supervision_refuses_missing_gpu_or_bad_receipts() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("status");
        let receipt = receipt();
        for status in [
            "supervisor_pid=42\nlock=bench-window (/tmp/lion-bench-window.lock): acquired immediately (uncontended)\n",
            &receipt.replace("acquired after waiting 2s", "waiting for lock"),
            &receipt.replace("supervisor_pid=42\n", ""),
            &receipt.replace("supervisor_pid=42", "supervisor_pid=0"),
            &receipt.replace("supervisor_pid=42", "supervisor_pid=not-a-pid"),
            &receipt.replace("lion-metal-gpu-test.lock", "some-other.lock"),
            &receipt.replace("acquired after waiting 2s", "acquired after waiting xs"),
            &receipt.replace("supervisor_pid=42", "supervisor_pid=42\nsupervisor_pid=42"),
            &receipt.replace(
                "lock=Metal GPU",
                "lock=Metal GPU (invalid): waiting\nlock=Metal GPU",
            ),
        ] {
            std::fs::write(&path, status).unwrap();
            assert!(matches!(
                supervision_admission(true, false, Some(&path)),
                Err(Refusal::BadConfig(_))
            ));
        }
        assert!(matches!(
            supervision_admission(true, false, Some(&dir.path().join("absent"))),
            Err(Refusal::BadConfig(_))
        ));
    }

    #[test]
    fn macos_supervision_accepts_acquired_receipt() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("status");
        let receipt = receipt();
        std::fs::write(&path, &receipt).unwrap();
        assert!(matches!(
            supervision_admission(true, false, Some(&path)),
            Ok(None)
        ));
        let gpu_only = "lock=Metal GPU (/tmp/lion-metal-gpu-test.lock): acquired after waiting 2s\nsupervisor_pid=42\n";
        std::fs::write(&path, gpu_only).unwrap();
        assert!(matches!(
            supervision_admission(true, false, Some(&path)),
            Ok(None)
        ));
        let immediate = receipt.replace(
            "acquired after waiting 2s",
            "acquired immediately (uncontended)",
        );
        std::fs::write(&path, immediate).unwrap();
        assert!(matches!(
            supervision_admission(true, false, Some(&path)),
            Ok(None)
        ));
    }

    #[test]
    fn explicit_unsupervised_run_is_labelled_uncertified() {
        let args = [std::ffi::OsString::from("--unsupervised")];
        assert!(macos_unsupervised_arg(args));
        assert!(matches!(
            supervision_admission(true, true, None),
            Ok(Some(UNSUPERVISED_NOTICE))
        ));
        assert!(UNSUPERVISED_NOTICE.contains("uncertified"));
        assert!(matches!(
            supervision_admission(false, false, None),
            Ok(None)
        ));
        assert!(!macos_unsupervised_arg([std::ffi::OsString::from(
            "--unknown"
        )]));
        assert!(macos_unsupervised_arg([
            std::ffi::OsString::from("--unknown"),
            std::ffi::OsString::from("--unsupervised"),
        ]));
    }

    fn lookup_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let owned: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |name| {
            owned
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    fn test_config(bin: PathBuf, model_dir: PathBuf) -> Config {
        Config {
            bin,
            model_dir,
            runs: 1,
            max_tokens: MAX_TOKENS as usize,
            long_repeats: 2,
            startup_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(10),
            marker: None,
            embedding_model: None,
            chat: true,
        }
    }

    fn model_dir_with_weights() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 4]);
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        dir
    }

    fn fake_binary(dir: &Path, name: &str, script: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn spawn_retry_immediate_success_does_not_pause() {
        let mut attempts = 0;
        let result = spawn_with_text_busy_retry(
            || {
                attempts += 1;
                Ok::<_, std::io::Error>(37)
            },
            |_| panic!("successful spawn must not pause"),
        );
        assert_eq!(result.unwrap(), 37);
        assert_eq!(attempts, 1);
    }

    #[test]
    fn spawn_retry_nonretryable_errors_are_returned_without_pausing() {
        for errno in [2, 13, 11, 5] {
            let mut attempts = 0;
            let result = spawn_with_text_busy_retry(
                || {
                    attempts += 1;
                    Err::<(), _>(std::io::Error::from_raw_os_error(errno))
                },
                |_| panic!("errno {errno} must not pause"),
            );
            assert_eq!(result.unwrap_err().raw_os_error(), Some(errno));
            assert_eq!(attempts, 1);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_retry_text_busy_recovers_on_the_last_attempt() {
        let mut attempts = 0;
        let mut pauses = Vec::new();
        let result = spawn_with_text_busy_retry(
            || {
                attempts += 1;
                if attempts < 10 {
                    Err(std::io::Error::from_raw_os_error(26))
                } else {
                    Ok(37)
                }
            },
            |delay| pauses.push(delay),
        );
        assert_eq!(result.unwrap(), 37);
        assert_eq!(attempts, 10);
        assert_eq!(pauses, vec![Duration::from_millis(10); 9]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_retry_text_busy_exhaustion_returns_the_final_error() {
        let mut attempts = 0;
        let mut pauses = Vec::new();
        let result = spawn_with_text_busy_retry(
            || {
                attempts += 1;
                Err::<(), _>(std::io::Error::from_raw_os_error(26))
            },
            |delay| pauses.push(delay),
        );
        assert_eq!(result.unwrap_err().raw_os_error(), Some(26));
        assert_eq!(attempts, 10);
        assert_eq!(pauses, vec![Duration::from_millis(10); 9]);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn spawn_retry_text_busy_is_not_retried_off_linux() {
        let mut attempts = 0;
        let result = spawn_with_text_busy_retry(
            || {
                attempts += 1;
                Err::<(), _>(std::io::Error::from_raw_os_error(26))
            },
            |_| panic!("non-Linux spawn must not pause"),
        );
        assert_eq!(result.unwrap_err().raw_os_error(), Some(26));
        assert_eq!(attempts, 1);
    }

    #[test]
    fn start_server_binds_retry_to_its_timed_spawn() {
        let source = include_str!("bench_serve_http.rs");
        let body = source
            .split_once("\nfn start_server(\n")
            .unwrap()
            .1
            .split_once("\nfn free_loopback_port()")
            .unwrap()
            .0;
        let timer = body.find("let started = Instant::now();").unwrap();
        let retry = body
            .find("spawn_with_text_busy_retry(|| command.spawn(), std::thread::sleep)")
            .unwrap();
        assert!(timer < retry);
        assert_eq!(body.matches("command.spawn()").count(), 1);
        assert_eq!(body.matches("spawn_with_text_busy_retry(").count(), 1);
        assert!(body.contains(".map_err(|e| Refusal::Spawn(e.to_string()))?;"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_retry_real_text_busy_exec_recovers_after_writer_closes() {
        const CHILD: &str = "LATTICE_HTTP_SPAWN_BUSY_FIXTURE_CHILD";
        if std::env::var(CHILD).as_deref() != Ok("1") {
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tests::spawn_retry_real_text_busy_exec_recovers_after_writer_closes",
                    "--test-threads=1",
                    "--color",
                    "never",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "busy-exec child failed: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout)
                    .contains("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;")
            );
            return;
        }

        // Isolate the writer from unrelated tests' forks until it is closed.
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(scratch.path(), "busy-exec", "exit 0");
        let mut writer = Some(std::fs::OpenOptions::new().write(true).open(&bin).unwrap());
        let mut command = Command::new(bin);
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        assert_eq!(command.spawn().unwrap_err().raw_os_error(), Some(26));
        let mut attempts = 0;
        let mut pauses = 0;
        let mut child = spawn_with_text_busy_retry(
            || {
                attempts += 1;
                command.spawn()
            },
            |delay| {
                assert_eq!(delay, Duration::from_millis(10));
                pauses += 1;
                drop(writer.take());
            },
        )
        .unwrap();
        assert!(child.wait().unwrap().success());
        assert_eq!(attempts, 2);
        assert_eq!(pauses, 1);
        assert!(writer.is_none());
    }

    fn data_chunk(text: &str, finish: Option<&str>) -> String {
        let delta = if text.is_empty() {
            json!({})
        } else {
            json!({"content": text})
        };
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}).to_string()
    }

    fn role_chunk() -> String {
        json!({"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]})
            .to_string()
    }

    fn feed(events: &[String]) -> Result<StreamTally, Refusal> {
        let mut tally = StreamTally::default();
        for (at, event) in events.iter().enumerate() {
            tally.feed_data(event, at as f64)?;
        }
        Ok(tally)
    }

    #[test]
    fn missing_model_dir_refusal_is_classified_as_a_skip_with_exit_code_two() {
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(scratch.path(), "lattice", "exit 0");
        let cfg = test_config(bin, scratch.path().join("no-such-checkpoint"));
        let refusal = run(&cfg).unwrap_err();
        assert!(matches!(refusal, Refusal::ModelAbsent(_)), "{refusal}");
        assert_eq!(refusal.exit_code(), 2);
        assert_eq!(refusal.verdict(), "SKIP");
    }

    #[test]
    fn model_dir_without_weights_is_a_skip() {
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(scratch.path(), "lattice", "exit 0");
        let refusal = run(&test_config(bin, scratch.path().to_path_buf())).unwrap_err();
        assert!(matches!(refusal, Refusal::ModelAbsent(_)), "{refusal}");
    }

    #[test]
    fn missing_binary_is_a_skip_and_never_a_success() {
        let model = model_dir_with_weights();
        let cfg = test_config(
            model.path().join("no-such-lattice"),
            model.path().to_path_buf(),
        );
        let refusal = run(&cfg).unwrap_err();
        assert!(matches!(refusal, Refusal::BinaryAbsent(_)), "{refusal}");
        assert_eq!(refusal.exit_code(), 2);
    }

    #[test]
    fn server_that_exits_before_listening_is_refused_whatever_its_status() {
        for (name, status_line) in [("fails", "exit 1"), ("clean", "exit 0")] {
            let scratch = tempfile::tempdir().unwrap();
            let model = model_dir_with_weights();
            let bin = fake_binary(
                scratch.path(),
                name,
                &format!("echo 'Error: failed to load model: boom' >&2\n{status_line}"),
            );
            let cfg = test_config(bin, model.path().to_path_buf());
            let refusal = run(&cfg).unwrap_err();
            match &refusal {
                Refusal::ServerExited { stderr_tail, .. } => {
                    assert!(stderr_tail.contains("boom"), "{name}: {stderr_tail:?}");
                }
                other => panic!("{name}: expected ServerExited, got {other}"),
            }
            assert_eq!(refusal.exit_code(), 1, "{name}");
        }
    }

    fn args_of(command: &Command) -> Vec<String> {
        command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn the_lattice_binary_keeps_its_serve_command_line() {
        let cfg = test_config(PathBuf::from("/x/lattice"), PathBuf::from("/m/qwen"));
        assert_eq!(
            args_of(&serve_command(&cfg, 4000)),
            [
                "serve",
                "--model",
                "/m/qwen",
                "--host",
                "127.0.0.1",
                "--port",
                "4000",
                "--model-id",
                MODEL_ID
            ]
        );
        assert_eq!(served_model_name(&cfg), MODEL_ID);
    }

    #[test]
    fn the_standalone_binary_is_started_without_a_subcommand_or_model_id() {
        let cfg = test_config(
            PathBuf::from("/x/release/lattice_serve"),
            PathBuf::from("/m/gemma-4-e2b-it"),
        );
        assert_eq!(
            args_of(&serve_command(&cfg, 4000)),
            [
                "--model",
                "/m/gemma-4-e2b-it",
                "--host",
                "127.0.0.1",
                "--port",
                "4000"
            ]
        );
        assert_eq!(served_model_name(&cfg), "gemma-4-e2b-it");
        let body = request_body(Case::Short, 1, false, &cfg);
        assert_eq!(body["model"], "gemma-4-e2b-it");
    }

    #[test]
    fn each_servers_announcement_yields_its_address() {
        assert_eq!(
            announced_address("Listening on 127.0.0.1:4000  (model: m)").as_deref(),
            Some("127.0.0.1:4000")
        );
        assert_eq!(
            announced_address("[lattice_serve] OpenAI-compatible API on http://127.0.0.1:4000/v1")
                .as_deref(),
            Some("127.0.0.1:4000")
        );
        assert_eq!(announced_address("[lattice_serve] loading model ..."), None);
        assert_eq!(
            announced_address("[route] selected family=gemma4 backend=cpu format=safetensors"),
            None
        );
    }

    #[test]
    fn standalone_server_that_announces_its_api_line_is_admitted() {
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(
            scratch.path(),
            "lattice_serve",
            "echo '[lattice_serve] OpenAI-compatible API on http://127.0.0.1:1/v1' >&2\nexec sleep 37",
        );
        let (server, _) = start_server(Command::new(bin), Duration::from_secs(10), "127.0.0.1:1")
            .unwrap_or_else(|refusal| panic!("{refusal}"));
        assert_eq!(server.stderr_lines().len(), 1);
    }

    #[test]
    fn server_that_announces_listening_is_admitted_and_timed() {
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(
            scratch.path(),
            "lattice",
            "echo 'Loading model...' >&2\nsleep 0.3\necho 'Listening on 127.0.0.1:1  (model: m)' >&2\nexec sleep 37",
        );
        let (server, startup_ms) =
            start_server(Command::new(bin), Duration::from_secs(10), "127.0.0.1:1")
                .unwrap_or_else(|refusal| panic!("{refusal}"));
        assert!(
            startup_ms >= 300.0,
            "the server announced after a 300 ms delay, startup_ms={startup_ms}"
        );
        let lines = server.stderr_lines();
        assert!(
            lines.iter().any(|line| line.starts_with(LISTENING_PREFIX)),
            "{lines:?}"
        );
    }

    #[test]
    fn server_announcing_a_different_address_than_the_selected_port_is_refused() {
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(
            scratch.path(),
            "lattice",
            "echo 'Listening on 127.0.0.1:2  (model: m)' >&2\nexec sleep 37",
        );
        let refusal = start_server(Command::new(bin), Duration::from_secs(10), "127.0.0.1:1")
            .err()
            .expect("an announcement for another port must be refused");
        match refusal {
            Refusal::AnnouncedAddress {
                expected,
                announced,
            } => {
                assert_eq!(expected, "127.0.0.1:1");
                assert_eq!(announced, "127.0.0.1:2");
            }
            other => panic!("expected AnnouncedAddress, got {other}"),
        }
    }

    #[test]
    fn server_that_never_listens_times_out_as_a_refusal() {
        let scratch = tempfile::tempdir().unwrap();
        let bin = fake_binary(
            scratch.path(),
            "lattice",
            "echo 'Loading model...' >&2\nexec sleep 37",
        );
        let refusal = start_server(Command::new(bin), Duration::from_millis(300), "127.0.0.1:1")
            .err()
            .expect("a server that never listens must be refused");
        assert!(matches!(refusal, Refusal::NotListening { .. }), "{refusal}");
    }

    #[test]
    fn zero_completion_tokens_refuse_certification_whatever_the_text() {
        let body = json!({
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7},
        })
        .to_string();
        assert!(matches!(
            certify_nonstream(&body, MAX_TOKENS),
            Err(Refusal::ZeroCompletionTokens)
        ));
    }

    #[test]
    fn positive_completion_tokens_are_certified_and_reported() {
        let body = json!({
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })
        .to_string();
        let stats = certify_nonstream(&body, MAX_TOKENS).unwrap();
        assert_eq!(stats.prompt_tokens, 7);
        assert_eq!(stats.completion_tokens, 3);
        assert_eq!(stats.finish_reason, "length");
    }

    fn nonstream_body(content: Value, finish_reason: &str) -> String {
        json!({
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })
        .to_string()
    }

    #[test]
    fn nonstream_response_without_generated_text_is_refused() {
        assert!(certify_nonstream(&nonstream_body(json!("hello"), "length"), MAX_TOKENS).is_ok());
        assert!(matches!(
            certify_nonstream(&nonstream_body(json!(""), "length"), MAX_TOKENS),
            Err(Refusal::EmptyContent)
        ));
        assert!(matches!(
            certify_nonstream(&nonstream_body(Value::Null, "length"), MAX_TOKENS),
            Err(Refusal::MalformedBody(_))
        ));
        let no_message = json!({
            "choices": [{"finish_reason": "length"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })
        .to_string();
        assert!(matches!(
            certify_nonstream(&no_message, MAX_TOKENS),
            Err(Refusal::MalformedBody(_))
        ));
    }

    #[test]
    fn empty_finish_reason_is_refused_in_both_modes() {
        assert!(matches!(
            certify_nonstream(&nonstream_body(json!("hello"), ""), MAX_TOKENS),
            Err(Refusal::EmptyFinishReason)
        ));
        let events = vec![
            role_chunk(),
            data_chunk("Hel", None),
            data_chunk("", Some("")),
            "[DONE]".to_string(),
        ];
        assert!(matches!(
            certify_stream(&feed(&events).unwrap(), MAX_TOKENS),
            Err(Refusal::EmptyFinishReason)
        ));
    }

    #[test]
    fn unknown_finish_reason_is_refused_in_both_modes() {
        for reason in SERVER_FINISH_REASONS {
            assert!(certify_nonstream(&nonstream_body(json!("hello"), reason), MAX_TOKENS).is_ok());
        }
        assert!(matches!(
            certify_nonstream(&nonstream_body(json!("hello"), "not-a-finish-reason"), MAX_TOKENS),
            Err(Refusal::UnknownFinishReason(reason)) if reason == "not-a-finish-reason"
        ));
        let events = vec![
            role_chunk(),
            data_chunk("Hel", None),
            data_chunk("", Some("not-a-finish-reason")),
            "[DONE]".to_string(),
        ];
        assert!(matches!(
            certify_stream(&feed(&events).unwrap(), MAX_TOKENS),
            Err(Refusal::UnknownFinishReason(reason)) if reason == "not-a-finish-reason"
        ));
    }

    #[test]
    fn completion_tokens_above_the_requested_max_tokens_are_refused() {
        let over = json!({
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": MAX_TOKENS + 1, "total_tokens": 7},
        })
        .to_string();
        assert!(matches!(
            certify_nonstream(&over, MAX_TOKENS),
            Err(Refusal::TokensOverBudget { reported, max_tokens })
                if reported == MAX_TOKENS + 1 && max_tokens == MAX_TOKENS
        ));
        let at_the_limit = over.replace(&(MAX_TOKENS + 1).to_string(), &MAX_TOKENS.to_string());
        assert!(certify_nonstream(&at_the_limit, MAX_TOKENS).is_ok());
    }

    #[test]
    fn stream_with_more_content_deltas_than_max_tokens_is_refused() {
        let tally = feed(&complete_events()).unwrap();
        assert_eq!(tally.content_deltas, 2);
        assert!(certify_stream(&tally, 2).is_ok());
        assert!(matches!(
            certify_stream(&tally, 1),
            Err(Refusal::TokensOverBudget {
                reported: 2,
                max_tokens: 1
            })
        ));
    }

    #[test]
    fn stream_event_with_an_empty_data_payload_is_refused() {
        let events = vec![role_chunk(), data_chunk("Hel", None), String::new()];
        assert!(matches!(feed(&events), Err(Refusal::MalformedBody(_))));
    }

    #[test]
    fn nonstream_body_without_usage_or_with_an_error_is_refused() {
        let no_usage = json!({"choices": [{"finish_reason": "stop"}]}).to_string();
        assert!(matches!(
            certify_nonstream(&no_usage, MAX_TOKENS),
            Err(Refusal::MalformedBody(_))
        ));
        let error = json!({"error": {"message": "inference failed"}}).to_string();
        assert!(matches!(
            certify_nonstream(&error, MAX_TOKENS),
            Err(Refusal::ServerError(_))
        ));
        assert!(matches!(
            certify_nonstream("not json", MAX_TOKENS),
            Err(Refusal::MalformedBody(_))
        ));
    }

    #[test]
    fn sse_lines_yield_data_and_ignore_comments_and_blanks() {
        assert_eq!(sse_data("data: {\"a\":1}\n"), Some("{\"a\":1}"));
        assert_eq!(sse_data("data:{\"a\":1}\r\n"), Some("{\"a\":1}"));
        assert_eq!(sse_data("data: [DONE]\n"), Some("[DONE]"));
        assert_eq!(sse_data(": keep-alive\n"), None);
        assert_eq!(sse_data("\n"), None);
        assert_eq!(sse_data("event: ping\n"), None);
    }

    #[test]
    fn complete_stream_is_certified_with_the_first_delta_after_the_role_chunk() {
        let mut events = vec![
            role_chunk(),
            data_chunk("Hel", None),
            data_chunk("lo", None),
            data_chunk("", Some("length")),
        ];
        events.push("[DONE]".to_string());
        let stats = certify_stream(&feed(&events).unwrap(), MAX_TOKENS).unwrap();
        assert_eq!(stats.deltas, 2);
        assert_eq!(stats.first_event_ms, 0.0);
        assert_eq!(stats.first_delta_ms, 1.0);
        assert_eq!(stats.finish_reason, "length");
    }

    #[test]
    fn stream_without_a_content_delta_is_refused() {
        let events = vec![
            role_chunk(),
            data_chunk("", Some("length")),
            "[DONE]".to_string(),
        ];
        assert!(matches!(
            certify_stream(&feed(&events).unwrap(), MAX_TOKENS),
            Err(Refusal::NoContentDelta)
        ));
    }

    #[test]
    fn stream_error_event_is_refused_even_with_earlier_deltas() {
        let events = vec![
            role_chunk(),
            data_chunk("Hel", None),
            json!({"error": {"message": "inference failed", "code": "internal_error"}}).to_string(),
            "[DONE]".to_string(),
        ];
        assert!(matches!(
            certify_stream(&feed(&events).unwrap(), MAX_TOKENS),
            Err(Refusal::StreamError(_))
        ));
    }

    #[test]
    fn truncated_stream_is_refused_for_a_missing_finish_or_done() {
        let no_done = vec![
            role_chunk(),
            data_chunk("Hel", None),
            data_chunk("", Some("length")),
        ];
        assert!(matches!(
            certify_stream(&feed(&no_done).unwrap(), MAX_TOKENS),
            Err(Refusal::StreamUnfinished)
        ));
        let no_finish = vec![role_chunk(), data_chunk("Hel", None), "[DONE]".to_string()];
        assert!(matches!(
            certify_stream(&feed(&no_finish).unwrap(), MAX_TOKENS),
            Err(Refusal::StreamUnfinished)
        ));
    }

    fn complete_events() -> Vec<String> {
        vec![
            role_chunk(),
            data_chunk("Hel", None),
            data_chunk("lo", None),
            data_chunk("", Some("length")),
            "[DONE]".to_string(),
        ]
    }

    #[test]
    fn any_event_after_done_is_refused() {
        assert!(certify_stream(&feed(&complete_events()).unwrap(), MAX_TOKENS).is_ok());
        for late in [
            data_chunk("late", None),
            json!({"error": {"message": "late failure"}}).to_string(),
            "[DONE]".to_string(),
            "not json".to_string(),
        ] {
            let mut events = complete_events();
            events.push(late.clone());
            assert!(
                matches!(
                    certify_stream(&feed(&events).unwrap(), MAX_TOKENS),
                    Err(Refusal::DataAfterDone)
                ),
                "{late}"
            );
        }
    }

    #[test]
    fn sse_data_lines_are_joined_at_the_blank_line_event_boundary() {
        let mut events = SseEventBuffer::default();
        let mut dispatched = Vec::new();
        for line in [
            "data: {\"a\":\n",
            "data: 1}\r\n",
            ": keep-alive\n",
            "event: ping\n",
            "\n",
            "\n",
            "data:\n",
            "\n",
            "data: [DONE]\n",
        ] {
            if let Some(event) = events.push_line(line) {
                dispatched.push(event);
            }
        }
        assert_eq!(
            dispatched,
            vec!["{\"a\":\n1}".to_string(), String::new()],
            "an event whose data is empty is dispatched so it can be refused"
        );
        assert!(serde_json::from_str::<Value>(&dispatched[0]).is_ok());
        assert!(events.is_pending(), "[DONE] has no blank line yet");
        assert_eq!(events.push_line("\n"), Some("[DONE]".to_string()));
        assert!(!events.is_pending());
        assert_eq!(
            events.push_line("\n"),
            None,
            "a blank line with no data field is not an event"
        );
    }

    #[test]
    fn marker_lines_are_counted_by_substring() {
        let lines = vec![
            "Loading model".to_string(),
            "[M] a=1".to_string(),
            "noise [M] a=2".to_string(),
        ];
        assert_eq!(count_marker_lines(&lines, "[M]"), 2);
        assert_eq!(count_marker_lines(&lines, "[X]"), 0);
    }

    fn embeddings_reply(vectors: &[Vec<f64>], prompt_tokens: u64) -> String {
        let data: Vec<Value> = vectors
            .iter()
            .enumerate()
            .map(|(index, vector)| json!({"object": "embedding", "index": index, "embedding": vector}))
            .collect();
        json!({
            "object": "list",
            "data": data,
            "model": "m",
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
        })
        .to_string()
    }

    #[test]
    fn embeddings_body_carries_one_input_per_item_and_no_model() {
        for (case, items) in [(EmbedCase::One, 1), (EmbedCase::Batch, EMBED_BATCH_ITEMS)] {
            let body = embeddings_body(case, 3);
            assert!(body.get("model").is_none(), "{}", case.name());
            assert_eq!(requested_items(&body).unwrap(), items, "{}", case.name());
            let first = body["input"][0].as_str().unwrap();
            assert!(first.starts_with("Request 3 item 0."), "{first}");
        }
        assert!(matches!(
            requested_items(&json!({"input": []})),
            Err(Refusal::BadConfig(_))
        ));
        assert!(matches!(
            requested_items(&json!({"input": "one"})),
            Err(Refusal::BadConfig(_))
        ));
    }

    #[test]
    fn a_well_formed_embeddings_reply_is_certified() {
        let reply = embeddings_reply(&[vec![0.5, -0.25, 1.0], vec![0.0, 0.1, 0.2]], 17);
        assert_eq!(
            certify_embeddings(&reply, 2).unwrap(),
            EmbeddingStats {
                dimensions: 3,
                prompt_tokens: 17
            }
        );
    }

    #[test]
    fn embeddings_replies_that_measure_nothing_are_refused() {
        let ok = vec![0.5, 0.25];
        let cases: Vec<(&str, String, usize)> = vec![
            ("too few entries", embeddings_reply(std::slice::from_ref(&ok), 3), 2),
            ("too many entries", embeddings_reply(&[ok.clone(), ok.clone()], 3), 1),
            ("empty vector", embeddings_reply(&[vec![]], 3), 1),
            ("ragged widths", embeddings_reply(&[ok.clone(), vec![0.5]], 3), 2),
            ("zero prompt tokens", embeddings_reply(std::slice::from_ref(&ok), 0), 1),
            (
                "out of order",
                json!({"data": [
                    {"index": 1, "embedding": [0.5]},
                    {"index": 0, "embedding": [0.5]},
                ], "usage": {"prompt_tokens": 2}})
                .to_string(),
                2,
            ),
            (
                "non-number value",
                json!({"data": [{"index": 0, "embedding": [0.5, "x"]}], "usage": {"prompt_tokens": 2}})
                    .to_string(),
                1,
            ),
            ("no data", json!({"usage": {"prompt_tokens": 2}}).to_string(), 1),
        ];
        for (name, reply, items) in cases {
            assert!(
                matches!(
                    certify_embeddings(&reply, items),
                    Err(Refusal::EmbeddingShape(_))
                ),
                "{name} must be refused as an embedding shape"
            );
        }
        let no_usage = json!({"data": [{"index": 0, "embedding": [0.5]}]}).to_string();
        assert!(matches!(
            certify_embeddings(&no_usage, 1),
            Err(Refusal::MalformedBody(_))
        ));
        let error = json!({"error": {"message": "boom"}}).to_string();
        assert!(matches!(
            certify_embeddings(&error, 1),
            Err(Refusal::ServerError(_))
        ));
        assert!(matches!(
            certify_embeddings("not json", 1),
            Err(Refusal::MalformedBody(_))
        ));
        assert_eq!(
            Refusal::EmbeddingShape("x".to_string()).exit_code(),
            1,
            "a bad embeddings reply is a refusal, never a skip"
        );
    }

    #[test]
    fn both_binaries_pass_the_embedding_model_when_one_is_named() {
        for (bin, subcommand) in [("/x/lattice", true), ("/x/release/lattice_serve", false)] {
            let mut cfg = test_config(PathBuf::from(bin), PathBuf::from("/m/qwen"));
            assert!(
                !args_of(&serve_command(&cfg, 4000)).contains(&"--embedding-model".to_string()),
                "{bin}"
            );
            cfg.embedding_model = Some(PathBuf::from("/m/embedder"));
            let args = args_of(&serve_command(&cfg, 4000));
            assert_eq!(
                args.first().map(String::as_str) == Some("serve"),
                subcommand,
                "{bin}"
            );
            assert_eq!(
                &args[args.len() - 2..],
                ["--embedding-model", "/m/embedder"],
                "{bin}"
            );
        }
    }

    #[test]
    fn config_reads_the_embedding_and_chat_switches() {
        let base = [("BENCH_BIN", "/x/lattice"), ("HOME", "/h")];
        let cfg = Config::from_lookup(&lookup_from(&base)).unwrap();
        assert!(cfg.chat);
        assert!(cfg.embedding_model.is_none());
        let mut pairs = base.to_vec();
        pairs.extend([
            ("BENCH_EMBEDDING_MODEL", "/m/embedder"),
            ("BENCH_CHAT", "0"),
        ]);
        let cfg = Config::from_lookup(&lookup_from(&pairs)).unwrap();
        assert!(!cfg.chat);
        assert_eq!(cfg.embedding_model, Some(PathBuf::from("/m/embedder")));
        for extra in [
            vec![("BENCH_CHAT", "0")],
            vec![("BENCH_CHAT", "yes")],
            vec![("BENCH_EMBEDDING_MODEL", "")],
        ] {
            let mut pairs = base.to_vec();
            pairs.extend(extra.iter().copied());
            assert!(
                matches!(
                    Config::from_lookup(&lookup_from(&pairs)),
                    Err(Refusal::BadConfig(_))
                ),
                "{extra:?} must be refused"
            );
        }
    }

    #[test]
    fn a_missing_embedding_checkpoint_is_a_skip() {
        let scratch = tempfile::tempdir().unwrap();
        let model = model_dir_with_weights();
        let bin = fake_binary(scratch.path(), "lattice", "exit 0");
        let mut cfg = test_config(bin, model.path().to_path_buf());
        cfg.embedding_model = Some(scratch.path().join("no-such-embedder"));
        let refusal = run(&cfg).unwrap_err();
        assert!(matches!(refusal, Refusal::ModelAbsent(_)), "{refusal}");
        assert_eq!(refusal.exit_code(), 2);
    }

    #[test]
    fn config_rejects_unusable_values_and_applies_defaults() {
        let base = [("BENCH_BIN", "/x/lattice"), ("HOME", "/h")];
        let cfg = Config::from_lookup(&lookup_from(&base)).unwrap();
        assert_eq!(cfg.runs, 5);
        assert_eq!(cfg.max_tokens, 32);
        assert!(cfg.model_dir.ends_with(".lattice/models/qwen3.5-0.8b"));
        for (name, value) in [
            ("BENCH_RUNS", "0"),
            ("BENCH_MAX_TOKENS", "0"),
            ("BENCH_MAX_TOKENS", "4097"),
            ("BENCH_LONG_REPEATS", "x"),
            ("BENCH_STDERR_MARKER", ""),
        ] {
            let mut pairs = base.to_vec();
            pairs.push((name, value));
            assert!(
                matches!(
                    Config::from_lookup(&lookup_from(&pairs)),
                    Err(Refusal::BadConfig(_))
                ),
                "{name}={value:?} must be refused"
            );
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fake {
        Healthy,
        ZeroTokens,
        OverBudget,
        NoDeltas,
    }

    fn read_request(stream: &mut TcpStream) -> Option<(String, Vec<u8>)> {
        let mut reader = BufReader::new(stream.try_clone().ok()?);
        let mut request_line = String::new();
        reader.read_line(&mut request_line).ok()?;
        let mut content_length = 0usize;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).ok()?;
            let header = header.trim_end();
            if header.is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                content_length = value.trim().parse().ok()?;
            }
        }
        let mut body = vec![0u8; content_length];
        reader.read_exact(&mut body).ok()?;
        Some((request_line, body))
    }

    fn respond(stream: &mut TcpStream, mode: Fake) -> Option<()> {
        let (request_line, body) = read_request(stream)?;
        if request_line.starts_with("GET /health") {
            let payload = b"{\"status\":\"ok\"}";
            write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                payload.len()
            )
            .ok()?;
            stream.write_all(payload).ok()?;
            return Some(());
        }
        let request: Value = serde_json::from_slice(&body).ok()?;
        if request["stream"].as_bool() == Some(true) {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n"
            )
            .ok()?;
            let mut events = vec![role_chunk()];
            if mode != Fake::NoDeltas {
                events.push(data_chunk("Hel", None));
                events.push(data_chunk("lo", None));
            }
            events.push(data_chunk("", Some("length")));
            events.push("[DONE]".to_string());
            for event in events {
                let frame = format!("data: {event}\n\n");
                write!(stream, "{:x}\r\n{frame}\r\n", frame.len()).ok()?;
                stream.flush().ok()?;
                std::thread::sleep(Duration::from_millis(5));
            }
            stream.write_all(b"0\r\n\r\n").ok()?;
            return Some(());
        }
        let completion = match mode {
            Fake::ZeroTokens => 0,
            Fake::OverBudget => MAX_TOKENS + 1,
            _ => 3,
        };
        let payload = json!({
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": completion, "total_tokens": 7 + completion},
        })
        .to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
            payload.len()
        )
        .ok()?;
        Some(())
    }

    fn spawn_fake_server(mode: Fake) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let _ = respond(&mut stream, mode);
            }
        });
        port
    }

    fn measure_against(mode: Fake) -> (Result<(), Refusal>, usize) {
        let port = spawn_fake_server(mode);
        let cfg = test_config(PathBuf::new(), PathBuf::new());
        let client = Client::new(format!("http://127.0.0.1:{port}"), cfg.request_timeout);
        let mut progress = Progress::default();
        let outcome = measure(&client, &cfg, &mut progress);
        (outcome, progress.requests)
    }

    fn spawn_scripted_server(
        script: impl Fn(&mut TcpStream) -> Option<()> + Send + 'static,
    ) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                if read_request(&mut stream).is_some() {
                    let _ = script(&mut stream);
                }
            }
        });
        port
    }

    fn write_chunk(stream: &mut TcpStream, text: &str) -> Option<()> {
        write!(stream, "{:x}\r\n{text}\r\n", text.len()).ok()?;
        stream.flush().ok()
    }

    fn end_body(stream: &mut TcpStream) -> Option<()> {
        stream.write_all(b"0\r\n\r\n").ok()
    }

    fn sse_frames(events: &[String]) -> Vec<String> {
        events
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect()
    }

    fn serve_stream(
        stream: &mut TcpStream,
        frames: &[String],
        end: impl FnOnce(&mut TcpStream) -> Option<()>,
    ) -> Option<()> {
        write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n"
        )
        .ok()?;
        for frame in frames {
            write_chunk(stream, frame)?;
        }
        end(stream)
    }

    fn client_for(port: u16, request_timeout: Duration) -> Client {
        Client::new(format!("http://127.0.0.1:{port}"), request_timeout)
    }

    fn probe_body() -> Value {
        json!({"stream": true, "max_tokens": MAX_TOKENS})
    }

    #[test]
    fn http_stream_with_an_event_after_done_is_refused() {
        let mut events = complete_events();
        events.push(json!({"error": {"message": "late failure"}}).to_string());
        let frames = sse_frames(&events);
        let port = spawn_scripted_server(move |stream| serve_stream(stream, &frames, end_body));
        let outcome = client_for(port, Duration::from_secs(10)).run_stream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::DataAfterDone)),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_stream_with_an_empty_data_event_is_refused() {
        let mut frames = sse_frames(&[role_chunk(), data_chunk("Hel", None)]);
        frames.push("data:\n\n".to_string());
        frames.extend(sse_frames(&[
            data_chunk("", Some("length")),
            "[DONE]".to_string(),
        ]));
        let port = spawn_scripted_server(move |stream| serve_stream(stream, &frames, end_body));
        let outcome = client_for(port, Duration::from_secs(10)).run_stream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::MalformedBody(_))),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_stream_ending_inside_an_event_is_refused() {
        let mut frames = sse_frames(&complete_events());
        frames.push("data: {\"late\":1}\n".to_string());
        let port = spawn_scripted_server(move |stream| serve_stream(stream, &frames, end_body));
        let outcome = client_for(port, Duration::from_secs(10)).run_stream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::UnterminatedEvent)),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_stream_left_open_after_done_is_refused_as_a_timeout() {
        let frames = sse_frames(&complete_events());
        let port = spawn_scripted_server(move |stream| {
            serve_stream(stream, &frames, |_| {
                std::thread::sleep(Duration::from_secs(4));
                Some(())
            })
        });
        let outcome = client_for(port, Duration::from_millis(400)).run_stream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::Timeout { .. })),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_stream_total_time_runs_to_the_end_of_the_body() {
        let frames = sse_frames(&complete_events());
        let port = spawn_scripted_server(move |stream| {
            serve_stream(stream, &frames, |stream| {
                std::thread::sleep(Duration::from_millis(300));
                end_body(stream)
            })
        });
        let (stats, total_ms) = client_for(port, Duration::from_secs(10))
            .run_stream(&probe_body())
            .unwrap_or_else(|refusal| panic!("{refusal}"));
        assert_eq!(stats.deltas, 2);
        assert!(
            total_ms >= 300.0,
            "the body ended 300 ms after [DONE], total_ms={total_ms}"
        );
        assert!(stats.first_delta_ms < total_ms);
    }

    #[test]
    fn http_stream_with_multi_line_data_events_is_certified() {
        let frames: Vec<String> = complete_events()
            .iter()
            .map(|event| {
                let text = serde_json::from_str::<Value>(event)
                    .and_then(|value| serde_json::to_string_pretty(&value))
                    .unwrap_or_else(|_| event.clone());
                let lines: String = text.lines().map(|line| format!("data: {line}\n")).collect();
                format!("{lines}\n")
            })
            .collect();
        assert!(
            frames
                .iter()
                .any(|frame| frame.matches("data: ").count() > 1),
            "the fixture must split at least one event across data lines"
        );
        let port = spawn_scripted_server(move |stream| serve_stream(stream, &frames, end_body));
        let (stats, _) = client_for(port, Duration::from_secs(10))
            .run_stream(&probe_body())
            .unwrap_or_else(|refusal| panic!("{refusal}"));
        assert_eq!(stats.deltas, 2);
        assert_eq!(stats.finish_reason, "length");
    }

    #[test]
    fn http_stream_that_trickles_past_the_request_deadline_is_refused() {
        let port = spawn_scripted_server(|stream| {
            serve_stream(stream, &sse_frames(&[role_chunk()]), |stream| {
                for _ in 0..30 {
                    write_chunk(stream, ": ping\n\n")?;
                    std::thread::sleep(Duration::from_millis(50));
                }
                end_body(stream)
            })
        });
        let outcome = client_for(port, Duration::from_millis(400)).run_stream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::Timeout { .. })),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_nonstream_body_that_trickles_past_the_request_deadline_is_refused() {
        let port = spawn_scripted_server(|stream| {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 30\r\nconnection: close\r\n\r\n"
            )
            .ok()?;
            for _ in 0..30 {
                stream.write_all(b" ").ok()?;
                stream.flush().ok()?;
                std::thread::sleep(Duration::from_millis(50));
            }
            Some(())
        });
        let outcome = client_for(port, Duration::from_millis(400)).run_nonstream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::Timeout { .. })),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_error_body_that_trickles_past_the_request_deadline_is_refused() {
        let port = spawn_scripted_server(|stream| {
            write!(
                stream,
                "HTTP/1.1 500 Internal Server Error\r\ncontent-type: text/plain\r\ncontent-length: 30\r\nconnection: close\r\n\r\n"
            )
            .ok()?;
            for _ in 0..30 {
                stream.write_all(b"x").ok()?;
                stream.flush().ok()?;
                std::thread::sleep(Duration::from_millis(50));
            }
            Some(())
        });
        let started = Instant::now();
        let outcome = client_for(port, Duration::from_millis(400)).run_nonstream(&probe_body());
        let elapsed = started.elapsed();
        assert!(
            matches!(outcome, Err(Refusal::Timeout { .. })),
            "{outcome:?}"
        );
        assert!(
            elapsed < Duration::from_millis(1400),
            "the refusal came at the request deadline, not after the 1.5 s body: {elapsed:?}"
        );
    }

    #[test]
    fn http_error_status_with_a_prompt_body_is_reported_with_that_body() {
        let port = spawn_scripted_server(|stream| {
            write!(
                stream,
                "HTTP/1.1 500 Internal Server Error\r\ncontent-type: text/plain\r\ncontent-length: 4\r\nconnection: close\r\n\r\nboom"
            )
            .ok()
        });
        let outcome = client_for(port, Duration::from_secs(10)).run_nonstream(&probe_body());
        assert!(
            matches!(&outcome, Err(Refusal::HttpStatus { status: 500, body }) if body == "boom"),
            "{outcome:?}"
        );
    }

    /// Only a 200 certifies health. Any other status below 400 is refused
    /// with that status and no body, so a reply that carries one does not
    /// leak it into the report.
    #[test]
    fn http_health_reply_below_400_other_than_200_is_refused_without_its_body() {
        let port = spawn_scripted_server(|stream| {
            write!(
                stream,
                "HTTP/1.1 202 Accepted\r\ncontent-type: text/plain\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
            )
            .ok()
        });
        let outcome = client_for(port, Duration::from_secs(10)).check_health();
        assert!(
            matches!(&outcome, Err(Refusal::HttpStatus { status: 202, body }) if body.is_empty()),
            "{outcome:?}"
        );
    }

    /// A successful reply is read to its end however large it is: the
    /// client's own string reader stops at 10 MB, which a long completion
    /// can pass.
    #[test]
    fn http_success_body_past_the_client_string_cap_is_read_whole() {
        let filler = "a".repeat(11 * 1024 * 1024);
        let payload = json!({
            "choices": [{"message": {"role": "assistant", "content": filler}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })
        .to_string();
        assert!(payload.len() > 10 * 1024 * 1024);
        let port = spawn_scripted_server(move |stream| {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            )
            .ok()
        });
        let outcome = client_for(port, Duration::from_secs(30)).run_nonstream(&probe_body());
        assert!(outcome.is_ok(), "{:?}", outcome.err());
    }

    const PROXY_CHILD_PORT: &str = "BENCH_SERVE_HTTP_PROXY_CHILD_PORT";

    /// Proxy settings in the environment never reach the loopback server.
    /// The check runs in a child process so the variables are set only there.
    /// In the child, a client built with the library's default configuration
    /// must fail through the dead proxy, which shows the variables were read.
    #[test]
    fn http_requests_ignore_proxy_settings_in_the_environment() {
        if let Ok(port) = std::env::var(PROXY_CHILD_PORT) {
            let port: u16 = port.parse().expect("child port");
            client_for(port, Duration::from_secs(10))
                .check_health()
                .unwrap_or_else(|refusal| panic!("the harness client used the proxy: {refusal}"));
            let through_env = ureq::Agent::new_with_defaults()
                .get(&format!("http://127.0.0.1:{port}/health"))
                .call();
            assert!(
                through_env.is_err(),
                "a default client reached the server, so the proxy variables were not read"
            );
            return;
        }
        let port = spawn_scripted_server(|stream| {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            )
            .ok()
        });
        let dead_proxy = "http://127.0.0.1:9";
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "tests::http_requests_ignore_proxy_settings_in_the_environment",
                "--exact",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(PROXY_CHILD_PORT, port.to_string())
            .env("ALL_PROXY", dead_proxy)
            .env("HTTP_PROXY", dead_proxy)
            .env("http_proxy", dead_proxy)
            .env_remove("NO_PROXY")
            .env_remove("no_proxy")
            .output()
            .expect("child test process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "child failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn http_server_that_never_answers_is_refused_as_a_timeout() {
        let port = spawn_scripted_server(|_| {
            std::thread::sleep(Duration::from_secs(4));
            Some(())
        });
        let outcome = client_for(port, Duration::from_millis(400)).run_nonstream(&probe_body());
        assert!(
            matches!(outcome, Err(Refusal::Timeout { .. })),
            "{outcome:?}"
        );
    }

    #[test]
    fn healthy_http_server_is_certified_in_both_modes_for_both_prompts() {
        let (outcome, requests) = measure_against(Fake::Healthy);
        outcome.unwrap_or_else(|refusal| panic!("{refusal}"));
        assert_eq!(
            requests,
            2 * 2 * (1 + 1),
            "warmup plus one measured run per case and mode"
        );
    }

    #[test]
    fn http_response_reporting_zero_completion_tokens_is_refused() {
        let (outcome, _) = measure_against(Fake::ZeroTokens);
        assert!(
            matches!(outcome, Err(Refusal::ZeroCompletionTokens)),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_response_reporting_more_tokens_than_requested_is_refused() {
        let (outcome, _) = measure_against(Fake::OverBudget);
        assert!(
            matches!(outcome, Err(Refusal::TokensOverBudget { .. })),
            "{outcome:?}"
        );
    }

    #[test]
    fn http_stream_without_content_deltas_is_refused() {
        let (outcome, requests) = measure_against(Fake::NoDeltas);
        assert!(
            matches!(outcome, Err(Refusal::NoContentDelta)),
            "{outcome:?}"
        );
        assert_eq!(
            requests, 3,
            "two short non-stream requests succeed, the third (the first stream) is refused"
        );
    }
}
