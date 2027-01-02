//! `lattice` CLI - interactive chat, HTTP serve, and preflight subcommands. See [docs/capability-matrix.md](../../../../docs/capability-matrix.md).
//!
//! # Usage
//!
//! ```text
//! lattice chat --model /path/to/model [--prompt "Hello"] [--max-tokens 256] [--temperature 0.7]
//! lattice generate --model /path/to/model --prompt-file prompt.txt --max-tokens 256 [--raw] [--jsonl]
//! lattice score --model /path/to/model --prompt-file requests.jsonl [--raw]
//! lattice serve --model /path/to/model [--host 127.0.0.1] [--port 8080] [--max-tokens 256]
//! lattice doctor --model /path/to/model [--context 4096]
//! lattice forecast --model /path/to/reverso [--input series.jsonl] [--output forecasts.jsonl]
//! lattice prune-score --q4-dir /path/to/model-q4 --tokenizer-dir /path/to/model \
//!   --calibration-corpus calibration.txt --validation-corpus validation.txt \
//!   --prune-layers 4 --output lattice_pruning.json
//! ```

use clap::{Parser, Subcommand};

use self::diagnostics::{diagnostic, error_diagnostic};
use lattice_inference::quant::quarot::convert::{ConversionOptions, convert_quarot_qwen35};
use lattice_model_io::download::{cached_pinned_snapshot, ensure_pinned_snapshot};
use lattice_serve::q4;
use std::path::{Path, PathBuf};

mod chat;
mod diagnostics;
mod doctor;
mod embed;
mod forecast;
mod generate;
mod list;
mod prune_score;
mod router;
mod score;
mod serve;

#[derive(Parser)]
#[command(name = "lattice", about = "Pure-Rust transformer inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

const CHAT_NAMES: [&str; 2] = ["qwen3.5-0.8b", "qwen3.5-2b"];
const QUAROT_MEMORY: &str = "Estimated peak memory for QuaRot, including dry runs, is about 13 GiB for qwen3.5-0.8b \
    and 29 GiB for qwen3.5-2b. This includes a 10% allowance. \
    Leave extra memory for your system and apps. A dry run still loads weights and checks the rotation.";
const SNAPSHOT_NAMES: [&str; 5] = [
    CHAT_NAMES[0],
    CHAT_NAMES[1],
    "embeddinggemma-2",
    "qwen3-embedding-0.6b",
    "qwen3-embedding-4b",
];

#[derive(Subcommand)]
enum Command {
    /// List cached model directories and their sizes
    #[command(
        after_help = r#"Lists immediate directories in the model cache without loading models.
Complete means the encoder weights and tokenizer or all pinned snapshot files
are present. STATUS follows file links and skips size and checksum checks.
BYTES sums regular-file lengths recursively, skipping symlinks. LINKS counts
skipped symlinks. Top-level links get their own rows.
PARTS counts regular files ending in .part; those files do not change STATUS."#
    )]
    List,
    /// Download a pinned Hugging Face snapshot or verify the cached copy
    Pull {
        /// Snapshot to install. Set LATTICE_OFFLINE=1 to require an existing copy.
        #[arg(value_parser = SNAPSHOT_NAMES)]
        slug: String,
    },
    /// Verify a cached snapshot and report its architecture and stored tensors
    Info {
        /// Snapshot to inspect. Reads and hashes every file and never downloads.
        #[arg(value_parser = SNAPSHOT_NAMES)]
        name: String,
    },
    /// Convert a verified local Qwen3.5 snapshot to a separate Q4 copy
    ///
    /// Preview with lattice quantize qwen3.5-0.8b --to q4 --dry-run.
    /// For Metal chat, use --model OUTPUT --tokenizer-dir SOURCE.
    #[command(after_help = QUAROT_MEMORY)]
    Quantize {
        /// Installed snapshot to re-read and verify. Never downloads.
        #[arg(value_parser = CHAT_NAMES)]
        name: String,
        /// Write NAME-q4 or NAME-quarot-q4 beside the source. Existing outputs are refused.
        #[arg(long, value_parser = ["q4", "q4-quarot"])]
        to: String,
        /// Decimal rotation seed, required only for q4-quarot
        #[arg(long, value_name = "U64", required_if_eq("to", "q4-quarot"), value_parser = decimal_seed)]
        seed: Option<u64>,
        /// Run conversion checks without writing files
        #[arg(long)]
        dry_run: bool,
    },
    /// Chat interactively or generate one response to --prompt
    #[command(group = clap::ArgGroup::new("source").required(true).args(["name", "model"]),
        after_help = r#"Examples:
  lattice pull qwen3.5-0.8b
  lattice chat qwen3.5-0.8b
  lattice chat --model /models/qwen3.5-0.8b
  lattice chat --model /models/qwen3.5-0.8b -p "Hello" --max-tokens 32 --temperature 0

Chat never downloads a model. NAME verifies every file on each start, which can
take a few seconds. Use --model PATH for your own local Qwen checkpoint directory.
Native Q4 checkpoints require a macOS Metal build. Add --tokenizer-dir when the
Q4 directory lacks tokenizer.json.
With -p, the prompt is used literally and stdin is not read."#)]
    Chat {
        /// Verify and open a previously downloaded snapshot
        #[arg(value_parser = CHAT_NAMES)]
        name: Option<String>,
        /// Path to model directory (SafeTensors, or a native Q4 quantized
        /// directory produced by `quantize_q4`)
        #[arg(long, value_name = "PATH")]
        model: Option<String>,
        /// Generate one response to this literal prompt and exit without reading stdin
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// Maximum tokens to generate per response
        #[arg(long, default_value = "256")]
        max_tokens: usize,
        /// Limit thinking tokens in addition to --max-tokens. Zero keeps the default.
        #[arg(
            long,
            value_name = "N",
            default_value_t = 0,
            allow_negative_numbers = true
        )]
        reasoning_budget: usize,
        /// Sampling temperature
        #[arg(long, default_value = "0.7")]
        temperature: f32,
        /// Directory containing tokenizer.json, when it is not shipped inside
        /// --model (only needed for Q4 directories produced without a
        /// co-located tokenizer; safetensors directories always ship one).
        #[arg(long)]
        tokenizer_dir: Option<String>,
    },
    /// Embed one literal text using a local embedding checkpoint
    #[command(after_help = r#"Example:
  lattice embed --model /models/bge-small-en-v1.5 --text "Hello"

Loads BERT, EmbeddingGemma 2 or Qwen3-Embedding from a local directory. Uses the text
literally without a retrieval-role prefix. Writes the full embedding as one JSON array
followed by a newline on stdout."#)]
    Embed {
        #[command(flatten)]
        args: embed::Args,
    },
    /// Generate one response offline and write only its text to stdout
    #[command(after_help = r#"Examples:
  lattice generate --model /models/gemma-4-e2b-it --prompt-file prompt.txt --max-tokens 256
  cat prompt.txt | lattice generate --model /models/gemma-4-e2b-it --prompt-file - --max-tokens 256
  lattice generate --model /models/gemma-4-e2b-it --prompt-file prompts.jsonl --jsonl --max-tokens 64

Runs a local Gemma 4 E2B or Qwen3.5 safetensors checkpoint on the CPU and never
downloads. The prompt becomes one user turn in the checkpoint's chat template;
--raw passes it unchanged, with no BOS token, and Qwen3.5 requires --raw.
The Gemma 4 template trims the prompt's leading and trailing white space.
Under --raw a Gemma 4 prompt is tokenized as plain text, so a turn marker
written in it stays text; a Qwen3.5 prompt's added-token spellings become
their tokens.
Decoding is greedy by default: no top-k, top-p or min-p filter and no
repetition penalty. Sampling with --temperature above 0 requires --seed.
stdout carries the generated text and one newline. On success stderr carries
one line, `generate: prompt_tokens=N generated_tokens=N stop_reason=R`, where R is eos,
length, grammar, kv_full, interrupt, other or none. A prompt that
does not fit the context window with --max-tokens exits nonzero before
generating, with nothing on stdout. A Gemma 4 instruct checkpoint given an
untemplated prompt under --raw may answer nothing.

With --jsonl the model loads once and each line of the prompt file is a
request, {"prompt": "..."}. stdout carries one JSON line per input line, in
order: {"line", "text", "prompt_tokens", "generated_tokens", "stop_reason"},
or {"line", "error"} for a line that is not a valid request or whose prompt
does not fit; later lines still run. On stderr the line starting `generate:`
is the tally, `generate: prompts=N failed=N`. The exit status is nonzero when
any line failed or the file held none, and then an `Error:` line follows the
tally. A model that fails to load, an unreadable prompt file or a failed write
to stdout stops the run with an error and no tally."#)]
    Generate {
        #[command(flatten)]
        args: generate::Args,
    },
    /// Score fixed answers to each prompt offline instead of generating
    #[command(after_help = r#"Examples:
  lattice score --model /models/gemma-4-e2b-it --prompt-file requests.jsonl
  cat requests.jsonl | lattice score --model /models/qwen3.5-0.8b --prompt-file - --raw

Runs a local Gemma 4 E2B or Qwen3.5 safetensors checkpoint on the CPU and never
downloads. Each line of the prompt file is a request,
{"prompt": "...", "choices": ["...", "..."]}, with 2 to 16 non-empty choices.
The model loads once. For each line it reads the prompt once and scores every
choice as the text that follows it; nothing is generated. A choice's score is
the sum over its tokens of the natural-log probability the model gives each
token, so it is at most 0 and a choice of more tokens tends to score lower.

The prompt becomes one user turn in the checkpoint's chat template, so a
choice is scored as the start of the model's reply; --raw passes the prompt
unchanged, with no BOS token, and Qwen3.5 requires --raw. The prompt and each
choice are tokenized separately, exactly as written, and nothing is put
between them. A leading space is therefore part of a choice's first token and
changes its score: write "Paris" for a reply that starts with the word, as
after the chat template, and " Paris" for a word that follows prompt text
and a space under --raw.

stdout carries one JSON line per input line, in order:
{"line", "prompt_tokens", "scores"}, the scores in choice order, or
{"line", "error"} for a line that is not a valid request (a blank line is one
and counts as a failed request) or whose prompt and longest choice do not fit
the context window; later lines still run. On
stderr the line starting `score:` is the tally, `score: prompts=N failed=N`.
The exit status is nonzero when any line failed or the file held none, and
then an `Error:` line follows the tally. A model that fails to load, an
unreadable prompt file or a failed write to stdout stops the run with an error
and no tally."#)]
    Score {
        #[command(flatten)]
        args: score::Args,
    },
    /// Start HTTP server with OpenAI-compatible API
    #[command(after_help = r#"Examples:
  lattice serve --model /models/qwen3.5-0.8b --port 8080
  lattice serve --model /models/qwen3.5-0.8b-q4 \
    --tokenizer-dir /models/qwen3.5-0.8b --port 8080

Use an existing local checkpoint directory. Native Q4 checkpoints require
a macOS Metal build. The default bind address is 127.0.0.1."#)]
    Serve {
        /// Path to model directory (SafeTensors, or a native Q4 quantized
        /// directory produced by `quantize_q4`). If this directory is a
        /// vision-language checkpoint, /v1/embeddings additionally loads its
        /// own independent f16-packed copy of the decoder alongside the chat
        /// backend, costing roughly 2 extra resident bytes per checkpoint
        /// parameter (f16 storage); a checkpoint without vision support
        /// skips that extra load entirely, so only the chat backend stays
        /// resident.
        #[arg(long)]
        model: String,
        /// Host address to bind (default: 127.0.0.1; use 0.0.0.0 for LAN)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on
        #[arg(long, default_value = "8080")]
        port: u16,
        /// Maximum tokens to generate per request (default when request omits max_tokens)
        #[arg(long, default_value = "256")]
        max_tokens: usize,
        /// Default thinking token budget when thinking is enabled. Zero leaves it unset.
        #[arg(
            long,
            value_name = "N",
            default_value_t = 0,
            allow_negative_numbers = true
        )]
        reasoning_budget: usize,
        /// Model identifier echoed in responses (defaults to the model path basename)
        #[arg(long)]
        model_id: Option<String>,
        /// Directory containing tokenizer.json, when it is not shipped inside
        /// --model (only needed for Q4 directories produced without a
        /// co-located tokenizer; safetensors directories always ship one).
        #[arg(long)]
        tokenizer_dir: Option<String>,
        /// Cap on outstanding (queued + in-flight) requests to the Metal GPU
        /// worker (issue #932) before new requests are rejected with HTTP
        /// 503. Only applies to Q4/Metal-backed serving; the CPU backend is
        /// bounded separately by `--max-cpu-requests`. Conservative
        /// default: this worker serializes all generation onto one dedicated
        /// thread, so a deep queue just means memory growth with no
        /// throughput benefit.
        /// Must be between 1 and `tokio::sync::Semaphore::MAX_PERMITS`
        /// (issue #939): zero would admit nothing (every request fails
        /// admission), and clap rejects anything larger here instead of
        /// deferring to `MetalWorker::spawn`'s own
        /// `Semaphore::new`-precondition panic.
        #[arg(
            long,
            default_value = "32",
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new()
                .range(1..=(tokio::sync::Semaphore::MAX_PERMITS as u64))
        )]
        max_pending: usize,
        /// Number of requests the CPU backend runs at once: chat generations
        /// and `/v1/systemone` scoring requests share this cap. A
        /// concurrency cap, not a queue: a request that arrives while this
        /// many CPU requests are already in flight is rejected with HTTP 503
        /// `server_busy` immediately, never queued. A resource guard rather
        /// than a throughput setting: each admitted request holds one
        /// serving runtime and its model state, and concurrent requests
        /// contend for the same CPU cores, so the default stays small and an
        /// operator with spare cores and memory can raise it. Ignored by the
        /// Q4/Metal backend, whose own bound is `--max-pending`.
        /// Must be between 1 and `tokio::sync::Semaphore::MAX_PERMITS`, the
        /// same range rule as `--max-pending`: zero would admit nothing, and
        /// clap rejects anything larger instead of deferring to
        /// `Semaphore::new`'s precondition panic. `--max-cpu-generations`,
        /// the flag's earlier name, is still accepted.
        #[arg(
            long,
            alias = "max-cpu-generations",
            default_value_t = serve::CPU_MAX_CONCURRENT_REQUESTS,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new()
                .range(1..=(tokio::sync::Semaphore::MAX_PERMITS as u64))
        )]
        max_cpu_requests: usize,
        /// Run each CPU chat generation and `/v1/systemone` scoring request
        /// alone on a pool of this many threads, one pool per request running
        /// at a time, so the CPU backend uses up to this value times
        /// `--max-cpu-requests` threads: twice this value with the default
        /// of 2. Unset, every request's parallel work uses the process-wide
        /// pool: one thread per core, or `RAYON_NUM_THREADS` when that is set.
        /// The first pool starts at startup, later ones when that many
        /// requests first run together, and each is kept for later requests.
        /// It does not change how many requests are admitted. On macOS the
        /// matrix multiplies run in Accelerate, which uses its own threads
        /// outside these pools. Ignored by the Q4/Metal backend.
        #[arg(long)]
        cpu_threads: Option<std::num::NonZeroUsize>,
        /// Qwen3.5 context window in tokens. This option previously applied
        /// only to CPU and now also applies to Q4/Metal. Defaults to 4096 on
        /// Metal and 32768 on CPU, capped at the model's position limit.
        /// Metal allocates KV for the window at startup. CPU requests reserve
        /// KV for their admitted length. The window also bounds CPU
        /// /v1/systemone input. Other backends ignore this option.
        #[arg(
            long,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
        )]
        max_context: Option<usize>,
        /// How a Qwen3.5 safetensors (CPU) checkpoint holds its embedding,
        /// output head and projection matrices. Dense checkpoints with
        /// `decider_config.json` default to `bf16`. Others default to `f32`.
        /// With `bf16`, each of those matrices the checkpoint stores as BF16
        /// stays in its two-byte form, which halves the memory those matrices
        /// take, and is widened to f32 in tiles as each product runs, which
        /// costs time. Matrices stored in another dtype, and every other
        /// tensor, stay f32. Startup prints how many tensors were held each
        /// way. A mixture-of-experts checkpoint refuses `bf16`. Other backends
        /// ignore it.
        #[arg(long, value_parser = parse_cpu_weight_store)]
        cpu_weight_store: Option<CpuWeightStore>,
        /// Serve a dense Qwen3.5 BF16 checkpoint on the CPU from a private
        /// copy, reading its large matrices in place instead of holding them
        /// in memory. The value is a `sha256sum` listing, made inside the
        /// checkpoint directory, of `config.json`, `tokenizer.json`,
        /// `model.safetensors` and, where there is one, `decider_config.json`.
        /// Startup copies those files under `~/.lattice/weight-snapshots`,
        /// checks the copy against the listing and refuses a mismatch. Every
        /// start pays for the copy, and it takes the checkpoint's size on
        /// disk, 4 GiB at most with any other copies there. It is removed when
        /// the server shuts down; one left by a server that was killed, or that
        /// failed later in startup, is removed by the next start with files of
        /// the same names and lengths. Pooled embeddings are off unless
        /// `--embedding-model` names a directory. A sharded checkpoint, files
        /// that are links and `--cpu-weight-store f32` are refused. Linux and
        /// macOS only.
        #[arg(long, value_name = "SHA256SUMS")]
        mapped_weights: Option<PathBuf>,
        /// Time limit, in seconds, on scoring one `/v1/systemone` request; 0
        /// turns it off. The clock starts when the request starts scoring on
        /// its backend, not when it arrives, so time spent queued behind
        /// another request does not count. A request that reaches the limit is
        /// stopped, its rows are discarded and it is answered with HTTP 503.
        /// The limit is checked between rows and inside each row's prefill:
        /// after each layer of the batched prefill on the CPU backend and
        /// before each prefill chunk of up to 512 tokens on the Q4/Metal
        /// backend, so a request can run past it by up to one of those steps.
        /// On the CPU backend a mixture-of-experts checkpoint is checked only
        /// between rows.
        #[arg(long, default_value_t = 300)]
        systemone_time_limit_secs: u64,
        /// Maximum resident adapter identities; reaching the cap rejects new loads.
        #[arg(long, default_value_t = lattice_serve::serve::lora::DEFAULT_MAX_RESIDENT_ADAPTERS,
            value_parser = lattice_serve::serve::lora::parse_resident_limit)]
        max_resident_adapters: usize,
        /// Resident A/B tensor payload budget in bytes, not a process-memory budget.
        #[arg(long, default_value_t = lattice_serve::serve::lora::DEFAULT_MAX_RESIDENT_ADAPTER_BYTES,
            value_parser = lattice_serve::serve::lora::parse_resident_limit)]
        max_resident_adapter_bytes: usize,
        /// Eagerly load vision weights at startup instead of on the first
        /// image request (issue #1336). Off by default: lazy loading keeps
        /// text-only startup time and resident memory unchanged from a
        /// text-only checkpoint, since vision weights are never read at all
        /// unless an image request arrives. Pass this flag to trade a
        /// longer, predictable startup (and the vision weights' resident
        /// memory footprint held from the first request onward instead of
        /// only after it) for eliminating the first image request's extra
        /// load latency. Only affects Q4/Metal-backed vision-capable
        /// checkpoints; text-only and non-Metal backends ignore it. If the
        /// eager load fails, startup still succeeds: the server warns on
        /// stderr and falls back to the normal lazy load on the first image
        /// request, exactly as if this flag had not been passed.
        #[arg(long)]
        preload_vision: bool,
        /// On a request with reasoning off, render an earlier assistant reply
        /// that carries no reasoning with the empty reasoning block the
        /// server's own prompt held when that reply was generated. This departs
        /// from the published chat template, which drops that block from
        /// earlier turns: the next turn can then reuse the cached reply instead
        /// of reading it again, but its prompt differs from the template's, so
        /// a later turn's output can differ from what the default rendering
        /// gives. Off by default. Only the Metal text route of Qwen3.5
        /// checkpoints reads it; a request with reasoning on, and a reply that
        /// carries reasoning text, render as the template renders them. A reply
        /// that begins with white space, which the template trims, is still
        /// read again.
        #[arg(long)]
        restore_empty_reasoning: bool,
        /// Directory holding versioned router gate artifacts (ADR-095
        /// decision 3). Omitted, the server has no router: a request that
        /// omits `lora` selects the base model, exactly as it does today.
        /// Given, a committed head record selects the artifact when the
        /// directory holds one (ADR-096 decision 5), and the highest counter
        /// present selects it otherwise, which is ADR-095's rule for a
        /// format-4 directory. A directory that holds an artifact which will
        /// not load FAILS the startup rather than serving with routing
        /// silently off -- those two states answer requests differently and
        /// only one of them was asked for.
        #[arg(long)]
        router_state: Option<String>,
        /// Serve a specific router gate version instead of the highest one
        /// present (ADR-095 decision 3). This is the rollback arm: when a
        /// refit degrades output, pinning is what an operator reaches for,
        /// and it works when the process itself is the thing misbehaving.
        ///
        /// A pinned version that is absent FAILS the startup. Falling back to
        /// the latest would serve exactly the artifact the operator was
        /// trying to get away from, under a flag that says otherwise. A pin
        /// without --router-state fails too, naming the missing flag.
        ///
        /// Takes `<version>` or `<version>:<hash-prefix>` -- the same two
        /// spellings a running server prints. The bare counter is ADR-095's
        /// pin and is what a format-4 directory can answer; the pair names a
        /// full version identity and is refused if that counter now holds a
        /// different artifact (ADR-096 decision 5).
        #[arg(long)]
        router_pin: Option<String>,
        /// Serve the router artifact's own recorded policy, including the
        /// exploration draw it records (ADR-096 decision 3, under the ruling
        /// that ADR-091 decision 5 gates the flip of the DEFAULT policy and not
        /// an explicitly enabled learning mode).
        ///
        /// Off by default, and with it off an artifact recording a learned
        /// policy FAILS the startup rather than being served uniform: serving
        /// it uniform would make one version label name two behaviours, and the
        /// operator would see a learned version number on a server that never
        /// ran it.
        ///
        /// Given over an artifact that records a uniform policy, or none at
        /// all, it fails too. The flag asks for a learned policy and there is
        /// not one, and reporting learning as enabled would then be true of the
        /// flag and false of the behaviour.
        ///
        /// Enabling this on a serving host is ADR-091 decision 5's
        /// qualification run: its kill threshold, decision rule and host belong
        /// in the run record before the process starts.
        #[arg(long)]
        router_learn: bool,
        /// Directory to load the embedding model from, instead of the served
        /// model's own directory (ADR-094 decision 1, amendment 2): an
        /// EmbeddingGemma 2, Qwen3-Embedding or BERT-family model for text, or
        /// a Qwen3.5 vision-language checkpoint for text and images.
        ///
        /// The last of these is required by `--router-state`, and the reason is a contradiction in
        /// the unamended design: routing applies adapters, adapters need the
        /// Metal backend, only a Q4 directory reaches it -- and a Q4 directory
        /// is exactly what the embeddings loader refuses, because it reads an
        /// f16 decoder. Served model and embedder therefore cannot be the same
        /// directory on any server that can route, and before this flag there
        /// was no second one to name.
        ///
        /// Given, the load is FAIL-CLOSED: an operator who names a directory
        /// gets an error if it cannot serve as an embedder, rather than a
        /// server that starts with embeddings quietly off. Omitted, the
        /// embedder is still loaded best-effort from the served model's
        /// directory, which is the existing behaviour for `/v1/embeddings` and
        /// is unchanged.
        #[arg(long)]
        embedding_model: Option<String>,
        #[arg(
            long,
            help = "Hash the embedding model at load so requests with the header \
            Lattice-Embedding-Identity: v1 get a vector space ID. Without this flag \
            those requests get status unavailable. Reads all weights at load."
        )]
        embedding_identity: bool,
        /// Identity recorded for the embedding model, overriding the
        /// directory basename (ADR-094 decision 1, amendment 2).
        ///
        /// Mirrors `--model-id` exactly, including its weakness: this is a
        /// NAME, so it detects a misconfigured server and not a substituted
        /// checkpoint. A different checkpoint of the same family and the same
        /// width, under a directory of the same name, is not detected -- the
        /// config carries only `model_type`, which reads identically for every
        /// member of the family.
        #[arg(long)]
        embedding_model_id: Option<String>,
    },
    /// Preflight check: memory fit and artifact compatibility, without
    /// loading any model weights (config + tensor index inspection only).
    #[command(after_help = r#"Examples:
  lattice doctor --model /models/qwen3.5-0.8b
  lattice doctor --model /models/qwen3.5-0.8b --context 4096
  lattice doctor --model /models/qwen3.5-0.8b-q4 --tokenizer-dir /models/qwen3.5-0.8b

Inspects existing Qwen checkpoint files without loading model weights.
A failed inspection or an unusable configuration returns a nonzero exit status."#)]
    Doctor {
        /// Path to model directory (SafeTensors, or a native Q4 quantized
        /// directory produced by `quantize_q4`)
        #[arg(long)]
        model: String,
        /// Context length to check feasibility for. When omitted, only the
        /// maximum feasible context length is reported.
        #[arg(long)]
        context: Option<usize>,
        /// Directory containing tokenizer.json, when it is not shipped inside
        /// --model (only needed for Q4 directories produced without a
        /// co-located tokenizer; safetensors directories always ship one).
        #[arg(long)]
        tokenizer_dir: Option<String>,
        /// Estimate `lattice serve` CPU weight memory with `f32` or `bf16`.
        /// Dense Qwen3.5 safetensors with `decider_config.json` default to
        /// `bf16`. Others default to `f32`. Q4 directories ignore this flag.
        #[arg(long, value_parser = parse_cpu_weight_store)]
        cpu_weight_store: Option<CpuWeightStore>,
    },
    /// Score layer importance on a calibration corpus and PPL-gate a pruning plan.
    ///
    /// The score is a last-token variant: one hidden-state cosine per calibration
    /// prompt, not the per-token-averaged metric that
    /// `lattice_inference::pruning::BlockInfluenceAccumulator` implements. The
    /// output artifact's `method` field names the estimator actually used.
    #[command(after_help = r#"Example:
  lattice prune-score --q4-dir /models/qwen3.5-0.8b-q4 \
    --tokenizer-dir /models/qwen3.5-0.8b \
    --calibration-corpus calibration.txt --validation-corpus validation.txt \
    --prune-layers 1 --output pruning-plan.json

Requires macOS, a build with metal-gpu, and an existing native Q4 Qwen checkpoint.
Calibration and validation must be separate UTF-8 files.
The command writes a pruning plan; a failed perplexity gate returns a nonzero exit status."#)]
    PruneScore {
        #[command(flatten)]
        args: prune_score::Args,
    },
    /// Point forecasts for univariate series read as JSON lines.
    #[command(after_help = r#"Examples:
  lattice forecast --model /models/chronos-2 --input series.jsonl --output forecasts.jsonl
  lattice forecast --model /models/chronos-2 --input series.jsonl

Use an existing Chronos-2, Toto 2.0, or Reverso checkpoint directory.
Each input line is a JSON object with target values and a horizon, for example:
  {"target":[1.0,2.0,3.0,4.0],"horizon":2}
Input and output default to stdin and stdout; use "-" explicitly for either."#)]
    Forecast {
        #[command(flatten)]
        args: forecast::Args,
    },
    /// Provision and inspect a router state directory.
    #[command(after_help = r#"Example:
  lattice router init --help

The init subcommand provisions an untrained router state directory.
It requires macOS and a build with metal-gpu and mixture."#)]
    Router {
        #[command(subcommand)]
        command: RouterCommand,
    },
}

#[derive(Subcommand)]
enum RouterCommand {
    /// Provision a state directory with an UNTRAINED bootstrap gate.
    ///
    /// The output is a deterministic gate whose logits are zero, carrying the
    /// uniform policy with nothing learned. It is legitimate to serve as a
    /// baseline and is not evidence of learning: the artifact says so, and
    /// `GET /v1/lora` reports it. Initialising does not enable learning.
    #[command(after_help = r#"Example:
  lattice router init --state ./router-state --adapters adapter-a,adapter-b \
    --schema-id example-v1 --base-model qwen3.5-0.8b \
    --embedding-model /models/gme-qwen35

Requires macOS and a build with metal-gpu and mixture.
The embedding checkpoint must be a supported local Qwen3.5 vision-language
safetensors directory. An existing router artifact is refused.
This creates an untrained uniform bootstrap; it does not enable learning."#)]
    Init {
        #[command(flatten)]
        args: router::InitArgs,
    },
}

// ---------------------------------------------------------------------------
// backend: model-directory format detection + Q4/Metal loading
//
// `lattice chat`/`lattice serve` originally only understood a safetensors
// directory (`model.safetensors` or a sharded index). Native Q4 quantized
// directories (per-tensor `.q4` files, the output of `quantize_q4`) route to
// the Metal GPU forward pass instead. Safetensors directories are completely
// unaffected: `detect_format` returns `Safetensors` for a readable,
// unquantized safetensors directory, and the safetensors load path is
// untouched.
//
// The detector itself (`ModelFormat` + `detect_format` + the two error
// message helpers) now lives in `lattice_inference::model_format` (ADR-080
// amendment, #829): it is shared, unmodified, with `lattice_serve.rs` and
// `chat_metal.rs`, which cannot see a `pub(crate)` item defined in this
// binary's own crate root. `backend` here is a local alias so every existing
// `backend::...` / `crate::backend::...` call site below is unchanged.
// ---------------------------------------------------------------------------

use lattice_inference::model_format as backend;
use lattice_model_qwen35::model::qwen35::CpuWeightStore;

/// `--cpu-weight-store`: `f32` or `bf16`, spelled as [`CpuWeightStore::as_str`] spells them.
fn parse_cpu_weight_store(value: &str) -> Result<CpuWeightStore, String> {
    [CpuWeightStore::F32, CpuWeightStore::Bf16]
        .into_iter()
        .find(|store| store.as_str() == value)
        .ok_or_else(|| format!("expected f32 or bf16, got '{value}'"))
}

/// The `/v1/systemone` time limit `--systemone-time-limit-secs` asks for; 0 is none.
fn systemone_time_limit(secs: u64) -> Option<std::time::Duration> {
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn fail(text: &str) -> ! {
    eprint!("{}", error_diagnostic(text));
    std::process::exit(1)
}

fn verified_snapshot(name: &str) -> PathBuf {
    let missing = |reason: &str, hint: &str| -> ! {
        eprint!("{}", error_diagnostic(reason));
        eprintln!("{hint} lattice pull {name}");
        std::process::exit(1)
    };
    match cached_pinned_snapshot(name) {
        Ok(Some(dir)) => dir,
        Ok(None) => missing(&format!("{name} is not installed"), "Run"),
        Err(e) => missing(&e.to_string(), "Repair the cache before running"),
    }
}

fn decimal_seed(value: &str) -> Result<u64, &'static str> {
    let error = "expected an unsigned decimal seed";
    if !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(error);
    }
    value.parse().map_err(|_| error)
}

#[derive(Clone, Copy)]
enum Q4Method {
    Plain,
    QuaRot(u64),
}

fn q4_method(to: &str, seed: Option<u64>) -> Result<Q4Method, &'static str> {
    match (to, seed) {
        ("q4", None) => Ok(Q4Method::Plain),
        ("q4", Some(_)) => Err("--seed is only valid with --to q4-quarot"),
        ("q4-quarot", Some(seed)) => Ok(Q4Method::QuaRot(seed)),
        ("q4-quarot", None) => Err("--to q4-quarot requires --seed"),
        _ => Err("expected --to q4 or --to q4-quarot"),
    }
}

fn rotation_options(rotation_seed: u64, dry_run: bool) -> ConversionOptions {
    ConversionOptions {
        rotation_seed,
        dry_run,
        ..Default::default()
    }
}

fn quantize(source: &Path, method: Q4Method, dry_run: bool) -> Result<Option<PathBuf>, String> {
    let mut output = source.to_path_buf();
    let suffix = match method {
        Q4Method::Plain => "-q4",
        Q4Method::QuaRot(_) => "-quarot-q4",
    };
    output.as_mut_os_string().push(suffix);
    let path = output.display();
    if !dry_run {
        std::fs::create_dir(&output).map_err(|e| format!("cannot create {path}: {e}"))?;
    }
    let result = match method {
        Q4Method::Plain => q4::quantize_model(source, &output, dry_run).map_err(|e| e.to_string()),
        Q4Method::QuaRot(seed) => {
            eprintln!(
                "QuaRot seed {seed}. Output is unpromoted. Conversion does not certify quality."
            );
            convert_quarot_qwen35(source, &output, &rotation_options(seed, dry_run))
                .map(|r| eprintln!("Planned weight data: {} bytes.", r.total_bytes_out))
                .map_err(|e| e.to_string())
        }
    };
    if dry_run {
        result?;
        eprintln!("Dry run complete. No files written.");
        return Ok(None);
    }
    result.map_err(|e| format!("{e}. Inspect partial output at {path} before retrying."))?;
    Ok(Some(output))
}

fn load_pooled_embedder(
    directory: &Path,
    identify: bool,
) -> Result<lattice_serve::serving_embeddings::PooledEmbeddingHandle, String> {
    let plan = lattice_serve::serving_provider::plan_pooled_embeddings(directory)
        .map_err(|error| error.to_string())?;
    let loaded = if identify {
        plan.load_identified()
    } else {
        plan.load()
    };
    loaded.map_err(|error| match error {
        lattice_inference::error::InferenceError::InvalidInput(message) => message,
        other => other.to_string(),
    })
}

/// The embedding model in `directory`: an encoder when its model type names one, and otherwise the
/// pooled decoder of a vision-language checkpoint.
fn load_embedder(directory: &Path, identify: bool) -> Result<serve::LoadedEmbedder, String> {
    let Some(plan) = lattice_serve::serving_provider::plan_claimed_text_embeddings(directory)
        .map_err(|error| error.to_string())?
    else {
        return load_pooled_embedder(directory, identify).map(serve::LoadedEmbedder::Pooled);
    };
    let model = if identify {
        plan.load_identified()
    } else {
        plan.load()
    }?;
    let model_id = directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("embedding")
        .to_owned();
    Ok(serve::LoadedEmbedder::Text { model, model_id })
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    match cli.command {
        Command::List => list::run().unwrap_or_else(|error| fail(&error.to_string())),
        Command::Info { name } => {
            let report = list::info(&name, &verified_snapshot(&name))
                .unwrap_or_else(|error| fail(&error.to_string()));
            print!("{report}");
        }
        Command::Quantize {
            name,
            to,
            seed,
            dry_run,
        } => {
            let method = q4_method(&to, seed).unwrap_or_else(|e| fail(e));
            if matches!(method, Q4Method::QuaRot(_)) {
                eprintln!("{QUAROT_MEMORY}");
            }
            let output =
                quantize(&verified_snapshot(&name), method, dry_run).unwrap_or_else(|e| fail(&e));
            if let Some(dir) = output {
                print!("{}", diagnostic("", &dir.to_string_lossy()));
            }
        }
        Command::Pull { slug } => match ensure_pinned_snapshot(&slug) {
            Ok(dir) => print!("{}", diagnostic("", &dir.to_string_lossy())),
            Err(e) => fail(&e.to_string()),
        },
        Command::Chat {
            name,
            model,
            prompt,
            max_tokens,
            reasoning_budget,
            temperature,
            tokenizer_dir,
        } => {
            let model = match (model, name) {
                (Some(path), None) => path,
                (None, Some(name)) => verified_snapshot(&name).to_string_lossy().into_owned(),
                _ => fail("choose either NAME or --model PATH"),
            };
            chat::run_chat(
                &model,
                max_tokens,
                reasoning_budget,
                temperature,
                tokenizer_dir.as_deref(),
                prompt.as_deref(),
            );
        }
        Command::Embed { args } => embed::run(&args).unwrap_or_else(|e| fail(&e)),
        Command::Generate { args } => generate::run(&args).unwrap_or_else(|e| fail(&e)),
        Command::Score { args } => score::run(&args).unwrap_or_else(|e| fail(&e)),
        Command::Serve {
            model,
            host,
            port,
            max_tokens,
            reasoning_budget,
            model_id,
            tokenizer_dir,
            max_pending,
            max_cpu_requests,
            cpu_threads,
            max_context,
            cpu_weight_store,
            mapped_weights,
            systemone_time_limit_secs,
            max_resident_adapters,
            max_resident_adapter_bytes,
            preload_vision,
            restore_empty_reasoning,
            router_state,
            router_pin,
            router_learn,
            embedding_model: embedding_model_dir,
            embedding_identity,
            embedding_model_id,
        } => {
            use std::sync::Arc;
            use std::sync::atomic::AtomicU64;
            use tokio::sync::Semaphore;

            // Derive a model identifier from the path basename when --model-id
            // is not provided.
            let served_model_id = model_id.unwrap_or_else(|| {
                Path::new(&model)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("lattice")
                    .to_string()
            });

            let model_path = Path::new(&model);
            let evidence = lattice_serve::serving_provider::inspect_checkpoint(model_path);

            eprint!(
                "{}",
                diagnostic("Loading model from ", &format!("{model}..."))
            );
            let selected = match lattice_serve::serving_provider::select(
                evidence,
                lattice_serve::serving_provider::ServingEntry::Lattice,
            )
            .map_err(|error| error.message())
            .and_then(|selected| selected.with_lattice_reasoning_budget(reasoning_budget))
            {
                Ok(selected) => selected,
                Err(error) => fail(&error),
            };
            let Some(marker) = selected.lattice_selection_marker() else {
                fail(&backend::unloadable_format_message(model_path));
            };
            eprintln!("{marker}");
            let selected = match mapped_weights {
                Some(listing) => match lattice_serve::serving_provider::mapped_weights_root()
                    .and_then(|root| {
                        selected.with_mapped_weights(&listing, &root, cpu_weight_store)
                    }) {
                    Ok(selected) => selected,
                    Err(error) => fail(&error),
                },
                None => selected,
            };
            let implicit_embedding_plan = selected.implicit_embeddings(&model);
            #[cfg(feature = "metal-gpu")]
            let context_window = chat::chat_max_cache_len();
            #[cfg(not(feature = "metal-gpu"))]
            let context_window = 0;
            let (selected, decider) = match selected.prepare_decider() {
                Ok(ready) => ready,
                Err(error) => fail(&error.to_string()),
            };
            let decider = decider.map(|decider| {
                Arc::new(decider.with_time_limit(systemone_time_limit(systemone_time_limit_secs)))
            });
            let cpu_admission = Arc::new(Semaphore::new(max_cpu_requests));
            let serving_model = match selected.open_lattice(
                lattice_serve::serving_provider::LatticeOpenOptions {
                    tokenizer_dir: tokenizer_dir.map(PathBuf::from),
                    max_pending,
                    max_resident_adapters,
                    max_resident_adapter_bytes,
                    preload_vision,
                    restore_empty_reasoning,
                    max_context,
                    cpu_weight_store,
                    context_window,
                },
                Arc::clone(&cpu_admission),
            ) {
                Ok(model) => model,
                Err(error) => fail(&error.to_string()),
            };
            let serving_model = match cpu_threads {
                Some(threads) => match serving_model.with_cpu_threads(threads) {
                    Ok(model) => model,
                    Err(error) => {
                        fail(&format!(
                            "--cpu-threads {threads}: the thread pool did not start: {error}"
                        ));
                    }
                },
                None => serving_model,
            };
            eprintln!("Model loaded. Serving as '{served_model_id}'.");

            // `/v1/embeddings` needs its own f16-packed vision-language
            // checkpoint load, independent of the serving model opened above (see
            // the pooled loader's module doc comment for why the two loaders
            // can't share weights).
            //
            // Two policies, because the two cases are different asks. An
            // explicitly named directory is an instruction and fails closed:
            // the operator said where the embedder is, so "it did not load"
            // is an error, not a downgrade. The implicit case keeps the
            // best-effort policy described above, since a chat-only
            // checkpoint having no embedder is ordinary and expected. Which
            // implicit attempt to make is the selected provider's answer: a
            // provider with no pooled embedder names its disabled line
            // instead of reporting another loader's config error about its
            // own files. An explicitly named `--embedding-model` is still
            // honored.
            let explicit_embedding_source = embedding_model_dir.as_deref();
            let implicit_embedding_directory = implicit_embedding_plan.directory_to_try.as_deref();
            let embedding_source = explicit_embedding_source
                .or_else(|| implicit_embedding_directory.map(|_| model.as_str()));
            let embedding_directory = explicit_embedding_source
                .map(Path::new)
                .or(implicit_embedding_directory);
            let embedding_model = if let Some(disabled_line) =
                implicit_embedding_plan.disabled_line.as_deref()
                && explicit_embedding_source.is_none()
            {
                eprint!("{}", diagnostic("", disabled_line));
                None
            } else if let (Some(embedding_source), Some(embedding_directory)) =
                (embedding_source, embedding_directory)
            {
                let result = load_embedder(embedding_directory, embedding_identity);
                match result {
                    Ok(embedding_model) => {
                        let (kind, dimensions) = match &embedding_model {
                            serve::LoadedEmbedder::Pooled(model) => {
                                ("pooled", model.representation().dimensions)
                            }
                            serve::LoadedEmbedder::Text { model, .. } => {
                                ("text", model.representation().dimensions)
                            }
                        };
                        eprintln!(
                            "Embeddings enabled: {kind} {dimensions}-dim vectors from {embedding_source}."
                        );
                        Some(embedding_model)
                    }
                    Err(err) => {
                        if explicit_embedding_source.is_some() {
                            fail(&format!(
                                "--embedding-model {embedding_source} cannot serve as an embedding model: {err}"
                            ));
                        }
                        // Implicit case: warn and continue, the same policy as
                        // `--preload-vision` failing. A checkpoint that is not
                        // vision-language-shaped is expected and common, since
                        // most `lattice serve` deployments serve chat only.
                        eprint!(
                            "{}",
                            diagnostic("Embeddings disabled ", &format!("({model}): {err}"))
                        );
                        None
                    }
                }
            } else {
                None
            };

            // Fail closed: a configured router that will not load stops the
            // startup. Degrading to no-router would serve base-model output
            // under a configuration that asked for routing, and the operator
            // would learn about it from the responses rather than from here.
            // The decision itself lives in `router_state::resolve_startup` so
            // it is a value a test can produce without launching a server.
            // A build without Metal cannot make an adapter resident, so it
            // cannot apply one either; accepting a router there would load a
            // gate nothing on this build could ever use. Refused for the same
            // reason `adapter_unsupported_build` refuses the adapter routes.
            // Both flags, not just --router-state. A pin is meaningless on a
            // build that cannot route at all, and accepting it silently is the
            // worse half of the pair: the operator pinning a version during an
            // incident would get a server that reports success and routes
            // nothing.
            #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
            if router_state.is_some() || router_pin.is_some() || router_learn {
                fail(
                    "--router-state, --router-pin and --router-learn require a macOS Metal \
                     build; adapter routing selects resident adapters, which this build cannot \
                     load.",
                );
            }

            // --embedding-model-id names the embedder identity the gate is
            // checked against, and nothing else reads it. On a build that
            // refuses routing outright it would be accepted and ignored, which
            // is the same silent success the refusal above exists to prevent
            // -- with the added cost that an operator who mistypes it here
            // learns nothing, and carries the typo to the build where it
            // decides whether the server starts.
            #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
            if embedding_model_id.is_some() {
                fail(
                    "--embedding-model-id requires a macOS Metal build; it names the \
                     embedder the routing gate is checked against, and this build cannot route.",
                );
            }

            #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
            let router_artifact = {
                use lattice_inference::router_state::{
                    RouterPin, StartupDisposition, resolve_startup,
                };
                // Parsed here rather than by clap so the refusal is this
                // module's error type, printed in the same shape as every
                // other startup refusal below.
                let parsed_pin = match router_pin.as_deref().map(RouterPin::parse).transpose() {
                    Ok(pin) => pin,
                    Err(e) => fail(&e.to_string()),
                };
                match resolve_startup(router_state.as_deref().map(Path::new), parsed_pin.as_ref()) {
                    Ok(StartupDisposition::NoRouter) => None,
                    Ok(StartupDisposition::Loaded(resolved)) => {
                        // Naming the embedder is REQUIRED for routing, rather
                        // than inheriting whatever the served checkpoint
                        // happened to yield. Two reasons, and the first alone
                        // decides it: a server that can route serves Q4, the
                        // embeddings loader refuses Q4, so on a routing server
                        // the inherited embedder is always absent. The second
                        // is that the gate's representation is recorded
                        // against a named embedder, and inheriting the name
                        // from the chat model is what made the old check pass
                        // by co-location rather than by agreement.
                        let Some(embedder_dir) = embedding_model_dir.as_deref() else {
                            fail(
                                "--router-state requires --embedding-model <dir>. Routing needs a context vector, and the served checkpoint cannot supply one: applying adapters needs the Metal backend, which needs a Q4 directory, and the embeddings loader reads an f16 decoder and refuses a Q4 directory. Point --embedding-model at an f16 Qwen3.5 checkpoint.",
                            );
                        };
                        // Unreachable rather than merely unlikely: an
                        // explicitly named --embedding-model that fails to
                        // load exits above. It says so instead of unwrapping.
                        let embedder = match embedding_model.as_ref() {
                            Some(serve::LoadedEmbedder::Pooled(embedder)) => embedder,
                            Some(serve::LoadedEmbedder::Text { .. }) => fail(
                                "--router-state needs an f16 Qwen3.5 checkpoint in --embedding-model; this directory holds a text embedding model.",
                            ),
                            None => fail(
                                "--embedding-model was given but no embedding model is loaded; this is a bug in the startup ordering.",
                            ),
                        };
                        let representation = embedder.representation();
                        // The identity RECORDED for the embedder, and it is
                        // the embedder's, never the chat model's. A NAME, so
                        // it catches a misconfigured server and not a
                        // substituted checkpoint: the config carries only
                        // `model_type`, which reads identically across a whole
                        // family, so a different checkpoint of the same family
                        // and width under a directory of the same name is not
                        // detected. Mirrors `--model-id`, weakness included.
                        let embedder_identity =
                            lattice_serve::serve::routing::EmbedderIdentity::resolve(
                                Path::new(embedder_dir),
                                embedding_model_id.as_deref(),
                            );
                        let version = resolved.artifact.version_label();
                        let names = resolved.artifact.adapter_names.len();
                        let pinned = resolved.pinned;
                        // Checked against THIS server's embedding model, not
                        // only against the gate the artifact ships with: the
                        // two are different pairings and the constructor can
                        // only see one of them.
                        match lattice_serve::serve::routing::ServedRouter::new_with_representation(
                            *resolved,
                            &embedder_identity,
                            &representation,
                            router_learn,
                        ) {
                            Ok(served) => {
                                eprintln!(
                                    "Router gate loaded: version {version} over {names} adapter(s){}",
                                    if pinned { " (pinned)" } else { "" }
                                );
                                Some(Arc::new(served))
                            }
                            Err(err) => fail(err.message()),
                        }
                    }
                    Err(e) => fail(&e.to_string()),
                }
            };

            let decider_route = decider.map(|decider| {
                let name = decider.model_name();
                (
                    lattice_serve::serve::systemone::http::router(serving_model.clone(), decider)
                        .layer(axum::extract::DefaultBodyLimit::max(
                            lattice_serve::serve::REQUEST_BODY_LIMIT_BYTES,
                        )),
                    name,
                )
            });

            let state = serve::AppState {
                model: serving_model,
                default_max_tokens: max_tokens,
                max_tokens_cap: 4096,
                model_id: served_model_id.clone(),
                request_counter: Arc::new(AtomicU64::new(0)),
                embedding_model,
                embedding_admission: Arc::new(Semaphore::new(serve::EMBEDDING_MAX_CONCURRENT_JOBS)),
                cpu_admission,
                #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
                router_state: router_artifact,
                #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
                episodes: serve::episode_store(),
            };

            let app = serve::router(state);
            let (app, decider_name) = match decider_route {
                Some((route, name)) => (app.merge(route), Some(name)),
                None => (app, None),
            };

            let addr = format!("{host}:{port}");
            let listener = match tokio::net::TcpListener::bind(&addr).await {
                Ok(l) => l,
                Err(e) => {
                    drop(app);
                    fail(&format!("failed to bind to {addr}: {e}"));
                }
            };
            eprintln!(
                "Listening on {addr}  (model: {served_model_id}, max_tokens default: {max_tokens})"
            );
            eprintln!("  POST /v1/chat/completions");
            eprintln!("  GET  /health");
            if let Some(name) = decider_name {
                eprintln!("  POST /v1/systemone  ({name})");
            }

            if let Err(e) = lattice_serve::serve::serve_until_shutdown(listener, app).await {
                eprint!("{}", diagnostic("Server error: ", &e.to_string()));
                std::process::exit(1);
            }
        }
        Command::Doctor {
            model,
            context,
            tokenizer_dir,
            cpu_weight_store,
        } => {
            let model_path = Path::new(&model);
            let tokenizer_dir_path = tokenizer_dir.as_deref().map(Path::new);
            match doctor::build_report_in_store(
                model_path,
                tokenizer_dir_path,
                context,
                None,
                cpu_weight_store,
            ) {
                Ok(report) => {
                    println!("{report}");
                    if !report.is_ready() {
                        eprintln!("doctor: model is NOT usable as configured (see reasons above)");
                        std::process::exit(1);
                    }
                }
                Err(e) => fail(&e),
            }
        }
        Command::Router { command } => match command {
            RouterCommand::Init { args } => {
                if !router::run(&args) {
                    std::process::exit(1);
                }
            }
        },
        Command::Forecast { args } => forecast::run(&args).unwrap_or_else(|e| fail(&e)),
        Command::PruneScore { args } => match prune_score::run(&args) {
            Ok(true) => {}
            Ok(false) => std::process::exit(1),
            Err(e) => fail(&e.to_string()),
        },
    }
}

#[cfg(test)]
mod quantize_tests {
    use super::*;
    use std::fs;

    const NAME: &str = "qwen3.5-0.8b";

    #[test]
    fn accepts_only_named_chat_models_and_decimal_rotation_seeds() {
        let parse = |args: &str| {
            Cli::try_parse_from(
                ["lattice", "quantize"]
                    .into_iter()
                    .chain(args.split_whitespace()),
            )
            .map(|cli| cli.command)
        };
        for name in [NAME, "qwen3.5-2b"] {
            for (flag, preview) in [("", false), ("--dry-run", true)] {
                assert!(matches!(
                    parse(&format!("{name} --to q4 {flag}")),
                    Ok(Command::Quantize { to, seed, dry_run, .. }) if dry_run == preview && matches!(q4_method(&to, seed), Ok(Q4Method::Plain))
                ));
                for seed in [0, 42, u64::MAX] {
                    let Ok(Command::Quantize {
                        to,
                        seed: input,
                        dry_run,
                        ..
                    }) = parse(&format!("{name} --to q4-quarot --seed {seed} {flag}"))
                    else {
                        panic!("rejected {name} with seed {seed}")
                    };
                    let Ok(Q4Method::QuaRot(parsed)) = q4_method(&to, input) else {
                        panic!("expected QuaRot")
                    };
                    let opts = rotation_options(parsed, dry_run);
                    assert_eq!((opts.rotation_seed, opts.dry_run), (seed, preview));
                    assert_eq!((opts.tolerance, opts.num_probe_tokens), (1e-5, 4));
                }
            }
        }
        for name in [
            "",
            "embeddinggemma-2",
            "qwen3-embedding-0.6b",
            "qwen3-embedding-4b",
            "decider-0.8b",
            "qwen3.5",
            "Qwen/Qwen3.5-0.8B",
            "foo/bar",
            "qwen3.5-2b-quarot-q4",
            "qwen3.5-0.8b-q4",
            "./qwen3.5-2b",
        ] {
            assert!(parse(&format!("{name} --to q4")).is_err(), "{name}");
        }
        for flags in [
            "",
            "--to q8",
            "--to q4-quarot",
            "--to q4 --output-dir x",
            "--to q4 --to q4",
            "--to q4 --model-dir x",
            "--to q4-quarot --seed=+42",
            "--to q4 --dry-run --dry-run",
            "--to q4-quarot --seed 1 --seed 2",
        ] {
            assert!(parse(&format!("{NAME} {flags}")).is_err(), "{flags}");
        }
        for seed in ["", "0x2a", "+42", "-1", "1.5", "18446744073709551616"] {
            assert!(
                parse(&format!("{NAME} --to q4-quarot --seed {seed}")).is_err(),
                "{seed}"
            );
        }
    }

    #[test]
    fn method_rejects_mismatched_seeds_before_verification() {
        assert!(matches!(q4_method("q4", None), Ok(Q4Method::Plain)));
        for seed in [0, 42, u64::MAX] {
            assert!(matches!(
                q4_method("q4-quarot", Some(seed)), Ok(Q4Method::QuaRot(s)) if s == seed
            ));
            assert!(q4_method("q4", Some(seed)).is_err());
            assert!(q4_method("unknown", Some(seed)).is_err());
        }
        assert!(q4_method("q4-quarot", None).is_err());
        assert!(q4_method("unknown", None).is_err());
    }

    #[test]
    fn preview_and_two_writers_preserve_the_source() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join(NAME);
        fs::create_dir(&source).unwrap();
        fs::write(source.join("config.json"), b"{}").unwrap();
        let header = br#"{"lm_head.weight":{"dtype":"F32","shape":[1,32],"data_offsets":[0,128]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend([0; 128]);
        let model = source.join("model.safetensors");
        fs::write(&model, &bytes).unwrap();
        let output = root.path().join("qwen3.5-0.8b-q4");
        assert_eq!(quantize(&source, Q4Method::Plain, true).unwrap(), None);
        assert!(!output.exists());

        let start = std::sync::Barrier::new(2);
        let convert = || {
            start.wait();
            quantize(&source, Q4Method::Plain, false)
        };
        let (a, b) = std::thread::scope(|scope| {
            let other = scope.spawn(convert);
            (convert(), other.join().unwrap())
        });
        let (won, lost) = if a.is_ok() { (a, b) } else { (b, a) };
        assert_eq!(won.unwrap().as_deref(), Some(output.as_path()));
        assert!(lost.unwrap_err().starts_with("cannot create"));
        assert_eq!(fs::read(output.join("config.json")).unwrap(), b"{}");
        let index = output.join("quantize_index.json");
        let original = fs::read(&index).unwrap();
        assert_eq!(quantize(&source, Q4Method::Plain, true).unwrap(), None);
        assert_eq!(fs::read(index).unwrap(), original);
        assert_eq!(fs::read(model).unwrap(), bytes);
        assert_eq!(source.read_dir().unwrap().count(), 2);
    }

    #[test]
    fn reserved_output_and_later_failures_are_distinct() {
        for (method, suffix) in [
            (Q4Method::Plain, "-q4"),
            (Q4Method::QuaRot(7), "-quarot-q4"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let source = root.path().join(NAME);
            let output = root.path().join(format!("{NAME}{suffix}"));
            fs::create_dir(&source).unwrap();
            let run = |preview| quantize(&source, method, preview).unwrap_err();
            assert!(!run(true).contains("partial output"));
            assert!(!output.exists());
            assert!(
                run(false).contains(&format!("Inspect partial output at {}", output.display()))
            );
            assert!(output.is_dir());
            let refused = || assert!(run(false).starts_with("cannot create"));
            refused();
            fs::write(output.join("keep"), b"original").unwrap();
            refused();
            assert_eq!(fs::read(output.join("keep")).unwrap(), b"original");
            fs::remove_file(output.join("keep")).unwrap();
            fs::remove_dir(&output).unwrap();
            fs::write(&output, b"original").unwrap();
            refused();
            assert_eq!(fs::read(&output).unwrap(), b"original");
            #[cfg(unix)]
            {
                fs::remove_file(&output).unwrap();
                std::os::unix::fs::symlink(&source, &output).unwrap();
                refused();
                fs::remove_dir(&source).unwrap();
                refused();
                assert_eq!(fs::read_link(&output).unwrap(), source);
            }
        }
    }
}

#[cfg(test)]
mod list_cli_tests {
    use super::Cli;
    use clap::Parser;

    #[test]
    fn list_subcommand_parses() {
        assert!(Cli::try_parse_from(["lattice", "list"]).is_ok());
    }
}

#[cfg(test)]
mod chat_prompt_cli_tests {
    use super::*;

    fn parse_chat(args: &[&str]) -> Result<Command, clap::Error> {
        let mut full = vec!["lattice", "chat", "--model", "/models/example"];
        full.extend_from_slice(args);
        Cli::try_parse_from(full).map(|cli| cli.command)
    }

    #[test]
    fn pinned_names_and_local_paths_are_distinct_sources() {
        for slug in [
            "qwen3.5-0.8b",
            "qwen3.5-2b",
            "embeddinggemma-2",
            "qwen3-embedding-0.6b",
            "qwen3-embedding-4b",
        ] {
            assert!(matches!(
                Cli::try_parse_from(["lattice", "pull", slug]).unwrap().command,
                Command::Pull { slug: parsed } if parsed == slug
            ));
            assert!(matches!(
                Cli::try_parse_from(["lattice", "info", slug]).unwrap().command,
                Command::Info { name } if name == slug
            ));
            let chat = Cli::try_parse_from(["lattice", "chat", slug, "-p", "hello"]);
            if slug.starts_with("qwen3.5-") {
                assert!(matches!(
                    chat.unwrap().command,
                    Command::Chat { name: Some(n), model: None, prompt: Some(p), .. } if n == slug && p == "hello"
                ));
            } else {
                assert!(chat.is_err());
            }
        }
        for bad in [
            "decider-0.8b",
            "bge-small-en-v1.5",
            "Qwen/Qwen3.5-0.8B",
            "./qwen3.5-2b",
            "qwen3.5-2b@main",
        ] {
            for command in ["pull", "info", "chat"] {
                let Err(error) = Cli::try_parse_from(["lattice", command, bad]) else {
                    panic!("accepted {command} {bad}");
                };
                assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
            }
        }
        assert!(Cli::try_parse_from(["lattice", "chat"]).is_err());
        for command in ["pull", "info"] {
            assert!(Cli::try_parse_from(["lattice", command]).is_err());
            assert!(Cli::try_parse_from(["lattice", command, "qwen3.5-2b", "extra"]).is_err());
            for flag in ["--token", "--revision", "--model"] {
                assert!(
                    Cli::try_parse_from(["lattice", command, "qwen3.5-2b", flag, "x"]).is_err()
                );
            }
        }
        assert!(parse_chat(&["qwen3.5-2b"]).is_err());
        assert!(
            Cli::try_parse_from(["lattice", "chat", "qwen3.5-2b", "--model", "local"]).is_err()
        );
    }

    #[test]
    fn snapshot_help_explains_download_and_startup() {
        for (command, text) in [
            ("pull", "LATTICE_OFFLINE"),
            ("info", "never downloads"),
            ("chat", "Chat never downloads"),
        ] {
            let Err(help) = Cli::try_parse_from(["lattice", command, "--help"]) else {
                panic!("expected help for {command}");
            };
            assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
            let help = help.to_string();
            assert!(
                help.contains(text) && help.contains("qwen3.5-0.8b"),
                "{help}"
            );
        }
    }

    #[test]
    fn omitted_prompt_keeps_interactive_defaults() {
        let Command::Chat {
            name,
            model,
            prompt,
            max_tokens,
            reasoning_budget,
            temperature,
            tokenizer_dir,
        } = parse_chat(&[]).unwrap()
        else {
            panic!("expected chat command");
        };
        assert!(name.is_none());
        assert_eq!(model.as_deref(), Some("/models/example"));
        assert!(prompt.is_none());
        assert_eq!(max_tokens, 256);
        assert_eq!(reasoning_budget, 0);
        assert_eq!(temperature, 0.7);
        assert!(tokenizer_dir.is_none());
    }

    #[test]
    fn short_and_long_prompt_flags_preserve_literal_text() {
        for flag in ["-p", "--prompt"] {
            for value in ["  hello\nworld  ", "exit", "quit", ""] {
                let Command::Chat { prompt, .. } = parse_chat(&[flag, value]).unwrap() else {
                    panic!("expected chat command");
                };
                assert_eq!(prompt.as_deref(), Some(value));
            }
        }
    }

    #[test]
    fn prompt_preserves_generation_options() {
        let Command::Chat {
            prompt,
            max_tokens,
            temperature,
            tokenizer_dir,
            ..
        } = parse_chat(&[
            "--prompt",
            "hello",
            "--max-tokens",
            "17",
            "--temperature",
            "0",
            "--tokenizer-dir",
            "/models/tokenizer",
        ])
        .unwrap()
        else {
            panic!("expected chat command");
        };
        assert_eq!(prompt.as_deref(), Some("hello"));
        assert_eq!(max_tokens, 17);
        assert_eq!(temperature, 0.0);
        assert_eq!(tokenizer_dir.as_deref(), Some("/models/tokenizer"));
    }

    #[test]
    fn prompt_flag_requires_a_value() {
        for flag in ["-p", "--prompt"] {
            assert!(
                parse_chat(&[flag]).is_err(),
                "{flag} accepted without a prompt"
            );
        }
    }

    #[test]
    fn reasoning_budget_is_an_unsigned_chat_and_serve_option_only() {
        use clap::CommandFactory;
        for sub in Cli::command().get_subcommands() {
            assert_eq!(
                sub.get_arguments()
                    .any(|a| a.get_long() == Some("reasoning-budget")),
                matches!(sub.get_name(), "chat" | "serve")
            );
        }
        for name in ["chat", "serve"] {
            let parse = |args: &[&str]| {
                let mut argv = vec!["lattice", name, "--model", "unused"];
                argv.extend_from_slice(args);
                Cli::try_parse_from(argv).map(|cli| match cli.command {
                    Command::Chat {
                        reasoning_budget, ..
                    }
                    | Command::Serve {
                        reasoning_budget, ..
                    } => reasoning_budget,
                    _ => panic!("unexpected command"),
                })
            };
            assert_eq!(parse(&[]).unwrap(), 0);
            for n in [0, 17, usize::MAX] {
                assert_eq!(parse(&["--reasoning-budget", &n.to_string()]).unwrap(), n);
            }
            for invalid in ["-1", "bad", "1.5", "", &format!("{}0", usize::MAX)] {
                let error = parse(&["--reasoning-budget", invalid]).unwrap_err();
                assert!(error.to_string().contains("--reasoning-budget"), "{error}");
            }
            assert!(parse(&["--reasoning-budget"]).is_err());
        }
    }

    #[test]
    fn parsed_prompt_reaches_the_chat_runner() {
        let source = include_str!("main.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap();
        let chat = source
            .split_once("Command::Chat {")
            .unwrap()
            .1
            .split_once("Command::Serve {")
            .unwrap()
            .0;
        assert!(chat.contains("chat::run_chat("));
        assert!(chat.contains("prompt.as_deref(),"));
    }
}

#[cfg(test)]
mod cpu_serve_prompt_tests {
    #[cfg(feature = "test-utils")]
    use lattice_inference::model::qwen35::test_support::tiny_zero_model_with_context;
    #[cfg(feature = "test-utils")]
    use lattice_inference::{GenerateConfig, Tokenizer};

    fn source_between<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
        &source[source.find(start).unwrap() + start.len()..source.find(end).unwrap()]
    }

    #[test]
    fn cpu_serve_load_keeps_tokenizer_initialization() {
        let startup = include_str!("main.rs")
            .split_once("Command::Serve {")
            .unwrap()
            .1;
        assert!(startup.contains("selected.lattice_selection_marker()"));
        assert!(startup.contains("selected.implicit_embeddings(&model)"));
        assert!(startup.contains("let context_window = chat::chat_max_cache_len();"));
        assert!(startup.contains("                    context_window,\n                },"));
        assert!(startup.contains("selected.open_lattice("));
        let provider_api = include_str!("../../serving_provider.rs");
        assert!(provider_api.contains("pub fn open_lattice("));
        assert!(provider_api.contains("plan.open(options, cpu_admission)"));
        let qwen_provider = include_str!("../../serving_provider/providers/qwen.rs");
        let qwen_plan = source_between(
            qwen_provider,
            "impl LatticeRoutePlan for QwenLatticeRoutePlan",
            "impl ServingProvider for QwenProvider",
        );
        let qwen_open = qwen_plan.split_once("fn open(").unwrap().1;
        let cpu_arm = source_between(
            qwen_open,
            "ModelFormat::Safetensors => {",
            "ModelFormat::Q4 => {",
        );
        let metal_arm = source_between(qwen_open, "ModelFormat::Q4 => {", "_ => {");
        assert!(
            cpu_arm.contains("cpu::resolve_cpu_weight_store(")
                && cpu_arm.contains("cpu::load_with_max_context(")
                && cpu_arm.contains("&self.evidence,")
                && cpu_arm.contains("options.max_context,")
                && cpu_arm.contains("options.cpu_weight_store,")
        );
        assert!(cpu_arm.contains("ServingHandle::shared_cpu(cpu, cpu_admission)"));
        assert!(!cpu_arm.contains("lattice_worker::open"));
        assert!(metal_arm.contains("lattice_worker::open(self.evidence.directory, options)"));
        let provider = include_str!("../../serving_provider/providers/qwen/cpu.rs");
        assert!(
            !provider.contains("pub(super) fn load("),
            "every CPU load goes through the window-bounding loader"
        );
        let loader = source_between(
            provider,
            "pub(super) fn load_with_max_context(",
            "\n}\n\n/// Resolve the served window",
        );
        let (options, load) = loader
            .split_once("Qwen35Model::from_safetensors_for_cpu_service(")
            .expect("load with options");
        assert!(options.contains(
            ".with_max_positions(requested.unwrap_or(super::context::DEFAULT_SERVE_MAX_CONTEXT))"
        ));
        assert!(
            options.contains(".with_cpu_weight_store(store)")
                && load.contains("model.weight_load_report()")
                && load.contains("bound_served_window(&mut model, requested)")
                && load.contains("Ok(from_model(model))"),
            "the serving loader must bound the window, then use the tokenizer-initializing constructor"
        );
        let initialization = provider
            .find("model.ensure_tokenizer_max_seq_len(model.max_context());")
            .unwrap();
        let sharing = provider.find("let model = Arc::new(model);").unwrap();
        assert!(initialization < sharing);
    }

    #[cfg(feature = "test-utils")]
    #[tokio::test]
    async fn serving_model_keeps_long_prompts_after_generation_tokenization() {
        let model = tiny_zero_model_with_context(8192);
        let context = model.max_context();
        assert_eq!(model.tokenizer().max_seq_len(), 4096);
        let host =
            lattice_serve::serving_cpu_host::SharedCpuHandle::from_qwen_model_for_test(model);
        assert_eq!(host.preparation().tokenizer().unwrap().max_seq_len(), 8192);
        for n in [4097, context] {
            let prompt = "a".repeat(n);
            assert_eq!(
                host.preparation()
                    .tokenizer()
                    .unwrap()
                    .tokenize(&prompt)
                    .real_length,
                n
            );
            let mut config = GenerateConfig::default();
            config.max_new_tokens = 0;
            let output = host
                .spawn_completion(prompt, config)
                .await
                .expect("completion task joins")
                .expect("completion succeeds");
            assert_eq!(output.output.prompt_tokens, n);
        }
    }
}

// ─── #939 CLI boundary tests: `--max-pending` range validation ────────────
//
// clap's own `value_parser!(usize).range(1..=Semaphore::MAX_PERMITS)` on the
// `Serve::max_pending` field (above) is the ONLY validation this binary
// needs for zero / too-large values -- unlike `lattice_serve.rs`'s hand
// rolled argv parser, clap already rejects a malformed string (`abc`,
// `-1`) itself, before this range check ever runs. These tests exercise
// that `value_parser` wiring directly through `Cli::try_parse_from`,
// rather than duplicating the range logic anywhere in this binary.
#[cfg(test)]
mod max_pending_cli_tests {
    use super::*;

    fn parse_max_pending(args: &[&str]) -> Result<usize, clap::Error> {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)?.command {
            Command::Serve { max_pending, .. } => Ok(max_pending),
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    fn parse_max_cpu_requests(args: &[&str]) -> Result<usize, clap::Error> {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)?.command {
            Command::Serve {
                max_cpu_requests, ..
            } => Ok(max_cpu_requests),
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    fn parse_cpu_threads(args: &[&str]) -> Result<Option<std::num::NonZeroUsize>, clap::Error> {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)?.command {
            Command::Serve { cpu_threads, .. } => Ok(cpu_threads),
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    #[test]
    fn cpu_threads_omitted_keeps_the_process_wide_pool() {
        assert_eq!(parse_cpu_threads(&[]).expect("no --cpu-threads"), None);
    }

    #[test]
    fn cpu_threads_zero_is_rejected() {
        parse_cpu_threads(&["--cpu-threads", "0"]).expect_err("0 threads must be rejected");
    }

    #[test]
    fn cpu_threads_valid_value_is_accepted() {
        assert_eq!(
            parse_cpu_threads(&["--cpu-threads", "4"])
                .expect("4 is valid")
                .map(std::num::NonZeroUsize::get),
            Some(4)
        );
    }

    #[test]
    fn mapped_weights_is_off_until_a_listing_is_named() {
        let parse = |args: &[&str]| {
            let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
            full.extend_from_slice(args);
            match Cli::try_parse_from(full)?.command {
                Command::Serve { mapped_weights, .. } => Ok::<_, clap::Error>(mapped_weights),
                _ => panic!("expected Command::Serve, got a different Command variant"),
            }
        };
        assert_eq!(parse(&[]).expect("no --mapped-weights"), None);
        assert_eq!(
            parse(&["--mapped-weights", "SHA256SUMS"]).expect("a listing"),
            Some(PathBuf::from("SHA256SUMS"))
        );
        parse(&["--mapped-weights"]).expect_err("a listing must be named");
    }

    fn parse_resident_limits(args: &[&str]) -> Result<(usize, usize), clap::Error> {
        let mut full = vec!["lattice", "serve", "--model", "fixture"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)?.command {
            Command::Serve {
                max_resident_adapters,
                max_resident_adapter_bytes,
                ..
            } => Ok((max_resident_adapters, max_resident_adapter_bytes)),
            _ => panic!("expected serve"),
        }
    }

    #[test]
    fn resident_limits_defaults_and_overrides() {
        assert_eq!(parse_resident_limits(&[]).unwrap(), (32, 536_870_912));
        assert_eq!(
            parse_resident_limits(&[
                "--max-resident-adapters",
                "2",
                "--max-resident-adapter-bytes",
                "128"
            ])
            .unwrap(),
            (2, 128)
        );
        assert_eq!(
            parse_resident_limits(&[
                "--max-resident-adapters",
                "1",
                "--max-resident-adapter-bytes",
                "1"
            ])
            .unwrap(),
            (1, 1)
        );
    }

    fn assert_resident_flag_rejects_invalid(flag: &str) {
        parse_resident_limits(&[flag, "8"]).unwrap();
        for value in ["not-a-number", "0", "-1", "18446744073709551616"] {
            assert!(
                parse_resident_limits(&[flag, value]).is_err(),
                "{flag} accepted {value}"
            );
        }
        assert!(parse_resident_limits(&[flag]).is_err());
    }

    #[test]
    fn resident_count_malformed_is_rejected() {
        assert_resident_flag_rejects_invalid("--max-resident-adapters");
    }

    #[test]
    fn resident_bytes_malformed_is_rejected() {
        assert_resident_flag_rejects_invalid("--max-resident-adapter-bytes");
    }

    #[test]
    fn resident_limits_valid_flags_are_accepted() {
        parse_max_pending(&[
            "--max-resident-adapters",
            "2",
            "--max-resident-adapter-bytes",
            "128",
        ])
        .unwrap();
    }

    #[test]
    fn max_pending_omitted_defaults_to_32() {
        assert_eq!(parse_max_pending(&[]).expect("no --max-pending"), 32);
    }

    #[test]
    fn max_pending_zero_is_rejected() {
        parse_max_pending(&["--max-pending", "0"])
            .expect_err("0 admits nothing and must be rejected, not silently accepted");
    }

    #[test]
    fn max_pending_one_above_max_permits_is_rejected() {
        let too_big = (tokio::sync::Semaphore::MAX_PERMITS as u128 + 1).to_string();
        parse_max_pending(&["--max-pending", &too_big]).expect_err(
            "Semaphore::MAX_PERMITS + 1 must be rejected before it can panic Semaphore::new",
        );
    }

    #[test]
    fn max_pending_at_max_permits_is_accepted() {
        let at_max = tokio::sync::Semaphore::MAX_PERMITS.to_string();
        assert_eq!(
            parse_max_pending(&["--max-pending", &at_max])
                .expect("Semaphore::MAX_PERMITS itself is the inclusive upper bound"),
            tokio::sync::Semaphore::MAX_PERMITS
        );
    }

    #[test]
    fn max_pending_negative_is_rejected() {
        parse_max_pending(&["--max-pending", "-1"])
            .expect_err("a negative value must be rejected, not silently defaulted");
    }

    #[test]
    fn max_pending_malformed_is_rejected() {
        parse_max_pending(&["--max-pending", "not-a-number"])
            .expect_err("a non-numeric value must be rejected, not silently defaulted");
    }

    #[test]
    fn max_pending_valid_override_is_accepted() {
        assert_eq!(
            parse_max_pending(&["--max-pending", "8"]).expect("8 is a valid cap"),
            8
        );
    }

    #[test]
    fn max_cpu_generations_omitted_defaults_to_2() {
        assert_eq!(
            parse_max_cpu_requests(&[]).expect("no --max-cpu-requests"),
            2
        );
    }

    #[test]
    fn max_cpu_generations_zero_is_rejected() {
        parse_max_cpu_requests(&["--max-cpu-generations", "0"])
            .expect_err("0 admits nothing and must be rejected, not silently accepted");
    }

    #[test]
    fn max_cpu_generations_valid_override_is_accepted() {
        assert_eq!(
            parse_max_cpu_requests(&["--max-cpu-generations", "4"]).expect("4 is a valid cap"),
            4
        );
    }

    #[test]
    fn max_cpu_requests_zero_is_rejected() {
        parse_max_cpu_requests(&["--max-cpu-requests", "0"])
            .expect_err("0 admits nothing and must be rejected, not silently accepted");
    }

    #[test]
    fn max_cpu_requests_valid_override_is_accepted() {
        assert_eq!(
            parse_max_cpu_requests(&["--max-cpu-requests", "4"]).expect("4 is a valid cap"),
            4
        );
    }

    #[test]
    fn max_cpu_generations_sets_the_same_field_as_max_cpu_requests() {
        for value in ["1", "3", "7"] {
            assert_eq!(
                parse_max_cpu_requests(&["--max-cpu-generations", value])
                    .expect("the older name parses"),
                parse_max_cpu_requests(&["--max-cpu-requests", value])
                    .expect("the new name parses"),
                "--max-cpu-generations {value}"
            );
        }
        parse_max_cpu_requests(&["--max-cpu-requests", "2", "--max-cpu-generations", "3"])
            .expect_err("the two names are one flag, so giving both is a repeated flag");
    }

    fn parse_systemone_time_limit(args: &[&str]) -> Option<std::time::Duration> {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full).expect("parses").command {
            Command::Serve {
                systemone_time_limit_secs,
                ..
            } => systemone_time_limit(systemone_time_limit_secs),
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    #[test]
    fn systemone_time_limit_is_on_by_default_and_0_turns_it_off() {
        assert_eq!(
            parse_systemone_time_limit(&[]),
            Some(std::time::Duration::from_secs(300))
        );
        assert_eq!(
            parse_systemone_time_limit(&["--systemone-time-limit-secs", "0"]),
            None
        );
        assert_eq!(
            parse_systemone_time_limit(&["--systemone-time-limit-secs", "45"]),
            Some(std::time::Duration::from_secs(45))
        );
    }
}

#[cfg(test)]
mod cpu_weight_store_cli_tests {
    use super::*;

    fn parse(command: &str, args: &[&str]) -> Result<Option<CpuWeightStore>, clap::Error> {
        let mut full = vec!["lattice", command, "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)?.command {
            Command::Serve {
                cpu_weight_store, ..
            }
            | Command::Doctor {
                cpu_weight_store, ..
            } => Ok(cpu_weight_store),
            _ => panic!("expected Command::Serve or Command::Doctor"),
        }
    }

    #[test]
    fn cpu_weight_store_distinguishes_omission_from_both_explicit_stores() {
        for command in ["serve", "doctor"] {
            assert_eq!(parse(command, &[]).unwrap(), None, "{command}");
            assert_eq!(
                parse(command, &["--cpu-weight-store", "f32"]).unwrap(),
                Some(CpuWeightStore::F32),
                "{command}"
            );
            assert_eq!(
                parse(command, &["--cpu-weight-store", "bf16"]).unwrap(),
                Some(CpuWeightStore::Bf16),
                "{command}"
            );
        }
    }

    #[test]
    fn cpu_weight_store_refuses_other_names() {
        for command in ["serve", "doctor"] {
            for value in ["f16", "BF16", "bfloat16"] {
                let error = parse(command, &["--cpu-weight-store", value])
                    .expect_err("only f32 and bf16 are stores");
                assert_eq!(
                    error.kind(),
                    clap::error::ErrorKind::ValueValidation,
                    "{command} {value}"
                );
                assert!(
                    error.to_string().contains("expected f32 or bf16"),
                    "{command} {value}: {error}"
                );
            }
        }
    }
}

// ─── #1336 CLI boundary tests: `--preload-vision` defaults to lazy ────────
#[cfg(test)]
mod preload_vision_cli_tests {
    use super::*;

    fn parse_preload_vision(args: &[&str]) -> bool {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)
            .expect("fixed --model arg always parses")
            .command
        {
            Command::Serve { preload_vision, .. } => preload_vision,
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    /// Lazy loading is the default: omitting `--preload-vision` must not
    /// flip it on. This is the CLI-level half of the "lazy stays the
    /// default" contract -- the startup behavior is structural (the serving
    /// command's Metal loader only calls
    /// `VisionRuntime::preload()` inside `if preload_vision { .. }`).
    #[test]
    fn preload_vision_omitted_defaults_to_false() {
        assert!(!parse_preload_vision(&[]));
    }

    #[test]
    fn preload_vision_flag_present_is_true() {
        assert!(parse_preload_vision(&["--preload-vision"]));
    }
}

/// The published chat template's rendering stays the default.
#[cfg(test)]
mod restore_empty_reasoning_cli_tests {
    use super::*;

    fn parse_restore_empty_reasoning(args: &[&str]) -> bool {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)
            .expect("fixed --model arg always parses")
            .command
        {
            Command::Serve {
                restore_empty_reasoning,
                ..
            } => restore_empty_reasoning,
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    #[test]
    fn restore_empty_reasoning_omitted_defaults_to_false() {
        assert!(!parse_restore_empty_reasoning(&[]));
    }

    #[test]
    fn restore_empty_reasoning_flag_present_is_true() {
        assert!(parse_restore_empty_reasoning(&[
            "--restore-empty-reasoning"
        ]));
    }
}

/// The enable for the artifact's recorded policy is opt-in and spelled as the
/// documents say it is.
#[cfg(test)]
mod router_learn_cli_tests {
    use super::*;

    fn parse_router_learn(args: &[&str]) -> bool {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)
            .expect("fixed --model arg always parses")
            .command
        {
            Command::Serve { router_learn, .. } => router_learn,
            _ => panic!("expected Command::Serve"),
        }
    }

    /// Off by default. If it ever acquired a default of `true`, every server
    /// would try to install a learned policy, and the uniform baseline this
    /// server has always served would become a mode nobody selected.
    #[test]
    fn enabling_learning_is_absent_unless_asked_for() {
        assert!(!parse_router_learn(&[]));
        assert!(parse_router_learn(&["--router-learn"]));
    }
}

// ─── ADR-094 D1 amendment 2: the embedder is nameable separately ──────────
#[cfg(test)]
mod embedding_model_cli_tests {
    use super::*;

    #[test]
    fn embedding_identity_requires_an_explicit_flag() {
        for (args, expected) in [(&[][..], false), (&["--embedding-identity"][..], true)] {
            let cli = Cli::try_parse_from(
                ["lattice", "serve", "--model", "/tmp/model"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .unwrap();
            assert!(
                matches!(cli.command, Command::Serve { embedding_identity, .. } if embedding_identity == expected)
            );
        }
    }

    fn parse_embedder(args: &[&str]) -> (Option<String>, Option<String>) {
        let mut full = vec!["lattice", "serve", "--model", "/tmp/model"];
        full.extend_from_slice(args);
        match Cli::try_parse_from(full)
            .expect("fixed --model arg always parses")
            .command
        {
            Command::Serve {
                embedding_model,
                embedding_model_id,
                ..
            } => (embedding_model, embedding_model_id),
            _ => panic!("expected Command::Serve, got a different Command variant"),
        }
    }

    /// The CLI half only. The startup behaviour these flags gate -- that
    /// `--router-state` without `--embedding-model` refuses naming the flag,
    /// and that a Q4 directory named as the embedder refuses naming the
    /// format -- exits the process, which a unit test cannot cross. Those two
    /// arms are verified by starting a server.
    #[test]
    fn omitting_both_embedder_flags_leaves_the_existing_behaviour() {
        assert_eq!(parse_embedder(&[]), (None, None));
    }

    /// The flag SPELLINGS are asserted, not just their presence: the
    /// amendment text and the operator runbook both name these strings, and a
    /// rename would leave those documents describing a server that refuses
    /// the command they print.
    #[test]
    fn the_embedder_directory_and_its_identity_are_separate_flags() {
        assert_eq!(
            parse_embedder(&["--embedding-model", "/models/qwen3.5-0.8b"]),
            (Some("/models/qwen3.5-0.8b".to_string()), None)
        );
        assert_eq!(
            parse_embedder(&[
                "--embedding-model",
                "/models/qwen3.5-0.8b",
                "--embedding-model-id",
                "gme-qwen35",
            ]),
            (
                Some("/models/qwen3.5-0.8b".to_string()),
                Some("gme-qwen35".to_string())
            )
        );
    }
}

// ─── `lattice router init` CLI boundary (ADR-096 decision 2) ──────────────
//
// The decision itself is tested in `lattice_inference::router_init`, which
// needs no CLI and no model. What is testable only here is the wiring: that
// the subcommand exists under `router`, that the ordered adapter list arrives
// as an ordered list rather than one comma-joined string, and that the flags
// the decision names are required rather than defaulted.
#[cfg(test)]
mod router_init_cli_tests {
    use super::*;

    fn init_args(extra: &[&str]) -> Result<router::InitArgs, clap::Error> {
        let mut full = vec![
            "lattice",
            "router",
            "init",
            "--state",
            "/tmp/router-state",
            "--adapters",
            "technical,casual",
            "--schema-id",
            "schema-1",
            "--base-model",
            "qwen3.5-0.8b",
            "--embedding-model",
            "/tmp/embedder",
        ];
        full.extend_from_slice(extra);
        match Cli::try_parse_from(full)?.command {
            Command::Router { command } => match command {
                RouterCommand::Init { args } => Ok(args),
            },
            _ => panic!("expected Command::Router"),
        }
    }

    /// The adapter list is the gate's COLUMN ORDER, so it has to arrive as an
    /// ordered list. A single comma-joined string would be accepted by clap,
    /// produce a one-element schema, and mint an artifact with one unroutable
    /// column named `"technical,casual"`.
    #[test]
    fn the_adapter_list_is_split_and_ordered() {
        let args = init_args(&[]).expect("the ordinary invocation parses");
        assert_eq!(args.adapters, vec!["technical", "casual"]);
        assert_eq!(args.pooling, "mean_visual");
        assert_eq!(args.prompt_source, "last_user_message");
        assert_eq!(args.embedding_model_id, None);

        let reordered = {
            let mut full = vec![
                "lattice",
                "router",
                "init",
                "--state",
                "/tmp/s",
                "--adapters",
                "casual,technical",
                "--schema-id",
                "s",
                "--base-model",
                "m",
                "--embedding-model",
                "/tmp/e",
            ];
            full.push("--pooling");
            full.push("last_token");
            match Cli::try_parse_from(full).expect("parses").command {
                Command::Router { command } => match command {
                    RouterCommand::Init { args } => args,
                },
                _ => panic!("expected Command::Router"),
            }
        };
        assert_eq!(
            reordered.adapters,
            vec!["casual", "technical"],
            "the order given is the order recorded"
        );
        assert_eq!(reordered.pooling, "last_token");
    }

    /// Each flag ADR-096 decision 2 names is required. A default for any of
    /// them would mint an artifact recording something nobody chose, and the
    /// schema and base model are inside the content hash.
    #[test]
    fn every_flag_the_decision_names_is_required() {
        for missing in [
            "--state",
            "--adapters",
            "--schema-id",
            "--base-model",
            "--embedding-model",
        ] {
            let full: Vec<&str> = vec![
                "lattice",
                "router",
                "init",
                "--state",
                "/tmp/s",
                "--adapters",
                "a,b",
                "--schema-id",
                "s",
                "--base-model",
                "m",
                "--embedding-model",
                "/tmp/e",
            ];
            // Drop the flag and its value.
            let mut kept = Vec::new();
            let mut skip = false;
            for token in full {
                if skip {
                    skip = false;
                    continue;
                }
                if token == missing {
                    skip = true;
                    continue;
                }
                kept.push(token);
            }
            assert!(
                Cli::try_parse_from(kept).is_err(),
                "{missing} should be required"
            );
        }
        // The control: nothing dropped, and it parses.
        assert!(init_args(&[]).is_ok());
    }
}
