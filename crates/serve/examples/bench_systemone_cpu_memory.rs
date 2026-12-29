//! In-process CPU prefixes of a System One request. The runner measures each process at exit.
//! Set BENCH_CPU_WEIGHT_STORE=f32|bf16|mapped and BENCH_STOP_AFTER=labels|load|ready|first|stop.
//! `mapped` is `lattice serve --mapped-weights`: it copies the checkpoint under ~/.lattice first,
//! and SVC_STAGE gives the time and the disk the copy took.
//! With stop, BENCH_SHARED_CASE=suffix|suffix-large|prefix|suffix-cold|prefix-cold
//! submits synthetic token rows directly to the CPU serving handle. Cold skips
//! the independent primer. Each row prints three raw f32 logits as ordered hex bits.
//! With stop and no shared case, BENCH_REPLIES=N times N more replies, BENCH_REPLY_GAP_MS apart.
//! BENCH_PRESSURE=hold takes them while a child process holds a fixed amount of memory,
//! hold-reclaim takes them again beside a larger one, and calibrate once for each amount it could
//! hold. A window whose SVC_PRESSURE line does not say stopped=asked is void, and the run fails
//! there unless it is a calibration.
//! Pass --model-dir PATH for the pinned, immutable decider-0.8b directory.
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::DefaultBodyLimit;
use axum::http::{Request, StatusCode};
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use lattice_serve::serve::{REQUEST_BODY_LIMIT_BYTES, lora, systemone::http};
use lattice_serve::serving_host::ServingHandle;
use lattice_serve::serving_provider::{
    self as provider, LatticeOpenOptions, SelectedProvider, ServingEntry,
};
use lattice_serve::serving_worker::ScoreRow;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tower::ServiceExt;

#[path = "bench_systemone_cpu_memory/pressure.rs"]
mod pressure;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REQUEST: &str = r#"{"state": "The sky is clear.", "questions": {"colour": {"type": "choice", "instructions": "Pick the colour.", "criteria": ["red", "green", "blue"]}}}"#;

const FILES: [(&str, u64, &str); 4] = [
    (
        "config.json",
        1_790,
        "3f56b6210db3c52e0bafb50da005eb52b6d340ab4ad980091879b397743675fc",
    ),
    (
        "decider_config.json",
        341,
        "a817fa20524b2c062753f59fd5fae02207f1eff4808b729db6e0aa8d1bc3cce2",
    ),
    (
        "model.safetensors",
        1_504_827_608,
        "6926f82ef7e9ea408ad881555204daa6bb694ca82509c4d1514b7be2e713563d",
    ),
    (
        "tokenizer.json",
        19_989_325,
        "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    ),
];

fn check(dir: &Path) -> Result<()> {
    if dir.join("model.safetensors.index.json").try_exists()? {
        return Err("expected a single checkpoint file".into());
    }
    // Admission must not build a vocabulary or create another model-size mapping.
    for (name, size, digest) in FILES {
        let path = dir.join(name);
        let meta = path.metadata()?;
        if !meta.is_file() || meta.len() != size {
            return Err(format!("wrong size or type for {name}").into());
        }
        let (n, actual) =
            lattice_model_io::download::sha256_reader(File::open(path)?.take(size + 1))?;
        if n != size || actual != digest {
            return Err(format!("wrong snapshot input {name}").into());
        }
    }
    Ok(())
}

/// The files and disk bytes of the private copies, or nothing where none was ever made.
fn copies(root: &Path) -> Result<Vec<(u64, u64)>> {
    #[cfg(unix)]
    let disk = |meta: &std::fs::Metadata| 512 * std::os::unix::fs::MetadataExt::blocks(meta);
    #[cfg(not(unix))]
    let disk = |meta: &std::fs::Metadata| meta.len();
    let mut files = Vec::new();
    for copy in root.join("weight-snapshots").read_dir()? {
        let copy = copy?;
        if copy.file_type()?.is_dir() {
            for file in copy.path().read_dir()? {
                let meta = file?.metadata()?;
                files.push((meta.len(), disk(&meta)));
            }
        }
    }
    Ok(files)
}

/// Pin the checkpoint as an operator does and select its private copy.
fn map(selected: SelectedProvider<'static>, root: &Path) -> Result<SelectedProvider<'static>> {
    let listing = tempfile::NamedTempFile::new()?;
    let lines: String = FILES
        .iter()
        .map(|(name, _, digest)| format!("{digest}  {name}\n"))
        .collect();
    std::fs::write(listing.path(), lines)?;
    if copies(root).is_ok_and(|files| !files.is_empty()) {
        return Err("another private copy is under ~/.lattice".into());
    }
    let start = Instant::now();
    let selected = selected.with_mapped_weights(listing.path(), root, None)?;
    let elapsed = start.elapsed().as_nanos();
    let files = copies(root)?;
    println!(
        "SVC_STAGE elapsed_ns={elapsed} logical_bytes={} disk_bytes={}",
        files.iter().map(|file| file.0).sum::<u64>(),
        files.iter().map(|file| file.1).sum::<u64>()
    );
    Ok(selected)
}

fn print_faults(phase: &str) -> Result<()> {
    let (memory, disk) = pressure::faults()?;
    println!("SVC_FAULTS phase={phase} from_memory={memory} from_disk={disk}");
    Ok(())
}

/// Replies after the warm one, and the memory to hold while they are taken.
struct Window {
    count: usize,
    gap: Duration,
    hold_gib: Vec<u64>,
    calibrate: bool,
}

impl Window {
    /// Read the three settings, each `None` when unset.
    fn parse(count: Option<&str>, gap: Option<&str>, hold: Option<&str>) -> Result<Option<Self>> {
        let Some(count) = count else {
            return if gap.or(hold).is_some() {
                Err("BENCH_REPLY_GAP_MS and BENCH_PRESSURE require BENCH_REPLIES".into())
            } else {
                Ok(None)
            };
        };
        let count = count.parse()?;
        if !(1..=1000).contains(&count) {
            return Err("BENCH_REPLIES must be 1 to 1000".into());
        }
        Ok(Some(Self {
            count,
            gap: Duration::from_millis(gap.unwrap_or("0").parse()?),
            hold_gib: hold.map_or(Ok(Vec::new()), pressure::amounts)?,
            calibrate: hold == Some("calibrate"),
        }))
    }

    /// Whether the window beside `gib` counts, or the end of a calibration. Any other run fails
    /// when its holder left before it was told to.
    fn counts(&self, gib: u64, samples: &str) -> Result<bool> {
        if samples.starts_with("stopped=asked ") {
            Ok(true)
        } else if self.calibrate {
            Ok(false)
        } else {
            Err(format!("the holder of {gib} GiB left by itself, so its window is void").into())
        }
    }

    async fn run(&self, app: &axum::Router, expected: &Bytes) -> Result<()> {
        if self.hold_gib.is_empty() {
            return self.replies(app, expected, "quiet").await;
        }
        for gib in &self.hold_gib {
            let samples = match pressure::Holder::start(*gib)? {
                Ok(holder) => {
                    self.replies(app, expected, &format!("hold-{gib}")).await?;
                    holder.stop()?
                }
                Err(why) => why,
            };
            println!("SVC_PRESSURE gib={gib} {samples}");
            if !self.counts(*gib, &samples)? {
                // A larger amount would only stop sooner.
                break;
            }
        }
        Ok(())
    }

    async fn replies(&self, app: &axum::Router, expected: &Bytes, phase: &str) -> Result<()> {
        let mut elapsed = Vec::with_capacity(self.count);
        for _ in 0..self.count {
            tokio::time::sleep(self.gap).await;
            let (bytes, time) = post(app).await?;
            if bytes != *expected {
                return Err("System One reply changed".into());
            }
            elapsed.push(time);
        }
        let mut sorted = elapsed.clone();
        sorted.sort_unstable();
        println!(
            "SVC_REPLIES phase={phase} count={} first_ns={} p95_ns={} max_ns={} elapsed_ns={elapsed:?}",
            self.count,
            elapsed[0],
            sorted[(self.count * 95).div_ceil(100) - 1],
            sorted[self.count - 1]
        );
        print_faults(phase)
    }
}

async fn post(app: &axum::Router) -> Result<(Bytes, u128)> {
    let start = Instant::now();
    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(REQUEST))?,
        )
        .await?;
    if response.status() != StatusCode::OK {
        return Err(format!("System One status {}", response.status()).into());
    }
    let bytes = to_bytes(response.into_body(), 4096).await?;
    Ok((bytes, start.elapsed().as_nanos()))
}

async fn request(app: &axum::Router, phase: &str) -> Result<Bytes> {
    let (bytes, elapsed) = post(app).await?;
    let body = std::str::from_utf8(&bytes)?;
    if body.contains(['\n', '\r']) {
        return Err("multiline System One response".into());
    }
    let value: serde_json::Value = serde_json::from_str(body)?;
    let choice = &value["answers"]["colour"];
    let tokens = value["usage"]["input_tokens"]
        .as_u64()
        .ok_or("missing input tokens")?;
    if value["model"] != "decider-0.8b-v1"
        || tokens == 0
        || value["usage"]["output_tokens"] != 0
        || choice["type"] != "choice"
        || !matches!(choice["choice"].as_str(), Some("red" | "green" | "blue"))
        || choice["probabilities"]
            .as_object()
            .is_none_or(|p| p.len() != 3)
    {
        return Err("unexpected System One response".into());
    }
    println!(
        "SVC_REPLY phase={phase} elapsed_ns={elapsed} sha256={} body={body}",
        lattice_inference_core::hex_lower(&Sha256::digest(&bytes))
    );
    Ok(bytes)
}

struct Replay {
    primer: usize,
    prefix: usize,
    tails: Vec<usize>,
}

impl Replay {
    fn parse(case: &str) -> Result<Self> {
        // The interior lengths distribute the remaining tokens evenly.
        let suffix = |primer| Self {
            primer,
            prefix: 538,
            tails: [&[181][..], &[390; 9], &[391; 21], &[6466]].concat(),
        };
        let prefix = |primer| Self {
            primer,
            prefix: 6331,
            tails: [&[64][..], &[70; 12], &[71; 3], &[83]].concat(),
        };
        Ok(match case {
            "suffix" => suffix(912),
            "suffix-large" => suffix(4863),
            "suffix-cold" => suffix(0),
            "prefix" => prefix(1880),
            "prefix-cold" => prefix(0),
            _ => return Err("unknown BENCH_SHARED_CASE".into()),
        })
    }
}

fn synthetic_rows(prefix: usize, tails: &[usize]) -> Vec<ScoreRow> {
    tails
        .iter()
        .enumerate()
        .map(|(row, &length)| {
            let ids = (0..prefix + length)
                .map(|i| {
                    let offset = if i < prefix { 0 } else { row * 127 };
                    ((i * 31 + offset + 5) % 32768) as u32
                })
                .collect();
            ScoreRow {
                ids,
                labels: vec![32, 33, 34],
            }
        })
        .collect()
}

async fn score_rows(model: &ServingHandle, phase: &str, rows: Vec<ScoreRow>) -> Result<()> {
    use std::fmt::Write as _;

    let mut input = Sha256::new();
    for row in &rows {
        input.update((row.ids.len() as u64).to_le_bytes());
        for token in row.ids.iter().chain(&row.labels) {
            input.update(token.to_le_bytes());
        }
    }
    let count = rows.len();
    let start = Instant::now();
    let scores = model
        .submit_score(rows, Some(Duration::from_secs(300)))
        .map_err(|e| format!("score admission failed: {e:?}"))?
        .await?
        .map_err(|e| format!("scoring failed: {e:?}"))?;
    let elapsed = start.elapsed().as_nanos();
    if count == 0
        || scores.len() != count
        || scores
            .iter()
            .any(|row| row.len() != 3 || row.iter().any(|x| !x.is_finite()))
    {
        return Err("unexpected synthetic scores".into());
    }
    let mut bits = String::with_capacity(24 * count);
    for value in scores.iter().flatten() {
        write!(bits, "{:08x}", value.to_bits())?;
    }
    println!(
        "SVC_ROWS phase={phase} rows={count} elapsed_ns={elapsed} input={} bits={bits}",
        lattice_inference_core::hex_lower(&input.finalize())
    );
    Ok(())
}

struct Owners {
    labels: std::sync::Weak<http::DeciderServing>,
    admission: std::sync::Weak<Semaphore>,
}

async fn run(
    dir: &Path,
    (store, mapped): (CpuWeightStore, Option<&Path>),
    through: &str,
    replay: Option<Replay>,
    window: Option<Window>,
    start: Instant,
) -> Result<Owners> {
    let mut selected = provider::select(provider::inspect_checkpoint(dir), ServingEntry::Lattice)
        .map_err(|error| error.message())?
        .with_lattice_reasoning_budget(0)?;
    if selected.lattice_selection_marker().as_deref()
        != Some("[route] selected family=qwen35 backend=cpu format=safetensors")
    {
        return Err("expected the Qwen CPU provider".into());
    }
    if let Some(root) = mapped {
        selected = map(selected, root)?;
    }
    let implicit = selected.implicit_embeddings(dir.to_str().ok_or("non-UTF-8 path")?);
    let (selected, decider) = selected.prepare_decider()?;
    let decider = Arc::new(
        decider
            .ok_or("missing decider config")?
            .with_time_limit(Some(Duration::from_secs(300))),
    );
    let admission = Arc::new(Semaphore::new(2));
    let owners = Owners {
        labels: Arc::downgrade(&decider),
        admission: Arc::downgrade(&admission),
    };
    println!("SVC_LABELS from_start_ns={}", start.elapsed().as_nanos());
    if through == "labels" {
        return Ok(owners);
    }
    let options = LatticeOpenOptions {
        tokenizer_dir: None,
        max_pending: 32,
        max_resident_adapters: lora::DEFAULT_MAX_RESIDENT_ADAPTERS,
        max_resident_adapter_bytes: lora::DEFAULT_MAX_RESIDENT_ADAPTER_BYTES,
        preload_vision: false,
        restore_empty_reasoning: false,
        max_context: None,
        cpu_weight_store: Some(store),
        context_window: 0,
    };
    let configured = options.cpu_weight_store.ok_or("missing explicit store")?;
    if configured != store {
        return Err("store differs from request".into());
    }
    let model = selected.open_lattice(options, admission)?;
    println!(
        "SVC_LOAD configured={configured} from_start_ns={}",
        start.elapsed().as_nanos()
    );
    print_faults("load")?;
    if through == "load" {
        return Ok(owners);
    }
    if implicit.directory_to_try.as_deref() != mapped.is_none().then_some(dir)
        || implicit.disabled_line.is_some() != mapped.is_some()
    {
        return Err("unexpected embedding plan".into());
    }
    if provider::plan_pooled_embeddings(dir)?.load().is_ok() {
        return Err("unexpected pooled embedder".into());
    }
    if let Some(replay) = replay {
        if replay.primer != 0 {
            score_rows(&model, "primer", synthetic_rows(0, &[replay.primer])).await?;
        }
        score_rows(
            &model,
            "shared",
            synthetic_rows(replay.prefix, &replay.tails),
        )
        .await?;
        return Ok(owners);
    }
    let app = http::router(model, decider).layer(DefaultBodyLimit::max(REQUEST_BODY_LIMIT_BYTES));
    println!(
        "SVC_READY embedded=false from_start_ns={}",
        start.elapsed().as_nanos()
    );
    if through != "ready" {
        let first = request(&app, "first").await?;
        if through == "stop" && first != request(&app, "warm").await? {
            return Err("System One reply changed".into());
        }
        print_faults(through)?;
        if let Some(window) = window {
            window.run(&app, &first).await?;
        }
    }
    Ok(owners)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let [flag, gib] = args.as_slice()
        && flag == pressure::HOLD_FLAG
    {
        return pressure::hold(gib.to_str().ok_or("non-UTF-8 amount")?);
    }
    let named = std::env::var("BENCH_CPU_WEIGHT_STORE").unwrap_or_default();
    let (store, root) = match named.as_str() {
        "f32" => (CpuWeightStore::F32, None),
        "bf16" => (CpuWeightStore::Bf16, None),
        "mapped" => (CpuWeightStore::Bf16, Some(provider::mapped_weights_root()?)),
        _ => return Err("BENCH_CPU_WEIGHT_STORE must be f32, bf16 or mapped".into()),
    };
    let through = std::env::var("BENCH_STOP_AFTER").unwrap_or_default();
    if !matches!(
        through.as_str(),
        "labels" | "load" | "ready" | "first" | "stop"
    ) {
        return Err("BENCH_STOP_AFTER must be labels, load, ready, first or stop".into());
    }
    let (replay, input) = match std::env::var("BENCH_SHARED_CASE") {
        Ok(case) if through == "stop" => (Some(Replay::parse(&case)?), format!("shared={case}")),
        Ok(_) => return Err("BENCH_SHARED_CASE requires BENCH_STOP_AFTER=stop".into()),
        Err(std::env::VarError::NotPresent) => (
            None,
            format!(
                "request={}",
                lattice_inference_core::hex_lower(&Sha256::digest(REQUEST.as_bytes()))
            ),
        ),
        Err(e) => return Err(e.into()),
    };
    let [count, gap, hold] = ["BENCH_REPLIES", "BENCH_REPLY_GAP_MS", "BENCH_PRESSURE"]
        .map(|name| std::env::var(name).ok());
    let window = Window::parse(count.as_deref(), gap.as_deref(), hold.as_deref())?;
    if window.is_some() && (through != "stop" || replay.is_some()) {
        return Err("BENCH_REPLIES requires BENCH_STOP_AFTER=stop and no BENCH_SHARED_CASE".into());
    }
    let [flag, path] = args.as_slice() else {
        return Err("expected --model-dir PATH".into());
    };
    if flag != "--model-dir" || path.is_empty() {
        return Err("expected --model-dir PATH".into());
    }
    if window.as_ref().is_some_and(|w| !w.hold_gib.is_empty()) {
        println!("SVC_HOST {}", pressure::host()?);
    }
    let dir = Path::new(path);
    let checking = Instant::now();
    check(dir)?;
    println!(
        "SVC_CHECK through={through} store={named} revision=a0a01d6f8135298f400a8c856b355793012ae971 {input} check_ns={}",
        checking.elapsed().as_nanos()
    );
    let start = Instant::now();
    let runtime = tokio::runtime::Runtime::new()?;
    let stores = (store, root.as_deref());
    let owners = runtime.block_on(run(dir, stores, &through, replay, window, start))?;
    drop(runtime);
    if owners.labels.upgrade().is_some() || owners.admission.upgrade().is_some() {
        return Err("live System One owner after shutdown".into());
    }
    if let Some(root) = root
        && !copies(&root)?.is_empty()
    {
        return Err("private copy left after shutdown".into());
    }
    println!(
        "SVC_END through={through} released=true from_start_ns={}",
        start.elapsed().as_nanos()
    );
    Ok(())
}

#[test]
fn reply_windows_parse_their_settings() {
    assert!(Window::parse(None, None, None).unwrap().is_none());
    let quiet = Window::parse(Some("3"), None, None).unwrap().unwrap();
    assert_eq!((quiet.count, quiet.gap), (3, Duration::ZERO));
    assert!(quiet.hold_gib.is_empty());
    let held = Window::parse(Some("100"), Some("500"), Some("calibrate"))
        .unwrap()
        .unwrap();
    assert_eq!((held.count, held.gap), (100, Duration::from_millis(500)));
    assert_eq!(held.hold_gib, [5, 6, 7]);
    for (count, gap, hold) in [
        (None, Some("5"), None),
        (None, None, Some("calibrate")),
        (Some("0"), None, None),
        (Some("1001"), None, None),
        (Some("1"), Some("soon"), None),
        (Some("1"), None, Some("release")),
    ] {
        assert!(
            Window::parse(count, gap, hold).is_err(),
            "{count:?} {gap:?} {hold:?}"
        );
    }
}

#[test]
fn only_a_calibration_may_lose_its_holder() {
    let (asked, left) = ("stopped=asked normal=1", "stopped=critical normal=1");
    for (mode, may_lose) in [
        ("calibrate", true),
        ("hold", false),
        ("hold-reclaim", false),
    ] {
        let window = Window::parse(Some("1"), None, Some(mode)).unwrap().unwrap();
        assert!(window.counts(7, asked).unwrap(), "{mode}");
        assert_eq!(
            window.counts(7, left).ok(),
            may_lose.then_some(false),
            "{mode}"
        );
    }
}

#[test]
fn synthetic_cases_preserve_full_lengths_and_the_shared_prefix() {
    use lattice_inference::model::qwen35::shared_scoring_prefix_len;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Shape {
        rows: usize,
        shortest: usize,
        longest: usize,
        tokens: usize,
        shared_prefix: usize,
    }
    let suffix = Shape {
        rows: 32,
        shortest: 719,
        longest: 7004,
        tokens: 35584,
        shared_prefix: 538,
    };
    let prefix = Shape {
        rows: 17,
        shortest: 6395,
        longest: 6414,
        tokens: 108827,
        shared_prefix: 6331,
    };
    for (name, primer, expected) in [
        ("suffix", 912, suffix),
        ("suffix-large", 4863, suffix),
        ("suffix-cold", 0, suffix),
        ("prefix", 1880, prefix),
        ("prefix-cold", 0, prefix),
    ] {
        let case = Replay::parse(name).unwrap();
        assert_eq!(case.primer, primer);
        let rows = synthetic_rows(case.prefix, &case.tails);
        let pairs: Vec<_> = rows
            .iter()
            .map(|r| (r.ids.as_slice(), r.labels.as_slice()))
            .collect();
        let lens = rows.iter().map(|r| r.ids.len());
        let shape = Shape {
            rows: rows.len(),
            shortest: lens.clone().min().unwrap(),
            longest: lens.clone().max().unwrap(),
            tokens: lens.sum(),
            shared_prefix: shared_scoring_prefix_len(&pairs),
        };
        assert_eq!(shape, expected, "{name}");
    }
    assert!(Replay::parse("").is_err());
}
