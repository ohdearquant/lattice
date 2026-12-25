//! In-process CPU prefixes of a System One request. The runner measures each process at exit.
//! Set BENCH_CPU_WEIGHT_STORE=f32|bf16 and BENCH_STOP_AFTER=labels|load|ready|first|stop.
//! With stop, BENCH_SHARED_CASE=suffix|suffix-large|prefix|suffix-cold|prefix-cold
//! submits synthetic token rows directly to the CPU serving handle. Cold skips
//! the independent primer. Each row prints three raw f32 logits as ordered hex bits.
//! Pass --model-dir PATH for the pinned, immutable decider-0.8b directory.
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::DefaultBodyLimit;
use axum::http::{Request, StatusCode};
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use lattice_serve::serve::{REQUEST_BODY_LIMIT_BYTES, lora, systemone::http};
use lattice_serve::serving_host::ServingHandle;
use lattice_serve::serving_provider::{self as provider, LatticeOpenOptions, ServingEntry};
use lattice_serve::serving_worker::ScoreRow;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tower::ServiceExt;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Records every allocation event of at least `TRACE_FLOOR` bytes, then forwards to the system allocator.
mod trace {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    pub const FLOOR: usize = 8 << 20;
    const SLOTS: usize = 8192;
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    static EVENTS: [[AtomicU64; 4]; SLOTS] = [const { [const { AtomicU64::new(0) }; 4] }; SLOTS];

    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut c_void) -> i32;
    }

    /// Current and lifetime maximum physical footprint in bytes.
    pub fn footprint() -> (u64, u64) {
        let mut words = [0_u64; 64];
        // SAFETY: flavor 4 writes a rusage_info_v4, 296 bytes, into this 512-byte buffer.
        let rc =
            unsafe { proc_pid_rusage(std::process::id() as i32, 4, words.as_mut_ptr().cast()) };
        // uuid[16] is words 0..2; ri_phys_footprint is the eighth u64 after it, and
        // ri_lifetime_max_phys_footprint is the twenty-ninth.
        if rc == 0 {
            (words[9], words[30])
        } else {
            (0, 0)
        }
    }

    fn note(kind: u64, old: usize, new: usize) {
        let slot = NEXT.fetch_add(1, Relaxed);
        if let Some(event) = EVENTS.get(slot) {
            event[0].store(kind, Relaxed);
            event[1].store(old as u64, Relaxed);
            event[2].store(new as u64, Relaxed);
            event[3].store(footprint().0, Relaxed);
        }
    }

    pub fn phase(name: &str) {
        let (now, max) = footprint();
        let count = NEXT.load(Relaxed);
        println!("SVC_MEM phase={name} footprint={now} max={max} events={count}");
    }

    pub fn dump() {
        for (i, event) in EVENTS.iter().take(NEXT.load(Relaxed)).enumerate() {
            let [kind, old, new, now] = event.each_ref().map(|v| v.load(Relaxed));
            let kind = ["alloc", "zeroed", "free", "grow-in-place", "grow-moved"]
                .get(kind as usize)
                .copied()
                .unwrap_or("?");
            println!("SVC_ALLOC i={i} {kind} old={old} new={new} footprint={now}");
        }
    }

    pub struct Traced;

    // SAFETY: every method forwards its arguments unchanged to `System`.
    unsafe impl GlobalAlloc for Traced {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let out = unsafe { System.alloc(layout) };
            if layout.size() >= FLOOR {
                note(0, 0, layout.size());
            }
            out
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let out = unsafe { System.alloc_zeroed(layout) };
            if layout.size() >= FLOOR {
                note(1, 0, layout.size());
            }
            out
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) };
            if layout.size() >= FLOOR {
                note(2, layout.size(), 0);
            }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let old = ptr as usize;
            let out = unsafe { System.realloc(ptr, layout, size) };
            if size.max(layout.size()) >= FLOOR {
                note(if out as usize == old { 3 } else { 4 }, layout.size(), size);
            }
            out
        }
    }
}

#[global_allocator]
static TRACED: trace::Traced = trace::Traced;

const REQUEST: &str = r#"{"state": "The sky is clear.", "questions": {"colour": {"type": "choice", "instructions": "Pick the colour.", "criteria": ["red", "green", "blue"]}}}"#;

fn check(dir: &Path) -> Result<()> {
    if dir.join("model.safetensors.index.json").try_exists()? {
        return Err("expected a single checkpoint file".into());
    }
    // Admission must not build a vocabulary or create another model-size mapping.
    for (name, size, digest) in [
        (
            "config.json",
            1_790_u64,
            "3f56b6210db3c52e0bafb50da005eb52b6d340ab4ad980091879b397743675fc",
        ),
        (
            "decider_config.json",
            341_u64,
            "a817fa20524b2c062753f59fd5fae02207f1eff4808b729db6e0aa8d1bc3cce2",
        ),
        (
            "model.safetensors",
            1_504_827_608_u64,
            "6926f82ef7e9ea408ad881555204daa6bb694ca82509c4d1514b7be2e713563d",
        ),
        (
            "tokenizer.json",
            19_989_325_u64,
            "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
        ),
    ] {
        let path = dir.join(name);
        let meta = path.metadata()?;
        if !meta.is_file() || meta.len() != size {
            return Err(format!("wrong size or type for {name}").into());
        }
        let mut hash = Sha256::new();
        if io::copy(&mut File::open(path)?.take(size + 1), &mut hash)? != size
            || format!("{:x}", hash.finalize()) != digest
        {
            return Err(format!("wrong snapshot input {name}").into());
        }
    }
    Ok(())
}

async fn request(app: &axum::Router, phase: &str) -> Result<Bytes> {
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
    let elapsed = start.elapsed().as_nanos();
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
        "SVC_REPLY phase={phase} elapsed_ns={elapsed} sha256={:x} body={body}",
        Sha256::digest(&bytes)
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
        "SVC_ROWS phase={phase} rows={count} elapsed_ns={elapsed} input={:x} bits={bits}",
        input.finalize()
    );
    Ok(())
}

struct Owners {
    labels: std::sync::Weak<http::DeciderServing>,
    admission: std::sync::Weak<Semaphore>,
}

async fn run(
    dir: &Path,
    store: CpuWeightStore,
    through: &str,
    replay: Option<Replay>,
    start: Instant,
) -> Result<Owners> {
    let selected = provider::select(provider::inspect_checkpoint(dir), ServingEntry::Lattice)
        .map_err(|error| error.message())?
        .with_lattice_reasoning_budget(0)?;
    if selected.lattice_selection_marker().as_deref()
        != Some("[route] selected family=qwen35 backend=cpu format=safetensors")
    {
        return Err("expected the Qwen CPU provider".into());
    }
    let implicit = selected.implicit_embeddings(dir.to_str().ok_or("non-UTF-8 path")?);
    trace::phase("start");
    let (selected, decider) = match std::env::var("BENCH_DECIDER_OPEN").as_deref() {
        Ok("shared") => selected.prepare_decider()?,
        Ok("separate") => (selected, http::DeciderServing::load(dir)?),
        _ => return Err("BENCH_DECIDER_OPEN must be shared or separate".into()),
    };
    trace::phase("labels");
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
    trace::phase("load");
    if through == "load" {
        return Ok(owners);
    }
    if implicit.directory_to_try.as_deref() != Some(dir) || implicit.disabled_line.is_some() {
        return Err("unexpected embedding plan".into());
    }
    if provider::plan_pooled_embeddings(dir)?.load().is_ok() {
        return Err("unexpected pooled embedder".into());
    }
    if let Some(replay) = replay {
        if replay.primer != 0 {
            score_rows(&model, "primer", synthetic_rows(0, &[replay.primer])).await?;
            trace::phase("primer");
        }
        score_rows(
            &model,
            "shared",
            synthetic_rows(replay.prefix, &replay.tails),
        )
        .await?;
        trace::phase("shared");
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
    }
    Ok(owners)
}

fn main() -> Result<()> {
    let store = match std::env::var("BENCH_CPU_WEIGHT_STORE").as_deref() {
        Ok("f32") => CpuWeightStore::F32,
        Ok("bf16") => CpuWeightStore::Bf16,
        _ => return Err("BENCH_CPU_WEIGHT_STORE must be f32 or bf16".into()),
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
            format!("request={:x}", Sha256::digest(REQUEST.as_bytes())),
        ),
        Err(e) => return Err(e.into()),
    };
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [flag, path] = args.as_slice() else {
        return Err("expected --model-dir PATH".into());
    };
    if flag != "--model-dir" || path.is_empty() {
        return Err("expected --model-dir PATH".into());
    }
    let dir = Path::new(path);
    let checking = Instant::now();
    check(dir)?;
    println!(
        "SVC_CHECK through={through} store={store} revision=a0a01d6f8135298f400a8c856b355793012ae971 {input} check_ns={}",
        checking.elapsed().as_nanos()
    );
    let start = Instant::now();
    let runtime = tokio::runtime::Runtime::new()?;
    let owners = runtime.block_on(run(dir, store, &through, replay, start))?;
    drop(runtime);
    trace::phase("dropped");
    trace::dump();
    if owners.labels.upgrade().is_some() || owners.admission.upgrade().is_some() {
        return Err("live System One owner after shutdown".into());
    }
    println!(
        "SVC_END through={through} released=true from_start_ns={}",
        start.elapsed().as_nanos()
    );
    Ok(())
}

#[test]
fn synthetic_cases_preserve_full_lengths_and_the_shared_prefix() {
    use lattice_inference::model::qwen35::shared_scoring_prefix_len;

    for (name, primer, expected) in [
        ("suffix", 912, (32, 719, 7004, 35584, 538)),
        ("suffix-large", 4863, (32, 719, 7004, 35584, 538)),
        ("suffix-cold", 0, (32, 719, 7004, 35584, 538)),
        ("prefix", 1880, (17, 6395, 6414, 108827, 6331)),
        ("prefix-cold", 0, (17, 6395, 6414, 108827, 6331)),
    ] {
        let case = Replay::parse(name).unwrap();
        assert_eq!(case.primer, primer);
        let rows = synthetic_rows(case.prefix, &case.tails);
        let pairs: Vec<_> = rows
            .iter()
            .map(|r| (r.ids.as_slice(), r.labels.as_slice()))
            .collect();
        let lens = rows.iter().map(|r| r.ids.len());
        let shape = (
            rows.len(),
            lens.clone().min().unwrap(),
            lens.clone().max().unwrap(),
            lens.sum::<usize>(),
            shared_scoring_prefix_len(&pairs),
        );
        assert_eq!(shape, expected, "{name}");
    }
    assert!(Replay::parse("").is_err());
}
