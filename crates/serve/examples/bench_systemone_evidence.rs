//! Compare automatic and explicit staging for the 0.8B Decider on Metal.
//! Set LATTICE_MODEL_DIR, BENCH_EVIDENCE=off, BENCH_STOP_AFTER=full and
//! BENCH_CPU_WEIGHT_STORE=worker, f32-owned or bf16-owned. Times exclude lock wait.
//! BENCH_MAX_CONTEXT selects a positive session window up to the model limit (default 1024).
//! For worker process peaks, stop after tokenizer, cpu, metal or first instead of full.
//! EVD_MEM gives the process memory footprint after each of those stages, in bytes, and the
//! highest it has been up to then. Two parts of it follow: `metal`, what the device has allocated
//! for this process, and `heap`, what the program holds from the allocator. `heap_held` is what the
//! allocator keeps for it, freed blocks included as far as the allocator reports them. The weights
//! are read while they are uploaded, so the cpu stage is an opened checkpoint with none read yet.

#[cfg(target_os = "macos")]
use lattice_model_qwen35::model::qwen35::{CpuWeightStore, Qwen35Checkpoint, Qwen35Model};

fn main() -> Result<(), String> {
    run_metal()
}

#[cfg(not(target_os = "macos"))]
fn run_metal() -> Result<(), String> {
    Err("this measurement requires macOS".into())
}

#[cfg(target_os = "macos")]
fn run_metal() -> Result<(), String> {
    use lattice_inference::forward::metal_qwen35::MetalQwen35State;
    use lattice_inference::model_format::{ModelFormat, detect_format};
    use lattice_inference::tokenizer::bpe::BpeTokenizer;
    use lattice_serve::serve::lora::ResidencyLimits;
    use lattice_serve::serve::metal_worker::{ContextWindowPolicy, VisionRuntime, WorkerMetadata};
    use lattice_serve::serve::systemone::{
        parse_decider_config, prepare_request, resolve_labels, score_prepared,
    };
    use lattice_serve::serving_factory::ServingFactory;
    use lattice_serve::serving_worker::{ScoreRow, StartupError};
    use lattice_weights::bounded_config::read_config_json_bounded;
    use sha2::{Digest, Sha256};
    use std::env::{var, var_os};
    use std::path::PathBuf;
    use std::time::Instant;

    const BODY: &str = r#"{"state": "The sky is clear.", "questions": {"colour": {"type": "choice", "instructions": "Pick the colour.", "criteria": ["red", "green", "blue"]}, "size": {"type": "choice", "instructions": "Pick the size.", "criteria": ["small", "large"]}}}"#;
    if var("BENCH_EVIDENCE").as_deref() != Ok("off") {
        return Err("requires BENCH_EVIDENCE=off".into());
    }
    let mode = var("BENCH_CPU_WEIGHT_STORE").map_err(|e| e.to_string())?;
    let stop = stop_after(&mode, var("BENCH_STOP_AFTER").as_deref().ok())?;
    let (store, expected) = match mode.as_str() {
        "f32-owned" => (Some(CpuWeightStore::F32), (320, 0)),
        "bf16-owned" => (Some(CpuWeightStore::Bf16), (169, 151)),
        "worker" => (None, (169, 151)),
        _ => return Err("expected worker, f32-owned or bf16-owned".into()),
    };
    let dir = var_os("LATTICE_MODEL_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or("missing LATTICE_MODEL_DIR")?;
    let context = match var_os("BENCH_MAX_CONTEXT") {
        None => 1024,
        Some(value) => {
            let cfg = lattice_arch::qwen35_config::Qwen35Config::from_model_dir_validated(&dir)
                .map_err(|e| e.to_string())?;
            parse_context(&value, cfg.max_position_embeddings)?
        }
    };
    let (send, stages) = std::sync::mpsc::channel();
    let worker_startup =
        lattice_serve::serve::metal_worker::bench_support::spawn_with_measurement_lock(
            ServingFactory::qwen_metal(
                move || {
                    let start = Instant::now();
                    let text = read_config_json_bounded(
                        &dir.join("decider_config.json"),
                        "decider_config.json",
                    )
                    .map_err(|e| e.to_string())?;
                    let config = parse_decider_config(&text).map_err(|e| e.to_string())?;
                    if !matches!(detect_format(&dir), ModelFormat::Safetensors) {
                        return Err("expected a safetensors Decider".into());
                    }
                    let tokenizer = BpeTokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))
                        .map_err(|e| e.to_string())?;
                    print_footprint("tokenizer")?;
                    checkpoint(&send, stop, "tokenizer", "pending", (0, 0))?;
                    // The BF16 counts alone cannot tell an automatic store from a requested one.
                    let (mut model, route) = stage(&dir, store)?;
                    let cpu_ns = start.elapsed().as_nanos();
                    print_footprint("cpu")?;
                    checkpoint(&send, stop, "cpu", route, (0, 0))?;
                    let state = MetalQwen35State::from_staged_model(&mut model, context)
                        .map_err(|e| e.to_string())?;
                    let model_max_context = state.max_context();
                    let metal_ns = start.elapsed().as_nanos();
                    if model_max_context != context {
                        return Err("unexpected Metal context".into());
                    }
                    let report = model.weight_load_report();
                    let counts = (
                        report.held_as(CpuWeightStore::F32),
                        report.held_as(CpuWeightStore::Bf16),
                    );
                    if counts != expected
                        || counts
                            != (
                                report.count("BF16", CpuWeightStore::F32),
                                report.count("BF16", CpuWeightStore::Bf16),
                            )
                    {
                        return Err("expected the BF16 Decider's weights".into());
                    }
                    print_footprint("metal")?;
                    checkpoint(&send, stop, "metal", route, counts)?;
                    send.send(Ok((
                        start,
                        config,
                        tokenizer.clone(),
                        counts,
                        cpu_ns,
                        metal_ns,
                        route,
                    )))
                    .map_err(|_| "stage receiver closed")?;
                    Ok((
                        state,
                        tokenizer,
                        WorkerMetadata {
                            format: "bf16".into(),
                            model_max_context,
                            context_window_policy:
                                ContextWindowPolicy::PromptAndDecodeWithDelimiter,
                        },
                    ))
                },
                VisionRuntime::unsupported(),
            ),
            1,
            ResidencyLimits::default(),
        );
    let (worker, loaded) = match (worker_startup, stages.recv()) {
        (Ok(worker), Ok(Ok(loaded))) => (worker, loaded),
        (Err(StartupError::Load(reason)), Ok(Err(Stopped(point, route, (wide, compact)))))
            if reason == stop && point == stop =>
        {
            println!("EVD_STOP stop={point} route={route} wide={wide} compact={compact}");
            return Ok(());
        }
        (Err(e), _) => return Err(format!("worker start: {e}")),
        _ => return Err("missing load stages".into()),
    };
    let (owner, client, meta, _preparation, _load) = worker;
    let (start, config, tokenizer, (wide, compact), cpu_ns, metal_ns, route) = loaded;
    let tokenizer = tokenizer.with_max_seq_len(usize::MAX);
    let labels = resolve_labels(&tokenizer, config.max_options).map_err(|e| e.to_string())?;
    let load_ns = start.elapsed().as_nanos();
    if meta.model_max_context != context {
        return Err("unexpected Metal context".into());
    }
    let score = |bits: &mut [Vec<u8>; 2]| -> Result<_, String> {
        let mut prepared =
            prepare_request(&tokenizer, &labels, &config, BODY).map_err(|e| e.to_string())?;
        if prepared.prompt.rows.len() != 2 {
            return Err("expected two prepared rows".into());
        }
        let mut rows = Vec::with_capacity(2);
        for row in &mut prepared.prompt.rows {
            if row.ids.len() > context {
                return Err("prompt exceeds context".into());
            }
            rows.push(ScoreRow {
                ids: std::mem::take(&mut row.ids),
                labels: prepared
                    .label_ids
                    .get(..row.nopts)
                    .ok_or("missing labels")?
                    .to_vec(),
            });
        }
        let logits = client
            .submit_score(rows, None)
            .map_err(|e| format!("admission: {e:?}"))?
            .blocking_recv()
            .map_err(|_| "worker stopped")?
            .map_err(|e| format!("scoring: {e:?}"))?;
        if logits.len() != bits.len() {
            return Err("expected two logit rows".into());
        }
        for (slot, row) in bits.iter_mut().zip(&logits) {
            slot.clear();
            slot.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        let mut scores = logits.into_iter();
        score_prepared(&prepared, |_, _| scores.next().ok_or("missing logits"))
            .map_err(|e| e.to_string())
    };
    let mut bits = [Vec::new(), Vec::new()];
    let start = Instant::now();
    let response = score(&mut bits)?;
    let first_ns = start.elapsed().as_nanos();
    print_footprint("first")?;
    if stop == "first" {
        let answer = serde_json::to_vec(&response.to_serde_json()).map_err(|e| e.to_string())?;
        println!(
            "EVD_STOP stop=first route={route} wide={wide} compact={compact} first={} second={} request={} response={} questions={} input_tokens={}",
            lattice_inference_core::hex_lower(&Sha256::digest(&bits[0])),
            lattice_inference_core::hex_lower(&Sha256::digest(&bits[1])),
            lattice_inference_core::hex_lower(&Sha256::digest(BODY.as_bytes())),
            lattice_inference_core::hex_lower(&Sha256::digest(answer)),
            response.answers.len(),
            response.input_tokens
        );
        return Ok(());
    }
    let mut warm = [0; 16];
    let mut sample = bits.each_ref().map(|row| Vec::with_capacity(row.len()));
    for (i, ns) in warm.iter_mut().enumerate() {
        let start = Instant::now();
        let repeated = score(&mut sample)?;
        *ns = start.elapsed().as_nanos();
        if sample != bits || repeated != response {
            return Err(format!("response or raw bits changed at repeat {}", i + 1));
        }
    }
    print_footprint("full")?;
    let [a, b] = bits;
    let answer = serde_json::to_vec(&response.to_serde_json()).map_err(|e| e.to_string())?;
    let held = if compact == 0 {
        "f32-owned"
    } else {
        "bf16-owned"
    };
    let measured = meta.model_max_context;
    println!(
        "EVD_PHASE stop=full store={held} context={measured} wide={wide} compact={compact} cpu_ns={cpu_ns} metal_ns={metal_ns} return_ns={load_ns} route={route}"
    );
    println!(
        "EVD_BITS first={} second={}",
        lattice_inference_core::hex_lower(&Sha256::digest(a)),
        lattice_inference_core::hex_lower(&Sha256::digest(b))
    );
    println!("EVD_LOAD mode=off load_ns={load_ns} weight_digest_ns=0");
    println!(
        "EVD_SCORE first_ns={first_ns} warm_ns={}",
        serde_json::to_string(&warm).map_err(|e| e.to_string())?
    );
    println!("EVD_RECORD null");
    println!("EVD_ROWS null");
    println!(
        "EVD_END request={} response={} repeats={} questions={} input_tokens={}",
        lattice_inference_core::hex_lower(&Sha256::digest(BODY.as_bytes())),
        lattice_inference_core::hex_lower(&Sha256::digest(answer)),
        warm.len(),
        response.answers.len(),
        response.input_tokens
    );
    drop(client);
    drop(owner);
    Ok(())
}

#[cfg(target_os = "macos")]
fn stage(
    dir: &std::path::Path,
    store: Option<CpuWeightStore>,
) -> Result<(Qwen35Checkpoint, &'static str), String> {
    let route = if store.is_none() { "worker" } else { "generic" };
    let model = Qwen35Model::stage_for_metal(dir, store).map_err(|e| e.to_string())?;
    Ok((model, route))
}

#[cfg(target_os = "macos")]
fn print_footprint(stage: &str) -> Result<(), String> {
    let (now, peak) = footprint()?;
    let metal =
        lattice_inference::measurement::device_allocated_bytes().ok_or("no Metal device")?;
    let (heap, heap_held) = heap();
    println!(
        "EVD_MEM stage={stage} now={now} peak={peak} metal={metal} heap={heap} heap_held={heap_held}"
    );
    Ok(())
}

/// The bytes allocated from every malloc zone, and the bytes those zones hold for them.
///
/// The system header `malloc/malloc.h` defines the null argument used here: "Fills statistics for
/// zone; if !zone, sums up all zones".
#[cfg(target_os = "macos")]
fn heap() -> (usize, usize) {
    let mut stats = std::mem::MaybeUninit::<libc::malloc_statistics_t>::zeroed();
    // SAFETY: a null zone asks for the sum over all zones, `stats` has room for the one structure
    // the call writes, and all-zero bytes are a valid one.
    let stats = unsafe {
        libc::malloc_zone_statistics(std::ptr::null_mut(), stats.as_mut_ptr());
        stats.assume_init()
    };
    (stats.size_in_use, stats.size_allocated)
}

/// The memory this process is charged for now, and the most it has been charged for so far.
#[cfg(target_os = "macos")]
fn footprint() -> Result<(u64, u64), String> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the flavor names the one structure `usage` has room for, and all-zero bytes are one.
    let usage = unsafe {
        let pid = libc::getpid();
        if libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, usage.as_mut_ptr().cast()) != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        usage.assume_init()
    };
    Ok((
        usage.ri_phys_footprint,
        usage.ri_lifetime_max_phys_footprint,
    ))
}

// A load error alone cannot certify a stop. Require the matching worker message.
#[cfg(any(test, target_os = "macos"))]
struct Stopped(&'static str, &'static str, (usize, usize));

#[cfg(any(test, target_os = "macos"))]
fn checkpoint<T>(
    send: &std::sync::mpsc::Sender<Result<T, Stopped>>,
    stop: &str,
    point: &'static str,
    route: &'static str,
    counts: (usize, usize),
) -> Result<(), String> {
    if stop != point {
        return Ok(());
    }
    send.send(Err(Stopped(point, route, counts)))
        .map_err(|_| "stage receiver closed")?;
    Err(point.to_owned())
}

#[cfg(any(test, target_os = "macos"))]
fn parse_context(value: &std::ffi::OsStr, limit: usize) -> Result<usize, String> {
    value
        .to_str()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse().ok())
        .filter(|n| (1..=limit).contains(n))
        .ok_or_else(|| format!("BENCH_MAX_CONTEXT must be an integer in 1..={limit}"))
}

#[cfg(any(test, target_os = "macos"))]
fn stop_after(mode: &str, value: Option<&str>) -> Result<&'static str, String> {
    ["full", "tokenizer", "cpu", "metal", "first"]
        .into_iter()
        .find(|&point| Some(point) == value && (point == "full" || mode == "worker"))
        .ok_or_else(|| {
            "BENCH_STOP_AFTER requires full, or tokenizer/cpu/metal/first for worker".into()
        })
}

#[test]
fn only_worker_may_stop_early() {
    for mode in ["worker", "bf16-owned", "f32-owned"] {
        assert_eq!(stop_after(mode, Some("full")).unwrap(), "full");
        for point in ["tokenizer", "cpu", "metal", "first"] {
            assert_eq!(
                stop_after(mode, Some(point)).ok(),
                (mode == "worker").then_some(point)
            );
        }
        for invalid in [None, Some(""), Some("CPU"), Some("cpu ")] {
            assert!(stop_after(mode, invalid).is_err());
        }
    }
}

#[test]
fn a_stop_needs_both_signals() {
    let (send, recv) = std::sync::mpsc::channel::<Result<(), Stopped>>();
    let hit = |point| checkpoint(&send, "cpu", point, "worker", (169, 151));
    assert!(hit("tokenizer").is_ok());
    assert!(recv.try_recv().is_err());
    assert_eq!(hit("cpu").unwrap_err(), "cpu");
    let Stopped(point, route, counts) = recv.try_recv().unwrap().unwrap_err();
    assert_eq!((point, route, counts), ("cpu", "worker", (169, 151)));
    drop(recv);
    assert_ne!(hit("cpu").unwrap_err(), "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn the_footprint_follows_written_memory() {
    unsafe extern "C" {
        fn malloc_create_zone(start: libc::size_t, flags: libc::c_uint)
        -> *mut libc::malloc_zone_t;
        fn malloc_destroy_zone(zone: *mut libc::malloc_zone_t);
    }
    const HELD: u64 = 64 << 20;
    let (before, _) = footprint().unwrap();
    let (heap_before, _) = heap();
    let mut held = vec![0_u8; HELD as usize];
    held.iter_mut().step_by(4096).for_each(|byte| *byte = 1);
    let (during, peak) = footprint().unwrap();
    let (heap_during, heap_held) = heap();
    assert!(during >= before + HELD * 9 / 10, "{before} {during}");
    assert!(peak >= during);
    assert!(
        heap_during >= heap_before + HELD as usize * 9 / 10,
        "{heap_before} {heap_during}"
    );
    assert!(heap_held >= heap_during);
    drop(std::hint::black_box(held));
    let (after, _) = heap();
    assert!(
        after <= heap_during - HELD as usize * 9 / 10,
        "{heap_during} {after}"
    );

    // A block in a zone of its own is counted too, so the reading is not the default zone's.
    // SAFETY: the zone is created here, its one block is never read, and destroying the zone
    // releases both.
    let (block, elsewhere) = unsafe {
        let zone = malloc_create_zone(0, 0);
        assert!(!zone.is_null() && zone != libc::malloc_default_zone());
        let block = libc::malloc_zone_malloc(zone, HELD as usize);
        let elsewhere = heap().0;
        malloc_destroy_zone(zone);
        (block, elsewhere)
    };
    assert!(!block.is_null());
    assert!(
        elsewhere >= after + HELD as usize * 9 / 10,
        "{after} {elsewhere}"
    );
}

#[test]
fn context_respects_the_model_limit() {
    use std::ffi::OsStr;
    let parse = |text: &str| parse_context(OsStr::new(text), 32768);
    for n in [1, 1024, 32768] {
        assert_eq!(parse(&n.to_string()), Ok(n));
    }
    for bad in ["", "0", "-1", "+1", "1 ", " 2", "1.5", "32769"] {
        assert!(parse(bad).is_err(), "{bad:?}");
    }
    assert!(parse("18446744073709551616").is_err());
    assert!(parse_context(OsStr::new("1024"), 512).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse_context(OsStr::from_bytes(&[0xff]), 32768).is_err());
    }
}
