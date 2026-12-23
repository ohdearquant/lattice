//! Cost of recording a fixed two-row System One request on Metal.
//! Set LATTICE_MODEL_DIR to the local Decider and BENCH_EVIDENCE to off or on.

#[cfg(not(target_os = "macos"))]
fn main() -> Result<(), &'static str> {
    Err("this measurement requires macOS")
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_inference::measurement::gpu_test_lock;
    use lattice_serve::serve::systemone::evidence::{LoadStage, Staging, Worker};
    use sha2::{Digest, Sha256};
    use std::path::Path;
    use std::time::Instant;

    const BODY: &str = r#"{"state": "The sky is clear.", "questions": {"colour": {"type": "choice", "instructions": "Pick the colour.", "criteria": ["red", "green", "blue"]}, "size": {"type": "choice", "instructions": "Pick the size.", "criteria": ["small", "large"]}}}"#;
    let _gpu = gpu_test_lock();
    let record = match std::env::var("BENCH_EVIDENCE").as_deref() {
        Ok("off") => false,
        Ok("on") => true,
        _ => return Err("BENCH_EVIDENCE must be off or on".into()),
    };
    let stop = std::env::var("BENCH_STOP_AFTER");
    let store = std::env::var("BENCH_CPU_WEIGHT_STORE");
    let probe = match (stop.as_deref(), store.as_deref()) {
        (Err(std::env::VarError::NotPresent), Err(std::env::VarError::NotPresent)) => None,
        (Ok(end @ ("cpu" | "metal" | "worker" | "full")), Ok(mode)) if !record => {
            let (staging, expected, consume) = match mode {
                "f32" => (Staging::F32, (320, 0), false),
                "bf16" => (Staging::Bf16, (169, 151), false),
                "wide-table" => (Staging::WideTable, (170, 150), false),
                "f32-owned" if end == "full" => (Staging::F32, (320, 0), true),
                "bf16-owned" if end == "full" => (Staging::Bf16, (169, 151), true),
                _ => return Err("unknown probe store".into()),
            };
            Some((end, mode, staging, expected, consume))
        }
        _ => return Err("probe requires off, BENCH_STOP_AFTER=cpu|metal|worker|full and BENCH_CPU_WEIGHT_STORE=f32|bf16|wide-table (full also accepts f32-owned|bf16-owned)".into()),
    };
    let dir = std::env::var_os("LATTICE_MODEL_DIR")
        .filter(|v| !v.is_empty())
        .ok_or("missing LATTICE_MODEL_DIR")?;
    let request = Sha256::digest(BODY.as_bytes());
    let input: [u8; 32] = request.into();
    let start = Instant::now();
    let (mut worker, load_ns) = if let Some((end, mode, staging, expected, consume)) = probe {
        let mut stages = Vec::with_capacity(2);
        let worker = Worker::measure_upload(Path::new(&dir), 1024, staging, consume, |stage| {
            let done = matches!(
                (&stage, end),
                (LoadStage::Cpu { .. }, "cpu") | (LoadStage::Metal { .. }, "metal")
            );
            stages.push((stage, start.elapsed().as_nanos()));
            done
        })?;
        let elapsed = start.elapsed().as_nanos();
        let Some((
            LoadStage::Cpu {
                wide,
                compact: held,
                context: 1024,
            },
            cpu_ns,
        )) = stages.first()
        else {
            return Err("missing CPU stage".into());
        };
        if (*wide, *held) != expected {
            return Err("unexpected staging counts".into());
        }
        let metal_ns = match (end, stages.get(1)) {
            ("cpu", None) => 0,
            ("metal" | "worker" | "full", Some((LoadStage::Metal { context: 1024 }, ns))) => *ns,
            _ => return Err("unexpected Metal stage".into()),
        };
        if stages.len() > 2
            || worker.is_some() != matches!(end, "worker" | "full")
            || worker.as_ref().is_some_and(|w| w.load_record().is_some())
        {
            return Err("unexpected worker or recording".into());
        }
        println!(
            "EVD_PHASE stop={end} store={mode} context=1024 wide={wide} compact={held} cpu_ns={cpu_ns} metal_ns={metal_ns} return_ns={elapsed}"
        );
        if end != "full" {
            return Ok(());
        }
        (worker.ok_or("missing full worker")?, elapsed)
    } else {
        let worker = Worker::load(Path::new(&dir), 1024, record)?;
        (worker, start.elapsed().as_nanos())
    };
    let digest_ns = worker
        .load_record()
        .map_or(0, |r| r.weight_digest_elapsed.as_nanos());
    if worker.load_record().is_some() != record || (digest_ns > 0) != record || digest_ns > load_ns
    {
        return Err("load recording mismatch".into());
    }

    let score = |worker: &mut Worker, bits: &mut [Vec<u8>; 2]| {
        if probe.is_none() {
            return worker.score(BODY, input, "r1");
        }
        let mut slots = bits.iter_mut();
        let mut extra = false;
        let pass = worker.score_with(BODY, input, "r1", |row| {
            if let Some(out) = slots.next() {
                out.clear();
                out.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            } else {
                extra = true;
            }
        })?;
        if extra || slots.next().is_some() || bits.iter().any(Vec::is_empty) {
            return Err("expected two nonempty logit rows".to_string());
        }
        Ok(pass)
    };
    let mut bits = [Vec::new(), Vec::new()];
    let start = Instant::now();
    let first = score(&mut worker, &mut bits)?;
    let first_ns = start.elapsed().as_nanos();
    let observed = first.check(&[]);
    match (record, observed) {
        (true, Ok(rows)) if rows.len() == 2 => {}
        (false, Err("no recorded scores")) => {}
        _ => return Err("score recording mismatch".into()),
    }
    let mut warm = [0; 16];
    let mut sample = bits.each_ref().map(|row| Vec::with_capacity(row.len()));
    for (i, ns) in warm.iter_mut().enumerate() {
        let start = Instant::now();
        let pass = score(&mut worker, &mut sample)?;
        *ns = start.elapsed().as_nanos();

        if sample != bits {
            return Err(format!("raw logit bits changed at repeat {}", i + 1).into());
        }
        if pass.response != first.response || pass.check(&[]) != observed {
            return Err("repeated score or recording changed".into());
        }
    }
    if probe.is_some() {
        let [a, b] = bits;
        println!(
            "EVD_BITS first={:x} second={:x}",
            Sha256::digest(a),
            Sha256::digest(b)
        );
    }
    let response = Sha256::digest(serde_json::to_vec(&first.response.to_serde_json())?);
    let mode = if record { "on" } else { "off" };
    println!("EVD_LOAD mode={mode} load_ns={load_ns} weight_digest_ns={digest_ns}");
    println!(
        "EVD_SCORE first_ns={first_ns} warm_ns={}",
        serde_json::to_string(&warm)?
    );
    println!(
        "EVD_RECORD {}",
        serde_json::to_string(&worker.load_record())?
    );
    println!("EVD_ROWS {}", serde_json::to_string(&observed.ok())?);
    println!(
        "EVD_END request={request:x} response={response:x} repeats={} questions={} input_tokens={}",
        warm.len(),
        first.response.answers.len(),
        first.response.input_tokens
    );
    Ok(())
}
