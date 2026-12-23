//! Cost of recording a fixed two-row System One request on Metal.
//! Set LATTICE_MODEL_DIR to the local Decider and BENCH_EVIDENCE to off or on.

#[cfg(not(target_os = "macos"))]
fn main() -> Result<(), &'static str> {
    Err("this measurement requires macOS")
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use lattice_inference::measurement::gpu_test_lock;
    use lattice_serve::serve::systemone::evidence::Worker;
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
    let dir = std::env::var_os("LATTICE_MODEL_DIR")
        .filter(|v| !v.is_empty())
        .ok_or("missing LATTICE_MODEL_DIR")?;
    let request = Sha256::digest(BODY.as_bytes());
    let input: [u8; 32] = request.into();
    let start = Instant::now();
    let mut worker = Worker::load(Path::new(&dir), 1024, record)?;
    let load_ns = start.elapsed().as_nanos();
    let digest_ns = worker
        .load_record()
        .map_or(0, |r| r.weight_digest_elapsed.as_nanos());
    if worker.load_record().is_some() != record || (digest_ns > 0) != record || digest_ns > load_ns
    {
        return Err("load recording mismatch".into());
    }

    let start = Instant::now();
    let first = worker.score(BODY, input, "r1")?;
    let first_ns = start.elapsed().as_nanos();
    let observed = first.check(&[]);
    match (record, observed) {
        (true, Ok(rows)) if rows.len() == 2 => {}
        (false, Err("no recorded scores")) => {}
        _ => return Err("score recording mismatch".into()),
    }
    let mut warm = [0; 16];
    for ns in &mut warm {
        let start = Instant::now();
        let pass = worker.score(BODY, input, "r1")?;
        *ns = start.elapsed().as_nanos();
        if pass.response != first.response || pass.check(&[]) != observed {
            return Err("repeated score or recording changed".into());
        }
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
