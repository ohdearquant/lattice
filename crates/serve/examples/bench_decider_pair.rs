//! Paired CPU costs on deterministic synthetic tokens. No model override is installed.
//! `BENCH_SCORE_SCRATCH=fresh|reuse` compares independent BF16 rows in their original order.
//! `BENCH_CPU_WEIGHT_STORE` selects `bf16` (default) or `f32` and `matrices` counts those held in BF16.
//! Set `BENCH_STOP_AFTER=load` to stop after checking the loaded profile, before warmup.
#[path = "support/decision_snapshot.rs"]
mod snapshot;

use lattice_model_qwen35::forward::batch_prefill::ScoreWorkspace;
use lattice_model_qwen35::model::qwen35::{CpuWeightStore, Qwen35LoadOptions, Qwen35Model};
use lattice_serve::serve::systemone::{calibrated_probabilities, resolve_labels};
use sha2::{Digest, Sha256};
use snapshot::Result;
use std::hint::black_box;
use std::time::{Duration, Instant};

const LIMIT: Duration = Duration::from_secs(120);
const LENGTHS: [usize; 6] = [256, 768, 1536, 2560, 5184, 384];
const K: usize = 7;

fn check_time(start: Instant) -> Result<()> {
    if start.elapsed() >= LIMIT {
        return Err("screening budget exhausted".into());
    }
    Ok(())
}

struct Pass {
    times: Vec<u128>,
    bits: Vec<u8>,
    nll_ns: u128,
    loss: Vec<f32>,
}

fn pass(
    model: &Qwen35Model,
    mut workspace: Option<&mut ScoreWorkspace<'_>>,
    prompts: &[Vec<u32>],
    labels: &[u32],
    temperature: f64,
    tokens: &[u32],
    start: Instant,
) -> Result<Pass> {
    let mut bits = Vec::new();
    let mut times = Vec::new();
    for row in prompts {
        check_time(start)?;
        let t = Instant::now();
        let mut cancel = || start.elapsed() >= LIMIT;
        let scores = match workspace.as_deref_mut() {
            Some(ws) => ws.score(row, labels, &mut cancel),
            None => model.score_option_letters_batched_with_cancel(row, labels, &mut cancel),
        }?
        .ok_or("screening budget exhausted during scoring")?;
        let calibrated = calibrated_probabilities(&scores.logits, temperature)?;
        times.push(t.elapsed().as_nanos());
        if scores.logits.len() != K
            || scores.probs.len() != K
            || calibrated.len() != K
            || !(0.0..=1.0).contains(&scores.label_mass)
            || calibrated.iter().any(|p| !(0.0..=1.0).contains(p))
            || (calibrated.iter().sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err("invalid option scores".into());
        }
        for x in scores
            .logits
            .iter()
            .chain(&scores.probs)
            .chain([&scores.label_mass])
        {
            if !x.is_finite() {
                return Err("nonfinite option output".into());
            }
            bits.extend_from_slice(&x.to_le_bytes());
        }
        for p in calibrated {
            bits.extend_from_slice(&p.to_le_bytes());
        }
    }
    check_time(start)?;
    let t = Instant::now();
    let loss = model.compute_token_nlls(tokens)?;
    let nll_ns = t.elapsed().as_nanos();
    check_time(start)?;
    if loss.len() != 256 || loss.iter().any(|x| !x.is_finite()) {
        return Err("invalid NLL slice".into());
    }
    for x in &loss {
        bits.extend_from_slice(&x.to_le_bytes());
    }
    Ok(Pass {
        times,
        bits,
        nll_ns,
        loss,
    })
}

fn main() -> Result<()> {
    let (store, bf16) = match std::env::var("BENCH_CPU_WEIGHT_STORE").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("bf16") => (CpuWeightStore::Bf16, 151),
        Ok("f32") => (CpuWeightStore::F32, 0),
        _ => return Err("BENCH_CPU_WEIGHT_STORE must be f32 or bf16".into()),
    };
    let load_only = match std::env::var("BENCH_STOP_AFTER").as_deref() {
        Err(std::env::VarError::NotPresent) => false,
        Ok("load") => true,
        _ => return Err("BENCH_STOP_AFTER must be load or unset".into()),
    };
    let reuse = match std::env::var("BENCH_SCORE_SCRATCH").as_deref() {
        Err(std::env::VarError::NotPresent) => None,
        Ok(mode @ ("fresh" | "reuse")) if !load_only && store == CpuWeightStore::Bf16 => {
            Some(mode == "reuse")
        }
        _ => return Err("BENCH_SCORE_SCRATCH requires fresh or reuse on a full BF16 run".into()),
    };
    let (dir, decision, labels, weights) = snapshot::admit()?;
    let projection = weights.raw_payload(snapshot::DOWN, "BF16")?.to_vec();
    drop(weights);
    let raw = projection.as_slice();
    let t = Instant::now();
    let model = Qwen35Model::from_safetensors_with_options(
        &dir,
        Qwen35LoadOptions::default()
            .with_cpu_weight_store(store)
            .with_max_positions(5184),
    )?;
    let load_ns = t.elapsed().as_nanos();
    let report = model.weight_load_report();
    if model.max_context() != 5184
        || report.store() != store
        || report.count("BF16", CpuWeightStore::Bf16) != bf16
        || report.count("BF16", CpuWeightStore::F32) != 320 - bf16
        || resolve_labels(model.tokenizer(), decision.max_options)? != labels
    {
        return Err("unexpected execution profile".into());
    }
    if load_only {
        black_box((&model, raw));
        println!("DEC_STOP after=load store={store} matrices={bf16} load_ns={load_ns}");
        return Ok(());
    }
    let options = &labels.ids[..K];
    let seed = model.tokenizer().encode_ordinary(
        "A review records the input, the selected answer, and the evidence for that answer. ",
    )?;
    if seed.is_empty() || labels.open_ids.len() >= LENGTHS[0] {
        return Err("invalid token fixture".into());
    }
    let sequence = |n, offset| {
        seed.iter()
            .copied()
            .cycle()
            .skip(offset)
            .take(n)
            .collect::<Vec<_>>()
    };
    let prompts: Vec<_> = LENGTHS
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let mut row = sequence(n - labels.open_ids.len(), i);
            row.extend_from_slice(&labels.open_ids);
            row
        })
        .collect();
    let tokens = sequence(257, 11);
    let mut inputs = Sha256::new();
    for id in prompts.iter().flatten().chain(&tokens).chain(options) {
        inputs.update(id.to_le_bytes());
    }
    let t = Instant::now();
    let warm = model.score_option_letters_batched(&prompts[0], options)?;
    let warm_loss = model.compute_token_nlls(&tokens[..3])?;
    let warm_ns = t.elapsed().as_nanos();
    if warm.logits.len() != K || warm_loss.len() != 2 || warm_loss.iter().any(|x| !x.is_finite()) {
        return Err("invalid warmup".into());
    }
    let start = Instant::now();
    let t = Instant::now();
    let mut view = Vec::with_capacity(1024);
    for row in raw.chunks_exact(3584 * 2).take(16) {
        view.extend_from_slice(&row[..64]);
    }
    let view_ns = t.elapsed().as_nanos();
    let mut workspace = if reuse == Some(true) {
        let longest = prompts
            .iter()
            .map(Vec::len)
            .max()
            .ok_or("missing prompts")?;
        Some(ScoreWorkspace::new(&model, longest)?)
    } else {
        None
    };
    let before = pass(
        &model,
        workspace.as_mut(),
        &prompts,
        options,
        decision.temperature,
        &tokens,
        start,
    )?;
    let t = Instant::now();
    let mut scratch = raw.to_vec();
    let copy_ns = t.elapsed().as_nanos();
    let t = Instant::now();
    if view.len() != 1024
        || black_box(scratch.as_slice()) != raw
        || scratch
            .chunks_exact(2)
            .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
    {
        return Err("invalid BF16 copy".into());
    }
    let validate_ns = t.elapsed().as_nanos();
    let after = pass(
        &model,
        workspace.as_mut(),
        &prompts,
        options,
        decision.temperature,
        &tokens,
        start,
    )?;
    let t = Instant::now();
    // Measure a full copy back into detached storage, never a live weight write.
    black_box(scratch.as_mut_slice()).copy_from_slice(raw);
    let restore_ns = t.elapsed().as_nanos();
    let t = Instant::now();
    if black_box(scratch.as_slice()) != raw || before.bits != after.bits {
        return Err("snapshot or paired outputs differ".into());
    }
    let verified_ns = t.elapsed().as_nanos();
    let completed = workspace.as_ref().map_or(0, ScoreWorkspace::completed);
    let expected = if reuse == Some(true) {
        2 * prompts.len()
    } else {
        0
    };
    if completed != expected {
        return Err("unexpected reused score count".into());
    }
    drop(workspace);
    check_time(start)?;
    let t = Instant::now();
    let sentinel = model.score_option_letters_batched(&prompts[0], options)?;
    if !warm.logits.iter().copied().map(f32::to_bits).eq(sentinel
        .logits
        .iter()
        .copied()
        .map(f32::to_bits))
    {
        return Err("sentinel logits differ".into());
    }
    let sentinel_ns = t.elapsed().as_nanos();
    let screen_ns = start.elapsed().as_nanos();
    check_time(start)?;
    let input = inputs.finalize();
    let output = Sha256::digest(&before.bits);
    let view_hash = Sha256::digest(&view);
    println!(
        "DEC_LOAD store={store} matrices={bf16} load_ns={load_ns} warm_ns={warm_ns} warm_rows=1 warm_targets=2 input={input:x}"
    );
    for (i, n) in LENGTHS.iter().enumerate() {
        let a = before.times[i];
        let b = after.times[i];
        println!("DEC_PAIR i={i} tokens={n} options={K} first_ns={a} second_ns={b}");
    }
    let total_loss: f64 = before.loss.iter().copied().map(f64::from).sum();
    println!(
        "DEC_NLL targets=256 total={total_loss:.9} first_ns={} second_ns={}",
        before.nll_ns, after.nll_ns
    );
    println!(
        "DEC_COPY bytes={} view_bytes={} view={view_hash:x} view_ns={view_ns} copy_ns={copy_ns} validate_ns={validate_ns} restore_ns={restore_ns} verify_ns={verified_ns}",
        raw.len(),
        view.len()
    );
    let proof = match reuse {
        Some(_) => format!(" reused_rows={completed}"),
        None => String::new(),
    };
    println!(
        "DEC_END mode=paired pairs=6 targets=512 sentinel_ns={sentinel_ns} screen_ns={screen_ns} output={output:x}{proof}"
    );
    Ok(())
}
