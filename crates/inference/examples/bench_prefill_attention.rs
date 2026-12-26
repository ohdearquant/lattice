//! Prefill attention of one layer: the batched kernel against the matrix-product kernel.
//!
//! Both kernels run from the engine's shader sources with the engine's bindings, in the
//! shape of Qwen3.5-0.8B: eight query heads, two key/value heads and a head size of 256,
//! once with an FP32 and once with an FP16 key/value cache. Queries and caches are random.
//! Each case is a number of rows after a history, and a row sees the history, the rows
//! before it and itself.
//!
//! A case is timed over seven rounds that swap the order of the two kernels, from the commit
//! of a command buffer to its completion, and the medians are printed. Small cases put
//! several dispatches into the command buffer and report the time of one.
//!
//! Before the timing, both outputs are compared with a 64-bit CPU reference on six rows. The
//! cache rows after the last visible one hold NaN, and the output buffer starts as a fixed
//! bit pattern, so a read too far, a row left out and a write past the last row all show.
//! Any of them, or an error above the limit, makes the program exit with 1.
//!
//! Usage:
//!   cargo run --release --example bench_prefill_attention -p lattice-inference \
//!     --features f16,metal-gpu

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn main() {
    eprintln!("bench_prefill_attention requires macOS + the metal-gpu feature.");
    std::process::exit(1);
}

/// The GPU lock is taken here and lives until the process exits.
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn main() {
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    if let Err(error) = run() {
        eprintln!("bench_prefill_attention: {error}");
        std::process::exit(1);
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() -> Result<(), String> {
    use lattice_model_qwen35::forward::metal_qwen35::{
        PREFILL_ATTENTION_MATRIX_SHADER_SOURCE, Q4_GEMV_SHADER_SOURCE,
    };
    use metal::{
        Buffer, CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus,
        MTLResourceOptions, MTLSize,
    };
    use std::time::Instant;

    const HEAD_DIM: usize = 256;
    const Q_HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const Q_DIM: usize = Q_HEADS * HEAD_DIM;
    const KV_DIM: usize = KV_HEADS * HEAD_DIM;
    const SCALE: f32 = 1.0 / 16.0;
    const ROWS: [usize; 7] = [8, 16, 32, 64, 128, 256, 512];
    const HISTORY: [usize; 6] = [0, 256, 1_000, 2_000, 4_000, 10_000];
    const ROUNDS: usize = 7;
    /// Cache rows after the last visible one, all NaN.
    const POISON: usize = 64;
    /// Output rows after the last one, which no kernel may write.
    const GUARD: usize = 8;
    const UNWRITTEN: u32 = 0x7f7f_7f7f;
    const ERROR_LIMIT: f64 = 2e-6;

    /// The cache values are multiples of 1/1024 of at most 1 in size, which half precision
    /// holds exactly, so both caches hold the same numbers.
    fn half_bits(x: f32) -> u16 {
        if x.is_nan() {
            return 0x7e00;
        }
        if x == 0.0 {
            return 0;
        }
        let bits = x.to_bits();
        let magnitude = ((bits >> 13) & 0x3_ffff) - (112 << 10);
        ((bits >> 16) & 0x8000 | magnitude) as u16
    }

    fn upload<T: Copy>(device: &Device, data: &[T]) -> Buffer {
        device.new_buffer_with_data(
            data.as_ptr().cast(),
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn median(times: &mut [f64]) -> f64 {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    let device = Device::system_default().ok_or("no Metal device available")?;
    let queue = device.new_command_queue();
    println!("PREFILL_ATTENTION device={:?}", device.name());
    let pipeline = |source: &str, name: &str| -> Result<ComputePipelineState, String> {
        let library = device.new_library_with_source(source, &CompileOptions::new())?;
        let function = library.get_function(name, None)?;
        device.new_compute_pipeline_state_with_function(&function)
    };

    let mut seed = 42_u32;
    let mut random = |n: usize, size: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                size * ((seed >> 21) as f32 / 1024.0 - 1.0)
            })
            .collect()
    };
    let window = ROWS[ROWS.len() - 1] + HISTORY[HISTORY.len() - 1];
    let q = random(ROWS[ROWS.len() - 1] * Q_DIM, 8.0);
    let k = random(window * KV_DIM, 1.0);
    let v = random(window * KV_DIM, 1.0);
    let q_buffer = upload(&device, &q);

    // One query head of one row over the keys it sees.
    let reference = |head: usize, row: usize, history: usize| -> Vec<f64> {
        let at = head / (Q_HEADS / KV_HEADS) * HEAD_DIM;
        let query = &q[row * Q_DIM + head * HEAD_DIM..][..HEAD_DIM];
        let mut weights: Vec<f64> = k
            .chunks_exact(KV_DIM)
            .take(history + row + 1)
            .map(|key| {
                let pairs = query.iter().zip(&key[at..at + HEAD_DIM]);
                let dot: f64 = pairs.map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                dot * f64::from(SCALE)
            })
            .collect();
        let max = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for weight in &mut weights {
            *weight = (*weight - max).exp();
        }
        let sum: f64 = weights.iter().sum();
        let mut out = vec![0.0; HEAD_DIM];
        for (weight, value) in weights.iter().zip(v.chunks_exact(KV_DIM)) {
            for (slot, &x) in out.iter_mut().zip(&value[at..at + HEAD_DIM]) {
                *slot += weight / sum * f64::from(x);
            }
        }
        out
    };

    let mut faults = 0_usize;
    for kv in ["f16", "f32"] {
        let suffix = if kv == "f16" { "_f16" } else { "" };
        let batched = pipeline(
            Q4_GEMV_SHADER_SOURCE,
            &format!("prefill_attention_batched_causal_g4{suffix}"),
        )?;
        let matrix = pipeline(
            PREFILL_ATTENTION_MATRIX_SHADER_SOURCE,
            &format!("prefill_attention_matrix_{kv}"),
        )?;
        for history in HISTORY {
            for rows in ROWS {
                let keys = history + rows;
                let cache = |values: &[f32]| -> Buffer {
                    let mut values = values[..keys * KV_DIM].to_vec();
                    values.resize((keys + POISON) * KV_DIM, f32::NAN);
                    if kv == "f16" {
                        let halves: Vec<u16> = values.iter().map(|&x| half_bits(x)).collect();
                        upload(&device, &halves)
                    } else {
                        upload(&device, &values)
                    }
                };
                let caches = [cache(&k), cache(&v)];
                let len = (rows + GUARD) * Q_DIM;
                let out = device.new_buffer(len as u64 * 4, MTLResourceOptions::StorageModeShared);

                let dispatch = |index: usize, repeats: usize| -> Result<f64, String> {
                    let (pipeline, grid, threads) = if index == 0 {
                        (&batched, MTLSize::new(KV_HEADS as u64, rows as u64, 1), 256)
                    } else {
                        let blocks = rows.div_ceil(8) as u64;
                        (&matrix, MTLSize::new(Q_HEADS as u64, blocks, 1), 128)
                    };
                    let command = queue.new_command_buffer();
                    let encoder = command.new_compute_command_encoder();
                    encoder.set_compute_pipeline_state(pipeline);
                    for (slot, buffer) in [&q_buffer, &caches[0], &caches[1], &out]
                        .into_iter()
                        .enumerate()
                    {
                        encoder.set_buffer(slot as u64, Some(buffer), 0);
                    }
                    let shape = [
                        history, rows, keys, HEAD_DIM, Q_HEADS, KV_HEADS, Q_DIM, KV_DIM,
                    ];
                    for (slot, value) in shape.into_iter().enumerate() {
                        let value = value as u32;
                        encoder.set_bytes(4 + slot as u64, 4, std::ptr::from_ref(&value).cast());
                    }
                    encoder.set_bytes(12, 4, std::ptr::from_ref(&SCALE).cast());
                    for _ in 0..repeats {
                        encoder.dispatch_thread_groups(grid, MTLSize::new(threads, 1, 1));
                    }
                    encoder.end_encoding();
                    let start = Instant::now();
                    command.commit();
                    command.wait_until_completed();
                    let elapsed = start.elapsed().as_secs_f64() * 1e3;
                    if command.status() != MTLCommandBufferStatus::Completed {
                        return Err(format!("command buffer ended as {:?}", command.status()));
                    }
                    Ok(elapsed / repeats as f64)
                };

                let samples: Vec<(usize, usize, Vec<f64>)> = (0..6)
                    .map(|i| {
                        let (head, row) = ((i * 5 + 1) % Q_HEADS, (i * rows / 6 + rows - 1) % rows);
                        (head, row, reference(head, row, history))
                    })
                    .collect();
                let mut errors = [0.0_f64; 2];
                for (index, error) in errors.iter_mut().enumerate() {
                    // SAFETY: shared storage of `len` f32 values, and no command is in flight.
                    unsafe { std::ptr::write_bytes(out.contents().cast::<u8>(), 0x7f, len * 4) };
                    dispatch(index, 1)?;
                    // SAFETY: as above; the command that wrote the buffer has completed.
                    let got =
                        unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), len) };
                    let (inside, past) = got.split_at(rows * Q_DIM);
                    let bad = |x: &&f32| x.to_bits() == UNWRITTEN || !x.is_finite();
                    let holes = inside.iter().filter(bad).count();
                    let writes = past.iter().filter(|x| x.to_bits() != UNWRITTEN).count();
                    for (head, row, want) in &samples {
                        let at = &got[row * Q_DIM + head * HEAD_DIM..][..HEAD_DIM];
                        for (&x, want) in at.iter().zip(want) {
                            *error = error.max((f64::from(x) - want).abs());
                        }
                    }
                    if holes + writes > 0 || *error > ERROR_LIMIT {
                        faults += 1;
                        println!(
                            "PREFILL_ATTENTION fault kernel={index} kv={kv} rows={rows} \
                             history={history} holes={holes} writes={writes} error={error:.2e}"
                        );
                    }
                }

                let repeats = (400_000 / (rows * keys)).clamp(1, 64);
                let mut times = [Vec::new(), Vec::new()];
                for round in 0..ROUNDS {
                    for index in [round % 2, 1 - round % 2] {
                        times[index].push(dispatch(index, repeats)?);
                    }
                }
                let [batched_ms, matrix_ms] = times.map(|mut times| median(&mut times));
                println!(
                    "PREFILL_ATTENTION kv={kv} history={history} rows={rows} \
                     batched_ms={batched_ms:.4} matrix_ms={matrix_ms:.4} ratio={:.3} \
                     batched_error={:.2e} matrix_error={:.2e}",
                    matrix_ms / batched_ms,
                    errors[0],
                    errors[1],
                );
            }
        }
    }
    if faults > 0 {
        return Err(format!("{faults} outputs are wrong"));
    }
    Ok(())
}
