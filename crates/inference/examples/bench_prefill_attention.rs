//! Prefill attention of one layer: the batched kernel against the matrix-product kernels.
//!
//! All kernels run from the engine's shader sources with the engine's bindings, in the shape
//! of Qwen3.5-0.8B: eight query heads, two key/value heads and a head size of 256, with an
//! FP16 and with an FP32 key/value cache. Queries and caches are random. Each case is a
//! number of rows after a history, and a row sees the history, the rows before it and itself.
//!
//! A case is timed over seven rounds that swap the order of the kernels, from the commit of a
//! command buffer to its completion, and the medians are printed. A command buffer holds six
//! dispatches or a multiple of it, each on the cache of another layer, as in the engine; the
//! time is that of one dispatch. A kernel that needs more rows than a case has is left out.
//!
//! Before the timing, every output is compared with a 64-bit CPU reference on six rows. The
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
    const ROWS: [usize; 24] = [
        2, 3, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 65, 96, 128, 192, 256,
        512,
    ];
    const HISTORY: [usize; 10] = [0, 128, 256, 500, 760, 1_000, 1_504, 2_000, 4_000, 10_000];
    const WINDOW: usize = 10_512;
    const LAYERS: usize = 6;
    const ROUNDS: usize = 7;
    /// Cache rows after the last visible one, all NaN.
    const POISON: usize = 64;
    /// Output rows after the last one, which no kernel may write.
    const GUARD: usize = 8;
    const UNWRITTEN: u32 = 0x7f7f_7f7f;
    /// Rounding over 10,000 keys takes the batched kernels to 2.2e-6.
    const ERROR_LIMIT: f64 = 4e-6;

    struct Kernel {
        name: &'static str,
        pipeline: ComputePipelineState,
        /// Rows of a threadgroup, and its threads.
        rows: usize,
        threads: u64,
    }

    /// The cache values are multiples of 1/1024 of at most 1 in size, which half precision
    /// holds exactly, so the reference sees the numbers of the cache.
    fn half_bits(x: f32) -> u16 {
        if x == 0.0 {
            return 0;
        }
        let bits = x.to_bits();
        let magnitude = ((bits >> 13) & 0x3_ffff) - (112 << 10);
        ((bits >> 16) & 0x8000 | magnitude) as u16
    }

    fn median(times: &mut [f64]) -> f64 {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    let device = Device::system_default().ok_or("no Metal device available")?;
    let queue = lattice_metal_runtime::command_queue(&device).expect("command queue");
    println!("PREFILL_ATTENTION device={:?}", device.name());
    let allocate = |bytes: usize| -> Buffer {
        device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
    };
    let kernel = |source: &str, name: &'static str, rows: usize, threads: u64| {
        let library = device.new_library_with_source(source, &CompileOptions::new())?;
        let function = library.get_function(name, None)?;
        let pipeline = device.new_compute_pipeline_state_with_function(&function)?;
        println!(
            "PREFILL_ATTENTION kernel={name} threadgroup_bytes={} max_threads={}",
            pipeline.static_threadgroup_memory_length(),
            pipeline.max_total_threads_per_threadgroup(),
        );
        Ok::<_, String>(Kernel {
            name,
            pipeline,
            rows,
            threads,
        })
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
    let most_rows = ROWS[ROWS.len() - 1];
    let q = random(most_rows * Q_DIM, 8.0);
    let k = random(WINDOW * KV_DIM, 1.0);
    let v = random(WINDOW * KV_DIM, 1.0);
    let q_buffer = device.new_buffer_with_data(
        q.as_ptr().cast(),
        size_of_val(q.as_slice()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let out = allocate((most_rows + GUARD) * Q_DIM * 4);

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
    for (kv, names) in [
        (
            "f16",
            [
                "prefill_attention_batched_causal_g4_f16",
                "prefill_attention_matrix_2_f16",
                "prefill_attention_matrix_4_f16",
            ],
        ),
        (
            "f32",
            [
                "prefill_attention_batched_causal_g4",
                "prefill_attention_matrix_2",
                "prefill_attention_matrix_4",
            ],
        ),
    ] {
        let kernels = [
            kernel(Q4_GEMV_SHADER_SOURCE, names[0], 1, 256)?,
            kernel(PREFILL_ATTENTION_MATRIX_SHADER_SOURCE, names[1], 2, 128)?,
            kernel(PREFILL_ATTENTION_MATRIX_SHADER_SOURCE, names[2], 4, 128)?,
        ];
        let encode = |values: &[f32]| -> Vec<u8> {
            if kv == "f16" {
                let halves = values.iter().map(|&x| half_bits(x));
                halves.flat_map(u16::to_ne_bytes).collect()
            } else {
                values.iter().flat_map(|x| x.to_ne_bytes()).collect()
            }
        };
        let caches = [encode(&k), encode(&v)];
        let row_bytes = caches[0].len() / WINDOW;
        let layers: Vec<[Buffer; 2]> = (0..LAYERS)
            .map(|_| [(); 2].map(|()| allocate((WINDOW + POISON) * row_bytes)))
            .collect();
        for history in HISTORY {
            for rows in ROWS {
                let keys = history + rows;
                for (buffer, bytes) in layers.iter().flat_map(|pair| pair.iter().zip(&caches)) {
                    let len = keys * row_bytes;
                    // SAFETY: the shared buffer holds WINDOW + POISON rows, keys <= WINDOW, and
                    // no command is in flight. Bytes of 0xff are NaN in both precisions.
                    unsafe {
                        let target = buffer.contents().cast::<u8>();
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), target, len);
                        std::ptr::write_bytes(target.add(len), 0xff, POISON * row_bytes);
                    }
                }

                let dispatch = |kernel: &Kernel, count: usize| -> Result<f64, String> {
                    let command = queue.new_command_buffer();
                    let encoder = command.new_compute_command_encoder();
                    encoder.set_compute_pipeline_state(&kernel.pipeline);
                    encoder.set_buffer(0, Some(&q_buffer), 0);
                    encoder.set_buffer(3, Some(&out), 0);
                    let shape = [
                        history, rows, keys, HEAD_DIM, Q_HEADS, KV_HEADS, Q_DIM, KV_DIM,
                    ];
                    for (slot, value) in shape.into_iter().enumerate() {
                        let value = value as u32;
                        encoder.set_bytes(4 + slot as u64, 4, std::ptr::from_ref(&value).cast());
                    }
                    encoder.set_bytes(12, 4, std::ptr::from_ref(&SCALE).cast());
                    let grid = MTLSize::new(KV_HEADS as u64, rows.div_ceil(kernel.rows) as u64, 1);
                    for [k, v] in layers.iter().cycle().take(count) {
                        encoder.set_buffer(1, Some(k), 0);
                        encoder.set_buffer(2, Some(v), 0);
                        encoder.dispatch_thread_groups(grid, MTLSize::new(kernel.threads, 1, 1));
                    }
                    encoder.end_encoding();
                    let start = Instant::now();
                    command.commit();
                    command.wait_until_completed();
                    let elapsed = start.elapsed().as_secs_f64() * 1e3;
                    if command.status() != MTLCommandBufferStatus::Completed {
                        return Err(format!("command buffer ended as {:?}", command.status()));
                    }
                    Ok(elapsed / count as f64)
                };

                let samples: Vec<(usize, usize, Vec<f64>)> = (0..6)
                    .map(|i| {
                        let (head, row) = ((i * 5 + 1) % Q_HEADS, (i * rows / 6 + rows - 1) % rows);
                        (head, row, reference(head, row, history))
                    })
                    .collect();
                let fitting: Vec<&Kernel> = kernels.iter().filter(|it| it.rows <= rows).collect();
                let len = (rows + GUARD) * Q_DIM;
                let mut worst = 0.0_f64;
                for kernel in &fitting {
                    // SAFETY: shared storage of at least `len` f32, and no command is in flight.
                    unsafe { std::ptr::write_bytes(out.contents().cast::<u8>(), 0x7f, len * 4) };
                    dispatch(kernel, 1)?;
                    // SAFETY: as above; the command that wrote the buffer has completed.
                    let got =
                        unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), len) };
                    let (inside, past) = got.split_at(rows * Q_DIM);
                    let bad = |x: &&f32| x.to_bits() == UNWRITTEN || !x.is_finite();
                    let holes = inside.iter().filter(bad).count();
                    let writes = past.iter().filter(|x| x.to_bits() != UNWRITTEN).count();
                    let mut error = 0.0_f64;
                    for (head, row, want) in &samples {
                        let at = &got[row * Q_DIM + head * HEAD_DIM..][..HEAD_DIM];
                        for (&x, want) in at.iter().zip(want) {
                            error = error.max((f64::from(x) - want).abs());
                        }
                    }
                    worst = worst.max(error);
                    if holes + writes > 0 || error > ERROR_LIMIT {
                        faults += 1;
                        println!(
                            "PREFILL_ATTENTION fault kernel={} rows={rows} history={history}                              holes={holes} writes={writes} error={error:.2e}",
                            kernel.name
                        );
                    }
                }

                let count = LAYERS * (100_000 / (rows * keys)).clamp(1, 8);
                let mut times = vec![Vec::new(); fitting.len()];
                for round in 0..ROUNDS {
                    for step in 0..fitting.len() {
                        let at = if round % 2 == 0 {
                            step
                        } else {
                            fitting.len() - 1 - step
                        };
                        times[at].push(dispatch(fitting[at], count)?);
                    }
                }
                let mut line = format!("PREFILL_ATTENTION kv={kv} history={history} rows={rows}");
                for (kernel, times) in fitting.iter().zip(&mut times) {
                    let label = ["", "batched", "matrix_2", "", "matrix_4"][kernel.rows];
                    line += &format!(" {label}_ms={:.4}", median(times));
                }
                println!("{line} error={worst:.2e}");
            }
        }
    }
    if faults > 0 {
        return Err(format!("{faults} outputs are wrong"));
    }
    Ok(())
}
