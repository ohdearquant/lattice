//! The chunked delta-rule kernels against the token-by-token recurrence in 64 bits.

use super::rms_reduce_854_parity::{f32_buf, read_f32};
use super::*;

const HEADS: usize = 2;
const DIM: usize = 128;
const CHUNK: usize = GDN_CHUNK_SIZE;

/// Entries after the last output. The kernels may not write them.
const GUARD: usize = 1024;

/// One token of one head: unit query and key, a value, and the two gates.
struct Token {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gates: [f32; 2],
}

/// Decay the state, move it toward the value along the key, then read it with the query.
fn recurrence(state: &mut [f64], tokens: &[Token], scale: f64) -> Vec<f64> {
    let dot = |row: &[f64], x: &[f32]| -> f64 {
        let pairs = row.iter().zip(x);
        pairs.map(|(a, &b)| a * f64::from(b)).sum()
    };
    let mut out = Vec::new();
    for token in tokens {
        let [beta, log_alpha] = token.gates.map(f64::from);
        for (row, &value) in state.chunks_exact_mut(DIM).zip(&token.v) {
            for s in row.iter_mut() {
                *s *= log_alpha.exp();
            }
            let step = beta * (f64::from(value) - dot(row, &token.k));
            for (s, &k) in row.iter_mut().zip(&token.k) {
                *s += step * f64::from(k);
            }
            out.push(scale * dot(row, &token.q));
        }
    }
    out
}

#[test]
fn gdn_chunk_kernels_match_the_recurrence() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "the chunk kernel test requires a Metal device"
        );
        return;
    };
    let queue = device.new_command_queue();
    let library = device
        .new_library_with_source(MSL_SOURCE, &CompileOptions::new())
        .expect("production Metal source must compile");
    let pipeline = |name: &str| {
        let function = library.get_function(name, None).expect("kernel missing");
        device
            .new_compute_pipeline_state_with_function(&function)
            .expect("kernel pipeline must compile")
    };
    let solve = pipeline("gdn_chunk_solve_c32");
    let output = pipeline("gdn_chunk_residual_output_c32");
    let update = pipeline("gdn_chunk_state_update_c32");

    let mut seed = 42_u32;
    let mut data = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    };
    let unit = |mut xs: Vec<f32>| {
        let norm = xs.iter().map(|x| x * x).sum::<f32>().sqrt();
        xs.iter_mut().for_each(|x| *x /= norm);
        xs
    };

    for tokens in [1usize, 5, 32, 33, 70] {
        let chunks = tokens.div_ceil(CHUNK);
        let start = data(HEADS * DIM * DIM);
        let heads: Vec<Vec<Token>> = (0..HEADS)
            .map(|_| {
                (0..tokens)
                    .map(|t| {
                        let [a, b] = [data(1)[0], data(1)[0]];
                        // Token 40 forgets everything before it.
                        let log_alpha = if t == 40 { -88.0 } else { 0.1 * (b - 1.0) };
                        Token {
                            q: unit(data(DIM)),
                            k: unit(data(DIM)),
                            v: data(DIM),
                            gates: [0.5 + 0.45 * a, log_alpha],
                        }
                    })
                    .collect()
            })
            .collect();

        let scale = 1.0 / (DIM as f32).sqrt();
        let mut want_state: Vec<f64> = start.iter().copied().map(f64::from).collect();
        let want: Vec<Vec<f64>> = heads
            .iter()
            .zip(want_state.chunks_exact_mut(DIM * DIM))
            .map(|(rows, state)| recurrence(state, rows, f64::from(scale)))
            .collect();

        // Rows past the last token stay NaN, so reading one shows.
        let slots = chunks * HEADS * CHUNK;
        let pack = |width: usize, field: fn(&Token) -> &[f32]| {
            let mut all = vec![f32::NAN; slots * width];
            for (h, rows) in heads.iter().enumerate() {
                for (t, token) in rows.iter().enumerate() {
                    let at = ((t / CHUNK * HEADS + h) * CHUNK + t % CHUNK) * width;
                    all[at..at + width].copy_from_slice(field(token));
                }
            }
            f32_buf(&device, &all)
        };
        let nan = |n: usize| f32_buf(&device, &vec![f32::NAN; n]);
        let [q, k, v, gates] = [
            pack(DIM, |t| &t.q),
            pack(DIM, |t| &t.k),
            pack(DIM, |t| &t.v),
            pack(2, |t| &t.gates),
        ];
        let [gamma, gamma_end] = [nan(slots), nan(chunks * HEADS)];
        let [kkt, qk_l] = [nan(slots * CHUNK), nan(slots * CHUNK)];
        let [w, u, k_right, r] = std::array::from_fn(|_| nan(slots * DIM));
        let state = f32_buf(&device, &start);
        let raw = nan(tokens * HEADS * DIM + GUARD);

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let dispatch = |pipeline: &ComputePipelineState,
                        buffers: &[&Buffer],
                        active_chunk: usize,
                        [groups, threads]: [MTLSize; 2]| {
            let params = GdnChunkParams {
                key_dim: DIM as u32,
                value_dim: DIM as u32,
                num_key_heads: HEADS as u32,
                num_value_heads: HEADS as u32,
                hidden_size: 0,
                q_total: 0,
                v_offset: 0,
                qkv_dim: 0,
                output_dim: (HEADS * DIM) as u32,
                chunk_size: CHUNK as u32,
                n_tokens: tokens as u32,
                num_chunks: chunks as u32,
                active_chunk: active_chunk as u32,
                scale,
                eps: 0.0,
            };
            enc.set_compute_pipeline_state(pipeline);
            for (index, buffer) in buffers.iter().enumerate() {
                enc.set_buffer(index as u64, Some(buffer), 0);
            }
            enc.set_bytes(
                buffers.len() as u64,
                std::mem::size_of::<GdnChunkParams>() as u64,
                &params as *const GdnChunkParams as *const _,
            );
            enc.dispatch_thread_groups(groups, threads);
        };
        let size = |x: usize, y: usize, z: usize| MTLSize::new(x as u64, y as u64, z as u64);
        dispatch(
            &solve,
            &[
                &q, &k, &v, &gates, &gamma, &gamma_end, &kkt, &qk_l, &w, &u, &k_right,
            ],
            0,
            [size(chunks, HEADS, 1), size(32, 4, 1)],
        );
        for chunk in 0..chunks {
            dispatch(
                &output,
                &[&state, &q, &w, &u, &gamma, &qk_l, &r, &raw],
                chunk,
                [size(DIM / 32, HEADS, 1), size(32, 4, 1)],
            );
            dispatch(
                &update,
                &[&state, &r, &k_right, &gamma_end],
                chunk,
                [size(DIM / 8, HEADS, 1), size(32, 4, 1)],
            );
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), metal::MTLCommandBufferStatus::Completed);

        let raw = read_f32(&raw, tokens * HEADS * DIM + GUARD);
        let (rows, guard) = raw.split_at(tokens * HEADS * DIM);
        assert!(
            guard.iter().all(|x| x.is_nan()),
            "tokens={tokens}: wrote past the last row"
        );
        let worst = |got: &mut dyn Iterator<Item = (f32, f64)>| {
            got.fold(0.0_f64, |worst, (x, want)| {
                let error = (f64::from(x) - want).abs();
                if error.is_nan() {
                    f64::INFINITY
                } else {
                    worst.max(error)
                }
            })
        };
        let out_error = worst(&mut rows.iter().enumerate().map(|(i, &x)| {
            let (t, h, d) = (i / (HEADS * DIM), i / DIM % HEADS, i % DIM);
            (x, want[h][t * DIM + d])
        }));
        let end = read_f32(&state, start.len());
        let state_error = worst(&mut end.into_iter().zip(want_state));
        eprintln!("GDN_CHUNK tokens={tokens} output={out_error:.3e} state={state_error:.3e}");
        assert!(
            out_error <= 1e-6,
            "tokens={tokens}: outputs off by {out_error}"
        );
        assert!(
            state_error <= 2e-6,
            "tokens={tokens}: state off by {state_error}"
        );
    }
}
