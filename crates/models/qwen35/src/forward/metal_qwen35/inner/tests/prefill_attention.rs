//! The prefill attention kernels against a 64-bit CPU reference.

use super::super::buffers::MetalKvCache;
use super::super::dispatch::{MATRIX_ATTENTION_ROWS, matrix_attention_index};
use super::lm_head::finite_vocab_gap;
use super::rms_reduce_854_parity::{f32_buf, read_f32};
use super::*;
use lattice_metal_runtime::{bind, scalar};

const KV_HEADS: usize = 2;

/// Entries after the last output row. The kernel may not write them.
const GUARD: usize = 1024;

/// Values are at most 1 in size, so every output is too. The largest error seen on
/// an M6 is 2.6e-7.
const TOLERANCE: f64 = 2e-6;

/// Row `r` attends to the first `min(total, base + r + 1)` cache rows.
fn reference(
    [q, k, v]: [&[f32]; 3],
    head_dim: usize,
    group: usize,
    base: usize,
    total: usize,
) -> Vec<f64> {
    let kv_dim = KV_HEADS * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0; q.len()];
    let heads = q.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim));
    for (index, (query, target)) in heads.enumerate() {
        let row = index / (KV_HEADS * group);
        let at = index % (KV_HEADS * group) / group * head_dim;
        let len = total.min(base + row + 1);
        let mut weights: Vec<f64> = k
            .chunks_exact(kv_dim)
            .take(len)
            .map(|key| {
                let pairs = query.iter().zip(&key[at..at + head_dim]);
                let dot: f64 = pairs.map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                scale * dot
            })
            .collect();
        let max = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for weight in &mut weights {
            *weight = (*weight - max).exp();
        }
        let sum: f64 = weights.iter().sum();
        for (weight, value) in weights.iter().zip(v.chunks_exact(kv_dim)) {
            for (slot, &x) in target.iter_mut().zip(&value[at..at + head_dim]) {
                *slot += weight / sum * f64::from(x);
            }
        }
    }
    out
}

struct Kernel<'a> {
    name: &'a str,
    pipeline: &'a ComputePipelineState,
    kv_f16: bool,
    grid: MTLSize,
    threads: u64,
}

struct Case {
    head_dim: usize,
    group: usize,
    base: usize,
    rows: usize,
    total: usize,
}

fn metal_device() -> Option<Device> {
    let device = Device::system_default();
    assert!(
        device.is_some() || std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "the prefill attention test requires a Metal device"
    );
    device
}

fn random_data() -> impl FnMut(usize, f32) -> Vec<f32> {
    let mut seed = 42_u32;
    move |n, size| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                size * ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect()
    }
}

/// Dispatches the kernel once in `cmd`, on the buffers of q, k, v and the output.
fn run_kernel(
    cmd: &metal::CommandBufferRef,
    kernel: &Kernel<'_>,
    case: &Case,
    buffers: [&Buffer; 4],
) {
    let &Case {
        head_dim,
        group,
        base,
        rows,
        total,
    } = case;
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(kernel.pipeline);
    for (index, buffer) in buffers.into_iter().enumerate() {
        bind(enc, index as u64, buffer);
    }
    let args = [
        base,
        rows,
        total,
        head_dim,
        KV_HEADS * group,
        KV_HEADS,
        KV_HEADS * group * head_dim,
        KV_HEADS * head_dim,
    ];
    for (index, arg) in args.into_iter().enumerate() {
        scalar(enc, 4 + index as u64, &(arg as u32));
    }
    scalar(enc, 12, &(1.0 / (head_dim as f32).sqrt()));
    enc.dispatch_thread_groups(kernel.grid, MTLSize::new(kernel.threads, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), metal::MTLCommandBufferStatus::Completed);
}

/// Dispatches the kernel once in `cmd` and compares every output with the reference.
fn assert_matches_reference(
    device: &Device,
    cmd: &metal::CommandBufferRef,
    kernel: &Kernel<'_>,
    case: &Case,
    inputs: [&[f32]; 3],
) {
    compare_output(
        device,
        kernel.name,
        kernel.kv_f16,
        case,
        inputs,
        |buffers| run_kernel(cmd, kernel, case, buffers),
    );
}

fn compare_output(
    device: &Device,
    name: &str,
    half_cache: bool,
    case: &Case,
    [q, k, v]: [&[f32]; 3],
    dispatch: impl FnOnce([&Buffer; 4]),
) {
    let &Case {
        head_dim,
        group,
        base,
        rows,
        total,
    } = case;
    let half = |xs: &[f32]| -> Vec<f32> {
        if half_cache {
            xs.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect()
        } else {
            xs.to_vec()
        }
    };
    let want = reference([q, &half(k), &half(v)], head_dim, group, base, total);
    let upload = if half_cache {
        make_buffer_f16
    } else {
        make_buffer
    };
    let out = f32_buf(device, &vec![f32::NAN; q.len() + GUARD]);
    let inputs = [
        f32_buf(device, q),
        upload(device, k, "k"),
        upload(device, v, "v"),
    ];
    let [q_buffer, k_buffer, v_buffer] = &inputs;
    dispatch([q_buffer, k_buffer, v_buffer, &out]);

    let got = read_f32(&out, q.len() + GUARD);
    assert!(
        got[q.len()..].iter().all(|x| x.is_nan()),
        "{name} base={base} rows={rows}: wrote past the last row"
    );
    let mut worst = 0.0_f64;
    for (index, (&x, &want)) in got.iter().zip(&want).enumerate() {
        let error = (f64::from(x) - want).abs();
        assert!(
            error <= TOLERANCE,
            "{name} base={base} rows={rows} total={total} index={index}: {x} against {want}"
        );
        worst = worst.max(error);
    }
    eprintln!(
        "PREFILL_ATTENTION {name} group={group} base={base} rows={rows} total={total} worst={worst:.3e}"
    );
}

#[test]
fn prefill_attention_matches_the_reference() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = metal_device() else {
        return;
    };
    let library = device
        .new_library_with_source(MSL_SOURCE, &CompileOptions::new())
        .expect("production Metal source must compile");
    let queue = device.new_command_queue();

    let mut data = random_data();
    // Groups of 3 and 5 leave rows of their g4 and g6 kernels unused.
    for (head_dim, group) in [
        (256, 4),
        (256, 3),
        (256, 5),
        (256, 6),
        (256, 8),
        (64, 4),
        (64, 5),
        (64, 8),
    ] {
        let suffix = prefill_maxgrp_suffix(group).expect("supported group size");
        let hd = if head_dim == 64 { "_hd64" } else { "" };
        let mut cases = vec![
            (0, 3, 0),
            (0, 9, 9),
            (0, 5, 2),
            (250, 9, 259),
            (511, 3, 514),
        ];
        if (head_dim, group) == (256, 4) {
            cases.push((8_190, 3, 8_193));
        }
        for (base, rows, total) in cases {
            let q_dim = KV_HEADS * group * head_dim;
            let kv_dim = KV_HEADS * head_dim;
            let mut q = data(rows * q_dim, 4.0);
            let mut k = data((base + rows) * kv_dim, 1.0);
            let v = data(k.len(), 1.0);
            if base == 511 {
                // The last key raises the maximum in the third tile.
                q[(rows - 1) * q_dim..].fill(1.0);
                k[(base + rows - 1) * kv_dim..].fill(0.5);
            }
            let case = Case {
                head_dim,
                group,
                base,
                rows,
                total,
            };
            for kv_f16 in [false, true] {
                let precision = if kv_f16 { "_f16" } else { "" };
                let name = format!("prefill_attention_batched_causal_{suffix}{precision}{hd}");
                let function = library.get_function(&name, None).expect("kernel missing");
                let pipeline = device
                    .new_compute_pipeline_state_with_function(&function)
                    .expect("kernel pipeline must compile");
                let kernel = Kernel {
                    name: &name,
                    pipeline: &pipeline,
                    kv_f16,
                    grid: MTLSize::new(KV_HEADS as u64, rows as u64, 1),
                    threads: 256,
                };
                let cmd = queue.new_command_buffer();
                assert_matches_reference(&device, cmd, &kernel, &case, [&q, &k, &v]);
            }
        }
    }
}

#[test]
fn matrix_attention_matches_the_reference() {
    const HEAD_DIM: usize = 256;
    const GROUP: usize = 4;
    // The kernels read whole tiles, so the rows after the last visible one hold NaN.
    const POISON: usize = 40;
    let _gpu_guard = gpu_test_lock();
    let Some(device) = metal_device() else {
        return;
    };
    if !device.supports_family(metal::MTLGPUFamily::Apple7) {
        #[cfg(feature = "bench-internals")]
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "split attention tests require Apple7 or newer"
        );
        return;
    }
    let library = device
        .new_library_with_source(MSL_ATTENTION_MATRIX_SOURCE, &CompileOptions::new())
        .expect("production Metal source must compile");
    let queue = device.new_command_queue();

    let mut data = random_data();
    for (base, rows) in [
        (0, 2),
        (0, 4),
        (0, 9),
        (5, 20),
        (28, 4),
        (30, 2),
        (31, 3),
        (31, 5),
        (32, 8),
        (33, 23),
        (250, 17),
        (511, 16),
        (8_190, 11),
    ] {
        let q_dim = KV_HEADS * GROUP * HEAD_DIM;
        let kv_dim = KV_HEADS * HEAD_DIM;
        let total = base + rows;
        let mut q = data(rows * q_dim, 4.0);
        let mut k = data(total * kv_dim, 1.0);
        let mut v = data(k.len(), 1.0);
        if base == 511 {
            // A key in the tenth tile raises the maximum of the last two rows, by so much in the
            // last one that the exponential overflows when the maximum does not follow.
            q[(rows - 2) * q_dim..(rows - 1) * q_dim].fill(1.0);
            q[(rows - 1) * q_dim..].fill(16.0);
            k[300 * kv_dim..301 * kv_dim].fill(0.5);
        }
        for cache in [&mut k, &mut v] {
            cache.resize((total + POISON) * kv_dim, f32::NAN);
        }
        let case = Case {
            head_dim: HEAD_DIM,
            group: GROUP,
            base,
            rows,
            total,
        };
        for block in MATRIX_ATTENTION_ROWS {
            if rows < block as usize {
                continue;
            }
            for kv_f16 in [false, true] {
                let precision = if kv_f16 { "_f16" } else { "" };
                let name = format!("prefill_attention_matrix_{block}{precision}");
                let function = library.get_function(&name, None).expect("kernel missing");
                let pipeline = device
                    .new_compute_pipeline_state_with_function(&function)
                    .expect("kernel pipeline must compile");
                let kernel = Kernel {
                    name: &name,
                    pipeline: &pipeline,
                    kv_f16,
                    grid: MTLSize::new(KV_HEADS as u64, rows.div_ceil(block as usize) as u64, 1),
                    threads: 128,
                };
                let cmd = queue.new_command_buffer();
                assert_matches_reference(&device, cmd, &kernel, &case, [&q, &k, &v]);
            }
        }
    }

    #[cfg(feature = "bench-internals")]
    {
        use super::super::bench_support::split_prefill::{
            RAW_BYTES, SplitPrefill, partitions, scratch_bytes,
        };
        let (mut cfg, weights) = tiny_chunked_prefill_fixture();
        cfg.max_position_embeddings = 512;
        let state = MetalQwen35State::new(&weights, &cfg, 512).expect("GDN scratch");
        let raw = &state.session.activations.gdn_chunk.raw_out;
        assert_eq!(raw.length(), RAW_BYTES as u64);
        let device = &state.engine.device;
        let q_dim = KV_HEADS * GROUP * HEAD_DIM;
        let kv_dim = KV_HEADS * HEAD_DIM;
        for half in [false, true] {
            let probe = SplitPrefill::new(device, raw, half).expect("split pipelines");
            assert!(!probe.fits(64, 8));
            assert!(!probe.fits(128, 2));
            let spikes = [32_usize, 288, 480, 513].map(|at| (512, 4, 4, Some(at)));
            // Empty early partitions, a shifted final block and a 35-key tail.
            let edges = [(0, 4, 16), (31, 5, 2), (511, 13, 6), (10_000, 4, 16)]
                .map(|(base, rows, parts)| (base, rows, parts, None));
            let grid = [4, 12, 16, 60, 64].into_iter().flat_map(|rows| {
                partitions(rows)
                    .iter()
                    .map(move |&parts| (543, rows, parts, None))
            });
            for (base, rows, parts, hot) in spikes.into_iter().chain(edges).chain(grid) {
                let total = base + rows;
                let mut q = data(rows * q_dim, 4.0);
                let mut k = data(total * kv_dim, 1.0);
                let mut v = data(k.len(), 1.0);
                if let Some(at) = hot {
                    // Gaps of 128 and 8 from the other keys. A hot key at base+1
                    // must not contribute to the first row's numerator or denominator.
                    q.fill(16.0);
                    q[q_dim..2 * q_dim].fill(1.0);
                    k.fill(0.0);
                    k[at * kv_dim..(at + 1) * kv_dim].fill(0.5);
                    v.fill(0.25);
                    v[at * kv_dim..(at + 1) * kv_dim].fill(-1.0);
                }
                for cache in [&mut k, &mut v] {
                    cache.resize((total + POISON) * kv_dim, f32::NAN);
                }
                let case = Case {
                    head_dim: HEAD_DIM,
                    group: GROUP,
                    base,
                    rows,
                    total,
                };
                let label = format!("split_{parts} half={half} hot={hot:?}");
                let used = scratch_bytes(rows, parts).expect("split layout") / 4;
                assert!(used + GUARD <= RAW_BYTES / 4);
                let guard = || {
                    read_f32(raw, used + GUARD)[used..]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                };
                let previous = guard();
                let cmd = state.engine.queue.new_command_buffer();
                compare_output(device, &label, half, &case, [&q, &k, &v], |buffers| {
                    let enc = cmd.new_compute_command_encoder();
                    probe
                        .encode(enc, buffers, base, rows, parts)
                        .expect("split dispatch");
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    assert_eq!(cmd.status(), metal::MTLCommandBufferStatus::Completed);
                });
                assert!(guard() == previous, "{label} wrote past its scratch");
            }
        }
    }
}

/// When the rows are not a multiple of a block, the last block overlaps the one before it.
/// Both compute the same rows, so the outputs do not show a second write: this counts them.
#[test]
fn matrix_attention_writes_every_output_once() {
    const STORE: &str = "out[at] = total[s] > 0.0f ? stage[s][lane] / total[s] : 0.0f;";
    const COUNT: &str =
        "atomic_fetch_add_explicit((device atomic_uint*)&out[at], 1, memory_order_relaxed);";
    const HEAD_DIM: usize = 256;
    const GROUP: usize = 4;
    let _gpu_guard = gpu_test_lock();
    let Some(device) = metal_device() else {
        return;
    };
    if !device.supports_family(metal::MTLGPUFamily::Apple7) {
        return;
    }
    assert_eq!(MSL_ATTENTION_MATRIX_SOURCE.matches(STORE).count(), 1);
    let library = device
        .new_library_with_source(
            &MSL_ATTENTION_MATRIX_SOURCE.replace(STORE, COUNT),
            &CompileOptions::new(),
        )
        .expect("counting Metal source must compile");
    let queue = device.new_command_queue();
    for block in MATRIX_ATTENTION_ROWS {
        let block = block as usize;
        let name = format!("prefill_attention_matrix_{block}");
        let function = library.get_function(&name, None).expect("kernel missing");
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .expect("kernel pipeline must compile");
        for rows in block..=3 * block {
            let outputs = rows * KV_HEADS * GROUP * HEAD_DIM;
            let zeros = |len: usize| f32_buf(&device, &vec![0.0; len]);
            let cache = [(); 2].map(|()| zeros((rows + 40) * KV_HEADS * HEAD_DIM));
            let (q, counts) = (zeros(outputs), zeros(outputs + GUARD));
            let case = Case {
                head_dim: HEAD_DIM,
                group: GROUP,
                base: 0,
                rows,
                total: rows,
            };
            let kernel = Kernel {
                name: &name,
                pipeline: &pipeline,
                kv_f16: false,
                grid: MTLSize::new(KV_HEADS as u64, rows.div_ceil(block) as u64, 1),
                threads: 128,
            };
            let cmd = queue.new_command_buffer();
            run_kernel(cmd, &kernel, &case, [&q, &cache[0], &cache[1], &counts]);
            let counts = read_f32(&counts, outputs + GUARD);
            let (inside, past) = counts.split_at(outputs);
            assert!(
                inside.iter().all(|x| x.to_bits() == 1),
                "{name} rows={rows}: an output is not written exactly once"
            );
            assert!(
                past.iter().all(|x| x.to_bits() == 0),
                "{name} rows={rows}: wrote past the last row"
            );
        }
    }
}

/// The engine gives the same logits with the matrix kernels as without them.
#[test]
fn long_prefill_agrees_across_the_attention_kernels() {
    let _gpu_guard = gpu_test_lock();
    if metal_device().is_none() {
        return;
    }
    let (mut cfg, weights) = tiny_chunked_prefill_fixture();
    cfg.max_position_embeddings = 2_048;
    let vocab = cfg.vocab_size as u32;
    // Two chunks of 512 rows, which take the kernel of four rows, and one of 35, which takes
    // the kernel of two.
    let ids: Vec<u32> = (0..1_059).map(|i| (i * 7 + i / 13) % vocab).collect();
    for kv_f16 in [false, true] {
        let mut states = [true, false].map(|matrix| {
            let mut state = MetalQwen35State::new(&weights, &cfg, 1_200).expect("Metal state");
            let layers = cfg.num_full_attention_layers();
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            state.session.kv_cache =
                MetalKvCache::new(&state.engine.device, layers, kv_dim, 1_200, kv_f16);
            state.use_kv_f16 = kv_f16;
            if !matrix {
                state.engine.pipelines.prefill_attention_matrix = None;
                state.engine.pipelines.prefill_attention_matrix_f16 = None;
            }
            state
        });
        let block = |state: &MetalQwen35State, rows, keys| {
            state.prefill_attention_matrix(rows, keys).map(|it| it.1)
        };
        if block(&states[0], 512, 1_024).is_none() {
            assert!(
                !states[0]
                    .engine
                    .device
                    .supports_family(metal::MTLGPUFamily::Apple7)
            );
            return;
        }
        assert_eq!(block(&states[0], 512, 1_024), Some(4));
        assert_eq!(block(&states[0], 35, 1_059), Some(2));
        assert_eq!(block(&states[1], 512, 1_024), None);
        let logits = states.each_mut().map(|state| state.forward_prefill(&ids));
        let gap = finite_vocab_gap(&logits[0], &logits[1], cfg.vocab_size).expect("finite logits");
        let size = logits[1].iter().fold(0.0_f32, |max, x| max.max(x.abs()));
        eprintln!("LONG_PREFILL kv_f16={kv_f16} gap={gap:.3e} size={size:.3e}");
        assert!(gap <= 1e-5 * size, "logits differ by {gap} of {size}");
    }
}

#[test]
fn the_attention_kernel_follows_the_rows_and_the_keys() {
    for (rows, keys, full, half) in [
        (1, 30_000, None, None),
        (2, 767, None, None),
        (2, 768, Some(0), Some(0)),
        (15, 767, None, None),
        (16, 255, None, None),
        (16, 256, Some(0), Some(0)),
        (31, 30_000, Some(0), Some(0)),
        (32, 1_535, Some(0), Some(0)),
        (32, 1_536, Some(1), Some(0)),
        (47, 1_535, Some(0), Some(0)),
        (48, 256, Some(1), Some(0)),
        (51, 30_000, Some(1), Some(0)),
        (52, 255, None, None),
        (52, 256, Some(1), Some(1)),
        (512, 512, Some(1), Some(1)),
    ] {
        assert_eq!(
            [false, true].map(|cache| matrix_attention_index(rows, keys, cache)),
            [full, half],
            "{rows} rows, {keys} keys"
        );
    }
}
