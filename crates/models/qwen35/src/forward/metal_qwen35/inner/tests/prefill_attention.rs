//! The batched prefill attention kernel against a 64-bit CPU reference.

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

#[test]
fn prefill_attention_matches_the_reference() {
    let _gpu_guard = gpu_test_lock();
    let Some(device) = Device::system_default() else {
        assert!(
            std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
            "the prefill attention test requires a Metal device"
        );
        return;
    };
    let queue = device.new_command_queue();
    let library = device
        .new_library_with_source(MSL_SOURCE, &CompileOptions::new())
        .expect("production Metal source must compile");

    let mut seed = 42_u32;
    let mut data = |n: usize, size: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                size * ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect()
    };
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
            for kv_f16 in [false, true] {
                let half = |xs: &[f32]| -> Vec<f32> {
                    if kv_f16 {
                        xs.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect()
                    } else {
                        xs.to_vec()
                    }
                };
                let want = reference([&q, &half(&k), &half(&v)], head_dim, group, base, total);
                let upload = if kv_f16 { make_buffer_f16 } else { make_buffer };
                let precision = if kv_f16 { "_f16" } else { "" };
                let name = format!("prefill_attention_batched_causal_{suffix}{precision}{hd}");
                let function = library.get_function(&name, None).expect("kernel missing");
                let pipeline = device
                    .new_compute_pipeline_state_with_function(&function)
                    .expect("kernel pipeline must compile");
                let out = f32_buf(&device, &vec![f32::NAN; q.len() + GUARD]);
                let inputs = [
                    f32_buf(&device, &q),
                    upload(&device, &k, "k"),
                    upload(&device, &v, "v"),
                ];

                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pipeline);
                for (index, buffer) in inputs.iter().chain([&out]).enumerate() {
                    bind(enc, index as u64, buffer);
                }
                let args = [
                    base,
                    rows,
                    total,
                    head_dim,
                    KV_HEADS * group,
                    KV_HEADS,
                    q_dim,
                    kv_dim,
                ];
                for (index, arg) in args.into_iter().enumerate() {
                    scalar(enc, 4 + index as u64, &(arg as u32));
                }
                scalar(enc, 12, &(1.0 / (head_dim as f32).sqrt()));
                enc.dispatch_thread_groups(
                    MTLSize::new(KV_HEADS as u64, rows as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), metal::MTLCommandBufferStatus::Completed);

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
        }
    }
}
