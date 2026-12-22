//! The first pre-trained model's shape (head size 64) decodes on Metal.
//!
//! The Metal state built from F32 weights computes with Q8_0 projections, so the checkpoint's
//! matrices are rounded through Q8_0 before they are written and the CPU forward sees the values
//! Metal uses. Each greedy step is compared against the CPU forward over the same prefix: the
//! largest log-probability difference anywhere in the vocabulary is bounded, and the token Metal
//! picks must be within `MAX_LOGPROB_GAP` of the CPU's best token.
//!
//! Token-by-token decode is held to `MAX_LOGPROB_GAP`. A 5-token prompt keeps the cache inside
//! one decode partition; a 300-token prompt takes the partitioned decode and its reduce pass.
//! The batched prefill is held to `PREFILL_MAX_LOGPROB_GAP`: on this checkpoint, after a
//! 300-token prompt, its first step measured 0.041 nats at head size 64 and 0.071 at head
//! size 256, and its worst step at head size 64 0.065, while token-by-token decode at head
//! size 64 measured at most 0.033. The prefill bound guards against regression and is not a
//! target; the batched prefill accumulation gap it leaves open is tracked in issue #3525.

use super::lm_head::finite_vocab_gap;
use super::*;
use crate::model::qwen35::first_model_fixture::{HEAD_DIM, write_first_model_checkpoint_with};

const NEW_TOKENS: usize = 6;
const MAX_LOGPROB_GAP: f32 = 0.035;
const PREFILL_MAX_LOGPROB_GAP: f32 = 0.1;

fn q8_round_trip(values: &mut [f32]) {
    let packed = quantize_row_q8_0(values).expect("fixture weights are finite");
    for (block, chunk) in packed
        .chunks_exact(Q8_0_BLOCK_SIZE)
        .zip(values.chunks_exact_mut(QK8_0))
    {
        let scale = f16_to_f32(u16::from_ne_bytes([block[0], block[1]]));
        for (value, &q) in chunk.iter_mut().zip(&block[2..]) {
            *value = scale * f32::from(q as i8);
        }
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, |max, x| {
        assert!(x.is_finite(), "non-finite logit before log-softmax");
        max.max(x)
    });
    let log_sum = logits.iter().map(|&x| (x - max).exp()).sum::<f32>().ln() + max;
    logits.iter().map(|&x| x - log_sum).collect()
}

fn metal_greedy_decode_tracks_cpu(prompt_len: usize, batched_prefill: bool) {
    let _gpu = gpu_test_lock();
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    if Device::system_default().is_none() {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    write_first_model_checkpoint_with(dir.path(), &q8_round_trip).expect("write checkpoint");
    let model = crate::model::qwen35::Qwen35Model::from_safetensors(dir.path())
        .expect("the first-model checkpoint loads");
    assert_eq!(model.config().head_dim, HEAD_DIM);
    let vocab = model.config().vocab_size;
    let mut state = MetalQwen35State::new(model.weights(), model.config(), prompt_len + NEW_TOKENS)
        .expect("the Metal forward builds a state for head size 64");

    let mut tokens: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 7919 + 17) % vocab) as u32)
        .collect();
    let mut metal_logits = if batched_prefill {
        state.forward_prefill(&tokens)
    } else {
        let mut logits = Vec::new();
        for (position, &token) in tokens.iter().enumerate() {
            logits = state.forward_step(token, position);
        }
        logits
    };
    let bound = if batched_prefill {
        PREFILL_MAX_LOGPROB_GAP
    } else {
        MAX_LOGPROB_GAP
    };
    let mut worst_gap = 0.0f32;
    for step in 0..=NEW_TOKENS {
        let cpu = log_softmax(&model.forward_prompt_debug(&tokens).expect("CPU forward"));
        let metal = log_softmax(&metal_logits);
        let gap = finite_vocab_gap(&cpu, &metal, vocab)
            .unwrap_or_else(|err| panic!("prompt {prompt_len} step {step}: {err}"));
        worst_gap = worst_gap.max(gap);
        let next = argmax_f32(&metal_logits);
        let cpu_best = cpu.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let shortfall = cpu_best - cpu[next];
        eprintln!(
            "prompt {prompt_len} prefill {batched_prefill} step {step}: log-prob gap {gap:.6}, \
             Metal token {next}, CPU log-prob shortfall {shortfall:.6}"
        );
        assert!(
            gap <= bound,
            "prompt {prompt_len} step {step}: Metal and CPU log-probabilities differ by {gap} nats"
        );
        assert!(
            shortfall <= MAX_LOGPROB_GAP,
            "prompt {prompt_len} step {step}: Metal picked token {next}, {shortfall} nats below the CPU's best"
        );
        if step == NEW_TOKENS {
            break;
        }
        let position = tokens.len();
        tokens.push(next as u32);
        metal_logits = state.forward_step(next as u32, position);
    }
    eprintln!(
        "prompt {prompt_len} prefill {batched_prefill}: worst log-prob gap {worst_gap:.6} nats"
    );
}

#[test]
#[should_panic(expected = "non-finite logit before log-softmax")]
fn first_model_shape_rejects_nan_below_winner() {
    let _ = log_softmax(&[1.0, 0.0, f32::NAN]);
}

#[test]
fn first_model_shape_metal_decode_tracks_cpu_inside_one_partition() {
    metal_greedy_decode_tracks_cpu(5, false);
}

#[test]
fn first_model_shape_metal_decode_tracks_cpu_across_partitions() {
    metal_greedy_decode_tracks_cpu(300, false);
}

#[test]
fn first_model_shape_metal_prefill_then_decode_tracks_cpu() {
    metal_greedy_decode_tracks_cpu(5, true);
    metal_greedy_decode_tracks_cpu(300, true);
}

fn live_kv(state: &MetalQwen35State, guard: &[f32]) -> Vec<[Vec<f32>; 2]> {
    use super::rms_reduce_854_parity::read_f32;

    let kv = &state.session.kv_cache;
    let live = state.session.position() * kv.kv_dim;
    assert!(live < guard.len());
    let read = |buf: &Buffer| {
        // Forward work has completed before readback. Keep the two native
        // half words in memory order, without arithmetic on the packed word.
        let mut values = if state.use_kv_f16 {
            assert_eq!(buf.length() as usize, guard.len() * 2);
            read_f32(buf, guard.len() / 2)
                .into_iter()
                .flat_map(|word| {
                    let [a, b, c, d] = word.to_ne_bytes();
                    [[a, b], [c, d]].map(|pair| f16_to_f32(u16::from_ne_bytes(pair)))
                })
                .collect()
        } else {
            assert_eq!(buf.length() as usize, std::mem::size_of_val(guard));
            read_f32(buf, guard.len())
        };
        assert!(
            values[live..] == guard[live..],
            "write beyond the KV cursor"
        );
        values.truncate(live);
        assert!(
            values
                .iter()
                .all(|x| x.is_finite() && !guard[..2].contains(x)),
            "invalid or unwritten KV"
        );
        values
    };
    kv.k_bufs
        .iter()
        .zip(&kv.v_bufs)
        .map(|(k, v)| [read(k), read(v)])
        .collect()
}

fn report_kv_split(pair: &str, a: &[[Vec<f32>; 2]], b: &[[Vec<f32>; 2]], dim: usize) {
    assert_eq!((a.len(), b.len()), (10, 10));
    let summarize = |a: &[f32], b: &[f32]| {
        let max = finite_vocab_gap(a, b, a.len()).expect("finite KV differences");
        let changed = a
            .chunks_exact(dim)
            .zip(b.chunks_exact(dim))
            .filter(|(x, y)| {
                x.iter()
                    .zip(y.iter())
                    .any(|(u, v)| u.to_bits() != v.to_bits())
            })
            .count();
        (max, changed)
    };
    let mut first = [None; 4];
    for (layer, (left, right)) in a.iter().zip(b).enumerate() {
        let gaps = [0_usize, 1].map(|i| {
            assert_eq!((left[i].len(), right[i].len()), (512 * dim, 512 * dim));
            let (a, x) = left[i].split_at(511 * dim);
            let (b, y) = right[i].split_at(511 * dim);
            [summarize(a, b), summarize(x, y)]
        });
        let [[(kp, pk), (kl, lk)], [(vp, pv), (vl, lv)]] = gaps;
        let values = [kp, vp, kl, vl];
        for (slot, gap) in first.iter_mut().zip(values) {
            if gap > 0.0 && slot.is_none() {
                *slot = Some(layer);
            }
        }
        let max = values.into_iter().fold(0.0_f32, f32::max);
        eprintln!(
            "kv_split pair={pair} layer={layer} k1_511={kp:.9e} v1_511={vp:.9e} k512={kl:.9e} v512={vl:.9e} max={max:.9e} changed_rows={pk},{pv},{lk},{lv}"
        );
    }
    let [kp, vp, kl, vl] = first;
    let earliest = first.into_iter().flatten().min();
    eprintln!(
        "kv_first pair={pair} any={earliest:?} k1_511={kp:?} v1_511={vp:?} k512={kl:?} v512={vl:?}"
    );
}

// Keep the token stream identical across all paths, including the overlap
// between 511 + 2, 512 + 1 and 513 + 0 at the chunk boundary.
#[test]
#[ignore = "#3525 fixed-prefix diagnostic on Metal, run separately for f32 and f16 KV"]
fn first_model_shape_fixed_prefix_trace() {
    use crate::model::qwen35::{ForwardScratch, KvCache, Qwen35Model};

    let _gpu = gpu_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    write_first_model_checkpoint_with(dir.path(), &q8_round_trip).expect("write checkpoint");
    let model = Qwen35Model::from_safetensors(dir.path()).expect("first-model checkpoint");
    let cfg = model.config();
    assert_eq!(cfg.num_linear_attention_layers(), 0);
    assert_eq!(
        (
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads
        ),
        (64, 4, 2)
    );
    let vocab = cfg.vocab_size;
    let starts = [5_usize, 300, 511, 512, 513];
    let tokens: Vec<u32> = (0..513 + NEW_TOKENS)
        .map(|i| ((i * 7919 + 17) % vocab) as u32)
        .collect();
    let mut state = MetalQwen35State::new(model.weights(), cfg, tokens.len()).expect("Metal");
    assert_eq!(state.engine.quant_format, QuantFormat::Q8_0);
    assert_eq!(state.session.max_prefill, 512);
    let dim = cfg.full_kv_dim();
    assert_eq!(dim, 128);
    // Different adjacent sentinels also expose a swapped pair of half words.
    let guard = [-32768.0_f32, 24576.0].repeat(tokens.len() * dim / 2);
    let prepare_kv = |state: &mut MetalQwen35State| {
        let kv = &mut state.session.kv_cache;
        let bytes = guard.len() * if state.use_kv_f16 { 2 } else { 4 };
        let upload = if state.use_kv_f16 {
            make_buffer_f16
        } else {
            make_buffer
        };
        assert_eq!(kv.kv_dim, dim);
        assert_eq!(kv.k_bufs.len(), cfg.num_full_attention_layers());
        assert_eq!(kv.v_bufs.len(), kv.k_bufs.len());
        for buf in kv.k_bufs.iter_mut().chain(&mut kv.v_bufs) {
            assert_eq!(buf.length() as usize, bytes);
            *buf = upload(&state.engine.device, &guard, "fixed-prefix KV guard");
        }
    };
    let mut captures = Vec::new();
    prepare_kv(&mut state);
    state.path_proof_enabled = true;
    state.reset_path_proof_counters();

    // The fixture has no recurrent layers. Advance the CPU cursor exactly
    // once between inputs, as in forward_prompt_debug.
    let mut cache = KvCache::new(cfg.num_full_attention_layers());
    let mut scratch = ForwardScratch::new();
    let mut rows = std::collections::BTreeMap::new();
    for (pos, &id) in tokens.iter().enumerate() {
        cache.seq_len = pos;
        model.forward_step(id, pos, &mut [], &mut cache, &mut scratch);
        let logits = state.forward_step(id, pos);
        let end = pos + 1;
        assert_eq!(state.session.position(), end);
        if end == 512 {
            captures.push((0, live_kv(&state, &guard)));
        }
        if end == 5 || end == 300 || end == tokens.len() {
            let replay = model
                .forward_prompt_debug(&tokens[..end])
                .expect("CPU replay");
            assert_eq!(finite_vocab_gap(&scratch.logits, &replay, vocab), Ok(0.0));
        }
        if starts.iter().any(|&n| (n..=n + NEW_TOKENS).contains(&end)) {
            rows.insert(
                end,
                (
                    log_softmax(&scratch.logits),
                    log_softmax(&logits),
                    Vec::<(usize, Vec<f32>)>::new(),
                ),
            );
        }
    }
    assert_eq!(rows.len(), 23);
    let serial = state.path_proof_snapshot();
    assert_eq!(serial.prefill_attn_batched, 0);
    assert!(serial.decode_attn_direct > 0 || serial.decode_attn_split_partial > 0);
    eprintln!("fixed_prefix serial={serial:?}");

    let mut comparisons = 0;
    for n in starts {
        // A fresh cache prevents identical stale KV rows masking omitted writes.
        state.session = state.engine.new_session(tokens.len()).expect("fresh KV");
        state.reset_state();
        prepare_kv(&mut state);
        state.reset_path_proof_counters();
        let mut logits = state.forward_prefill(&tokens[..n]);
        let proof = state.path_proof_snapshot();
        assert_eq!(proof.kv_f16, serial.kv_f16);
        assert!(proof.prefill_kv_batch > 0 && proof.prefill_attn_batched > 0);
        eprintln!("fixed_prefix n={n} prefill={proof:?}");
        for step in 0..=NEW_TOKENS {
            let end = n + step;
            if step > 0 {
                logits = state.forward_step(tokens[end - 1], end - 1);
            }
            assert_eq!(state.session.position(), end);
            if step == 0 || end == 512 {
                let kv = live_kv(&state, &guard);
                if end == 512 {
                    captures.push((n, kv));
                }
            }
            let (cpu, single, prior) = rows.get_mut(&end).expect("reference prefix");
            let batch = log_softmax(&logits);
            let gap = |a: &[f32], b: &[f32]| {
                finite_vocab_gap(a, b, vocab).expect("complete finite log probabilities")
            };
            let cpu_step = gap(cpu, single);
            let cpu_batch = gap(cpu, &batch);
            let step_batch = gap(single, &batch);
            eprintln!(
                "fixed_prefix n={n} step={step} end={end} id={} cpu_step={cpu_step:.8} cpu_batch={cpu_batch:.8} step_batch={step_batch:.8}",
                tokens[end - 1]
            );
            for (from, previous) in prior.iter() {
                let delta = gap(previous, &batch);
                eprintln!("fixed_split from={from} to={n} end={end} max_abs={delta:.8}");
                comparisons += 1;
            }
            if (511..513).contains(&n) {
                prior.push((n, batch));
            }
        }
    }
    assert_eq!(comparisons, 17);
    let [(0, serial_kv), (511, split), (512, full)] = captures.as_slice() else {
        panic!("missing KV snapshot at cursor 512");
    };
    report_kv_split("serial/511+1", serial_kv, split, dim);
    report_kv_split("serial/512+0", serial_kv, full, dim);
    report_kv_split("511+1/512+0", split, full, dim);
}
