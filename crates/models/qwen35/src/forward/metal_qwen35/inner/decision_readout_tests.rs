use std::fs;
use std::path::Path;

use lattice_compute::option_scoring::OptionScores;
use lattice_metal_runtime::measurement::gpu_test_lock;
use serde_json::{Value, json};

use super::{MetalQwen35State, QuantFormat};
use crate::model::qwen35::{CpuWeightStore, PrefillInput, Qwen35LoadOptions, Qwen35Model};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().copied().map(f32::to_bits).collect()
}

fn exact(a: &[f32], b: &[f32]) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}

fn first_max(p: &[f32]) -> usize {
    (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}

fn agree(a: &[f32], b: &[f32]) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && first_max(a) == first_max(b)
        && a.iter().zip(b).all(|(&x, &y)| {
            (0.0..=1.0).contains(&x)
                && (0.0..=1.0).contains(&y)
                && (f64::from(x) - f64::from(y)).abs() <= 0.001
        })
}

#[test]
fn decision_comparator_controls() {
    use lattice_compute::option_scoring::option_scores_from_logits;
    let p = |x, y| option_scores_from_logits(&[x, y], &[0, 1]).unwrap().probs;
    let tie = p(0.0, 0.0);
    assert_eq!(first_max(&tie), 0);
    assert!(agree(&tie, &p(0.003999, 0.0)));
    assert!(!agree(&tie, &p(0.004002, 0.0)));
    assert!(!agree(&p(0.0008, 0.0), &p(0.0, 0.0008)));
    assert!(exact(&[0.0, -1.0], &[0.0, -1.0]));
    assert!(!exact(&[0.0], &[-0.0]));
    assert!(!exact(&[1.0], &[1.0_f32.next_up()]));
    assert!(!exact(&[f32::NAN], &[f32::NAN]));
    assert!(!agree(&[f32::NAN], &[f32::NAN]));
    assert!(!agree(&tie, &[0.5]));
}

fn trace(row: Value) {
    eprintln!("D1 {row}");
}

fn record(scores: &OptionScores) -> Value {
    json!({"logits": bits(&scores.logits), "probs": bits(&scores.probs)})
}

#[test]
#[ignore = "requires the pinned offline decider-0.8b checkpoint and exclusive Metal access"]
fn decider_prefix_parity() {
    let _gpu_guard = gpu_test_lock();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../serve/tests/fixtures/systemone_decider_0_8b");
    let edges = fs::read_to_string(root.join("edge_requests.jsonl")).unwrap();
    let mut inputs = edges
        .lines()
        .take(3)
        .map(|line| serde_json::from_str::<Value>(line).unwrap());
    let mut input = |name: &str| {
        let mut case = inputs.find(|v| v["name"] == name).unwrap();
        serde_json::from_value::<Vec<u32>>(case["rows"][0]["ids"].take()).unwrap()
    };
    let n = input("narrow-10");
    let w = input("wide-255");
    let mut table: Value =
        serde_json::from_slice(&fs::read(root.join("label_table.json")).unwrap()).unwrap();
    let mut r: Vec<u32> = serde_json::from_value(table["ids"].take()).unwrap();
    assert_eq!((n.len(), w.len(), r.len()), (98, 1948, 255));
    let t = r[..10].to_vec();
    r.reverse();
    let x = &[34, 32, 78382, 33];
    type Case<'a> = (&'static str, &'a [u32], &'static [usize], &'a [u32]);
    let cases: &[Case<'_>] = &[
        ("A", &n[..1], &[0], &[78382]),
        ("B", &n, &[97], &t),
        ("C", &n, &[0, 46, 96, 97], x),
        ("D", &w[..511], &[0, 509, 510], x),
        ("E", &w[..512], &[1, 255, 511], x),
        ("F", &w[..513], &[510, 511, 512], x),
        ("G", &w[..1025], &[0, 511, 1024], x),
        ("H", &w, &[0, 511, 512, 1023, 1024, 1535, 1536, 1947], &r),
        ("I", &w, &[510, 512], x),
    ];

    let path = lattice_model_io::download::cached_pinned_snapshot("decider-0.8b")
        .unwrap()
        .expect("missing pinned decider-0.8b");
    let options = Qwen35LoadOptions::default()
        .with_max_positions(2048)
        .with_cpu_weight_store(CpuWeightStore::F32);
    let cpu = Qwen35Model::from_safetensors_with_options(&path, options).unwrap();
    let cfg = cpu.config();
    let report = cpu.weight_load_report();
    assert_eq!(report.store(), CpuWeightStore::F32);
    assert_eq!(report.held_as(CpuWeightStore::Bf16), 0);
    assert!(report.held_as(CpuWeightStore::F32) > 0);
    assert_eq!(cpu.max_context(), 2048);
    assert_eq!(
        (cfg.hidden_size, cfg.vocab_size, cfg.num_hidden_layers),
        (1024, 248320, 24)
    );
    assert!(cfg.tie_word_embeddings);
    let full = cfg.num_active_full_attention_layers() as u64;
    assert!(full > 0);
    assert_eq!(cfg.num_active_layers(), cfg.num_hidden_layers);

    let mut metal = MetalQwen35State::new(cpu.weights(), cfg, 2048).unwrap();
    let tiled = metal.engine.pipelines.gemm_q8_tiled.is_some();
    let chunked = metal.use_gdn_chunked && MetalQwen35State::supports_gdn_chunked_prefill(cfg);
    trace(json!({
        "device": metal.engine.device.name(), "cpu": format!("{:?}", report.store()),
        "quant": format!("{:?}", metal.engine.quant_format), "kv_f16": metal.use_kv_f16,
        "full_layers": full, "chunked": chunked, "tiled": tiled, "width": metal.session.max_prefill,
        "window": metal.session.kv_cache.max_cache_len, "proof": metal.path_proof_enabled,
    }));
    assert_eq!(metal.engine.quant_format, QuantFormat::Q8_0);
    assert!(tiled && chunked && metal.path_proof_enabled && !metal.use_kv_f16);
    assert!(!metal.has_mtp() && !metal.engine.has_moe_layer && !metal.checkpoint_is_rotated());
    assert!(metal.lora.is_none());
    assert_eq!(metal.session.max_prefill, 512);
    assert_eq!(metal.session.kv_cache.max_cache_len, 2048);

    let mut counts = (0_usize, 0_usize);
    for &(case, tokens, slots, rows) in cases {
        trace(json!({"case": case, "tokens": tokens, "slots": slots, "rows": rows}));
        let whole = cpu
            .prefill_readout(PrefillInput::TokenIds(tokens), slots, rows)
            .unwrap();
        assert_eq!(whole.len(), slots.len());
        for (&slot, logits) in slots.iter().zip(whole) {
            let prefix = &tokens[..=slot];
            trace(json!({"case": case, "slot": slot, "whole": bits(&logits)}));
            let a = cpu.score_option_letters(prefix, rows).unwrap();
            trace(json!({"cpu": record(&a)}));
            assert_eq!(logits.len(), rows.len());
            assert!(exact(&logits, &a.logits), "CPU {case}{slot}");
            assert_eq!(a.probs.len(), rows.len());

            metal.reset_path_proof_counters();
            let b = metal.score_option_letters(prefix, rows).unwrap();
            let p = metal.path_proof_snapshot();
            let r = metal.logit_readback_path_proof_snapshot();
            let kv = [
                p.decode_kv_copy,
                p.decode_attn_direct,
                p.decode_attn_split_partial,
                p.decode_attn_split_reduce,
                p.prefill_kv_batch,
                p.prefill_attn_batched,
            ];
            let reads = [
                r.decode_full_vocab,
                r.prefill_full_vocab,
                r.decode_full_vocab_bytes,
                r.prefill_full_vocab_bytes,
                r.decode_compact_candidate,
                r.prefill_compact_candidate,
                r.decode_compact_candidate_bytes,
                r.prefill_compact_candidate_bytes,
            ];
            trace(json!({
                "metal": record(&b), "position": metal.session.position(),
                "kv": kv, "reads": reads, "kv_f16": p.kv_f16,
            }));
            let step = u64::from(slot == 0);
            let batch = 1 - step;
            let chunks = prefix.len().div_ceil(metal.session.max_prefill) as u64;
            let layers = full * batch * chunks;
            assert_eq!(kv, [2 * full * step, full * step, 0, 0, layers, layers]);
            assert_eq!(
                reads,
                [step, batch, step * 993280, batch * 993280, 0, 0, 0, 0]
            );
            assert!(!p.kv_f16);
            assert_eq!(metal.session.position(), prefix.len());
            assert_eq!(metal.session.compact_topk, 0);
            assert_eq!(b.logits.len(), rows.len());
            assert!(b.logits.iter().all(|v| v.is_finite()));
            assert!(agree(&a.probs, &b.probs), "CPU vs Metal {case}{slot}");
            counts.0 += 1;
            counts.1 += rows.len();
        }
    }
    assert_eq!(counts, (28, 2123));
    trace(json!({"slots": counts.0, "logits": counts.1}));
}
