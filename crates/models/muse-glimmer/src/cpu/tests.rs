mod reference;

use std::collections::BTreeMap;

use lattice_weights::{Bf16Bits, TensorSource};
use serde_json::{Value, json};

use super::*;
use crate::{ModelPart, expected_tensors};

const CONFIG: &str = include_str!("../../tests/fixtures/glimmer_config.json");
const H: usize = 12;
const FF: usize = 19;
const D: usize = 8;
const HEADS: usize = 4;
const KV: usize = 2;
const VOCAB: usize = 31;
const FULL: [bool; 4] = [false, true, false, true];
const WINDOW: usize = 5;
const LIMIT: usize = 48;

fn tiny_json() -> Value {
    let mut raw: Value = serde_json::from_str(CONFIG).unwrap();
    raw["image_token_id"] = json!(3);
    raw["video_token_id"] = json!(4);
    let fields = json!({
        "num_hidden_layers": FULL.len(), "hidden_size": H, "intermediate_size": FF,
        "head_dim": D, "num_attention_heads": HEADS, "num_key_value_heads": KV,
        "sliding_window": WINDOW, "max_position_embeddings": LIMIT, "vocab_size": VOCAB,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "layer_types": FULL.map(|full| if full { "full_attention" } else { "sliding_attention" }),
        "layer_rope_theta": FULL.map(|full| if full { 0 } else { 500000 }),
    });
    raw["text_config"]
        .as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    raw
}

fn tiny() -> MuseGlimmerConfig {
    MuseGlimmerConfig::from_json(&tiny_json().to_string()).unwrap()
}

fn tokens() -> Vec<u32> {
    (0..27).map(|i| 5 + (i * 7 + (i / 4) * 3) % 26).collect()
}

fn values(name: &str, n: usize) -> Vec<f32> {
    let mut seed = name.bytes().fold(0x9e37_79b9u32, |s, b| {
        s.wrapping_mul(16_777_619) ^ u32::from(b)
    });
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (seed >> 24) as i32 - 128;
            if name == "model.language_model.norm.weight" {
                (128 + r / 4) as f32 / 128.
            } else if name.contains(".post_") {
                (-96 + r / 10) as f32 / 128.
            } else if name == "lm_head.weight" {
                r as f32 / 64.
            } else if name.contains("embed_tokens") {
                r as f32 / 128.
            } else {
                r as f32 / 512.
            }
        })
        .collect()
}

fn bits(x: f32) -> u16 {
    assert_eq!(x.to_bits() & 0xffff, 0);
    (x.to_bits() >> 16) as u16
}

struct Source {
    shapes: BTreeMap<String, Vec<usize>>,
    reads: usize,
    fault: &'static str,
}

impl Source {
    fn new(cfg: &MuseGlimmerConfig) -> Self {
        let shapes = expected_tensors(cfg)
            .into_iter()
            .filter(|s| s.part == ModelPart::Text)
            .map(|s| (s.name, s.shape))
            .collect();
        Self {
            shapes,
            reads: 0,
            fault: "",
        }
    }
}

impl TensorSource for Source {
    fn has_tensor(&mut self, name: &str) -> Result<bool> {
        Ok(self.shapes.contains_key(name))
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>> {
        Ok(self.shapes.get(name).cloned())
    }

    fn tensor_dtype(&mut self, name: &str) -> Result<Option<String>> {
        if name.ends_with(".3.mlp.down_proj.weight") {
            match self.fault {
                "dtype" => return Ok(Some("F16".into())),
                "missing" => return Ok(None),
                _ => {}
            }
        }
        Ok(Some("BF16".into()))
    }

    fn get_f32_tensor_owned(&mut self, _: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        panic!("must read BF16")
    }

    fn get_bf16_bits_owned(&mut self, name: &str) -> Result<Option<Bf16Bits>> {
        let mut shape = self.shapes[name].clone();
        self.reads += 1;
        let mut data: Vec<_> = values(name, shape.iter().product())
            .into_iter()
            .map(bits)
            .collect();
        match self.fault {
            "absent" => return Ok(None),
            "transpose" => shape.reverse(),
            "short" => data.truncate(data.len() - 1),
            "nan" => data[0] = 0x7fc1,
            "inf" if name.ends_with("layernorm.weight") => data[0] = 0xff80,
            _ => {}
        }
        Ok(Some((data, shape)))
    }
}

fn model(cfg: MuseGlimmerConfig) -> Decoder {
    let mut src = Source::new(&cfg);
    let budget = cfg.cpu_weight_bytes().unwrap();
    let d = Decoder::load(cfg, &mut src, budget).unwrap();
    assert_eq!(src.reads, src.shapes.len());
    d
}

fn close(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut peak = 0f64;
    for (i, (&x, &y)) in got.iter().zip(expected).enumerate() {
        let diff = (f64::from(x) - y).abs();
        assert!(diff <= 1e-4, "column {i}: {x} vs {y}");
        peak = peak.max(diff);
    }
    peak
}

#[test]
fn all_layers_and_logits_match_f64_across_wraps() {
    let ids = tokens();
    assert!(ids.len() > 2 * WINDOW);
    let (layers, logits) = reference::trace(&ids);
    let d = model(tiny());
    let mut s = d.sequence(ids.len(), usize::MAX).unwrap();
    let mut peaks = [0f64; FULL.len()];
    let mut count = 0;
    let mut worst = 0f64;
    for (p, &id) in ids.iter().enumerate() {
        let got = s
            .run(&[id], |pos, i, hidden| {
                assert_eq!((pos, i), (p, count % FULL.len()));
                peaks[i] = peaks[i].max(close(hidden, &layers[i][p]));
                count += 1;
            })
            .unwrap();
        worst = worst.max(close(got, &logits[p]));
        let best = (1..VOCAB).fold(0, |b, i| if logits[p][i] > logits[p][b] { i } else { b });
        assert_eq!(s.greedy_id(), Some(best as u32));
    }
    assert_eq!(count, ids.len() * FULL.len());
    eprintln!("visited {count} layers, max errors by layer {peaks:?}, logits {worst}");
}

#[test]
fn centered_norms_resolve_each_epsilon() {
    let d = model(tiny());
    let layer = &d.layers[0];
    for (norm, name, post, centered) in [
        (&layer.input, "layers.0.input_layernorm", false, true),
        (
            &layer.post_attention,
            "layers.0.post_attention_layernorm",
            true,
            true,
        ),
        (
            &layer.pre_ff,
            "layers.0.pre_feedforward_layernorm",
            false,
            true,
        ),
        (
            &layer.post_ff,
            "layers.0.post_feedforward_layernorm",
            true,
            true,
        ),
        (&d.norm, "norm", false, false),
    ] {
        let name = format!("model.language_model.{name}.weight");
        for mag in [0., 1e-4, 1.] {
            let mut row: Vec<_> = (0..H).map(|i| (i as f32 - 5.) * mag).collect();
            let input: Vec<_> = row.iter().copied().map(f64::from).collect();
            let expected = reference::norm(&name, &input, post, centered);
            norm.apply(&mut row).unwrap();
            close(&row, &expected);
        }
    }
}

#[test]
fn continuation_and_reset_preserve_exact_rows() {
    let d = model(tiny());
    let ids = tokens();
    let mut one = d.sequence(ids.len(), usize::MAX).unwrap();
    let mut split = d.sequence(ids.len(), usize::MAX).unwrap();
    let mut whole = d.sequence(ids.len(), usize::MAX).unwrap();
    let last = whole.prefill(&ids).unwrap().to_vec();
    let mut start = 0;
    for end in [4, 5, 6, 10, 18, 19, ids.len()] {
        for &token in &ids[start..end] {
            one.step(token).unwrap();
        }
        assert_eq!(split.prefill(&ids[start..end]).unwrap(), one.logits);
        assert_eq!(split.kv, one.kv);
        assert_eq!(split.position(), end);
        start = end;
    }
    assert_eq!(one.logits, last);
    assert_eq!(one.kv, whole.kv);
    split.reset();
    assert_eq!(split.position(), 0);
    assert_eq!(split.greedy_id(), None);
    split.kv.fill(f32::NAN);
    let mut fresh = d.sequence(ids.len(), usize::MAX).unwrap();
    for &id in ids.iter().rev() {
        assert_eq!(split.step(id).unwrap(), fresh.step(id).unwrap());
    }
    assert_eq!(split.kv, fresh.kv);
    assert_eq!(one.kv, whole.kv);
}

#[test]
fn three_threads_share_weights_with_independent_histories() {
    let d = model(tiny());
    let ids = tokens();
    let prompts = [&ids[..], &ids[1..22], &ids[12..19]];
    let run = |tokens: &[u32], chunk: usize| {
        let mut s = d.sequence(tokens.len(), usize::MAX).unwrap();
        for group in tokens.chunks(chunk) {
            s.prefill(group).unwrap();
        }
        s.kv.into_iter()
            .chain(s.logits)
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let expected = prompts.map(|p| run(p, p.len()));
    std::thread::scope(|scope| {
        let threads = [0, 1, 2].map(|i| scope.spawn(move || run(prompts[i], [1, 4, 6][i])));
        for (thread, reference) in threads.into_iter().zip(expected) {
            assert_eq!(thread.join().unwrap(), reference);
        }
    });
}

#[test]
fn only_live_slots_in_a_one_token_window() {
    let mut raw = tiny_json();
    let t = &mut raw["text_config"];
    t["layer_types"] = json!(["sliding_attention"]);
    t["layer_rope_theta"] = json!([500000]);
    t["num_hidden_layers"] = json!(1);
    t["sliding_window"] = json!(1);
    let d = model(MuseGlimmerConfig::from_json(&raw.to_string()).unwrap());
    let bytes = d.config().cpu_sequence_bytes(1).unwrap();
    assert_eq!(d.config().cpu_sequence_bytes(LIMIT).unwrap(), bytes);
    let mut s = d.sequence(LIMIT, bytes).unwrap();
    let mut single = d.sequence(1, bytes).unwrap();
    for id in tokens() {
        single.reset();
        assert_eq!(s.step(id).unwrap(), single.step(id).unwrap());
    }
}

#[test]
fn budgets_cover_exact_payloads() {
    let cfg = tiny();
    let mut src = Source::new(&cfg);
    let budget = cfg.cpu_weight_bytes().unwrap();
    let bytes: usize = src
        .shapes
        .values()
        .map(|shape| 2 * shape.iter().product::<usize>())
        .sum();
    assert_eq!(budget, bytes);
    assert!(Decoder::load(cfg.clone(), &mut src, budget - 1).is_err());
    assert_eq!(src.reads, 0);
    let d = model(cfg);
    for n in [0, LIMIT + 1, usize::MAX] {
        assert!(d.sequence(n, usize::MAX).is_err());
    }
    for n in [1, 4, 5, 6, 11, LIMIT] {
        let size = d.config().cpu_sequence_bytes(n).unwrap();
        assert!(d.sequence(n, size - 1).is_err());
        let s = d.sequence(n, size).unwrap();
        assert_eq!(size, (s.kv.len() + s.work.len() + s.logits.len()) * 4);
        assert_eq!(s.kv.len(), 2 * D * KV * (2 * WINDOW.min(n) + 2 * n));
    }
    let published = MuseGlimmerConfig::from_json(CONFIG).unwrap();
    #[cfg(target_pointer_width = "64")]
    assert_eq!(published.cpu_weight_bytes().unwrap(), 55_709_561_856);
    assert_eq!(published.cpu_sequence_bytes(10_000).unwrap(), 430_839_808);
}

#[test]
fn rejects_invalid_headers_before_payload_and_bad_payloads() {
    let cfg = tiny();
    for fault in [
        "dtype",
        "missing",
        "header",
        "absent",
        "transpose",
        "short",
        "nan",
        "inf",
    ] {
        let mut src = Source::new(&cfg);
        src.fault = fault;
        if fault == "header" {
            src.shapes
                .get_mut("model.language_model.layers.3.mlp.down_proj.weight")
                .unwrap()
                .reverse();
        }
        assert!(
            Decoder::load(cfg.clone(), &mut src, usize::MAX).is_err(),
            "{fault}"
        );
        if matches!(fault, "dtype" | "missing" | "header") {
            assert_eq!(src.reads, 0, "{fault}");
        } else {
            assert!(src.reads > 0, "{fault}");
        }
    }
    for field in [
        "rms_norm_eps",
        "post_norm_eps",
        "output_multiplier",
        "final_logit_softcapping",
        "qk_scale_factor",
    ] {
        for bad in [1e-100, 1e100] {
            let mut raw = tiny_json();
            raw["text_config"][field] = json!(bad);
            let cfg = MuseGlimmerConfig::from_json(&raw.to_string()).unwrap();
            let mut src = Source::new(&cfg);
            assert!(Decoder::load(cfg, &mut src, usize::MAX).is_err());
            assert_eq!(src.reads, 0);
        }
    }
}

#[test]
fn invalid_input_is_atomic_and_arithmetic_errors_reset() {
    let mut d = model(tiny());
    d.embedding[H..2 * H].fill(0x7f7f);
    let mut s = d.sequence(4, usize::MAX).unwrap();
    let first = s.step(2).unwrap().to_vec();
    let state = s.kv.clone();
    for invalid in [&[][..], &[3, 4, VOCAB as u32], &[5, 6, 7, 8]] {
        assert!(s.prefill(invalid).is_err());
        assert_eq!(s.position(), 1);
        assert_eq!(s.kv, state);
        assert_eq!(s.logits, first);
    }
    assert!(s.prefill(&[3, 1]).is_err());
    assert_eq!(s.position(), 0);
    assert_eq!(s.greedy_id(), None);
    assert_eq!(s.step(2).unwrap(), first);
}

#[test]
fn capped_ties_use_the_lower_id() {
    let mut d = model(tiny());
    d.embedding.fill(bits(1.));
    d.norm.weight.fill(bits(1.));
    for layer in &mut d.layers {
        layer.post_attention.weight.fill(bits(-1.));
        layer.post_ff.weight.fill(bits(-1.));
    }
    d.head.fill(0);
    d.head[2 * H..3 * H].fill(bits(1024.));
    d.head[4 * H..5 * H].fill(bits(2048.));
    let mut s = d.sequence(1, usize::MAX).unwrap();
    let logits = s.step(2).unwrap();
    assert_eq!((logits[2], logits[4]), (20., 20.));
    assert_eq!(s.greedy_id(), Some(2));
}
