#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod decoder;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod metal;
mod reference;

use std::collections::BTreeMap;

use lattice_weights::{Bf16Bits, TensorSource};
use serde_json::{Value, json};

use super::*;
use crate::{StoredElement, TensorSpec, expected_tensors};

const CONFIG: &str = include_str!("../../tests/fixtures/cascade3_config.json");

fn tiny_json() -> Value {
    let mut raw: Value = serde_json::from_str(CONFIG).unwrap();
    let fields = json!({
        "hybrid_override_pattern": "ME*ME*", "num_hidden_layers": 6,
        "hidden_size": 6, "vocab_size": 16, "max_position_embeddings": 300,
        "mamba_num_heads": 4, "mamba_head_dim": 2, "n_groups": 2, "ssm_state_size": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 2,
        "n_routed_experts": 9, "num_experts_per_tok": 3, "n_group": 3, "topk_group": 2,
        "moe_intermediate_size": 5, "moe_shared_expert_intermediate_size": 7,
    });
    raw.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    raw
}

/// The text of a small model whose matrices can be packed.
pub(crate) fn small_config(pattern: &str) -> String {
    let mut raw = tiny_json();
    let fields = json!({
        "hybrid_override_pattern": pattern, "num_hidden_layers": pattern.len(),
        "hidden_size": 64, "vocab_size": 96, "max_position_embeddings": 4096,
        "mamba_num_heads": 8, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 16,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "n_routed_experts": 12, "num_experts_per_tok": 4, "n_group": 1, "topk_group": 1,
        "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 160,
    });
    raw.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    raw.to_string()
}

pub(crate) fn tiny() -> NemotronHConfig {
    NemotronHConfig::from_json(&tiny_json().to_string()).unwrap()
}

fn tokens() -> Vec<u32> {
    (0..259)
        .map(|i| (7 * i + i / 11 + i % 5 * 3) % 16)
        .collect()
}

// Exact BF16 samples except for the F32 correction. Keep the group boundaries
// separated so changes of expert cannot hide in a numerical tie.
fn values(name: &str, len: usize) -> Vec<f32> {
    if name.ends_with("e_score_correction_bias") {
        let mut bias = vec![0.95, 0.11, -0.07, 0.81, 0.55, 0.1, 1.04, -0.85, -0.99];
        if name.contains("layers.4.") {
            bias.reverse();
        }
        return bias;
    }
    let mut seed = name.bytes().fold(0x9e37_79b9u32, |s, b| {
        s.wrapping_mul(16_777_619) ^ u32::from(b)
    });
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (seed >> 24) as i32 - 128;
            if name.ends_with("norm.weight") || name.ends_with("norm_f.weight") {
                (128 + r / 4) as f32 / 128.0
            } else if name.ends_with("gate.weight") {
                r as f32 / 4096.0
            } else if name.contains("embeddings") || name.ends_with(".D") {
                r as f32 / 128.0
            } else if name.contains("conv1d.weight") {
                r as f32 / 256.0
            } else {
                r as f32 / 512.0
            }
        })
        .collect()
}

struct Source {
    tensors: BTreeMap<String, TensorSpec>,
    fault: &'static str,
    reads: usize,
}

impl Source {
    fn new(cfg: &NemotronHConfig) -> Self {
        Self {
            tensors: expected_tensors(cfg)
                .into_iter()
                .map(|t| (t.name.clone(), t))
                .collect(),
            fault: "",
            reads: 0,
        }
    }

    fn row(&mut self, name: &str) -> (Vec<f32>, Vec<usize>) {
        self.reads += 1;
        let shape = self.tensors[name].shape.clone();
        (values(name, shape.iter().product()), shape)
    }
}

impl TensorSource for Source {
    fn has_tensor(&mut self, name: &str) -> Result<bool> {
        Ok(self.tensors.contains_key(name))
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Option<Vec<usize>>> {
        Ok(self.tensors.get(name).map(|t| t.shape.clone()))
    }

    fn tensor_dtype(&mut self, name: &str) -> Result<Option<String>> {
        Ok(self.tensors.get(name).map(|t| match t.element {
            StoredElement::Bf16 => "BF16".to_owned(),
            StoredElement::F32 => "F32".to_owned(),
        }))
    }

    fn get_f32_tensor_owned(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (mut data, mut shape) = self.row(name);
        match self.fault {
            "short" => data.truncate(data.len() - 1),
            "vector" => data[0] = f32::NEG_INFINITY,
            "shape" => shape.push(1),
            "decay" if name.ends_with(".A_log") => data[0] = 100.0,
            _ => {}
        }
        Ok((data, shape))
    }

    fn get_bf16_bits_owned(&mut self, name: &str) -> Result<Option<Bf16Bits>> {
        let (data, mut shape) = self.row(name);
        let mut bits: Vec<_> = data
            .into_iter()
            .map(|x| {
                assert_eq!(x.to_bits() & 0xffff, 0);
                (x.to_bits() >> 16) as u16
            })
            .collect();
        match self.fault {
            "matrix" => bits[0] = 0x7fc1,
            "matrix-short" => bits.truncate(bits.len() - 1),
            "transpose" => shape.reverse(),
            "no-bits" => return Ok(None),
            _ => {}
        }
        Ok(Some((bits, shape)))
    }
}

fn model() -> Decoder {
    let cfg = tiny();
    let mut source = Source::new(&cfg);
    let limit = cfg.cpu_weight_bytes().unwrap();
    let decoder = Decoder::load(cfg, &mut source, limit).unwrap();
    assert_eq!(source.reads, source.tensors.len());
    decoder
}

fn assert_close(got: &[f32], expected: &[f64], tolerance: f64) {
    assert_eq!(got.len(), expected.len());
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(a) - b).abs() <= tolerance,
            "index {i}: {a} vs {b}"
        );
    }
}

fn same_bits(a: &Sequence<'_>, b: &Sequence<'_>) {
    assert_eq!(a.position(), b.position());
    for (x, y) in [
        (&a.logits, &b.logits),
        (&a.conv, &b.conv),
        (&a.state, &b.state),
        (&a.kv, &b.kv),
    ] {
        assert_eq!(x.len(), y.len());
        assert!(x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
    }
}

#[test]
fn prompt_and_steps_match_each_layer() {
    let model = model();
    let ids = tokens();
    let expected = reference::prompt(&ids);
    let mut whole = model.sequence(ids.len(), usize::MAX).unwrap();
    let mut single = model.sequence(ids.len(), usize::MAX).unwrap();
    let mut visits = 0;
    let mut compare = |pos: usize, i: usize, hidden: &[f32], picks: &[Choice]| {
        assert_close(hidden, &expected.layers[i][pos], 1e-4);
        let ids: Vec<_> = picks.iter().map(|x| x.id).collect();
        assert_eq!(ids, expected.choices[i][pos], "layer {i} token {pos}");
        visits += 1;
    };
    let last = whole.run(&ids, &mut compare).unwrap();
    assert_close(last, expected.logits.last().unwrap(), 1e-4);
    for (pos, id) in ids.iter().enumerate() {
        let row = single.run(std::slice::from_ref(id), &mut compare).unwrap();
        assert_close(row, &expected.logits[pos], 1e-4);
    }
    assert_eq!(visits, 2 * ids.len() * 6);
    same_bits(&whole, &single);
    let mut chunked = model.sequence(ids.len(), usize::MAX).unwrap();
    for chunk in ids.chunks(128) {
        chunked.prefill(chunk).unwrap();
    }
    same_bits(&whole, &chunked);
}

#[test]
fn histories_are_separate_and_reset_replays() {
    fn shared<T: Send + Sync>() {}
    shared::<Decoder>();
    let d = model();
    let mut sessions = [0, 1, 2].map(|_| d.sequence(12, usize::MAX).unwrap());
    let inputs = [[0, 1, 2, 3, 4, 5], [1, 2, 3, 0, 2, 6], [0, 1, 7, 8, 9, 10]];
    for t in 0..6 {
        for (seq, ids) in sessions.iter_mut().zip(&inputs) {
            let mut other = d.sequence(t + 1, usize::MAX).unwrap();
            let want = other.prefill(&ids[..=t]).unwrap();
            assert_eq!(seq.step(ids[t]).unwrap(), want);
        }
    }
    for (i, seq) in sessions.iter_mut().enumerate() {
        let logits = seq.logits.clone();
        for buf in [&seq.state, &seq.conv, &seq.kv] {
            assert!(buf.iter().any(|v| *v != 0.0));
        }
        seq.reset();
        assert_eq!(seq.position(), 0);
        assert!(seq.state.iter().all(|x| *x == 0.0), "recurrent memory");
        assert!(seq.conv.iter().all(|x| *x == 0.0), "convolution window");
        assert!(seq.kv.iter().all(|x| *x == 0.0), "attention history");
        assert_eq!(seq.prefill(&inputs[i]).unwrap(), logits.as_slice());
    }
}

#[test]
fn invalid_inputs_do_not_advance_and_bad_arithmetic_resets() {
    let mut d = model();
    let mut seq = d.sequence(3, usize::MAX).unwrap();
    seq.step(2).unwrap();
    assert!(seq.prefill(&[]).is_err());
    assert!(seq.prefill(&[3, 16]).is_err());
    assert!(seq.prefill(&[3, 4, 5]).is_err());
    assert_eq!(seq.position(), 1);
    let mut clean = d.sequence(3, usize::MAX).unwrap();
    assert_eq!(
        seq.prefill(&[3, 4]).unwrap(),
        clean.prefill(&[2, 3, 4]).unwrap()
    );
    assert!(seq.step(0).is_err());
    assert_eq!(seq.position(), 3);

    let head = d.head;
    d.head = WeightMatrix::F32(vec![f32::NAN; 6 * 16]);
    let mut seq = d.sequence(3, usize::MAX).unwrap();
    assert!(seq.prefill(&[3, 4]).is_err());
    assert_eq!(seq.position(), 0);
    d.head = head;
    d.layers[3].norm[0] = f32::NAN;
    let mut seq = d.sequence(3, usize::MAX).unwrap();
    assert!(seq.step(0).is_err());
    assert_eq!(seq.position(), 0);
    assert!(seq.kv.iter().all(|x| *x == 0.0));
}

#[test]
fn loader_refuses_inconsistent_data() {
    let cfg = tiny();
    let mut src = Source::new(&cfg);
    let last = "backbone.layers.5.mixer.o_proj.weight";
    src.tensors.get_mut(last).unwrap().shape.reverse();
    assert!(Decoder::load(cfg.clone(), &mut src, usize::MAX).is_err());
    assert_eq!(src.reads, 0);
    let mut src = Source::new(&cfg);
    src.tensors.get_mut(last).unwrap().element = StoredElement::F32;
    assert!(Decoder::load(cfg.clone(), &mut src, usize::MAX).is_err());
    src.tensors.remove(last);
    assert!(Decoder::load(cfg.clone(), &mut src, usize::MAX).is_err());
    assert_eq!(src.reads, 0);
    for fault in [
        "shape",
        "vector",
        "short",
        "matrix",
        "matrix-short",
        "transpose",
        "no-bits",
        "decay",
    ] {
        let mut src = Source::new(&cfg);
        src.fault = fault;
        assert!(
            Decoder::load(cfg.clone(), &mut src, usize::MAX).is_err(),
            "{fault}"
        );
    }
}

#[test]
fn budgets_match_buffer_lengths() {
    let cfg = tiny();
    let limit = cfg.cpu_weight_bytes().unwrap();
    let mut src = Source::new(&cfg);
    assert!(Decoder::load(cfg, &mut src, limit - 1).is_err());
    assert_eq!(src.reads, 0);
    let d = model();
    assert!(d.embedding.is_bf16() && d.head.is_bf16());
    let cap = 259;
    let bytes = d.config().cpu_sequence_bytes(cap).unwrap();
    assert!(d.sequence(cap, bytes - 1).is_err());
    assert!(d.sequence(0, usize::MAX).is_err());
    assert!(d.sequence(301, usize::MAX).is_err());
    let s = d.sequence(cap, bytes).unwrap();
    let floats = s.state.len() + s.conv.len() + s.kv.len() + s.logits.len() + s.work.len();
    assert_eq!(
        bytes,
        floats * 4 + std::mem::size_of_val(s.choices.as_slice())
    );
    let full = NemotronHConfig::from_json(CONFIG).unwrap();
    assert_eq!(full.cpu_sequence_bytes(10_000).unwrap(), 174_680_584);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(full.cpu_weight_bytes().unwrap(), 63_157_781_760);
    #[cfg(target_pointer_width = "32")]
    assert!(full.cpu_weight_bytes().is_err());
}

#[test]
fn group_ranking_excludes_the_best_individual_and_preserves_unbiased_weights() {
    let cfg = tiny();
    let l = 3f32.ln();
    let mut raw = [-l, 0.0, 0.0, l, 0.0, 0.0, 0.0, 0.0, 0.0];
    // The top two in each group sum to 1.9, 3.0 and 1.85. Including the
    // third value or using only the strongest would promote group 2.
    let bias = [1.55, -0.4, -2.5, 0.85, 0.90, -0.4, 1.35, -0.5, -0.5];
    let mut buf = [Choice::default(); 12];
    let picks = moe::route(&cfg.raw, &mut raw, &bias, &mut buf);
    assert_eq!(picks.iter().map(|p| p.id).collect::<Vec<_>>(), [0, 3, 4]);
    let weights: Vec<_> = picks.iter().map(|p| p.score).collect();
    assert_close(&weights, &[5.0 / 12.0, 1.25, 5.0 / 6.0], 2e-6);
}

#[test]
fn routing_ties_and_nonfinite_scores_are_ordered() {
    let mut c = tiny().raw;
    let mut buf = [Choice::default(); 12];
    let tied = moe::route(&c, &mut [f32::NEG_INFINITY; 9], &[0.0; 9], &mut buf);
    assert_eq!(tied.iter().map(|p| p.id).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(tied.iter().all(|p| p.score < 1e-12));
    c.topk_group = 3;
    c.num_experts_per_tok = 9;
    let mut x = [
        f32::NAN,
        0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        f32::NAN,
        0.0,
        1.0,
        1.0,
    ];
    let picked = moe::route(&c, &mut x, &[0.0; 9], &mut buf);
    assert_eq!(
        picked.iter().map(|p| p.id).collect::<Vec<_>>(),
        [2, 7, 8, 1, 4, 6, 3, 0, 5]
    );
}

#[test]
fn one_channel_recurrence_has_half_decay_and_one_tap() {
    let mut c = tiny().raw;
    c.n_groups = 1;
    c.mamba_num_heads = 1;
    c.mamba_head_dim = 1;
    c.ssm_state_size = 1;
    c.conv_kernel = 1;
    c.layer_norm_epsilon = 1.0;
    let m = Mamba {
        input: WeightMatrix::F32(vec![1.0, 1.0, 1.0, 1.0, 0.0]),
        kernel: vec![1.0; 3],
        bias: vec![0.0; 3],
        a: vec![-1.0],
        skip: vec![2.0],
        dt_bias: vec![0.0],
        norm: vec![2.0],
        output: WeightMatrix::F32(vec![3.0]),
    };
    let mut state = [0.0];
    let mut out = [0.0];
    // x = B = C = SiLU(1), dt = ln(2), state = old/2 + dt*x*x.
    for (cell, y) in [(0.3704501854, 4.7095998674), (0.5556752781, 4.8411997052)] {
        m.apply(&c, &[1.0], &mut out, &mut [0.0; 5], &mut state, &mut []);
        assert_close(&state, &[cell], 1e-6);
        assert_close(&out, &[y], 1e-5);
    }
}

#[test]
fn two_queries_share_an_unrotated_key() {
    let cfg = GqaConfig {
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 1,
    };
    let attention = Attention {
        q: WeightMatrix::F32(vec![1.0, 0.0, 2.0, 0.0]),
        k: WeightMatrix::F32(vec![1.0, 0.0]),
        v: WeightMatrix::F32(vec![0.0, 1.0]),
        o: WeightMatrix::F32(vec![1.0, 0.0, 0.0, 1.0]),
    };
    let mut kv = [0.0; 4];
    let mut out = [0.0; 2];
    attention.apply(cfg, 0, &mut kv, &[0.0, 4.0], &mut out, &mut [0.0; 8]);
    assert_eq!(out, [4.0, 4.0]);
    attention.apply(cfg, 1, &mut kv, &[1.0, 2.0], &mut out, &mut [0.0; 8]);
    // At the second token the two answers are 4 - 2*sigmoid(q).
    assert_close(&out, &[2.5378828427, 2.2384058440], 1e-5);
}
