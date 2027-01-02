//! Tests for the EmbeddingGemma 2 text encoder.
//!
//! The checkpoints here are far smaller than the published one, whose shape is built into the
//! CPU text encoder. A plain f64 implementation, written in this file from the reference model's
//! definition, runs their text layers, so these tests check what surrounds the layers: loading,
//! word and image rows, pooling, widths, batches and cancellation. The CPU layers have their own
//! tests in `lattice-encoder-embeddinggemma2`, and the Metal tests compare the GPU with them.

use super::*;
use crate::checkpoint::{detect_prefix, load_bf16_tensor};
use crate::config::EmbeddingGemma2LayerKind;
use lattice_weights::half_bits::bf16_bits_to_f32;
use std::collections::HashMap;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod metal_parity;

const PREFIX: &str = "language_model.";

/// 4 layers (sliding, full, sliding, full), a sliding window of 2 and distinct rope bases so a
/// swap between layer types shows up. Sliding layers use 4 heads of width 4 over 2 key/value
/// heads; full layers use width 8 over 1.
const TINY_CONFIG: &str = r#"{
  "vocab_size": 32,
  "hidden_size": 8,
  "intermediate_size": 16,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 4,
  "hidden_size_per_layer_input": 6,
  "embedding_dim": 10,
  "rms_norm_eps": 1e-6,
  "sliding_window": 2,
  "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
  "hidden_activation": "gelu_pytorch_tanh",
  "per_layer_config": {
    "1": {"head_dim": 8, "num_key_value_heads": 1},
    "3": {"head_dim": 8, "num_key_value_heads": 1}
  },
  "rope_parameters": {
    "full_attention": {"rope_theta": 1000.0, "rope_type": "default"},
    "sliding_attention": {"rope_theta": 100.0, "rope_type": "default"}
  }
}"#;

const IDS: [u32; 9] = [3, 17, 5, 5, 28, 1, 9, 22, 14];

// ---------------------------------------------------------------------------
// Synthetic checkpoint
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    /// Uniform in `[-1, 1)`.
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / (1u64 << 23) as f32 - 1.0
    }
}

/// Truncates to bf16 precision, so the value survives a bf16 round trip exactly.
fn bf16(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0xFFFF_0000)
}

fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..n).map(|_| scale * rng.next()).collect()
}

type NamedTensor = (String, Vec<usize>, Vec<f32>);

struct Synth {
    rng: Lcg,
    prefix: String,
    tensors: Vec<NamedTensor>,
}

impl Synth {
    fn add(&mut self, name: &str, shape: &[usize], offset: f32, scale: f32) {
        let n: usize = shape.iter().product();
        let values = (0..n)
            .map(|_| bf16(offset + scale * self.rng.next()))
            .collect();
        self.tensors
            .push((format!("{}{name}", self.prefix), shape.to_vec(), values));
    }
}

fn synth_tensors(cfg: &EmbeddingGemma2Config, prefix: &str, seed: u64) -> Vec<NamedTensor> {
    let mut s = Synth {
        rng: Lcg(seed),
        prefix: prefix.to_string(),
        tensors: Vec::new(),
    };
    let hidden = cfg.hidden_size;
    let per_layer = cfg.hidden_size_per_layer_input;
    s.add("embed_tokens.weight", &[cfg.vocab_size, hidden], 0.0, 1.0);
    s.add(
        "ple.per_layer_model_projection.weight",
        &[cfg.num_hidden_layers * per_layer, hidden],
        0.0,
        0.5,
    );
    s.add(
        "ple.per_layer_projection_norm.weight",
        &[per_layer],
        1.0,
        0.2,
    );
    for l in 0..cfg.num_hidden_layers {
        let shape = cfg.layer_shapes[l];
        let q_dim = cfg.num_attention_heads * shape.head_dim;
        let kv_dim = shape.num_key_value_heads * shape.head_dim;
        let lp = format!("layers.{l}.");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            s.add(&format!("{lp}{norm}.weight"), &[hidden], 1.0, 0.2);
        }
        s.add(
            &format!("{lp}self_attn.q_proj.weight"),
            &[q_dim, hidden],
            0.0,
            0.5,
        );
        s.add(
            &format!("{lp}self_attn.k_proj.weight"),
            &[kv_dim, hidden],
            0.0,
            0.5,
        );
        s.add(
            &format!("{lp}self_attn.v_proj.weight"),
            &[kv_dim, hidden],
            0.0,
            0.5,
        );
        s.add(
            &format!("{lp}self_attn.o_proj.weight"),
            &[hidden, q_dim],
            0.0,
            0.5,
        );
        s.add(
            &format!("{lp}self_attn.q_norm.weight"),
            &[shape.head_dim],
            1.0,
            0.2,
        );
        s.add(
            &format!("{lp}self_attn.k_norm.weight"),
            &[shape.head_dim],
            1.0,
            0.2,
        );
        let ff = cfg.intermediate_size;
        s.add(
            &format!("{lp}mlp.gate_proj.weight"),
            &[ff, hidden],
            0.0,
            0.5,
        );
        s.add(&format!("{lp}mlp.up_proj.weight"), &[ff, hidden], 0.0, 0.5);
        s.add(
            &format!("{lp}mlp.down_proj.weight"),
            &[hidden, ff],
            0.0,
            0.5,
        );
        s.add(&format!("{lp}layer_scalar"), &[1], 0.9, 0.05);
        s.add(
            &format!("{lp}ple_block.per_layer_input_gate.weight"),
            &[per_layer, hidden],
            0.0,
            0.5,
        );
        s.add(
            &format!("{lp}ple_block.per_layer_projection.weight"),
            &[hidden, per_layer],
            0.0,
            0.5,
        );
        s.add(
            &format!("{lp}ple_block.post_per_layer_input_norm.weight"),
            &[hidden],
            1.0,
            0.2,
        );
    }
    s.add("norm.weight", &[hidden], 1.0, 0.2);
    s.add(
        "embedding_projection.weight",
        &[cfg.embedding_dim, hidden],
        0.0,
        0.5,
    );
    s.tensors
}

/// A safetensors buffer holding BF16 tensors, except for the names in `f32_names`, which are
/// stored as F32.
fn safetensors_bytes(tensors: &[NamedTensor], f32_names: &[&str]) -> Vec<u8> {
    let mut entries = Vec::new();
    let mut payload = Vec::new();
    for (name, shape, values) in tensors {
        let start = payload.len();
        let is_f32 = f32_names.contains(&name.as_str());
        for v in values {
            if is_f32 {
                payload.extend_from_slice(&v.to_le_bytes());
            } else {
                payload.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let dtype = if is_f32 { "F32" } else { "BF16" };
        entries.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{}],"data_offsets":[{start},{}]}}"#,
            dims.join(","),
            payload.len()
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&payload);
    out
}

fn tiny_cfg() -> EmbeddingGemma2Config {
    EmbeddingGemma2Config::from_config_json_str(TINY_CONFIG).expect("tiny config parses")
}

/// The text layers in f64, with the tensors of one checkpoint by their name without a prefix.
pub(crate) struct Reference {
    cfg: EmbeddingGemma2Config,
    tensors: HashMap<String, Vec<f32>>,
}

impl Reference {
    pub(super) fn load(
        file: &mut SafetensorsFile,
        cfg: &EmbeddingGemma2Config,
    ) -> Result<Self, InferenceError> {
        let prefix = detect_prefix(file, cfg)?;
        let tensors = synth_tensors(cfg, "", 0)
            .into_iter()
            .map(|(name, shape, _)| {
                let mut bits = vec![0; shape.iter().product()];
                load_bf16_tensor(file, &format!("{prefix}{name}"), &shape, 0, &mut bits)?;
                Ok((name, bits.into_iter().map(bf16_bits_to_f32).collect()))
            })
            .collect::<Result<_, InferenceError>>()?;
        Ok(Self {
            cfg: cfg.clone(),
            tensors,
        })
    }

    fn w(&self, name: &str) -> &[f32] {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("fixture has no tensor {name}"))
    }

    pub(super) fn states(&self, rows: &[f32], stop: &mut dyn FnMut() -> bool) -> Option<Vec<f32>> {
        let states = ref_states_of_rows(self, to64(rows), stop)?;
        Some(states.into_iter().map(|v| v as f32).collect())
    }

    pub(super) fn sums(
        &self,
        rows: &[f32],
        width: usize,
        stop: &mut dyn FnMut() -> bool,
    ) -> Option<Vec<f32>> {
        let mut sums = row_sums(&self.states(rows, stop)?, self.cfg.embedding_dim);
        sums.truncate(width);
        Some(sums)
    }
}

struct Fixture {
    reference: Reference,
    model: EmbeddingGemma2Model,
    /// The model reads word rows from here.
    _directory: tempfile::TempDir,
}

impl std::ops::Deref for Fixture {
    type Target = Reference;

    fn deref(&self) -> &Reference {
        &self.reference
    }
}

fn fixture() -> Fixture {
    let cfg = tiny_cfg();
    let list = synth_tensors(&cfg, PREFIX, 7);
    fixture_from(cfg, list)
}

fn fixture_from(cfg: EmbeddingGemma2Config, list: Vec<NamedTensor>) -> Fixture {
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("model.safetensors");
    std::fs::write(&path, safetensors_bytes(&list, &[])).expect("writes");
    let model = model_from_path(&path, &cfg).expect("synthetic checkpoint loads");
    let tensors = list
        .into_iter()
        .map(|(name, _, values)| (name[PREFIX.len()..].to_string(), values))
        .collect();
    Fixture {
        reference: Reference { cfg, tensors },
        model,
        _directory: directory,
    }
}

/// A model over the text tower of a checkpoint file, loaded as
/// [`EmbeddingGemma2Model::from_model_dir`] does.
fn model_from_path(
    path: &Path,
    cfg: &EmbeddingGemma2Config,
) -> Result<EmbeddingGemma2Model, InferenceError> {
    let checkpoint = Arc::new(Checkpoint::open(path)?);
    let mut file = checkpoint.parse()?;
    EmbeddingGemma2Model::from_checkpoint(cfg.clone(), checkpoint, &mut file)
}

// ---------------------------------------------------------------------------
// Scalar reference (f64)
// ---------------------------------------------------------------------------

const EPS: f64 = 1e-6;

/// `x [rows, inn] * w[out, inn]^T`.
fn lin(x: &[f64], rows: usize, inn: usize, w: &[f32], out: usize) -> Vec<f64> {
    assert_eq!(x.len(), rows * inn);
    assert_eq!(w.len(), out * inn);
    let mut y = vec![0.0; rows * out];
    for r in 0..rows {
        for o in 0..out {
            let mut s = 0.0;
            for i in 0..inn {
                s += x[r * inn + i] * f64::from(w[o * inn + i]);
            }
            y[r * out + o] = s;
        }
    }
    y
}

/// `x * (mean(x^2) + eps)^-0.5 * weight`, with the weight used as given.
fn rms(x: &[f64], weight: Option<&[f32]>) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = (mean_sq + EPS).powf(-0.5);
    x.iter()
        .enumerate()
        .map(|(i, v)| v * inv * weight.map_or(1.0, |w| f64::from(w[i])))
        .collect()
}

fn rms_rows(x: &[f64], width: usize, weight: Option<&[f32]>) -> Vec<f64> {
    x.chunks(width).flat_map(|row| rms(row, weight)).collect()
}

fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// `x * cos + rotate_half(x) * sin` for one head vector at position `pos`.
fn rope(x: &mut [f64], pos: usize, theta: f64) {
    let hd = x.len();
    let half = hd / 2;
    let original = x.to_vec();
    for i in 0..half {
        let angle = pos as f64 * theta.powf(-(2.0 * i as f64) / hd as f64);
        let (s, c) = angle.sin_cos();
        // rotate_half(x) = cat(-x[half..], x[..half])
        x[i] = original[i] * c - original[half + i] * s;
        x[half + i] = original[half + i] * c + original[i] * s;
    }
}

fn to64(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

/// Per-layer signal for every layer, laid out `[t, layers, per_layer]` as the reference reshapes it.
fn ref_ple(fx: &Reference, emb: &[f64], t: usize) -> Vec<f64> {
    let cfg = &fx.cfg;
    let (hidden, p, nl) = (
        cfg.hidden_size,
        cfg.hidden_size_per_layer_input,
        cfg.num_hidden_layers,
    );
    let mut proj = lin(
        emb,
        t,
        hidden,
        fx.w("ple.per_layer_model_projection.weight"),
        nl * p,
    );
    for v in proj.iter_mut() {
        *v *= (hidden as f64).powf(-0.5);
    }
    rms_rows(&proj, p, Some(fx.w("ple.per_layer_projection_norm.weight")))
}

fn layer_signal(fx: &Reference, ple: &[f64], t: usize, l: usize) -> Vec<f64> {
    let (p, nl) = (fx.cfg.hidden_size_per_layer_input, fx.cfg.num_hidden_layers);
    (0..t)
        .flat_map(|r| ple[(r * nl + l) * p..(r * nl + l) * p + p].to_vec())
        .collect()
}

/// One encoder layer on `h [t, hidden]` with this layer's per-layer signal `pli [t, per_layer]`.
fn ref_layer(fx: &Reference, l: usize, h: &[f64], pli: &[f64]) -> Vec<f64> {
    let cfg = &fx.cfg;
    let hidden = cfg.hidden_size;
    let p = cfg.hidden_size_per_layer_input;
    let heads = cfg.num_attention_heads;
    let shape = cfg.layer_shapes[l];
    let (hd, kvh) = (shape.head_dim, shape.num_key_value_heads);
    let t = h.len() / hidden;
    let kind = cfg.layer_types[l];
    let theta = match kind {
        EmbeddingGemma2LayerKind::Sliding => cfg.rope_theta_sliding,
        EmbeddingGemma2LayerKind::Full => cfg.rope_theta_full,
    };
    let g = |n: &str| fx.w(&format!("layers.{l}.{n}"));

    // Attention.
    let x = rms_rows(h, hidden, Some(g("input_layernorm.weight")));
    let q = lin(&x, t, hidden, g("self_attn.q_proj.weight"), heads * hd);
    let k = lin(&x, t, hidden, g("self_attn.k_proj.weight"), kvh * hd);
    let v = lin(&x, t, hidden, g("self_attn.v_proj.weight"), kvh * hd);
    let mut qn = vec![0.0; q.len()];
    let mut kn = vec![0.0; k.len()];
    let mut vn = vec![0.0; v.len()];
    for r in 0..t {
        for hh in 0..heads {
            let b = (r * heads + hh) * hd;
            let mut head = rms(&q[b..b + hd], Some(g("self_attn.q_norm.weight")));
            rope(&mut head, r, theta);
            qn[b..b + hd].copy_from_slice(&head);
        }
        for hh in 0..kvh {
            let b = (r * kvh + hh) * hd;
            let mut head = rms(&k[b..b + hd], Some(g("self_attn.k_norm.weight")));
            rope(&mut head, r, theta);
            kn[b..b + hd].copy_from_slice(&head);
            vn[b..b + hd].copy_from_slice(&rms(&v[b..b + hd], None));
        }
    }
    let mut ctx = vec![0.0; t * heads * hd];
    for hh in 0..heads {
        let kv = hh / (heads / kvh);
        for i in 0..t {
            let mut js = Vec::new();
            let mut scores = Vec::new();
            for j in 0..t {
                let allowed = match kind {
                    EmbeddingGemma2LayerKind::Full => true,
                    EmbeddingGemma2LayerKind::Sliding => {
                        (i as i64 - j as i64).abs() <= cfg.sliding_window as i64
                    }
                };
                if allowed {
                    let qb = (i * heads + hh) * hd;
                    let kb = (j * kvh + kv) * hd;
                    let dot: f64 = (0..hd).map(|d| qn[qb + d] * kn[kb + d]).sum();
                    js.push(j);
                    scores.push(dot);
                }
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for (&j, e) in js.iter().zip(&exps) {
                let vb = (j * kvh + kv) * hd;
                for d in 0..hd {
                    ctx[(i * heads + hh) * hd + d] += e / sum * vn[vb + d];
                }
            }
        }
    }
    let attn = lin(&ctx, t, heads * hd, g("self_attn.o_proj.weight"), hidden);
    let attn = rms_rows(&attn, hidden, Some(g("post_attention_layernorm.weight")));
    let h1: Vec<f64> = h.iter().zip(&attn).map(|(a, b)| a + b).collect();

    // Feed-forward.
    let x = rms_rows(&h1, hidden, Some(g("pre_feedforward_layernorm.weight")));
    let ff = cfg.intermediate_size;
    let gate = lin(&x, t, hidden, g("mlp.gate_proj.weight"), ff);
    let up = lin(&x, t, hidden, g("mlp.up_proj.weight"), ff);
    let act: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(a, b)| gelu_tanh(*a) * b)
        .collect();
    let mlp = lin(&act, t, ff, g("mlp.down_proj.weight"), hidden);
    let mlp = rms_rows(&mlp, hidden, Some(g("post_feedforward_layernorm.weight")));
    let h2: Vec<f64> = h1.iter().zip(&mlp).map(|(a, b)| a + b).collect();

    // Per-layer input block, then the layer scalar.
    let gate = lin(
        &h2,
        t,
        hidden,
        g("ple_block.per_layer_input_gate.weight"),
        p,
    );
    let gated: Vec<f64> = gate
        .iter()
        .zip(pli)
        .map(|(a, b)| gelu_tanh(*a) * b)
        .collect();
    let back = lin(
        &gated,
        t,
        p,
        g("ple_block.per_layer_projection.weight"),
        hidden,
    );
    let back = rms_rows(
        &back,
        hidden,
        Some(g("ple_block.post_per_layer_input_norm.weight")),
    );
    let scalar = f64::from(g("layer_scalar")[0]);
    h2.iter()
        .zip(&back)
        .map(|(a, b)| (a + b) * scalar)
        .collect()
}

fn ref_embeddings(fx: &Reference, ids: &[u32]) -> Vec<f64> {
    let hidden = fx.cfg.hidden_size;
    let table = fx.w("embed_tokens.weight");
    let scale = (hidden as f64).sqrt();
    ids.iter()
        .flat_map(|&id| {
            table[id as usize * hidden..(id as usize + 1) * hidden]
                .iter()
                .map(move |&v| f64::from(v) * scale)
        })
        .collect()
}

/// Per-token states `[t, embedding_dim]`.
fn ref_states(fx: &Reference, ids: &[u32]) -> Vec<f64> {
    ref_states_of_rows(fx, ref_embeddings(fx, ids), &mut || false).expect("never stopped")
}

fn ref_states_of_rows(
    fx: &Reference,
    emb: Vec<f64>,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Vec<f64>> {
    let cfg = &fx.cfg;
    let t = emb.len() / cfg.hidden_size;
    let ple = ref_ple(fx, &emb, t);
    let mut h = emb;
    for l in 0..cfg.num_hidden_layers {
        if stop() {
            return None;
        }
        let pli = layer_signal(fx, &ple, t, l);
        h = ref_layer(fx, l, &h, &pli);
    }
    let h = rms_rows(&h, cfg.hidden_size, Some(fx.w("norm.weight")));
    Some(lin(
        &h,
        t,
        cfg.hidden_size,
        fx.w("embedding_projection.weight"),
        cfg.embedding_dim,
    ))
}

/// Mean over tokens, the leading `dim` entries, then L2.
fn ref_embedding(states: &[f64], dim_full: usize, dim: usize) -> Vec<f64> {
    let t = states.len() / dim_full;
    let mut mean = vec![0.0; dim_full];
    for row in states.chunks(dim_full) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v / t as f64;
        }
    }
    mean.truncate(dim);
    let norm = mean.iter().map(|v| v * v).sum::<f64>().sqrt();
    mean.iter().map(|v| v / norm).collect()
}

fn max_diff(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0.0, f64::max)
}

fn max_diff32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

// ---------------------------------------------------------------------------
// The whole model over the f64 layers
// ---------------------------------------------------------------------------

#[test]
fn whole_model_matches_scalar_reference() {
    let fx = fixture();
    let states = fx.model.token_states(&IDS).expect("forward runs");
    let want = ref_states(&fx, &IDS);
    let diff = max_diff(&states, &want);
    assert!(
        diff < 1e-5,
        "token states differ from the scalar reference by {diff}"
    );

    for dim in [10, 8, 5] {
        let got = fx.model.encode_ids(&IDS, Some(dim)).expect("encode runs");
        let want = ref_embedding(&want, fx.cfg.embedding_dim, dim);
        let diff = max_diff(&got, &want);
        assert!(
            diff < 1e-5,
            "embedding at {dim} differs from the reference by {diff}"
        );
    }
}

// ---------------------------------------------------------------------------
// Attention of the vision tower
// ---------------------------------------------------------------------------

/// Naive masked attention in f64 over `[seq, heads, hd]` inputs.
fn naive_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kvh: usize,
    hd: usize,
    window: Option<usize>,
) -> Vec<f64> {
    let mut out = vec![0.0; seq * heads * hd];
    for hh in 0..heads {
        let kv = hh / (heads / kvh);
        for i in 0..seq {
            let allowed: Vec<usize> = (0..seq)
                .filter(|&j| window.is_none_or(|w| i.abs_diff(j) <= w))
                .collect();
            let scores: Vec<f64> = allowed
                .iter()
                .map(|&j| {
                    (0..hd)
                        .map(|d| {
                            f64::from(q[(i * heads + hh) * hd + d])
                                * f64::from(k[(j * kvh + kv) * hd + d])
                        })
                        .sum()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for (&j, e) in allowed.iter().zip(&exps) {
                for d in 0..hd {
                    out[(i * heads + hh) * hd + d] +=
                        e / sum * f64::from(v[(j * kvh + kv) * hd + d]);
                }
            }
        }
    }
    out
}

#[test]
fn attention_kernel_matches_naive_across_tile_edges_and_windows() {
    // 300 positions span three query tiles, so tile boundaries fall inside every window below.
    let (seq, heads, kvh, hd) = (300, 4, 2, 8);
    let q = rand_vec(seq * heads * hd, 1, 1.0);
    let k = rand_vec(seq * kvh * hd, 2, 1.0);
    let v = rand_vec(seq * kvh * hd, 3, 1.0);
    for window in [
        None,
        Some(0),
        Some(1),
        Some(50),
        Some(127),
        Some(128),
        Some(400),
    ] {
        let got = bidirectional_attention(&q, &k, &v, seq, heads, kvh, hd, window);
        let want = naive_attention(&q, &k, &v, seq, heads, kvh, hd, window);
        let diff = max_diff(&got, &want);
        assert!(
            diff < 1e-5,
            "window {window:?}: differs from naive by {diff}"
        );
    }
}

// ---------------------------------------------------------------------------
// Pooling, truncation, limits
// ---------------------------------------------------------------------------

#[test]
fn pooling_covers_every_token_including_the_prompt() {
    let fx = fixture();
    let dim = fx.cfg.embedding_dim;
    let states = to64(&fx.model.token_states(&IDS).expect("forward runs"));
    let all = ref_embedding(&states, dim, dim);
    let got = fx.model.encode_ids(&IDS, None).expect("encode runs");
    assert!(max_diff(&got, &all) < 1e-5);

    // Dropping the first three tokens (a stand-in for a task prompt) must change the result.
    let without_prompt = ref_embedding(&states[3 * dim..], dim, dim);
    assert!(
        max_diff(&got, &without_prompt) > 1e-3,
        "the leading tokens must contribute to the pooled embedding"
    );
}

#[test]
fn gemma_and_ordered_l2_match_on_the_measured_inputs() {
    fn compare(case: &str, input: &[f32]) {
        let mut native = input.to_vec();
        let mut ordered = input.to_vec();
        l2_normalize(&mut native).unwrap();
        lattice_compute::pool::l2_normalize_ordered(&mut ordered).unwrap();
        for (i, (&a, b)) in native.iter().zip(ordered).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{case} d={} index {i}: Gemma {a:?}, ordered {b:?}",
                input.len()
            );
        }
    }

    compare("golden", &[1.0, 3.0, -0.0]);
    let dense: [f32; 384] = std::array::from_fn(|i| ((1543 * i + 97) % 8191) as f32 - 4095.0);
    compare("golden", &dense);
    let sparse: [f32; 1024] = std::array::from_fn(|i| match i {
        0 => 8.0,
        1 => 1.0 / 512.0,
        _ => ((73 * i % 509) as f32 - 254.0) / 4_294_967_296.0,
    });
    compare("golden", &sparse);
    compare("rounding", &[1.0, 3.0, 0.0]);
    compare("overflow", &[f32::MAX, 0.0]);
    let full: [f32; 768] =
        std::array::from_fn(|i| ((257 * i + 51) % 4093) as f32 / 131_072.0 - 0.015625);
    for width in 1..=full.len() {
        compare("prefix", &full[..width]);
    }
}

#[test]
fn gemma_preserves_its_original_f64_kernel_and_orders_only_the_prefix() {
    let model = fixture().model;
    let mut row = vec![0.0; model.cfg.embedding_dim];
    row[..3].copy_from_slice(&[1.0, 3.0, 0.0]);
    let native = model.finish(&row, 1, &[3]).unwrap();
    assert_eq!(native[0][1].to_bits(), 0x3f72dce9);
    row[0] = f32::MAX;
    row[1] = 0.0;
    assert_eq!(model.finish(&row, 1, &[2]).unwrap()[0], [1.0, 0.0]);

    let model = model.with_ordered_l2();
    row[..3].copy_from_slice(&[1.0, 3.0, f32::NAN]);
    let prefix = model.finish(&row, 1, &[2]).unwrap();
    assert_eq!(prefix[0], native[0][..2]);
    let error = model.finish(&row, 1, &[3]).unwrap_err();
    assert!(error.to_string().contains("index 2"));
}

#[test]
fn embeddings_are_unit_length_at_every_width() {
    let fx = fixture();
    for dim in [None, Some(10), Some(8), Some(5), Some(1)] {
        let e = fx.model.encode_ids(&IDS, dim).expect("encode runs");
        assert_eq!(e.len(), dim.unwrap_or(10));
        let norm = e.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "width {dim:?} has norm {norm}");
    }
}

#[test]
fn matryoshka_truncation_is_the_renormalized_prefix() {
    let fx = fixture();
    let full = to64(&fx.model.encode_ids(&IDS, None).expect("encode runs"));
    for dim in [8usize, 5, 3] {
        let got = fx.model.encode_ids(&IDS, Some(dim)).expect("encode runs");
        let prefix = &full[..dim];
        let norm = prefix.iter().map(|v| v * v).sum::<f64>().sqrt();
        let want: Vec<f64> = prefix.iter().map(|v| v / norm).collect();
        assert!(max_diff(&got, &want) < 1e-6, "width {dim}");
        // Without the re-normalization the prefix would be shorter than a unit vector.
        assert!(
            norm < 1.0 - 1e-3,
            "width {dim}: fixture prefix must be strictly shorter"
        );
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    let fx = fixture();
    assert!(matches!(
        fx.model.encode_ids(&[], None),
        Err(InferenceError::InvalidInput(_))
    ));
    assert!(matches!(
        fx.model.encode_ids(&[1, 32], None),
        Err(InferenceError::InvalidInput(_))
    ));
    for dim in [0usize, 11] {
        assert!(matches!(
            fx.model.encode_ids(&IDS, Some(dim)),
            Err(InferenceError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        fx.model.tokenize("x"),
        Err(InferenceError::Tokenizer(_))
    ));
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Loads the text tower of a file with `tensors`, those in `f32_names` stored as F32.
fn load_tower(tensors: &[NamedTensor], f32_names: &[&str]) -> Result<(), InferenceError> {
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("model.safetensors");
    std::fs::write(&path, safetensors_bytes(tensors, f32_names)).expect("writes");
    model_from_path(&path, &tiny_cfg()).map(|_| ())
}

#[test]
fn loader_finds_the_text_tower_under_any_known_prefix() {
    let cfg = tiny_cfg();
    for prefix in ["model.language_model.", "model.", ""] {
        let list = synth_tensors(&cfg, prefix, 7);
        assert!(load_tower(&list, &[]).is_ok(), "prefix {prefix:?}");
    }
    assert!(matches!(
        load_tower(&synth_tensors(&cfg, "elsewhere.", 7), &[]),
        Err(InferenceError::MissingTensor(_))
    ));
}

#[test]
fn loader_rejects_a_missing_tensor_a_wrong_shape_and_a_wrong_dtype() {
    let cfg = tiny_cfg();

    let mut list = synth_tensors(&cfg, PREFIX, 7);
    list.retain(|(n, _, _)| !n.ends_with("layers.2.mlp.up_proj.weight"));
    assert!(matches!(
        load_tower(&list, &[]),
        Err(InferenceError::MissingTensor(_))
    ));

    let mut list = synth_tensors(&cfg, PREFIX, 7);
    for (name, shape, values) in &mut list {
        if name.ends_with("layers.1.self_attn.k_proj.weight") {
            // The full layers use one key/value head of width 8; two would be a Gemma 4 shape.
            *shape = vec![16, 8];
            *values = vec![0.0; 16 * 8];
        }
    }
    assert!(matches!(
        load_tower(&list, &[]),
        Err(InferenceError::ShapeMismatch { .. })
    ));

    let list = synth_tensors(&cfg, PREFIX, 7);
    for name in ["norm.weight", "embed_tokens.weight"] {
        let target = format!("{PREFIX}{name}");
        assert!(matches!(
            load_tower(&list, &[target.as_str()]),
            Err(InferenceError::Inference(message)) if message.contains(name)
        ));
    }
}

#[test]
fn token_table_keeps_the_checkpoint_bf16_bits() {
    let fx = fixture();
    let values = fx.w("embed_tokens.weight");
    let all: Vec<u32> = (0..fx.cfg.vocab_size as u32).collect();
    let mut rows = vec![0.0; values.len()];
    let mut input = fx.model.word_rows(&all).unwrap();
    input.scale = 1.0;
    assert!(
        input
            .gather(&mut [], |_, _| panic!("empty buffer"))
            .is_err()
    );
    input.gather(&mut rows, |_, _| {}).expect("every row");
    let ids: Vec<_> = all.iter().copied().cycle().take(35).collect();
    let expected = fx.model.scaled_embeddings(&ids).unwrap();
    for n in [1, 3, 8, 17, 36] {
        let mut buf = vec![f32::NAN; n * fx.cfg.hidden_size];
        let mut got = Vec::new();
        fx.model
            .word_rows(&ids)
            .unwrap()
            .gather(&mut buf, |at, part| {
                assert_eq!(at, got.len());
                got.extend(part.iter().map(|x| x.to_bits()));
            })
            .unwrap();
        assert!(got.iter().copied().eq(expected.iter().map(|x| x.to_bits())));
    }
    for (index, (row, value)) in rows.iter().zip(values).enumerate() {
        assert_eq!(row.to_bits(), value.to_bits(), "entry {index}");
    }
}

#[cfg(unix)]
#[test]
fn a_replaced_file_keeps_serving_and_a_changed_one_is_refused() {
    use std::os::unix::fs::FileExt;

    let fx = fixture();
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("model.safetensors");
    let bytes = safetensors_bytes(&synth_tensors(&fx.cfg, PREFIX, 7), &[]);
    std::fs::write(&path, &bytes).expect("writes");
    let model = model_from_path(&path, &fx.cfg).expect("loads");
    // A new file under the same name is another file; the open one still has the old rows.
    std::fs::remove_file(&path).expect("removes");
    std::fs::write(&path, b"another file").expect("writes");
    assert_eq!(
        model.encode_ids(&IDS, None).expect("the open file"),
        fx.model.encode_ids(&IDS, None).expect("its twin")
    );

    std::fs::write(&path, &bytes).expect("writes");
    let served = model_from_path(&path, &fx.cfg).expect("loads");
    served.encode_ids(&IDS, None).expect("unchanged file");
    let fresh = model_from_path(&path, &fx.cfg).expect("loads");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .expect("opens");
    let last = bytes.len() as u64 - 1;
    file.write_all_at(&bytes[bytes.len() - 1..], last)
        .expect("writes one byte");
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
    file.set_modified(later).expect("sets the time");
    for model in [&served, &fresh] {
        assert!(matches!(
            model.encode_ids(&IDS, None),
            Err(InferenceError::InvalidSafetensors(message)) if message.contains("was changed after")
        ));
    }

    let model = model_from_path(&path, &fx.cfg).expect("loads the changed file");
    file.set_len(last).expect("cuts the file");
    file.set_modified(later).expect("keeps the time");
    assert!(model.encode_ids(&IDS, None).is_err());
}

#[test]
fn a_file_with_a_non_finite_word_value_is_refused() {
    let mut list = synth_tensors(&tiny_cfg(), PREFIX, 7);
    list[0].2[100] = f32::INFINITY;
    assert!(matches!(
        load_tower(&list, &[]),
        Err(InferenceError::InvalidSafetensors(message)) if message.contains("embed_tokens.weight")
    ));
}

// ---------------------------------------------------------------------------
// Task prompts
// ---------------------------------------------------------------------------

#[test]
fn task_prefixes_match_the_published_prompts() {
    use EmbeddingGemma2Task::*;
    let expected = [
        (Query, "task: search result | query: "),
        (Document, "title: none | text: "),
        (CodeRetrieval, "task: code retrieval | query: "),
        (SentenceSimilarity, "task: sentence similarity | query: "),
        (Classification, "task: classification | query: "),
        (Clustering, "task: clustering | query: "),
        (QuestionAnswering, "task: question answering | query: "),
        (FactChecking, "task: fact checking | query: "),
    ];
    for (task, prefix) in expected {
        assert_eq!(task.prefix(), prefix);
        assert_eq!(task.format("hello"), format!("{prefix}hello"));
    }
    assert_eq!(
        format_titled_document("Rust", "A language."),
        "title: Rust | text: A language."
    );
}

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

/// A tokenizer.json in the Gemma shape with eleven entries: the five specials, `a b c d`, the
/// space marker, and one merge (`a` + `b`).
const TINY_TOKENIZER: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 4, "content": "<mask>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [{"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {}
  },
  "decoder": {"type": "Sequence", "decoders": [
    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
    {"type": "ByteFallback"},
    {"type": "Fuse"}
  ]},
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": true,
    "byte_fallback": true,
    "ignore_merges": false,
    "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<mask>": 4,
              "a": 5, "b": 6, "c": 7, "d": 8, "\u2581": 9, "ab": 10},
    "merges": [["a", "b"]]
  }
}"#;

const A: u32 = 5;
const C: u32 = 7;
const AB: u32 = 10;

fn fixture_with_tokenizer() -> Fixture {
    let mut fx = fixture();
    fx.model.tokenizer = Some(
        TextTokenizer::from_tokenizer_json_str(
            TINY_TOKENIZER,
            fx.cfg.bos_token_id,
            fx.cfg.eos_token_id,
        )
        .expect("tiny tokenizer loads"),
    );
    fx
}

#[test]
fn text_encode_ignores_absent_and_poisoned_vision() {
    let expected = fixture_with_tokenizer()
        .model
        .encode("a b c", None)
        .unwrap();
    let cfg = tiny_cfg();
    let text_config: serde_json::Value = serde_json::from_str(TINY_CONFIG).unwrap();
    let config = serde_json::json!({
        "text_config": text_config,
        "vision_config": {"not_a_valid_vision_configuration": true}
    });
    for poisoned in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let mut tensors = synth_tensors(&cfg, PREFIX, 7);
        let poison = "vision_tower.patch_embedder.input_proj.weight";
        if poisoned {
            tensors.push((poison.into(), vec![1], vec![f32::from_bits(0x7fc0_0000)]));
        }
        let bytes = safetensors_bytes(&tensors, &[]);
        let proof = SafetensorsFile::from_bytes(bytes.clone()).unwrap();
        if poisoned {
            assert!(
                matches!(proof.get_f32_tensor(poison), Err(InferenceError::InvalidSafetensors(message)) if message.contains(poison))
            );
        } else {
            assert!(!proof.has_tensor(poison));
        }
        std::fs::write(directory.path().join("config.json"), config.to_string()).unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), TINY_TOKENIZER).unwrap();
        std::fs::write(directory.path().join("model.safetensors"), bytes).unwrap();
        let model = EmbeddingGemma2Model::from_model_dir(directory.path()).unwrap();
        assert!(!model.vision.is_loaded());
        assert_eq!(model.encode("a b c", None).unwrap(), expected);
        assert!(!model.vision.is_loaded());
        assert!(model.vision_weights().is_err());
        assert!(!model.vision.is_loaded());
    }
}

#[test]
fn every_input_is_wrapped_in_the_beginning_and_end_tokens() {
    let fx = fixture_with_tokenizer();
    assert_eq!((fx.cfg.bos_token_id, fx.cfg.eos_token_id), (2, 1));
    assert_eq!(fx.model.tokenize("abc").unwrap(), vec![2, AB, C, 1]);
    assert_eq!(fx.model.tokenize("a").unwrap(), vec![2, A, 1]);
    assert_eq!(fx.model.tokenize("").unwrap(), vec![2, 1]);
}

#[test]
fn pooling_covers_the_beginning_and_end_tokens() {
    let fx = fixture_with_tokenizer();
    let got = fx.model.encode("abc", None).expect("encode runs");
    let wrapped = fx
        .model
        .encode_ids(&[2, AB, C, 1], None)
        .expect("encode runs");
    assert_eq!(got, wrapped);
    let bare = fx.model.encode_ids(&[AB, C], None).expect("encode runs");
    assert!(
        max_diff32(&got, &bare) > 1e-3,
        "the wrapping tokens must contribute to the pooled embedding"
    );
}

#[test]
fn token_counts_are_exact_one_under_at_and_one_over_the_limit() {
    // Every "a" is one token, so a text of n letters is n + 2 tokens with the wrapping pair.
    let limited = fixture_with_tokenizer()
        .model
        .with_max_tokens(Some(5))
        .expect("limit of 5 is valid");
    let cases: [(usize, usize, usize); 4] = [(2, 4, 4), (3, 5, 5), (4, 6, 5), (20, 22, 5)];
    for (letters, before, embedded) in cases {
        let text = "a".repeat(letters);
        let (ids, counts) = limited.tokenize_with_counts(&text).expect("tokenizes");
        assert_eq!(
            (counts.before_truncation, counts.embedded),
            (before, embedded),
            "{letters} letters"
        );
        assert_eq!(ids.len(), counts.embedded);
        assert_eq!(ids, limited.tokenize(&text).unwrap(), "{letters} letters");
    }

    let fx = fixture_with_tokenizer();
    let limit = EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS;
    let at_the_limit = [(limit - 1, limit - 1), (limit, limit), (limit + 1, limit)];
    for (model_visible, embedded) in at_the_limit {
        let text = "a".repeat(model_visible - 2);
        let (ids, counts) = fx.model.tokenize_with_counts(&text).expect("tokenizes");
        assert_eq!(counts.before_truncation, model_visible);
        assert_eq!(counts.embedded, embedded);
        assert_eq!(ids, fx.model.tokenize(&text).unwrap());
        assert_eq!((ids.first(), ids.last()), (Some(&2), Some(&1)));
    }

    // No limit: nothing is cut, and both counts agree.
    let unlimited = fixture_with_tokenizer()
        .model
        .with_max_tokens(None)
        .expect("no limit is valid");
    let (_, counts) = unlimited
        .tokenize_with_counts(&"a".repeat(limit + 100))
        .expect("tokenizes");
    assert_eq!(counts.before_truncation, limit + 102);
    assert_eq!(counts.embedded, counts.before_truncation);

    // A model built without a tokenizer reports the same error as `tokenize`.
    assert!(matches!(
        fixture().model.tokenize_with_counts("a"),
        Err(InferenceError::Tokenizer(_))
    ));
}

#[test]
fn the_token_limit_keeps_both_wrapping_tokens_and_cuts_the_text() {
    let text = "a".repeat(20);
    let fx = fixture_with_tokenizer();

    let five = fixture_with_tokenizer()
        .model
        .with_max_tokens(Some(5))
        .expect("limit of 5 is valid");
    assert_eq!(five.tokenize(&text).unwrap(), vec![2, A, A, A, 1]);
    let two = fixture_with_tokenizer()
        .model
        .with_max_tokens(Some(2))
        .expect("limit of 2 is valid");
    assert_eq!(two.tokenize(&text).unwrap(), vec![2, 1]);
    // A text that already fits is untouched.
    assert_eq!(five.tokenize("ab").unwrap(), vec![2, AB, 1]);

    for n in [0usize, 1] {
        assert!(matches!(
            fixture_with_tokenizer().model.with_max_tokens(Some(n)),
            Err(InferenceError::InvalidInput(_))
        ));
    }

    // Default: the limit counts the wrapping tokens and truncates instead of failing.
    let long = "a".repeat(EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS + 100);
    let capped = fx
        .model
        .tokenize(&long)
        .expect("over-long text is truncated");
    assert_eq!(capped.len(), EMBEDDINGGEMMA2_DEFAULT_MAX_TOKENS);
    assert_eq!((capped.first(), capped.last()), (Some(&2), Some(&1)));

    // No limit: every token is kept.
    let unlimited = fx
        .model
        .with_max_tokens(None)
        .expect("no limit is valid")
        .tokenize(&long)
        .expect("tokenizes");
    assert_eq!(unlimited.len(), long.len() + 2);
}

// ---------------------------------------------------------------------------
// Multimodal parts: layout, injection, per-layer signal, cancellation, errors.
// ---------------------------------------------------------------------------

const IMAGE_TOKEN: u32 = 9;
const BOI_TOKEN: u32 = 10;
const EOI_TOKEN: u32 = 11;

fn fixture_with_image_parts() -> Fixture {
    let mut fx = fixture_with_tokenizer();
    fx.model.image_parts = Some(ImagePartsConfig {
        image_token_id: IMAGE_TOKEN,
        boi_token_id: BOI_TOKEN,
        eoi_token_id: EOI_TOKEN,
    });
    fx.model.vision = crate::vision::tiny_test_loader();
    fx
}

fn tiny_rgb8(side: usize, value: u8) -> EmbeddingGemma2Rgb8Image {
    EmbeddingGemma2Rgb8Image::new(side, side, vec![value; side * side * 3]).unwrap()
}

#[test]
fn text_only_parts_reproduce_encode_ids_at_widths() {
    let fx = fixture_with_tokenizer();
    let widths = [8usize, 4, 2];
    let mut cancelled = || false;
    let encoding = fx
        .model
        .encode_parts_at_widths(
            &[EmbeddingGemma2Part::Text("abc".into())],
            &widths,
            &mut cancelled,
        )
        .expect("text parts run");
    assert_eq!(encoding.input_ids, fx.model.tokenize("abc").unwrap());
    let direct = fx
        .model
        .encode_ids_at_widths(&encoding.input_ids, &widths)
        .expect("direct encode runs");
    assert_eq!(encoding.embeddings, direct);
    assert!(encoding.image_rows.is_empty());
    assert!(encoding.image_stages.is_empty());
    assert_eq!(encoding.counts.image_rows, 0);
    assert_eq!(encoding.counts.sequence_length, encoding.input_ids.len());
}

#[test]
fn only_image_slots_replace_text_even_when_the_ids_match() {
    let mut fx = fixture_with_image_parts();
    fx.model.image_parts.as_mut().unwrap().image_token_id = A;
    let widths = [8, 4];
    let parts = [
        EmbeddingGemma2Part::Text("a".into()),
        EmbeddingGemma2Part::Image(tiny_rgb8(48, 200)),
        EmbeddingGemma2Part::Text("a".into()),
    ];
    let text = fx
        .model
        .encode_parts_at_widths(&parts[..1], &widths, &mut || false)
        .unwrap();
    assert_eq!(text.input_ids, [2, A, 1]);
    let direct = fx
        .model
        .encode_ids_at_widths(&text.input_ids, &widths)
        .unwrap();
    assert_eq!(
        text.embeddings, direct,
        "text id must keep its own embedding"
    );

    let mixed = fx
        .model
        .encode_parts_at_widths(&parts, &widths, &mut || false)
        .unwrap();
    let soft = mixed.counts.image_rows;
    assert!(soft > 0);
    assert_eq!(&mixed.input_ids[..3], &[2, A, BOI_TOKEN]);
    assert!(mixed.input_ids[3..3 + soft].iter().all(|&id| id == A));
    assert_eq!(&mixed.input_ids[3 + soft..], &[EOI_TOKEN, A, 1]);

    fx.model.image_parts.as_mut().unwrap().image_token_id = u32::MAX;
    let distinct = fx
        .model
        .encode_parts_at_widths(&parts, &widths, &mut || false)
        .unwrap();
    assert_eq!(mixed.embeddings, distinct.embeddings);
    assert!(fx.model.combine_rows(&[u32::MAX], &[], &[]).is_err());
}

#[test]
fn image_rows_land_in_the_marker_slots_without_a_text_scale() {
    let fx = fixture_with_image_parts();
    let widths = [8usize];
    let mut cancelled = || false;
    let encoding = fx
        .model
        .encode_parts_at_widths(
            &[
                EmbeddingGemma2Part::Text("a".into()),
                EmbeddingGemma2Part::Image(tiny_rgb8(48, 200)),
                EmbeddingGemma2Part::Text("b".into()),
            ],
            &widths,
            &mut cancelled,
        )
        .expect("mixed parts run");

    let ids = &encoding.input_ids;
    let hidden = fx.cfg.hidden_size;
    assert_eq!(ids[0], fx.cfg.bos_token_id);
    assert_eq!(*ids.last().unwrap(), fx.cfg.eos_token_id);
    let first_image = ids
        .iter()
        .position(|&id| id == BOI_TOKEN)
        .expect("begin-image marker");
    let first_end = ids
        .iter()
        .position(|&id| id == EOI_TOKEN)
        .expect("end-image marker");
    let soft = encoding.counts.image_rows;
    assert!(soft > 0);
    assert_eq!(first_end, first_image + 1 + soft);
    for id in &ids[first_image + 1..first_end] {
        assert_eq!(*id, IMAGE_TOKEN);
    }

    let slots: Vec<usize> = (first_image + 1..first_end).collect();
    let combined = fx
        .model
        .combine_rows(ids, &slots, &encoding.image_rows)
        .expect("combine rows");
    assert_eq!(combined.len(), ids.len() * hidden);
    for (row, &slot) in slots.iter().enumerate() {
        let source = &encoding.image_rows[row * hidden..(row + 1) * hidden];
        assert_eq!(
            &combined[slot * hidden..(slot + 1) * hidden],
            source,
            "image row {row} must land in marker slot {slot} unscaled"
        );
    }

    for (slot, id) in [(first_image, BOI_TOKEN), (first_end, EOI_TOKEN)] {
        let delimiter = &combined[slot * hidden..(slot + 1) * hidden];
        let table = fx.w("embed_tokens.weight");
        let raw = &table[id as usize * hidden..(id as usize + 1) * hidden];
        for (index, (&gathered, &embedding)) in delimiter.iter().zip(raw).enumerate() {
            assert_eq!(
                gathered,
                embedding * fx.cfg.embed_scale,
                "delimiter {id} lane {index}"
            );
        }
    }
}

#[test]
fn mixed_parts_cancel_at_each_checkpoint() {
    let fx = fixture_with_image_parts();
    let widths = [8usize];
    let parts = [
        EmbeddingGemma2Part::Text("a".into()),
        EmbeddingGemma2Part::Image(tiny_rgb8(48, 10)),
    ];
    let mut expected_checkpoints = [
        "cancelled before embedding preparations",
        "EmbeddingGemma 2 vision: cancelled before the patch embed",
        "EmbeddingGemma 2 vision: cancelled during the vision tower",
        "EmbeddingGemma 2 vision: cancelled during the vision tower",
        "EmbeddingGemma 2 vision: cancelled before pooling",
        "cancelled before assembling the combined sequence",
        "cancelled before the text encoder",
    ]
    .map(str::to_string)
    .to_vec();
    expected_checkpoints.extend(
        (0..fx.cfg.num_hidden_layers).map(|layer| format!("cancelled before text layer {layer}")),
    );
    let mut total_polls = 0usize;
    let mut never = || {
        total_polls += 1;
        false
    };
    fx.model
        .encode_parts_at_widths(&parts, &widths, &mut never)
        .expect("uncancelled run completes");
    assert_eq!(
        total_polls,
        expected_checkpoints.len(),
        "the two-layer vision fixture and every text layer must retain their checkpoints"
    );

    for threshold in 1..=total_polls {
        let mut calls = 0usize;
        let mut cancel_at = || {
            calls += 1;
            calls >= threshold
        };
        let result = fx
            .model
            .encode_parts_at_widths(&parts, &widths, &mut cancel_at);
        assert!(
            matches!(result, Err(InferenceError::Inference(ref message)) if message == &expected_checkpoints[threshold - 1]),
            "threshold {threshold}: {result:?}"
        );
        assert_eq!(calls, threshold, "must stop at checkpoint {threshold}");
    }
}

#[test]
fn image_parts_without_a_layout_return_a_typed_error() {
    let fx = fixture_with_tokenizer();
    assert!(fx.model.image_parts.is_none());
    let mut cancelled = || false;
    let error = fx
        .model
        .encode_parts_at_widths(
            &[EmbeddingGemma2Part::Image(tiny_rgb8(48, 0))],
            &[8],
            &mut cancelled,
        )
        .unwrap_err();
    assert!(
        matches!(error, InferenceError::UnsupportedModel(_)),
        "{error:?}"
    );
}

#[test]
fn empty_part_lists_and_bad_widths_are_rejected() {
    let fx = fixture_with_tokenizer();
    let mut cancelled = || false;
    assert!(matches!(
        fx.model.encode_parts_at_widths(&[], &[8], &mut cancelled),
        Err(InferenceError::InvalidInput(_))
    ));
    assert!(matches!(
        fx.model.encode_parts_at_widths(
            &[EmbeddingGemma2Part::Text("a".into())],
            &[0],
            &mut cancelled
        ),
        Err(InferenceError::InvalidInput(_))
    ));
    assert!(matches!(
        fx.model.encode_parts_at_widths(
            &[EmbeddingGemma2Part::Text("a".into())],
            &[99],
            &mut cancelled
        ),
        Err(InferenceError::InvalidInput(_))
    ));
}

#[test]
fn text_only_parts_never_load_vision_weights() {
    let mut fx = fixture_with_tokenizer();
    fx.model.image_parts = Some(ImagePartsConfig {
        image_token_id: IMAGE_TOKEN,
        boi_token_id: BOI_TOKEN,
        eoi_token_id: EOI_TOKEN,
    });
    // No vision checkpoint: any load returns a typed error, so a text-only call that
    // succeeds proves it never touched the loader.
    assert!(fx.model.vision_weights().is_err());
    let mut cancelled = || false;
    let encoding = fx
        .model
        .encode_parts_at_widths(
            &[EmbeddingGemma2Part::Text("abc".into())],
            &[8],
            &mut cancelled,
        )
        .expect("text-only parts run without the vision loader");
    assert!(encoding.image_stages.is_empty());
    assert_eq!(encoding.counts.valid_patches, 0);
}

#[test]
fn encoder_adapter_embeds_the_ids_it_counts_in_input_order() {
    use crate::encoder::EmbeddingGemma2Encoder;
    use lattice_arch::encoder::{Encoder, Normalization, Pooling};
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    const WIDTH: usize = 4;
    const LIMIT: usize = 4;
    let limited = |fx: Fixture| fx.model.with_max_tokens(Some(LIMIT)).unwrap();
    let model = Arc::new(limited(fixture_with_tokenizer()));
    let reference = limited(fixture_with_tokenizer());
    let encoder = EmbeddingGemma2Encoder::new(Arc::clone(&model), Some(WIDTH)).unwrap();
    assert_eq!(encoder.output_dimension().get(), WIDTH);
    assert_eq!(encoder.identity().output_dimension().get(), WIDTH);
    assert_eq!(encoder.identity().pooling(), Pooling::Mean);
    assert_eq!(encoder.identity().normalization(), Normalization::L2);
    assert!(!encoder.identity().has_pinned_provenance());
    assert_eq!(
        encoder
            .capabilities()
            .max_input_tokens()
            .map(NonZeroUsize::get),
        Some(LIMIT)
    );

    let inputs = ["a b c a b c", "c", "a b"];
    let outputs = encoder.encode_texts(&inputs).unwrap();
    assert_eq!(outputs.len(), inputs.len());
    for (text, output) in inputs.iter().zip(&outputs) {
        let (_, counts) = reference.tokenize_with_counts(text).unwrap();
        assert_eq!(
            output.vector(),
            reference.encode(text, Some(WIDTH)).unwrap(),
            "{text:?}"
        );
        assert_eq!(
            (
                output.usage().before_truncation(),
                output.usage().embedded()
            ),
            (counts.before_truncation, counts.embedded)
        );
    }
    assert!(outputs[0].usage().truncated() > 0, "the first input is cut");
    assert_eq!(outputs[1].usage().truncated(), 0);

    let unlimited = fixture_with_tokenizer()
        .model
        .with_max_tokens(None)
        .unwrap();
    let native = EmbeddingGemma2Encoder::new(Arc::new(unlimited), None).unwrap();
    assert_eq!(native.capabilities().max_input_tokens(), None);
    assert_eq!(native.output_dimension().get(), tiny_cfg().embedding_dim);

    for refused in [0, tiny_cfg().embedding_dim + 1] {
        assert!(matches!(
            EmbeddingGemma2Encoder::new(Arc::clone(&model), Some(refused)),
            Err(InferenceError::InvalidInput(_))
        ));
    }
    let untokenized = EmbeddingGemma2Encoder::new(Arc::new(fixture().model), None).unwrap();
    assert!(matches!(
        untokenized.encode_texts(&["a", "c"]),
        Err(InferenceError::Tokenizer(_))
    ));
}

#[test]
fn reported_directory_load_binds_full_consumed_inputs() {
    use lattice_weights::consumed::{DigestKind, WeightDigestMode};
    use sha2::{Digest, Sha256};

    let cfg = tiny_cfg();
    let original = safetensors_bytes(&synth_tensors(&cfg, PREFIX, 7), &[]);
    let mut changed = original.clone();
    let header_len = u64::from_le_bytes(changed[..8].try_into().unwrap()) as usize;
    changed[8 + header_len] ^= 1;
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    for (dir, weights) in [(first.path(), &original), (second.path(), &changed)] {
        std::fs::write(dir.join("config.json"), TINY_CONFIG).unwrap();
        std::fs::write(dir.join("tokenizer.json"), TINY_TOKENIZER).unwrap();
        std::fs::write(dir.join("model.safetensors"), weights).unwrap();
    }
    let mut requests = Vec::new();
    let model = EmbeddingGemma2Model::from_model_dir_with_full_report(first.path(), &mut |r| {
        requests.push(r)
    })
    .unwrap();
    let report = model.load_report().unwrap();
    let config_digest: [u8; 32] = Sha256::digest(TINY_CONFIG.as_bytes()).into();
    let tokenizer_digest: [u8; 32] = Sha256::digest(TINY_TOKENIZER.as_bytes()).into();
    let weight_digest: [u8; 32] = Sha256::digest(&original).into();
    assert_eq!(report.config().digest(), config_digest);
    assert_eq!(report.tokenizer().digest(), tokenizer_digest);
    assert_eq!(report.weights().mode(), WeightDigestMode::Full);
    assert_eq!(report.weights().file_size(), original.len() as u64);
    assert_eq!(report.weights().content_digest(), Some(weight_digest));
    assert!(
        requests
            .iter()
            .any(|r| r.kind == DigestKind::SafetensorsContent
                && r.logical_identifier == "model.safetensors"
                && r.bytes == original.len() as u64)
    );
    assert!(requests.iter().any(|r| r.kind == DigestKind::ExactBytes
        && r.logical_identifier == "config.json"
        && r.bytes == TINY_CONFIG.len() as u64));
    assert!(requests.iter().any(|r| r.kind == DigestKind::ExactBytes
        && r.logical_identifier == "tokenizer.json"
        && r.bytes == TINY_TOKENIZER.len() as u64));
    let plain = EmbeddingGemma2Model::from_model_dir(first.path()).unwrap();
    assert!(plain.load_report().is_none());
    assert_eq!(
        model.encode("a b c", None).unwrap(),
        plain.encode("a b c", None).unwrap()
    );

    let other =
        EmbeddingGemma2Model::from_model_dir_with_full_report(second.path(), &mut |_| {}).unwrap();
    let other_report = other.load_report().unwrap();
    assert_eq!(
        report.weights().header_bytes(),
        other_report.weights().header_bytes()
    );
    assert_eq!(
        report.weights().file_size(),
        other_report.weights().file_size()
    );
    assert_ne!(
        report.weights().content_digest(),
        other_report.weights().content_digest()
    );
    assert_ne!(
        report.weights().recipe_digest(),
        other_report.weights().recipe_digest()
    );
}

#[test]
fn reported_directory_load_failure_does_not_return_a_model() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = tiny_cfg();
    std::fs::write(dir.path().join("config.json"), TINY_CONFIG).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), "not a tokenizer").unwrap();
    std::fs::write(
        dir.path().join("model.safetensors"),
        safetensors_bytes(&synth_tensors(&cfg, PREFIX, 7), &[]),
    )
    .unwrap();
    let mut requests = Vec::new();
    let result = EmbeddingGemma2Model::from_model_dir_with_full_report(dir.path(), &mut |r| {
        requests.push(r)
    });
    assert!(result.is_err());
    assert!(!requests.is_empty());
}

// ---------------------------------------------------------------------------
// Batches
// ---------------------------------------------------------------------------

fn cycled_ids(len: usize, start: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1 + (start + i * 7) % 31).collect()
}

#[test]
fn a_batch_gives_the_bits_of_one_sequence_at_a_time() {
    let fx = fixture();
    let batch = vec![
        IDS.to_vec(),
        vec![3, 17],
        IDS.iter().rev().copied().collect(),
        vec![9],
        cycled_ids(13, 4),
        cycled_ids(300, 2),
    ];
    for width in [fx.model.dimensions(), 6] {
        let together = fx
            .model
            .encode_ids_batch(&batch, width)
            .expect("batch runs");
        assert_eq!(together.len(), batch.len());
        for (ids, got) in batch.iter().zip(&together) {
            let alone = fx.model.encode_ids(ids, Some(width)).expect("encode runs");
            assert_eq!(got, &alone, "{} tokens", ids.len());
            let want = ref_embedding(&ref_states(&fx, ids), fx.cfg.embedding_dim, width);
            let diff = max_diff(got, &want);
            assert!(diff < 1e-5, "{} tokens differ by {diff}", ids.len());
        }
    }
    assert!(fx.model.encode_ids_batch(&[], 6).expect("empty").is_empty());
    assert!(fx.model.encode_ids_batch(&[IDS.to_vec()], 0).is_err());
    assert!(
        fx.model
            .encode_ids_batch(&[IDS.to_vec(), vec![]], 6)
            .is_err()
    );
}

#[test]
fn external_rows_equal_the_scaled_token_rows_they_replace() {
    let fx = fixture();
    let ids = [3u32, 1, 4, 1, 5];
    let direct = fx.model.encode_ids_at_widths(&ids, &[8, 4]).unwrap();
    let scaled = fx.model.scaled_embeddings(&ids).unwrap();
    let hidden = fx.model.config().hidden_size;
    let rows: Vec<(usize, &[f32])> = [1usize, 3]
        .iter()
        .map(|&p| (p, &scaled[p * hidden..(p + 1) * hidden]))
        .collect();
    // The placeholder ids differ from the originals, so only the rows can restore the result.
    let mut placeholder_ids = ids;
    placeholder_ids[1] = 2;
    placeholder_ids[3] = 2;
    let mut cancelled = || false;
    let via_rows = fx
        .model
        .encode_rows_at_widths(&placeholder_ids, &rows, &[8, 4], &mut cancelled)
        .unwrap();
    for (a, b) in direct.iter().flatten().zip(via_rows.iter().flatten()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn external_rows_reject_bad_positions_and_shapes() {
    let fx = fixture();
    let ids = [3u32, 1, 4];
    let hidden = fx.model.config().hidden_size;
    let row = vec![0.5f32; hidden];
    let short = vec![0.5f32; hidden - 1];
    let nan = vec![f32::NAN; hidden];
    let mut cancelled = || false;
    for rows in [
        vec![(3usize, row.as_slice())],
        vec![(1, short.as_slice())],
        vec![(1, nan.as_slice())],
        vec![(2, row.as_slice()), (1, row.as_slice())],
    ] {
        assert!(
            fx.model
                .encode_rows_at_widths(&ids, &rows, &[8], &mut cancelled)
                .is_err()
        );
    }
}
