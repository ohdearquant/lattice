//! The chunked, layer-major prefill against the token-by-token step it
//! replaced in `prefill_hidden_states_f16`.

use super::super::batch_prefill::{PrefillToken, prefill_hidden_f16};
use super::super::forward_step_f16_hidden;
use super::make_nonzero_f16_cpu_test_model;
use crate::attention::gdn::{GatedDeltaNetState, qwen35_gdn_geometry};
use crate::model::qwen35::{ForwardScratch, KvCache};
use crate::weights::f16_weights::F16ModelWeights;
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::rope::RopeTable;

const PROMPT: [u32; 11] = [5, 17, 99, 3, 42, 64, 7, 120, 1, 88, 11];

struct Prefilled {
    hidden: Vec<f32>,
    states: Vec<GatedDeltaNetState>,
    kv: KvCache,
}

fn fresh_state(cfg: &Qwen35Config) -> (Vec<GatedDeltaNetState>, KvCache) {
    let geometry = qwen35_gdn_geometry(cfg).expect("fixture geometry");
    let states = (0..cfg.num_linear_attention_layers())
        .map(|_| GatedDeltaNetState::from_geometry(&geometry))
        .collect();
    (states, KvCache::new(cfg.num_full_attention_layers()))
}

fn token_by_token(
    weights: &F16ModelWeights,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    tokens: &[PrefillToken<'_>],
) -> Prefilled {
    let (mut states, mut kv) = fresh_state(cfg);
    let mut scratch = ForwardScratch::new();
    let mut hidden = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        forward_step_f16_hidden(
            weights,
            cfg,
            rope,
            token.token_id,
            pos,
            &mut states,
            &mut kv,
            &mut scratch,
            token.injected,
            token.cos_sin,
        )
        .expect("token step");
        hidden.extend_from_slice(&scratch.hidden[..cfg.hidden_size]);
        kv.seq_len += 1;
    }
    Prefilled { hidden, states, kv }
}

fn chunked(
    weights: &F16ModelWeights,
    cfg: &Qwen35Config,
    rope: &RopeTable,
    tokens: &[PrefillToken<'_>],
    chunk_tokens: usize,
) -> Prefilled {
    let (mut states, mut kv) = fresh_state(cfg);
    let hidden = prefill_hidden_f16(
        weights,
        cfg,
        rope,
        tokens,
        &mut states,
        &mut kv,
        chunk_tokens,
    )
    .expect("chunked prefill");
    Prefilled { hidden, states, kv }
}

fn text_tokens() -> Vec<PrefillToken<'static>> {
    PROMPT
        .iter()
        .map(|&token_id| PrefillToken {
            token_id,
            injected: None,
            cos_sin: None,
        })
        .collect()
}

/// Rotary rows and injected embedding rows for an image-shaped prompt: every
/// position carries its own cos/sin row, and positions 2..=5 replace their
/// embedding lookup with a supplied row.
struct ImageInputs {
    cos: Vec<Vec<f32>>,
    sin: Vec<Vec<f32>>,
    rows: Vec<Vec<f32>>,
}

fn image_inputs(cfg: &Qwen35Config) -> ImageInputs {
    let half = cfg.rope_dim() / 2;
    let angle = |pos: usize, i: usize| 0.07 * (pos as f32 + 1.0) * (i as f32 + 1.0);
    let cos = (0..PROMPT.len())
        .map(|pos| (0..half).map(|i| angle(pos, i).cos()).collect())
        .collect();
    let sin = (0..PROMPT.len())
        .map(|pos| (0..half).map(|i| angle(pos, i).sin()).collect())
        .collect();
    let rows = (0..4)
        .map(|r| {
            (0..cfg.hidden_size)
                .map(|i| (((i * 7 + r * 13) % 23) as f32 - 11.0) * 0.02)
                .collect()
        })
        .collect();
    ImageInputs { cos, sin, rows }
}

fn image_tokens(inputs: &ImageInputs) -> Vec<PrefillToken<'_>> {
    PROMPT
        .iter()
        .enumerate()
        .map(|(pos, &token_id)| PrefillToken {
            token_id,
            injected: (2..=5)
                .contains(&pos)
                .then(|| inputs.rows[pos - 2].as_slice()),
            cos_sin: Some((inputs.cos[pos].as_slice(), inputs.sin[pos].as_slice())),
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn assert_same_state(got: &Prefilled, want: &Prefilled) {
    assert_eq!(got.kv.seq_len, want.kv.seq_len);
    assert_eq!(got.states.len(), want.states.len());
    for (g, w) in got.states.iter().zip(&want.states) {
        assert_eq!(bits(&g.s_matrices), bits(&w.s_matrices));
        assert_eq!(bits(&g.conv_buffer), bits(&w.conv_buffer));
    }
    for layer in 0..want.kv.k.len() {
        assert_eq!(bits(&got.kv.k[layer]), bits(&want.kv.k[layer]));
        assert_eq!(bits(&got.kv.v[layer]), bits(&want.kv.v[layer]));
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// A chunk of one position runs every matrix product with one row, so it must
/// reproduce the token step bit for bit: hidden states, recurrent states, and
/// the KV cache.
#[test]
fn chunk_of_one_reproduces_the_token_step_exactly() {
    let (cfg, weights, rope) = make_nonzero_f16_cpu_test_model();
    let inputs = image_inputs(&cfg);
    for tokens in [text_tokens(), image_tokens(&inputs)] {
        let want = token_by_token(&weights, &cfg, &rope, &tokens);
        let got = chunked(&weights, &cfg, &rope, &tokens, 1);
        assert_eq!(got.hidden.len(), PROMPT.len() * cfg.hidden_size);
        assert_eq!(bits(&got.hidden), bits(&want.hidden));
        assert_same_state(&got, &want);
    }
}

/// Wider chunks, including ones that split the prompt unevenly, agree with
/// the token step up to the rounding of the batched matrix products.
///
/// What the batched path guarantees depends on `matmul_bt_f16`. Everything
/// else it does runs one row at a time with the token step's own code, which
/// the chunk-of-one test pins bit for bit. On macOS a product over many rows
/// goes through one Accelerate sgemm call, whose summation order differs from
/// the one-row call, so the result agrees only up to rounding. Elsewhere each
/// row goes through the same dot kernel as a one-row product, so the result
/// is bit-identical and this test asserts that.
///
/// The macOS tolerance is `1e-5` of the largest hidden magnitude, which is
/// about `1.0` for the text prompt and `1.3` for the image one. On this
/// fixture the batched rounding measured at most `3.6e-7` and `9.7e-7`, about
/// a thirteenth of the bound or less, and the smallest gap from a deliberately
/// wrong batched path (a wrong KV length, chunk start or rotary row) measured
/// `6.8e-4`, about fifty times above it.
#[test]
fn wider_chunks_match_the_token_step_within_rounding() {
    let (cfg, weights, rope) = make_nonzero_f16_cpu_test_model();
    let inputs = image_inputs(&cfg);
    for tokens in [text_tokens(), image_tokens(&inputs)] {
        let want = token_by_token(&weights, &cfg, &rope, &tokens);
        let scale = want.hidden.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.1, "fixture hidden states are not trivially small");
        for chunk_tokens in [2, 3, 4, PROMPT.len(), 256] {
            let got = chunked(&weights, &cfg, &rope, &tokens, chunk_tokens);
            let diff = max_abs_diff(&got.hidden, &want.hidden);
            assert!(
                diff <= 1e-5 * scale,
                "chunk {chunk_tokens}: max abs diff {diff} against scale {scale}"
            );
            #[cfg(not(target_os = "macos"))]
            {
                assert_eq!(bits(&got.hidden), bits(&want.hidden));
                assert_same_state(&got, &want);
            }
            assert_eq!(got.kv.seq_len, PROMPT.len());
            for layer in 0..want.kv.k.len() {
                assert_eq!(got.kv.k[layer].len(), want.kv.k[layer].len());
            }
        }
    }
}

#[test]
fn zero_chunk_size_is_refused() {
    let (cfg, weights, rope) = make_nonzero_f16_cpu_test_model();
    let (mut states, mut kv) = fresh_state(&cfg);
    let err = prefill_hidden_f16(
        &weights,
        &cfg,
        &rope,
        &text_tokens(),
        &mut states,
        &mut kv,
        0,
    )
    .expect_err("a chunk size of zero must be refused");
    assert!(matches!(
        err,
        lattice_inference_core::InferenceError::InvalidInput(_)
    ));
}

#[test]
fn a_short_injected_row_is_refused() {
    let (cfg, weights, rope) = make_nonzero_f16_cpu_test_model();
    let short = vec![0.0f32; cfg.hidden_size - 1];
    let mut tokens: Vec<PrefillToken<'_>> = text_tokens();
    tokens[1].injected = Some(&short);
    let (mut states, mut kv) = fresh_state(&cfg);
    let err = prefill_hidden_f16(&weights, &cfg, &rope, &tokens, &mut states, &mut kv, 4)
        .expect_err("an injected row of the wrong length must be refused");
    assert!(matches!(
        err,
        lattice_inference_core::InferenceError::InvalidInput(_)
    ));
}
