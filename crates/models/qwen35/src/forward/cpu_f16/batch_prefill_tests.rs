//! The chunked, layer-major prefill against the token-by-token step it
//! replaced in `prefill_hidden_states_f16`.

use super::super::batch_prefill::{PrefillToken, prefill_hidden_f16};
use super::super::forward_step_f16_hidden;
use super::make_nonzero_f16_cpu_test_model;
use crate::attention::gdn::{GatedDeltaNetState, qwen35_gdn_geometry};
use crate::model::qwen35::{ForwardScratch, KvCache};
use crate::weights::f16_weights::{
    F16, F16FeedForwardWeights, F16ModelWeights, F16MoeLayerWeights, F16MoeRouter,
    F16RoutedExperts, F16SharedExpert,
};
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

/// The nonzero fixture with every feed-forward block replaced by a
/// mixture-of-experts block (four routed experts, two chosen per position,
/// and a shared expert), so the batched path takes its per-position
/// mixture-of-experts arm instead of the dense matrix products.
fn make_moe_f16_cpu_test_model() -> (Qwen35Config, F16ModelWeights, RopeTable) {
    let (mut cfg, mut weights, rope) = make_nonzero_f16_cpu_test_model();
    let hidden = cfg.hidden_size;
    let (num_experts, top_k, inter, shared_inter) = (4, 2, 48, 32);
    cfg.num_experts = Some(num_experts);
    cfg.num_experts_per_tok = Some(top_k);
    cfg.moe_intermediate_size = Some(inter);
    cfg.shared_expert_intermediate_size = Some(shared_inter);

    let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
    let mut draw = |n: usize, scale: f32| -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = (seed >> 40) as f32 / (1u64 << 24) as f32;
                F16::from_f32((unit - 0.5) * scale).0
            })
            .collect()
    };
    for (_, common) in &mut weights.layers {
        let router = F16MoeRouter::new(draw(num_experts * hidden, 1.0), num_experts, top_k, hidden)
            .expect("router");
        let experts = F16RoutedExperts::new(
            draw(num_experts * 2 * inter * hidden, 0.25),
            draw(num_experts * hidden * inter, 0.25),
            num_experts,
            hidden,
            inter,
        )
        .expect("routed experts");
        let shared_expert = F16SharedExpert::new(
            draw(shared_inter * hidden, 0.25),
            draw(shared_inter * hidden, 0.25),
            draw(hidden * shared_inter, 0.25),
            draw(hidden, 0.25),
            hidden,
            shared_inter,
        )
        .expect("shared expert");
        common.ffn = F16FeedForwardWeights::Moe(F16MoeLayerWeights {
            router,
            experts,
            shared_expert,
        });
    }
    (cfg, weights, rope)
}

fn assert_chunk_of_one_is_exact(cfg: &Qwen35Config, weights: &F16ModelWeights, rope: &RopeTable) {
    let inputs = image_inputs(cfg);
    for tokens in [text_tokens(), image_tokens(&inputs)] {
        let want = token_by_token(weights, cfg, rope, &tokens);
        let got = chunked(weights, cfg, rope, &tokens, 1);
        assert_eq!(got.hidden.len(), PROMPT.len() * cfg.hidden_size);
        assert_eq!(bits(&got.hidden), bits(&want.hidden));
        assert_same_state(&got, &want);
    }
}

fn assert_wider_chunks_within_rounding(
    cfg: &Qwen35Config,
    weights: &F16ModelWeights,
    rope: &RopeTable,
) {
    let inputs = image_inputs(cfg);
    for tokens in [text_tokens(), image_tokens(&inputs)] {
        let want = token_by_token(weights, cfg, rope, &tokens);
        let scale = want.hidden.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.1, "fixture hidden states are not trivially small");
        for chunk_tokens in [2, 3, 4, PROMPT.len(), 256] {
            let got = chunked(weights, cfg, rope, &tokens, chunk_tokens);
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

/// A chunk of one position runs every matrix product with one row, so it must
/// reproduce the token step bit for bit: hidden states, recurrent states, and
/// the KV cache.
#[test]
fn chunk_of_one_reproduces_the_token_step_exactly() {
    let (cfg, weights, rope) = make_nonzero_f16_cpu_test_model();
    assert_chunk_of_one_is_exact(&cfg, &weights, &rope);
}

/// The mixture-of-experts arm routes each position through the token step's
/// own expert code, so a chunk of one reproduces the token step bit for bit.
#[test]
fn moe_chunk_of_one_reproduces_the_token_step_exactly() {
    let (cfg, weights, rope) = make_moe_f16_cpu_test_model();
    assert!(cfg.is_moe());
    assert_chunk_of_one_is_exact(&cfg, &weights, &rope);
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
    assert_wider_chunks_within_rounding(&cfg, &weights, &rope);
}

/// Wider chunks through the mixture-of-experts arm, under the same bound as
/// the dense fixture. On macOS the batched rounding on this fixture measured
/// at most `4.8e-7` against a largest hidden magnitude of about `1.07`, about
/// a twentieth of the bound. A mistaken arm that hands every position of a
/// chunk the first position's normalized row moved the hidden states by
/// `1.0e-2` at a chunk of two, about nine hundred times the bound. A chunk of
/// one cannot show that mistake, so this test is needed beside the exact one.
#[test]
fn moe_wider_chunks_match_the_token_step_within_rounding() {
    let (cfg, weights, rope) = make_moe_f16_cpu_test_model();
    assert!(cfg.is_moe());
    assert_wider_chunks_within_rounding(&cfg, &weights, &rope);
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

/// A bad row in the second chunk is refused before the first chunk runs, so
/// the recurrent states and the KV cache stay exactly as they were passed in.
#[test]
fn a_bad_row_in_a_later_chunk_leaves_the_state_untouched() {
    let (cfg, weights, rope) = make_nonzero_f16_cpu_test_model();
    let mut bad = vec![0.0f32; cfg.hidden_size];
    bad[0] = f32::NAN;
    let mut tokens: Vec<PrefillToken<'_>> = text_tokens();
    tokens[6].injected = Some(&bad);
    let (mut states, mut kv) = fresh_state(&cfg);
    let err = prefill_hidden_f16(&weights, &cfg, &rope, &tokens, &mut states, &mut kv, 4)
        .expect_err("a non-finite injected row must be refused");
    assert!(matches!(
        err,
        lattice_inference_core::InferenceError::InvalidInput(_)
    ));
    let (fresh_states, fresh_kv) = fresh_state(&cfg);
    assert_same_state(
        &Prefilled {
            hidden: Vec::new(),
            states,
            kv,
        },
        &Prefilled {
            hidden: Vec::new(),
            states: fresh_states,
            kv: fresh_kv,
        },
    );
}
