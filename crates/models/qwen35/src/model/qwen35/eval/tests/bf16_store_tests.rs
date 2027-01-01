//! The bf16 CPU weight store against the f32 store holding the same values.
//!
//! Both models are built from one seed, and every large matrix of the f32 model is first
//! rounded to a bf16 value, so the two stores hold identical numbers and differ only in how a
//! product reads them. The assertions are a tolerance well below any answer-changing
//! difference; whether the outputs are also bit-identical is printed as an observation.

use super::*;
use crate::model::qwen35::{AttentionWeights, FeedForwardWeights, ModelMatrix};
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;

fn large_matrices(weights: &mut ModelWeights) -> Vec<&mut WeightMatrix> {
    let mut matrices = vec![weights.embed_tokens.owned_mut()];
    if let Some(head) = weights.lm_head.as_mut() {
        matrices.push(head.owned_mut());
    }
    for (attn, common) in &mut weights.layers {
        match attn {
            AttentionWeights::Linear(w) => {
                matrices.extend([&mut w.in_proj_qkv, &mut w.in_proj_z, &mut w.out_proj]);
            }
            AttentionWeights::Full(w) => {
                matrices.extend(
                    [&mut w.q_proj, &mut w.k_proj, &mut w.v_proj, &mut w.o_proj]
                        .map(ModelMatrix::owned_mut),
                );
            }
            AttentionWeights::LinearMapped(_) => unreachable!("the fixture owns its weights"),
        }
        if let FeedForwardWeights::Dense(ffn) = &mut common.ffn {
            matrices.extend(
                [&mut ffn.gate_proj, &mut ffn.up_proj, &mut ffn.down_proj]
                    .map(ModelMatrix::owned_mut),
            );
        }
    }
    matrices
}

/// The f32 model with each large matrix rounded to bf16 values, and its twin holding those
/// matrices as bf16 bits.
pub(super) fn f32_and_bf16_models(seed: u64) -> (Qwen35Model, Qwen35Model) {
    store_models(test_config(), seed)
}

fn store_models(cfg: Qwen35Config, seed: u64) -> (Qwen35Model, Qwen35Model) {
    let mut f32_model = build_model(cfg.clone(), seed);
    let mut bf16_model = build_model(cfg, seed);
    let f32_matrices = large_matrices(&mut f32_model.weights);
    let bf16_matrices = large_matrices(&mut bf16_model.weights);
    assert_eq!(f32_matrices.len(), bf16_matrices.len());
    for (f32_matrix, bf16_matrix) in f32_matrices.into_iter().zip(bf16_matrices) {
        let values = f32_matrix
            .as_f32_mut()
            .expect("the test model is built as f32");
        let bits: Vec<u16> = values
            .iter()
            .map(|value| (value.to_bits() >> 16) as u16)
            .collect();
        for (value, &b) in values.iter_mut().zip(&bits) {
            *value = f32::from_bits(u32::from(b) << 16);
        }
        *bf16_matrix = WeightMatrix::Bf16(bits);
    }
    assert!(bf16_model.weights.embed_tokens.view().is_bf16());
    (f32_model, bf16_model)
}

/// Largest absolute difference, and whether every pair is bit-identical.
fn compare(label: &str, f32_values: &[f32], bf16_values: &[f32]) -> f32 {
    assert_eq!(f32_values.len(), bf16_values.len(), "{label}: lengths");
    let identical = f32_values
        .iter()
        .zip(bf16_values)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let max_diff = f32_values
        .iter()
        .zip(bf16_values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("{label}: max |f32 - bf16| = {max_diff:e}, bit-identical = {identical}");
    max_diff
}

fn scale(values: &[f32]) -> f32 {
    values
        .iter()
        .map(|value| value.abs())
        .fold(1e-6_f32, f32::max)
}

#[test]
fn bf16_store_readout_matches_the_f32_store_on_the_same_values() {
    let (f32_model, bf16_model) = f32_and_bf16_models(0x5eed_0001);
    let tokens = [1_u32, 5, 2, 6, 3, 4, 6, 1, 2];
    let slots = [3, 8];
    let rows = [1_u32, 2, 3, 4, 5];
    let f32_out = f32_model
        .prefill_readout(PrefillInput::TokenIds(&tokens), &slots, &rows)
        .expect("f32 readout");
    let bf16_out = bf16_model
        .prefill_readout(PrefillInput::TokenIds(&tokens), &slots, &rows)
        .expect("bf16 readout");
    for (slot, (a, b)) in f32_out.iter().zip(&bf16_out).enumerate() {
        let diff = compare(&format!("readout slot {slot}"), a, b);
        assert!(diff <= 1e-5 * scale(a), "slot {slot}: {diff:e}");
    }
}

#[test]
fn bf16_store_packed_rows_match_each_row_scored_alone() {
    let (_, bf16_model) = f32_and_bf16_models(0x5eed_0003);
    let state = [1_u32, 5, 2, 6, 3, 4, 6, 1, 2, 3];
    let prompts = [
        [&state[..], &[4]].concat(),
        [&state[..], &[5, 6, 1]].concat(),
        [&state[..], &[2, 2]].concat(),
    ];
    let letters = [1_u32, 2, 3];
    let rows: Vec<(&[u32], &[u32])> = prompts
        .iter()
        .map(|p| (p.as_slice(), &letters[..]))
        .collect();
    let prefix = bf16_model.prefill_scoring_prefix(&state).expect("prefix");
    let packed = bf16_model
        .score_option_rows_after_prefix_with_cancel(&prefix, &rows, &mut || false)
        .expect("packed")
        .expect("not cancelled");
    for (row, ((prompt_ids, letter_ids), scores)) in rows.iter().zip(&packed).enumerate() {
        let alone = bf16_model
            .score_option_letters_after_prefix(&prefix, prompt_ids, letter_ids)
            .expect("alone");
        let diff = compare(&format!("packed row {row}"), &alone.logits, &scores.logits);
        assert!(diff <= 1e-4 * scale(&alone.logits), "row {row}: {diff:e}");
    }
}

#[test]
fn bf16_store_option_scores_match_the_f32_store_on_the_same_values() {
    let (f32_model, bf16_model) = f32_and_bf16_models(0x5eed_0002);
    let first = [1_u32, 5, 2, 6, 3, 4, 6, 1];
    let second = [1_u32, 5, 2, 6, 3, 4, 6, 2, 3];
    let letters = [1_u32, 2, 3];
    let rows: [(&[u32], &[u32]); 2] = [(&first, &letters), (&second, &letters)];
    let f32_scores = f32_model
        .score_option_rows_shared_prefix(&rows)
        .expect("f32 scores");
    let bf16_scores = bf16_model
        .score_option_rows_shared_prefix(&rows)
        .expect("bf16 scores");
    for (row, (a, b)) in f32_scores.iter().zip(&bf16_scores).enumerate() {
        let diff = compare(&format!("option row {row} logits"), &a.logits, &b.logits);
        assert!(diff <= 1e-5 * scale(&a.logits), "row {row}: {diff:e}");
        let diff = compare(&format!("option row {row} probs"), &a.probs, &b.probs);
        assert!(diff <= 1e-5, "row {row} probs: {diff:e}");
    }
}

fn retained_logits(model: &Qwen35Model, prompt: &[u32]) -> Vec<f32> {
    let cfg = &model.config;
    let geometry = require_qwen35_gdn_geometry(cfg);
    let mut states: Vec<_> = (0..cfg.num_linear_attention_layers())
        .map(|_| GatedDeltaNetState::from_geometry(&geometry))
        .collect();
    let mut cache = KvCache::new(cfg.num_full_attention_layers());
    let logits = model
        .prefill_tokens_batched_for_generate(prompt, &mut states, &mut cache)
        .unwrap();
    assert_eq!(cache.seq_len, prompt.len());
    assert!(
        cache
            .k
            .iter()
            .chain(&cache.v)
            .all(|row| row.len() == prompt.len() * cfg.full_kv_dim())
    );
    logits
}

fn attention_model(interval: usize) -> Qwen35Model {
    let mut cfg = test_config();
    cfg.full_attention_interval = interval;
    cfg.layer_types = compute_layer_types(cfg.num_hidden_layers, interval);
    build_model(cfg, 0x5eed_0004)
}

fn assert_score_bits(actual: &OptionScores, expected: &OptionScores) {
    assert_eq!(logit_bits(actual), logit_bits(expected));
    let bits = |scores: &OptionScores| scores.probs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(actual), bits(expected));
    assert_eq!(actual.label_mass.to_bits(), expected.label_mass.to_bits());
}

#[test]
fn fresh_prefill_starts_each_linear_layer_with_empty_history() {
    let prompt = [5, 6, 7, 8, 9];
    for interval in [1, 2, 5] {
        let model = attention_model(interval);
        let expected = retained_logits(&model, &prompt);
        let actual = model
            .prefill_for_score_with_cancel(&prompt, &mut || false)
            .unwrap()
            .unwrap();
        assert!(
            actual
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits())),
            "fresh logits differ at interval {interval}"
        );
    }
}

#[test]
fn fresh_scores_match_retained_prefill_bit_for_bit() {
    let (f32_model, bf16_model) = f32_and_bf16_models(0x5eed_0003);
    let mut seed = 0x51ce_0003;
    for model in [f32_model, bf16_model] {
        use crate::forward::batch_prefill::CpuOptionScorer;
        let model = std::sync::Arc::new(model);
        let scorer = CpuOptionScorer::new(std::sync::Arc::clone(&model));
        let planned = CpuOptionScorer::new(model);
        let model = scorer.model();
        let letters = [9, 6, 1, 4];
        let lengths = [1, 12, 13, 97, 150, 1, 150];
        planned.reserve_rows(lengths.into_iter());
        for len in lengths {
            let prompt = random_prompt(&mut seed, len);
            let logits = retained_logits(model, &prompt);
            let expected = option_scores_from_logits(&logits, &letters).unwrap();
            let fresh = model
                .score_option_letters_batched(&prompt, &letters)
                .unwrap();
            let reused = scorer
                .score(&prompt, &letters, &mut || false)
                .unwrap()
                .unwrap();
            let reserved = planned
                .score(&prompt, &letters, &mut || false)
                .unwrap()
                .unwrap();
            for actual in [fresh, reused, reserved] {
                assert_score_bits(&actual, &expected);
            }
        }
    }
}

#[cfg(not(feature = "gdn-state-observer"))]
#[test]
fn packed_scan_matches_full_suffix_scores_in_both_stores() {
    let mut cfg = test_config();
    cfg.max_position_embeddings = 8192;
    cfg.num_hidden_layers = 1;
    cfg.layer_types.truncate(1);
    cfg.layer_mask.truncate(1);
    cfg.hidden_size = 16;
    cfg.intermediate_size = 16;
    cfg.num_attention_heads = 1;
    cfg.num_key_value_heads = 1;
    cfg.linear_num_key_heads = 2;
    cfg.linear_num_value_heads = Some(2);
    cfg.linear_key_head_dim = 8;
    cfg.linear_value_head_dim = 8;
    let (f32, bf16) = store_models(cfg, 0x5ca2);
    let tokens = random_prompt(&mut 0x5ca3, 7 + 6466);
    let letters: Vec<_> = (0..f32.config.vocab_size as u32).collect();
    for model in [f32, bf16] {
        let prefix = model.prefill_scoring_prefix(&tokens[..7]).unwrap();
        for n in [2047, 2048, 2049, 3233, 4095, 4096, 4097, 6466] {
            let prompt = &tokens[..7 + n];
            let mut states = prefix.gdn_states.clone();
            let mut kv = prefix
                .kv_cache
                .fork(prompt.len(), model.config.full_kv_dim());
            let logits = model
                .prefill_tokens_batched_for_generate(&prompt[7..], &mut states, &mut kv)
                .unwrap();
            let expected = option_scores_from_logits(&logits, &letters).unwrap();
            let actual = model
                .score_option_letters_after_prefix(&prefix, prompt, &letters)
                .unwrap();
            assert_score_bits(&actual, &expected);
        }
    }
}

#[test]
fn single_suffix_matches_a_full_state_fork_after_cancellation() {
    let (f32_model, bf16_model) = f32_and_bf16_models(0x5eed_0005);
    let mut seed = 0x51ce_0005;
    let tokens = random_prompt(&mut seed, 40 + 97);
    let head = &tokens[..40];
    for model in [
        f32_model,
        bf16_model,
        attention_model(1),
        attention_model(2),
        attention_model(5),
        build_moe_model(0x5eed_0006),
    ] {
        let prefix = model.prefill_scoring_prefix(head).unwrap();
        let cfg = &model.config;
        let letters: Vec<_> = (0..cfg.vocab_size as u32).rev().collect();
        for len in [1, 97] {
            let prompt = &tokens[..head.len() + len];
            let suffix = &prompt[head.len()..];
            // The previous scorer kept every layer of a private fork.
            let mut states = prefix.gdn_states.clone();
            let mut kv = prefix.kv_cache.fork(prompt.len(), cfg.full_kv_dim());
            let logits = model
                .prefill_tokens_batched_for_generate(suffix, &mut states, &mut kv)
                .unwrap();
            assert_eq!(logits.len(), cfg.vocab_size);
            let expected = option_scores_from_logits(&logits, &letters).unwrap();

            let calls = std::cell::Cell::new(0);
            let mut cancel = cancel_on_call(cfg.num_hidden_layers, &calls);
            let stopped = model
                .score_option_letters_after_prefix_with_cancel(
                    &prefix,
                    prompt,
                    &letters,
                    &mut cancel,
                )
                .unwrap();
            assert!(stopped.is_none());
            assert_eq!(calls.get(), cfg.num_hidden_layers);

            let single = model
                .score_option_letters_after_prefix(&prefix, prompt, &letters)
                .unwrap();
            assert_score_bits(&single, &expected);
            let row = [(prompt, letters.as_slice())];
            let rows = model
                .score_option_rows_after_prefix_with_cancel(&prefix, &row, &mut || false)
                .unwrap()
                .unwrap();
            assert_eq!(rows.len(), 1);
            assert_score_bits(&rows[0], &expected);
        }
    }
}
