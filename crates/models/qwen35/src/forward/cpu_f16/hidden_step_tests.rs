use super::*;

/// Prompt positions whose logits are never read take the hidden-only step. It
/// must leave the same final-norm hidden state as the full step at every
/// position (so the recurrent and KV state it advances match too), and it must
/// not write `scratch.logits`.
#[test]
fn hidden_only_step_matches_full_step_and_skips_logits() {
    let (cfg, weights) = tiny_vision_splice_model();
    let hidden = cfg.hidden_size;
    let rope = RopeTable::new(cfg.rope_dim(), 8, cfg.rope_theta);
    let mut full_gdn: Vec<GatedDeltaNetState> = vec![];
    let mut full_kv = KvCache::new(cfg.num_full_attention_layers());
    let mut full_scratch = ForwardScratch::new();
    let mut lean_gdn: Vec<GatedDeltaNetState> = vec![];
    let mut lean_kv = KvCache::new(cfg.num_full_attention_layers());
    let mut lean_scratch = ForwardScratch::new();
    let sentinel = vec![7.0f32; cfg.vocab_size];
    for (position, token_id) in [0u32, 1, 1].into_iter().enumerate() {
        forward_step_f16(
            &weights,
            &cfg,
            &rope,
            token_id,
            position,
            &mut full_gdn,
            &mut full_kv,
            &mut full_scratch,
            None,
            None,
        )
        .expect("full step succeeds");
        lean_scratch.logits.clone_from(&sentinel);
        forward_step_f16_hidden(
            &weights,
            &cfg,
            &rope,
            token_id,
            position,
            &mut lean_gdn,
            &mut lean_kv,
            &mut lean_scratch,
            None,
            None,
        )
        .expect("hidden-only step succeeds");
        assert_eq!(
            lean_scratch.hidden[..hidden],
            full_scratch.hidden[..hidden],
            "hidden state differs at position {position}"
        );
        assert_eq!(
            lean_scratch.logits, sentinel,
            "the hidden-only step wrote logits at position {position}"
        );
        assert!(
            full_scratch.logits[..cfg.vocab_size]
                .iter()
                .any(|v| *v != 7.0),
            "the full step must still produce logits"
        );
        full_kv.seq_len += 1;
        lean_kv.seq_len += 1;
    }
}
