use super::tests::{assert_allclose, build_random_model, run_sequential_prefill, tiny_test_config};
use super::*;
use crate::attention::gdn::require_qwen35_gdn_geometry;

fn expected_lengths(cfg: &Qwen35Config, seq_len: usize) -> ([usize; 5], [usize; 5], [usize; 3]) {
    let q = cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let value_heads = cfg.linear_num_value_heads.unwrap_or(32);
    let output = value_heads * cfg.linear_value_head_dim;
    let qkv = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + output;
    (
        [
            seq_len * 2 * q,
            seq_len * q,
            seq_len * kv,
            seq_len * kv,
            seq_len * q,
        ],
        [
            seq_len * qkv,
            seq_len * output,
            seq_len * value_heads,
            seq_len * value_heads,
            seq_len * output,
        ],
        [
            seq_len * cfg.intermediate_size,
            seq_len * cfg.intermediate_size,
            seq_len * cfg.hidden_size,
        ],
    )
}

fn asymmetric_config() -> Qwen35Config {
    let mut cfg = tiny_test_config();
    cfg.hidden_size = 19;
    cfg.intermediate_size = 23;
    cfg.num_attention_heads = 6;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 7;
    cfg.linear_num_key_heads = 2;
    cfg.linear_num_value_heads = Some(3);
    cfg.linear_key_head_dim = 5;
    cfg.linear_value_head_dim = 7;
    cfg
}

fn persistent_vectors(scratch: &PrefillScratch) -> [&Vec<f32>; 17] {
    [
        &scratch.hidden,
        &scratch.residual,
        &scratch.gdn_conv_token,
        &scratch.gdn_output_heads,
        &scratch.gdn_q_tmp,
        &scratch.gdn_k_tmp,
        &scratch.gdn_kv_mem,
        &scratch.gdn_delta,
        &scratch.gdn_conv_history,
        &scratch.gdn_conv_acc,
        &scratch.tiled_buffers.q_tile,
        &scratch.tiled_buffers.k_tile,
        &scratch.tiled_buffers.v_tile,
        &scratch.tiled_buffers.s_tile,
        &scratch.tiled_buffers.output,
        &scratch.tiled_buffers.row_max,
        &scratch.tiled_buffers.row_sum,
    ]
}

fn poison_scratch(scratch: &mut PrefillScratch) {
    scratch.phase.values.fill(f32::NAN);
    for values in [
        &mut scratch.hidden,
        &mut scratch.residual,
        &mut scratch.gdn_conv_token,
        &mut scratch.gdn_output_heads,
        &mut scratch.gdn_q_tmp,
        &mut scratch.gdn_k_tmp,
        &mut scratch.gdn_kv_mem,
        &mut scratch.gdn_delta,
        &mut scratch.gdn_conv_history,
        &mut scratch.gdn_conv_acc,
        &mut scratch.tiled_buffers.q_tile,
        &mut scratch.tiled_buffers.k_tile,
        &mut scratch.tiled_buffers.v_tile,
        &mut scratch.tiled_buffers.s_tile,
        &mut scratch.tiled_buffers.output,
        &mut scratch.tiled_buffers.row_max,
        &mut scratch.tiled_buffers.row_sum,
    ] {
        values.fill(f32::NAN);
    }
    for slot in &mut scratch.tiled_workers.slots {
        let buffers = slot.get_mut().unwrap();
        for values in [
            &mut buffers.q_tile,
            &mut buffers.k_tile,
            &mut buffers.v_tile,
            &mut buffers.s_tile,
            &mut buffers.output,
            &mut buffers.row_max,
            &mut buffers.row_sum,
        ] {
            values.fill(f32::NAN);
        }
    }
}

/// Every vector of every worker tile slot, slot by slot.
fn worker_snapshots(scratch: &PrefillScratch) -> Vec<VectorSnapshot> {
    let mut snapshots = Vec::new();
    for slot in &scratch.tiled_workers.slots {
        let buffers = slot.lock().unwrap();
        for values in [
            &buffers.q_tile,
            &buffers.k_tile,
            &buffers.v_tile,
            &buffers.s_tile,
            &buffers.output,
            &buffers.row_max,
            &buffers.row_sum,
        ] {
            snapshots.push(vector_snapshot(values));
        }
    }
    snapshots
}

type VectorSnapshot = (Vec<u32>, usize, usize);

fn vector_snapshot(values: &Vec<f32>) -> VectorSnapshot {
    (
        values.iter().map(|v| v.to_bits()).collect(),
        values.capacity(),
        values.as_ptr() as usize,
    )
}

#[derive(Debug, PartialEq, Eq)]
struct ScratchSnapshot {
    layout: PhaseLayout,
    vectors: Vec<VectorSnapshot>,
    tiling: TiledAttentionConfig,
}

fn scratch_snapshot(scratch: &PrefillScratch) -> ScratchSnapshot {
    let mut vectors = vec![vector_snapshot(&scratch.phase.values)];
    vectors.extend(persistent_vectors(scratch).into_iter().map(vector_snapshot));
    vectors.extend(worker_snapshots(scratch));
    ScratchSnapshot {
        layout: scratch.phase.layout,
        vectors,
        tiling: scratch.tiled_config.clone(),
    }
}

#[test]
fn phase_layout_matches_independent_full_gdn_ffn_lengths() {
    let mut ffn_dominant = asymmetric_config();
    ffn_dominant.intermediate_size = 1000;
    for cfg in [tiny_test_config(), asymmetric_config(), ffn_dominant] {
        for seq_len in [0, 1, 7, 31] {
            let layout = PhaseLayout::new(&cfg, seq_len).unwrap();
            let (full, gdn, ffn) = expected_lengths(&cfg, seq_len);
            assert_eq!(layout.full, full);
            assert_eq!(layout.gdn, gdn);
            assert_eq!(layout.ffn, ffn);
            let totals = [
                full.into_iter().sum::<usize>(),
                gdn.into_iter().sum(),
                ffn.into_iter().sum(),
            ];
            assert_eq!(layout.len, *totals.iter().max().unwrap());
            if seq_len > 0 {
                assert!(layout.len < totals.into_iter().sum());
            }
        }
    }

    let addressable = isize::MAX as usize / size_of::<f32>();
    assert_eq!(checked_f32_len(addressable).unwrap(), addressable);
    assert!(checked_f32_len(addressable + 1).is_err());
    assert!(checked_phase_sum(&[usize::MAX, 1]).is_err());
    assert!(checked_phase_sum(&[addressable, 1]).is_err());
    let cfg = asymmetric_config();
    let (full, _, _) = expected_lengths(&cfg, 1);
    let full_per_token: usize = full.into_iter().sum();
    let seq_len = addressable / full_per_token + 1;
    assert!(full.into_iter().all(|len| seq_len * len <= addressable));
    assert!(PhaseLayout::new(&cfg, seq_len).is_err());
    let mut bad_logits = cfg;
    bad_logits.vocab_size = addressable + 1;
    assert!(PhaseLayout::new(&bad_logits, 0).is_err());
}

#[test]
fn new_scratch_capacity_uses_largest_phase_not_the_sum() {
    let cfg = tiny_test_config();
    let seq_len = 2048;
    let (full, gdn, ffn) = expected_lengths(&cfg, seq_len);
    let phase_totals = [
        full.into_iter().sum::<usize>(),
        gdn.into_iter().sum(),
        ffn.into_iter().sum(),
    ];
    let expected = *phase_totals.iter().max().unwrap();
    let old_total: usize = phase_totals.into_iter().sum();
    assert!(expected > 500_000);
    let mut scratch = PrefillScratch::new(&cfg);
    assert_eq!(scratch.phase.values.capacity(), 0);
    scratch.ensure_capacity(&cfg, seq_len).unwrap();
    assert_eq!(scratch.phase.values.len(), expected);
    assert!(scratch.phase.values.capacity() >= expected);
    assert!(scratch.phase.values.capacity() < old_total);

    let value_heads = cfg.linear_num_value_heads.unwrap();
    let output = value_heads * cfg.linear_value_head_dim;
    let qkv = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + output;
    let br = scratch.tiled_config.tile_size_q.max(1);
    let bc = scratch.tiled_config.tile_size_kv.max(1);
    let hd = scratch.tiled_config.head_dim;
    let expected_persistent = [
        seq_len * cfg.hidden_size,
        seq_len * cfg.hidden_size,
        qkv,
        output,
        value_heads * cfg.linear_key_head_dim,
        value_heads * cfg.linear_key_head_dim,
        output,
        output,
        (gdn_scan::CONV_BLOCKS + 1) * (cfg.linear_conv_kernel_dim - 1) * qkv,
        gdn_scan::CONV_BLOCKS * qkv,
        br * hd,
        bc * hd,
        bc * hd,
        br * bc,
        br * hd,
        br,
        br,
    ];
    let vectors = persistent_vectors(&scratch);
    assert_eq!(vectors.map(Vec::len), expected_persistent);
    for (values, expected) in vectors.into_iter().zip(expected_persistent) {
        assert!(values.capacity() >= expected);
    }
}

fn assert_view_offsets<const N: usize>(views: [&[f32]; N], lengths: [usize; N], base: usize) {
    let mut offset = 0;
    for (index, (view, len)) in views.into_iter().zip(lengths).enumerate() {
        assert_eq!(view.len(), len, "view {index} length");
        assert_eq!(
            view.as_ptr() as usize,
            base + offset * size_of::<f32>(),
            "view {index} start offset"
        );
        offset += len;
    }
}

#[test]
fn phase_views_start_at_layout_offsets_and_match_expected_lengths() {
    let cfg = asymmetric_config();
    let mut scratch = PrefillScratch::new(&cfg);
    scratch.ensure_capacity(&cfg, 17).unwrap();
    scratch.ensure_capacity(&cfg, 5).unwrap();
    let (full, gdn, ffn) = expected_lengths(&cfg, 5);
    let base = scratch.phase.values.as_ptr() as usize;

    {
        let view = scratch.phase.full();
        assert_view_offsets(
            [
                view.q_batch,
                view.gate_z_batch,
                view.k_batch,
                view.v_batch,
                view.context_batch,
            ],
            full,
            base,
        );
    }

    {
        let view = scratch.phase.gdn();
        assert_view_offsets(
            [
                view.gdn_qkv_batch,
                view.gdn_z_batch,
                view.gdn_beta_batch,
                view.gdn_alpha_batch,
                view.gdn_out_batch,
            ],
            gdn,
            base,
        );
    }

    {
        let view = scratch.phase.ffn();
        assert_view_offsets([view.gate_batch, view.up_batch, view.ffn_batch], ffn, base);
    }
}

#[test]
fn phase_arena_grows_then_reuses_capacity_and_pointer_when_prompts_shrink() {
    let cfg = tiny_test_config();
    let mut scratch = PrefillScratch::new(&cfg);
    scratch.ensure_capacity(&cfg, 3).unwrap();
    let first_capacity = scratch.phase.values.capacity();
    scratch.ensure_capacity(&cfg, 29).unwrap();
    assert!(scratch.phase.values.capacity() > first_capacity);
    let capacity = scratch.phase.values.capacity();
    let pointer = scratch.phase.values.as_ptr();
    let highwater_len = scratch.phase.values.len();
    scratch.phase.values.fill(-77.0);
    let original = scratch.phase.values.clone();
    for seq_len in [1, 7, 0, 19, 29] {
        scratch.ensure_capacity(&cfg, seq_len).unwrap();
        assert_eq!(
            scratch.phase.layout,
            PhaseLayout::new(&cfg, seq_len).unwrap()
        );
        assert_eq!(scratch.phase.values.as_ptr(), pointer);
        assert_eq!(scratch.phase.values.capacity(), capacity);
        assert_eq!(scratch.phase.values.len(), highwater_len);
        assert_eq!(scratch.phase.values, original);
    }
}

fn assert_finite_signal(name: &str, values: &[f32]) {
    assert!(values.iter().all(|v| v.is_finite()), "{name}: nonfinite");
    assert!(values.iter().any(|v| *v != 0.0), "{name}: no signal");
}

#[test]
fn poisoned_reused_scratch_matches_sequential_mixed_prefill() {
    let cfg = tiny_test_config();
    assert_eq!(cfg.num_linear_attention_layers(), 6);
    assert_eq!(cfg.num_full_attention_layers(), 2);
    let model = build_random_model(cfg.clone(), 0x3a17_4b26_5c35_6d44);
    assert!(model.weights.layers.iter().all(|(_, common)| {
        matches!(&common.ffn, FeedForwardWeights::Dense(dense) if dense.gate_proj.as_f32().unwrap().iter().any(|v| *v != 0.0)
            && dense.up_proj.as_f32().unwrap().iter().any(|v| *v != 0.0)
            && dense.down_proj.as_f32().unwrap().iter().any(|v| *v != 0.0))
    }));
    let mut scratch = PrefillScratch::new(&cfg);
    scratch.ensure_capacity(&cfg, 101).unwrap();
    let arena_pointer = scratch.phase.values.as_ptr();
    let arena_capacity = scratch.phase.values.capacity();
    let persistent_capacities: Vec<_> = persistent_vectors(&scratch)
        .into_iter()
        .map(|values| (values.as_ptr(), values.capacity()))
        .collect();
    assert_eq!(
        scratch.tiled_workers.slots.len(),
        rayon::current_num_threads()
    );
    let worker_storage: Vec<_> = worker_snapshots(&scratch)
        .into_iter()
        .map(|(_, capacity, pointer)| (pointer, capacity))
        .collect();

    for seq_len in [1, 3, 9, 2, 17, 5, 65, 97] {
        let prompt: Vec<_> = (0..seq_len)
            .map(|i| ((i * 13 + 7) % cfg.vocab_size) as u32)
            .collect();
        let (expected_logits, expected_states, expected_kv) =
            run_sequential_prefill(&model, &prompt);
        let mut states: Vec<_> = (0..cfg.num_linear_attention_layers())
            .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
            .collect();
        let mut kv = KvCache::new(cfg.num_full_attention_layers());
        poison_scratch(&mut scratch);
        let logits = model
            .prefill_prompt(
                &prompt,
                &mut states,
                &mut kv,
                &mut scratch,
                model.lora.as_ref(),
            )
            .unwrap();
        assert_eq!(kv.seq_len, seq_len);
        assert_eq!(expected_kv.seq_len, seq_len);
        assert_finite_signal("logits", &logits);
        assert_allclose("poisoned logits", &expected_logits, &logits, 1e-5);
        assert_eq!(kv.k.len(), expected_kv.k.len());
        assert_eq!(kv.v.len(), expected_kv.v.len());
        for layer in 0..kv.k.len() {
            assert_eq!(kv.k[layer].len(), seq_len * cfg.full_kv_dim());
            assert_eq!(kv.v[layer].len(), seq_len * cfg.full_kv_dim());
            assert_finite_signal("cached K", &kv.k[layer]);
            assert_finite_signal("cached V", &kv.v[layer]);
            assert_allclose("poisoned K", &expected_kv.k[layer], &kv.k[layer], 1e-5);
            assert_allclose("poisoned V", &expected_kv.v[layer], &kv.v[layer], 1e-5);
        }
        assert_eq!(states.len(), expected_states.len());
        for (actual, expected) in states.iter().zip(&expected_states) {
            assert_finite_signal("GDN state", &actual.s_matrices);
            assert_finite_signal("GDN convolution", &actual.conv_buffer);
            assert_allclose(
                "poisoned GDN",
                &expected.s_matrices,
                &actual.s_matrices,
                1e-5,
            );
            assert_allclose(
                "poisoned convolution",
                &expected.conv_buffer,
                &actual.conv_buffer,
                1e-5,
            );
        }
        assert_eq!(scratch.phase.values.as_ptr(), arena_pointer);
        assert_eq!(scratch.phase.values.capacity(), arena_capacity);
        for (values, (pointer, capacity)) in persistent_vectors(&scratch)
            .into_iter()
            .zip(&persistent_capacities)
        {
            assert_eq!(values.as_ptr(), *pointer);
            assert_eq!(values.capacity(), *capacity);
        }
        let worker_now: Vec<_> = worker_snapshots(&scratch)
            .into_iter()
            .map(|(_, capacity, pointer)| (pointer, capacity))
            .collect();
        assert_eq!(worker_now, worker_storage);
    }
}

/// One scratch reused under pools of different widths keeps one tile slot per
/// thread of the pool it runs in, through both shrinking and growing, and its
/// logits do not depend on the width.
#[test]
fn reused_scratch_follows_the_pool_width_and_keeps_its_logits() {
    let cfg = tiny_test_config();
    let model = build_random_model(cfg.clone(), 0x5b28_6c37_7d46_8e55);
    let prompt: Vec<_> = (0..97)
        .map(|i| ((i * 13 + 7) % cfg.vocab_size) as u32)
        .collect();
    let (expected_logits, _, _) = run_sequential_prefill(&model, &prompt);
    let mut scratch = PrefillScratch::new(&cfg);
    let mut first_bits: Option<Vec<u32>> = None;
    for threads in [4, 2, 1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut states: Vec<_> = (0..cfg.num_linear_attention_layers())
            .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
            .collect();
        let mut kv = KvCache::new(cfg.num_full_attention_layers());
        poison_scratch(&mut scratch);
        let logits = pool
            .install(|| {
                model.prefill_prompt(
                    &prompt,
                    &mut states,
                    &mut kv,
                    &mut scratch,
                    model.lora.as_ref(),
                )
            })
            .unwrap();
        assert_eq!(scratch.tiled_workers.slots.len(), threads);
        // A slot carried over from the previous call holds NaN and a slot
        // added by this call holds zeros, so only a slot a tile wrote holds a
        // finite nonzero query value.
        assert!(
            scratch.tiled_workers.slots.iter().any(|slot| {
                slot.lock()
                    .unwrap()
                    .q_tile
                    .iter()
                    .any(|v| v.is_finite() && *v != 0.0)
            }),
            "no tile used a worker slot under {threads} threads"
        );
        assert_finite_signal("logits", &logits);
        assert_allclose("pool logits", &expected_logits, &logits, 1e-5);
        let bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
        match &first_bits {
            None => first_bits = Some(bits),
            Some(first) => assert_eq!(&bits, first, "logits under {threads} threads"),
        }
    }
}

#[test]
fn scratch_dimension_overflow_refuses_without_mutating_reused_buffers() {
    let cfg = tiny_test_config();
    let mutations: &[fn(&mut Qwen35Config)] = &[
        |cfg| cfg.hidden_size = usize::MAX,
        |cfg| cfg.intermediate_size = usize::MAX,
        |cfg| cfg.num_attention_heads = usize::MAX,
        |cfg| cfg.num_key_value_heads = usize::MAX,
        |cfg| cfg.linear_num_key_heads = usize::MAX,
        |cfg| cfg.linear_num_value_heads = Some(usize::MAX),
        |cfg| cfg.linear_key_head_dim = usize::MAX,
        |cfg| cfg.linear_value_head_dim = usize::MAX,
        |cfg| cfg.vocab_size = usize::MAX,
        |cfg| cfg.hidden_size = isize::MAX as usize / size_of::<f32>() + 1,
        |cfg| {
            cfg.num_attention_heads = 1;
            cfg.num_key_value_heads = 1;
            cfg.head_dim = (1 << 56) + 1;
        },
    ];
    for mutate in mutations {
        let mut scratch = PrefillScratch::new(&cfg);
        scratch.ensure_capacity(&cfg, 9).unwrap();
        poison_scratch(&mut scratch);
        let before = scratch_snapshot(&scratch);
        let mut bad_cfg = cfg.clone();
        mutate(&mut bad_cfg);
        assert!(matches!(
            scratch.ensure_capacity(&bad_cfg, 2),
            Err(InferenceError::InvalidInput(_))
        ));
        assert_eq!(scratch_snapshot(&scratch), before);
    }

    let mut scratch = PrefillScratch::new(&cfg);
    scratch.ensure_capacity(&cfg, 9).unwrap();
    poison_scratch(&mut scratch);
    let before = scratch_snapshot(&scratch);
    assert!(matches!(
        scratch.ensure_capacity(&cfg, usize::MAX),
        Err(InferenceError::InvalidInput(_))
    ));
    assert_eq!(scratch_snapshot(&scratch), before);

    scratch.tiled_config.tile_size_kv = usize::MAX;
    let before = scratch_snapshot(&scratch);
    assert!(matches!(
        scratch.ensure_capacity(&cfg, 2),
        Err(InferenceError::InvalidInput(_))
    ));
    assert_eq!(scratch_snapshot(&scratch), before);
}

#[test]
fn prefill_dimension_overflow_refuses_before_state_cache_or_scratch_mutation() {
    let cfg = tiny_test_config();
    let mut model = build_random_model(cfg.clone(), 0x8162_7344_9556_b778);
    let mut scratch = PrefillScratch::new(&cfg);
    scratch.ensure_capacity(&cfg, 9).unwrap();
    poison_scratch(&mut scratch);
    let before_scratch = scratch_snapshot(&scratch);
    let mut states: Vec<_> = (0..cfg.num_linear_attention_layers())
        .map(|_| GatedDeltaNetState::from_geometry(&require_qwen35_gdn_geometry(&cfg)))
        .collect();
    for state in &mut states {
        state.s_matrices.fill(3.25);
        state.conv_buffer.fill(-4.5);
    }
    let before_states: Vec<_> = states.iter().map(GatedDeltaNetState::snapshot).collect();
    let mut kv = KvCache::new(cfg.num_full_attention_layers());
    for values in kv.k.iter_mut().chain(&mut kv.v) {
        values.reserve_exact(1024);
    }
    let before_kv: Vec<_> = kv.k.iter().chain(&kv.v).map(vector_snapshot).collect();
    model.config.hidden_size = usize::MAX;
    assert!(matches!(
        model.prefill_prompt(
            &[1, 2],
            &mut states,
            &mut kv,
            &mut scratch,
            model.lora.as_ref()
        ),
        Err(InferenceError::InvalidInput(_))
    ));
    assert_eq!(scratch_snapshot(&scratch), before_scratch);
    assert_eq!(
        states
            .iter()
            .map(GatedDeltaNetState::snapshot)
            .collect::<Vec<_>>(),
        before_states
    );
    assert_eq!(kv.seq_len, 0);
    assert_eq!(
        kv.k.iter()
            .chain(&kv.v)
            .map(vector_snapshot)
            .collect::<Vec<_>>(),
        before_kv
    );

    model.config = cfg;
    let addressable = isize::MAX as usize / size_of::<f32>();
    model.config.num_key_value_heads = addressable / (2 * model.config.head_dim) + 1;
    let kv_dim = model.config.num_key_value_heads * model.config.head_dim;
    assert!(kv_dim <= addressable);
    assert!(2 * kv_dim > addressable);
    assert!(matches!(
        model.prefill_tokens_batched_for_generate(&[1, 2], &mut states, &mut kv),
        Err(InferenceError::InvalidInput(_))
    ));
    assert_eq!(scratch_snapshot(&scratch), before_scratch);
    assert_eq!(
        states
            .iter()
            .map(GatedDeltaNetState::snapshot)
            .collect::<Vec<_>>(),
        before_states
    );
    assert_eq!(kv.seq_len, 0);
    assert_eq!(
        kv.k.iter()
            .chain(&kv.v)
            .map(vector_snapshot)
            .collect::<Vec<_>>(),
        before_kv
    );
}

#[test]
fn allclose_rejects_nonfinite_values_in_either_operand() {
    for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (lhs, rhs) in [
            ([nonfinite], [1.0]),
            ([1.0], [nonfinite]),
            ([nonfinite], [nonfinite]),
        ] {
            assert!(
                std::panic::catch_unwind(|| assert_allclose("nonfinite control", &lhs, &rhs, 1e-5))
                    .is_err()
            );
        }
    }
}

fn option_scorer() -> CpuOptionScorer {
    CpuOptionScorer::new(std::sync::Arc::new(build_random_model(
        tiny_test_config(),
        0x31b3_eff8,
    )))
}

fn row_storage(s: &PrefillScratch) -> [(*const f32, usize); 3] {
    [&s.phase.values, &s.hidden, &s.residual].map(|v| (v.as_ptr(), v.capacity()))
}

fn score_bits(scores: lattice_compute::option_scoring::OptionScores) -> Vec<u32> {
    scores
        .logits
        .into_iter()
        .chain(scores.probs)
        .chain([scores.label_mass])
        .map(f32::to_bits)
        .collect()
}

#[test]
fn reserved_rows_are_lazy_bounded_and_stable_across_growth() {
    let scorer = option_scorer();
    let model = scorer.model();
    let cfg = model.config();
    let sizes = [3, 13, 31, 97, 98, 7];
    let row = [5; 98];
    let labels = &[1, 5, 9];
    let phase = PhaseLayout::new(cfg, 98).unwrap().len;
    let hidden = 98 * cfg.hidden_size;
    let limit = (phase + 2 * hidden) * size_of::<f32>();
    for lengths in [
        &[][..],
        &[3],
        &[98, 3],
        &[3, 3],
        &[0, 7],
        &[3, 0, 9],
        &[3, usize::MAX],
    ] {
        scorer.reserve_rows(lengths.iter().copied());
        assert!(scorer.slot.lock().unwrap().is_none());
    }
    scorer.reserve_bounded(sizes.into_iter(), limit - 1);
    assert!(scorer.slot.lock().unwrap().is_none());
    scorer.reserve_bounded(sizes.into_iter(), limit);
    let original = {
        let slot = scorer.slot.lock().unwrap();
        let s = slot.as_ref().unwrap();
        assert!(s.phase.values.is_empty() && s.hidden.is_empty() && s.residual.is_empty());
        assert_eq!(row_storage(s).map(|(_, n)| n), [phase, hidden, hidden]);
        row_storage(s)
    };
    for n in sizes {
        let expected = model
            .score_option_letters_batched(&row[..n], labels)
            .unwrap();
        let actual = scorer
            .score(&row[..n], labels, &mut || false)
            .unwrap()
            .unwrap();
        assert_eq!(score_bits(actual), score_bits(expected));
        let slot = scorer.slot.lock().unwrap();
        let s = slot.as_ref().unwrap();
        assert_eq!(row_storage(s), original);
        if n == 3 {
            assert_eq!(s.hidden.len(), 3 * cfg.hidden_size);
        }
    }
    scorer.reserve_rows([2, 9].into_iter());
    assert_eq!(
        row_storage(scorer.slot.lock().unwrap().as_ref().unwrap()),
        original
    );
}

#[test]
fn shared_prefix_releases_idle_rows_before_prefill_only_over_budget() {
    let scorer = option_scorer();
    let cfg = scorer.model().config();
    let labels: &[u32] = &[1, 5, 9];
    for (idle, longest) in [(4, 13), (13, 4)] {
        scorer
            .score(&vec![7; idle], labels, &mut || false)
            .unwrap()
            .unwrap();
        let row = vec![7; longest];
        let rows: &[(&[u32], &[u32])] = &[(&[7, 3], labels), (&row, labels)];
        let held = {
            let slot = scorer.slot.lock().unwrap();
            row_storage(slot.as_ref().unwrap())
                .iter()
                .map(|&(_, n)| n)
                .sum::<usize>()
        };
        let next = PhaseLayout::new(cfg, longest).unwrap().len + 2 * cfg.hidden_size * longest;
        let limit = (held + held.max(next)) * size_of::<f32>();
        for bytes in [limit, limit - 1] {
            let cancelled = scorer
                .prepare_shared_bounded(
                    rows,
                    &mut || {
                        assert_eq!(scorer.slot.try_lock().unwrap().is_some(), bytes == limit);
                        true
                    },
                    bytes,
                )
                .unwrap();
            assert!(cancelled.is_none());
            assert_eq!(scorer.slot.lock().unwrap().is_some(), bytes == limit);
        }
    }
}

#[test]
fn independent_or_refused_rows_leave_idle_storage_alone() {
    let scorer = option_scorer();
    scorer.reserve_rows([1, 9].into_iter());
    let labels: &[u32] = &[1, 5];
    let first: (&[u32], &[u32]) = (&[2, 3], labels);
    let separate = [first, (&[4, 5][..], labels)];
    let original = || row_storage(scorer.slot.lock().unwrap().as_ref().unwrap());
    let before = original();
    for n in 0..=2 {
        let shared = scorer
            .prepare_shared_bounded(&separate[..n], &mut || panic!(), 0)
            .unwrap();
        assert!(matches!(shared, Some(None)));
        assert_eq!(original(), before);
    }
    let invalid = [first, (&[2, u32::MAX][..], labels)];
    assert!(
        scorer
            .prepare_shared_bounded(&invalid, &mut || panic!(), 0)
            .is_err()
    );
    assert_eq!(original(), before);
}

#[test]
fn independent_scores_retire_before_growth_and_release_oversized_rows() {
    let scorer = option_scorer();
    let cfg = scorer.model().config();
    let row = [7; 99];
    let labels = &[1, 5, 9];
    let mut control = PrefillScratch::new(cfg);
    control.ensure_capacity(cfg, 98).unwrap();
    let capacities = row_storage(&control).map(|(_, size)| size);
    let limit = capacities.iter().sum::<usize>() * size_of::<f32>();
    for n in [97, 98, 2, 99, 3] {
        let expected = scorer
            .model()
            .score_option_letters_batched(&row[..n], labels)
            .unwrap();
        let actual = scorer
            .score_bounded(&row[..n], labels, &mut || false, limit)
            .unwrap()
            .unwrap();
        assert_eq!(score_bits(actual), score_bits(expected));
        let slot = scorer.slot.lock().unwrap();
        match n {
            98 | 2 => assert_eq!(
                row_storage(slot.as_ref().unwrap()).map(|(_, size)| size),
                capacities
            ),
            99 => assert!(slot.is_none()),
            _ => assert_eq!(slot.as_ref().unwrap().hidden.len(), n * cfg.hidden_size),
        }
    }
}

#[test]
fn independent_scores_reuse_buffers_after_cancel_and_reject_invalid_rows() {
    let scorer = option_scorer();
    let model = scorer.model();
    let labels = &[1, 5, 9];
    let row: Vec<_> = (0..98)
        .map(|i| ((13 * i + 3) % model.config().vocab_size) as u32)
        .collect();
    for (tokens, choices) in [
        (&row[..0], &labels[..]),
        (&row[..13], &[1, 1][..]),
        (&[model.config().vocab_size as u32][..], &labels[..]),
    ] {
        assert!(
            scorer
                .score(tokens, choices, &mut || panic!(
                    "invalid row reached prefill"
                ))
                .is_err()
        );
    }
    assert!(scorer.slot.lock().unwrap().is_none());
    let mut seen = 0;
    assert!(
        scorer
            .score(&row[..97], labels, &mut || {
                seen += 1;
                seen == 4
            })
            .unwrap()
            .is_none()
    );
    assert_eq!(seen, 4);
    let original = row_storage(scorer.slot.lock().unwrap().as_ref().unwrap());
    for (threads, tokens) in [(3, &row[5..6]), (1, &row[2..15]), (2, &row[1..])] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        poison_scratch(scorer.slot.lock().unwrap().as_mut().unwrap());
        pool.install(|| {
            let expected = model.score_option_letters_batched(tokens, labels).unwrap();
            let actual = scorer
                .score(tokens, labels, &mut || false)
                .unwrap()
                .unwrap();
            assert_eq!(score_bits(actual), score_bits(expected));
        });
        let slot = scorer.slot.lock().unwrap();
        let scratch = slot.as_ref().unwrap();
        assert!(scratch.hidden[0].is_finite());
        assert_eq!(scratch.tiled_workers.slots.len(), threads);
        assert_eq!(row_storage(scratch), original);
    }
}

#[test]
fn concurrent_scores_fall_back_without_waiting_for_the_slot() {
    use std::sync::{TryLockError, mpsc};
    use std::time::Duration;
    let scorer = option_scorer();
    let scorer = &scorer;
    let a = &[1, 2, 3, 4, 5];
    let b = &[2, 8, 7, 3, 1, 9, 4, 5];
    let labels = &[1, 5, 9];
    let fresh = |ids: &[u32]| {
        score_bits(
            scorer
                .model()
                .score_option_letters_batched(ids, labels)
                .unwrap(),
        )
    };
    let (first, second) = (fresh(a), fresh(b));
    let timeout = Duration::from_secs(15);
    std::thread::scope(|scope| {
        let (go, ready) = mpsc::channel();
        let (finish, done) = mpsc::channel();
        scope.spawn(move || {
            ready.recv_timeout(timeout).unwrap();
            assert!(matches!(
                scorer.slot.try_lock(),
                Err(TryLockError::WouldBlock)
            ));
            scorer.reserve_rows([a.len(), b.len()].into_iter());
            let shared = [
                (b.as_slice(), labels.as_slice()),
                (&b[..3], labels.as_slice()),
            ];
            let prefix = scorer
                .prepare_shared_bounded(&shared, &mut || false, 0)
                .unwrap();
            assert!(matches!(prefix, Some(Some(_))));
            let score = scorer.score(b, labels, &mut || false).unwrap().unwrap();
            finish.send(score_bits(score)).unwrap();
        });
        let mut start = Some(go);
        let score = scorer
            .score(a, labels, &mut || {
                if let Some(go) = start.take() {
                    go.send(()).unwrap();
                    assert_eq!(done.recv_timeout(timeout).unwrap(), second);
                }
                false
            })
            .unwrap()
            .unwrap();
        assert!(start.is_none());
        assert_eq!(score_bits(score), first);
    });
    let slot = scorer.slot.lock().unwrap();
    assert_eq!(
        slot.as_ref().unwrap().hidden.len(),
        a.len() * scorer.model().config().hidden_size
    );
}
