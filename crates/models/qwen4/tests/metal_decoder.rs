//! The reference used to compare the Metal decoder, including every step after an EOS.

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_model_qwen4::{
    MixerKind, ModelPart, Qwen4Config, StoredElement, cpu, expected_tensors,
};
use lattice_weights::TensorSource;
use lattice_weights::q4_weights::{
    Q4_BLOCK_WEIGHTS, dequantize_q4_to_f32, q4_block_bytes, quantize_bf16_to_q4,
};

#[path = "support/metal_decoder.rs"]
mod metal_decoder;
use metal_decoder::{GeneratedTensors, Reference, reference};

#[test]
fn the_reference_decodes_the_packed_matrices_and_keeps_the_small_gates() {
    let Reference {
        config,
        mut weights,
        ..
    } = reference();
    weights.reads.sort();
    assert!(weights.reads.iter().eq(weights.shapes.keys()));
    assert_eq!(weights.q4.len(), 58);
    let mut original = GeneratedTensors::new(&config);
    let mut unquantized = 0;
    for spec in expected_tensors(&config) {
        if spec.element != StoredElement::Float {
            continue;
        }
        let name = &spec.name;
        let (bits, shape) = original.get_bf16_bits_owned(name).unwrap().unwrap();
        let (decoded, dimensions) = weights.get_f32_tensor_owned(name).unwrap();
        assert_eq!(dimensions, shape, "{name}");
        let keep = spec.part == ModelPart::NgramTable
            || shape.len() == 1
            || [
                ".conv1d.weight",
                ".mlp.gate.weight",
                ".linear_attn.in_proj_a.weight",
                ".linear_attn.in_proj_b.weight",
                ".block_inject_weight.weight",
                ".mlp.shared_expert_gate.weight",
            ]
            .into_iter()
            .any(|suffix| name.ends_with(suffix));
        if keep {
            unquantized += 1;
            assert!(!weights.q4.contains_key(name), "{name}");
            assert!(
                decoded
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(bits.iter().map(|&b| u32::from(b) << 16)),
                "{name}"
            );
        } else {
            let packed = &weights.q4[name];
            assert_eq!(packed.shape, shape);
            assert_eq!(packed.original_len, bits.len());
            assert_eq!(packed.blocks.len() * Q4_BLOCK_WEIGHTS, bits.len());
            let expected = quantize_bf16_to_q4(&bits, &shape).unwrap();
            assert_eq!(
                q4_block_bytes(&packed.blocks),
                q4_block_bytes(&expected.blocks),
                "{name}"
            );
            assert_eq!(decoded, dequantize_q4_to_f32(&expected), "{name}");
            assert!(
                weights.get_bf16_bits_owned(name).unwrap().is_none(),
                "{name}"
            );
        }
    }
    assert_eq!(unquantized, 53);
}

#[test]
fn all_forty_inputs_replay_and_both_sparse_layers_drop_groups() {
    let Reference {
        config,
        mut weights,
        steps,
    } = reference();
    let text = &config.text;
    let (sparse, linear) = (&text.sparse_attention, &text.linear_attention);
    assert_eq!(text.ngram().unwrap().layer, 1);
    assert!(sparse.num_kv_heads < sparse.num_heads);
    assert_eq!((text.moe.num_experts, text.moe.experts_per_token), (8, 3));
    for width in [
        sparse.head_dim,
        sparse.index_head_dim,
        linear.key_head_dim,
        linear.value_head_dim,
    ] {
        assert!(width.is_multiple_of(4));
    }
    let mut replay = cpu::Decoder::load(text, &mut weights, CpuWeightStore::F32).unwrap();
    let mut exclusions = [0; 4];
    let mut routes = 0;
    assert_eq!(steps.len(), 40);
    for (i, (input, step)) in steps.iter().enumerate() {
        assert_eq!(input.position, [i; 3]);
        assert_eq!(step.logits.len(), text.vocab_size());
        assert!(step.logits.iter().all(|value| value.is_finite()));
        assert_eq!(step.choices.len(), 4);
        for (layer, choice) in step.choices.iter().enumerate() {
            routes += 1;
            assert_eq!(choice.experts.len(), 3);
            for (rank, &id) in choice.experts.iter().enumerate() {
                assert!(id < 8 && !choice.experts[..rank].contains(&id));
            }
            if text.layers[layer] == MixerKind::LinearAttention {
                assert!(choice.groups.is_none());
                continue;
            }
            let groups = choice.groups.as_ref().unwrap();
            let whole = (i + 1) / sparse.group_size;
            assert_eq!(
                groups.len(),
                whole.min(sparse.token_budget / sparse.group_size)
            );
            assert!(groups.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(groups.iter().all(|&group| group < whole));
            if groups.len() < whole {
                if exclusions[layer] == 0 {
                    assert_eq!(i + 1, 12);
                }
                exclusions[layer] += 1;
            }
        }
        assert_eq!(replay.step(*input).unwrap(), *step, "input {i}");
    }
    assert_eq!(exclusions, [0, 0, 29, 29]);
    assert_eq!(routes, 160);
}
