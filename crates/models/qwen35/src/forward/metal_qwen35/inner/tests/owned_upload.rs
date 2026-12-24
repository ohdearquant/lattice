use super::*;
use crate::model::qwen35::{Qwen35Model, cpu_rope_table};
use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use std::cell::Cell;

#[test]
fn owned_layers_live_until_their_upload_completes() {
    struct Layer<'a>(usize, &'a Cell<u32>);

    impl Drop for Layer<'_> {
        fn drop(&mut self) {
            self.1.set(self.1.get() | (1 << self.0));
        }
    }

    for fail in [None, Some(0), Some(1), Some(3)] {
        let released = Cell::new(0);
        let mut layers = (0..4).map(|i| Layer(i, &released)).collect::<Vec<_>>();
        let mut visited = 0;
        let result = engine::upload_owned_layers(&mut layers, |i, layer| {
            assert_eq!((i, layer.0), (visited, visited));
            assert_eq!(released.get(), (1 << i) - 1, "released before layer {i}");
            visited += 1;
            if fail == Some(i) {
                Err(format!("layer {i}"))
            } else {
                Ok(())
            }
        });
        assert_eq!(result.err(), fail.map(|i| format!("layer {i}")));
        assert_eq!(visited, fail.map_or(4, |i| i + 1));
        assert!(layers.is_empty());
        assert_eq!(released.get(), 0b1111);
    }
}

fn scores(state: &mut MetalQwen35State) -> Vec<u32> {
    let mut words = Vec::new();
    for (position, token) in [3, 9, 1].into_iter().enumerate() {
        let row = state.try_forward_step(token, position).unwrap();
        assert_eq!(row.len(), 32);
        assert!(row.iter().all(|v| v.is_finite()));
        assert!(row.windows(2).any(|pair| pair[0] != pair[1]));
        words.extend(row.into_iter().map(f32::to_bits));
    }
    words
}

#[test]
fn owned_and_borrowed_uploads_match_for_both_tables() {
    let _gpu = gpu_test_lock();
    if Device::system_default().is_none() {
        assert!(std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none());
        return;
    }
    for compact in [false, true] {
        let (config, mut weights) = option_scoring_fixture();
        if compact {
            let words = weights
                .embed_tokens
                .as_f32()
                .unwrap()
                .iter()
                .map(|v| (v.to_bits() >> 16) as u16)
                .collect();
            weights.embed_tokens = WeightMatrix::Bf16(words);
        }
        let mut borrowed = MetalQwen35State::new(&weights, &config, 32).unwrap();
        assert!(borrowed.engine.embed_tokens.owned_words().is_none());
        let expected = scores(&mut borrowed);
        drop(borrowed);
        let allocation = |words: &Vec<u16>| (words.as_ptr(), words.len(), words.capacity());
        let original = match &weights.embed_tokens {
            WeightMatrix::Bf16(words) => Some(allocation(words)),
            _ => None,
        };
        assert_eq!(weights.layers.len(), 4);
        let model = Qwen35Model {
            rope: cpu_rope_table(&config),
            config,
            weights,
            tokenizer: single_char_vocab_tokenizer(),
            lora: Box::new(lattice_compute::lora_hook::NoopLoraHook),
            load_report: Default::default(),
        };
        let mut state = MetalQwen35State::from_staged_model(model, 32).unwrap();
        let reused = state.engine.embed_tokens.owned_words().map(allocation);
        assert_eq!(
            reused,
            original.filter(|_| state.engine.quant_format == QuantFormat::Q8_0)
        );
        assert_eq!(expected, scores(&mut state), "compact table {compact}");
        state.reset_state();
        assert_eq!(
            expected,
            scores(&mut state),
            "reset, compact table {compact}"
        );
        state.session = state.engine.new_session(32).unwrap();
        assert_eq!(
            expected,
            scores(&mut state),
            "fresh session, compact table {compact}"
        );
        assert_eq!(
            state.engine.embed_tokens.owned_words().map(allocation),
            reused
        );
    }
}
