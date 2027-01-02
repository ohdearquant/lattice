//! The Metal entry points of a loaded model. `metal/text/tests.rs` compares the layers themselves.

use super::*;
use crate::metal::MetalEmbeddingGemma2State;
use crate::test_support::write_checkpoint;
use lattice_metal_runtime::measurement::gpu_test_lock;

/// A model of the published shape, or `None` (after saying so) when this machine has no Metal device
/// and the run is not enforcing one.
fn loaded() -> Option<EmbeddingGemma2Model> {
    if ::metal::Device::system_default().is_none() {
        let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
        assert!(!enforce, "Metal device required under enforcement");
        eprintln!("SKIP embeddinggemma2 Metal: no Metal device");
        return None;
    }
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(directory.path()).unwrap();
    Some(EmbeddingGemma2Model::from_model_dir(directory.path()).unwrap())
}

fn ids_for(len: usize, step: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * step + 1) % 32) as u32).collect()
}

#[test]
fn metal_embeddings_have_the_bits_of_the_cpu_at_every_width() {
    let _gpu = gpu_test_lock();
    let Some(model) = loaded() else { return };
    let mut state = MetalEmbeddingGemma2State::new(&model).unwrap();
    let ids = ids_for(23, 5);
    let widths = [768, 512, 300, 1];
    let metal = model.encode_ids_at_widths_metal(&mut state, &ids, &widths);
    assert_eq!(
        metal.unwrap(),
        model.encode_ids_at_widths(&ids, &widths).unwrap()
    );
    assert_eq!(
        model.token_states_metal(&mut state, &ids).unwrap(),
        model.token_states(&ids).unwrap()
    );
    let none = model.encode_ids_at_widths_metal(&mut state, &ids, &[]);
    assert!(none.unwrap().is_empty());

    let row = vec![0.5; 512];
    let rows = [(3, &row[..])];
    let metal = model.encode_rows_at_widths_metal(&mut state, &ids, &rows, &widths);
    let cpu = model.encode_rows_at_widths(&ids, &rows, &widths, &mut || false);
    assert_eq!(metal.unwrap(), cpu.unwrap());
}

/// The layers for long texts give other bits than the CPU, so their lengths are compared with a call
/// of their own.
#[test]
fn metal_batches_have_the_bits_of_each_text_alone() {
    let _gpu = gpu_test_lock();
    let Some(model) = loaded() else { return };
    let mut state = MetalEmbeddingGemma2State::new(&model).unwrap();
    // A long text runs alone, and 255 tokens fit four times in a pack.
    let batch: Vec<_> = [5, 1, 600, 500, 3, 1100, 7, 255, 255, 255, 255, 2049]
        .into_iter()
        .enumerate()
        .map(|(i, len)| ids_for(len, 2 * i + 3))
        .collect();
    for width in [512, 768] {
        let metal = model.encode_ids_batch_metal(&mut state, &batch, width);
        let cpu = model.encode_ids_batch(&batch, width).unwrap();
        for ((ids, metal), cpu) in batch.iter().zip(metal.unwrap()).zip(cpu) {
            let alone = model.encode_ids_at_widths_metal(&mut state, ids, &[width]);
            assert_eq!(metal, alone.unwrap()[0], "{} tokens", ids.len());
            if !(256..=2048).contains(&ids.len()) {
                assert_eq!(metal, cpu, "{} tokens", ids.len());
            }
        }
    }
    // Rows from elsewhere always get the bits of the CPU.
    let row = vec![0.5; 512];
    let rows = [(3, &row[..])];
    let metal = model.encode_rows_at_widths_metal(&mut state, &batch[2], &rows, &[768, 128]);
    let cpu = model.encode_rows_at_widths(&batch[2], &rows, &[768, 128], &mut || false);
    assert_eq!(metal.unwrap(), cpu.unwrap());
    let none = model.encode_ids_batch_metal(&mut state, &[], 512);
    assert!(none.unwrap().is_empty());
    let empty = model.encode_ids_batch_metal(&mut state, &[vec![5], vec![]], 512);
    assert!(empty.is_err());
}

#[test]
fn metal_refuses_a_foreign_state_and_invalid_inputs() {
    let _gpu = gpu_test_lock();
    let (Some(model), Some(other)) = (loaded(), loaded()) else {
        return;
    };
    let mut state = MetalEmbeddingGemma2State::new(&model).unwrap();
    let ids = ids_for(6, 5);
    match other.token_states_metal(&mut state, &ids) {
        Err(InferenceError::InvalidInput(reason)) => {
            assert!(
                reason.contains("different model"),
                "wrong rejection: {reason}"
            );
        }
        result => panic!("a state from another model must be refused, got {result:?}"),
    }
    let batch = std::slice::from_ref(&ids);
    assert!(
        other
            .encode_ids_batch_metal(&mut state, batch, 512)
            .is_err()
    );
    assert!(
        other
            .encode_ids_at_widths_metal(&mut state, &ids, &[512])
            .is_err()
    );
    for ids in [&[][..], &[1, 32, 2]] {
        assert!(matches!(
            model.token_states_metal(&mut state, ids),
            Err(InferenceError::InvalidInput(_))
        ));
    }
    let invalid = model.encode_ids_batch_metal(&mut state, &[vec![u32::MAX], vec![]], 512);
    assert!(matches!(invalid, Err(InferenceError::InvalidInput(e)) if e.contains("token id")));
    for width in [0, 769] {
        assert!(matches!(
            model.encode_ids_at_widths_metal(&mut state, &ids, &[width]),
            Err(InferenceError::InvalidInput(_))
        ));
    }
}

#[test]
fn metal_refuses_another_shape() {
    let _gpu = gpu_test_lock();
    let state = MetalEmbeddingGemma2State::new(&fixture().model);
    assert!(matches!(state, Err(InferenceError::UnsupportedModel(_))));
}

#[test]
fn a_state_outlives_its_model() {
    let _gpu = gpu_test_lock();
    let Some(model) = loaded() else { return };
    let mut state = MetalEmbeddingGemma2State::new(&model).unwrap();
    let rows = model.scaled_embeddings(&ids_for(9, 7)).unwrap();
    let before = state.row_states(&rows).unwrap();
    drop(model);
    assert_eq!(state.row_states(&rows).unwrap(), before);
}
