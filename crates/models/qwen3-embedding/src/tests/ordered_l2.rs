use super::build_forward_test_model;
use crate::{FinalRowsObserver, QwenEncoder};
use lattice_arch::encoder::{Encoder, Normalization};
use lattice_compute::pool::l2_normalize_ordered;

#[test]
fn ordered_qwen_uses_the_requested_prefix_for_cached_and_uncached_encodes() {
    let mut model = build_forward_test_model().with_ordered_l2();
    model.set_output_dim(Some(2));
    let prefix = model
        .normalized_embedding(vec![1.0, 3.0, f32::NAN])
        .unwrap();
    assert_eq!(prefix[1].to_bits(), 0x3f72dce9);
    let (ids, _) = model.tokenize_for_embedding("one").unwrap();
    let mut expected = model.forward_cpu_embedding_row(&ids);
    expected.truncate(2);
    l2_normalize_ordered(&mut expected).unwrap();
    assert_eq!(model.encode_identified_uncached("one").unwrap().0, expected);
    assert!(
        model
            .normalized_embedding(vec![1.0, f32::INFINITY])
            .is_err()
    );
    let (other, _) = model.tokenize_for_embedding("two").unwrap();
    let segments = [ids.len(), other.len()];
    let mut packed = model.forward_cpu_segments(
        &[ids, other].concat(),
        &segments,
        FinalRowsObserver {
            segments: &segments,
            hidden_size: 4,
        },
    );
    for row in &mut packed {
        row.truncate(2);
        l2_normalize_ordered(row).unwrap();
    }
    assert_eq!(model.encode_batch(&["one", "two"]).unwrap(), packed);
    assert_eq!(model.encode("one").unwrap(), packed[0]);
    let encoder = QwenEncoder::new(std::sync::Arc::new(model)).unwrap();
    assert_eq!(
        encoder.identity().normalization(),
        Normalization::L2OrderedF64V1
    );
}

#[test]
fn qwen_caches_cannot_cross_normalization_modes() {
    let dir = tempfile::tempdir().unwrap();
    let ordinary = dir.path().join("ordinary");
    let ordered = dir.path().join("ordered");
    let model = build_forward_test_model();
    model.encode("one").unwrap();
    assert_eq!(model.cache_save(&ordinary).unwrap(), 1);
    let model = model.with_ordered_l2();
    assert_eq!(model.cache_size(), 0);
    let err = model.cache_load(&ordinary).unwrap_err();
    assert!(
        err.to_string()
            .contains("version mismatch: expected 3, found 2")
    );
    assert_eq!(model.cache_size(), 0);
    let expected = model.encode("one").unwrap();
    assert_eq!(model.cache_save(&ordered).unwrap(), 1);
    let restored = build_forward_test_model().with_ordered_l2();
    assert_eq!(restored.cache_load(&ordered).unwrap(), 1);
    assert_eq!(restored.encode("one").unwrap(), expected);
    let plain = build_forward_test_model();
    let err = plain.cache_load(&ordered).unwrap_err();
    assert!(
        err.to_string()
            .contains("version mismatch: expected 2, found 3")
    );
    assert_eq!(plain.cache_size(), 0);
    assert_eq!(plain.cache_load(&ordinary).unwrap(), 1);
}
