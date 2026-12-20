//! The Metal forward refuses the first pre-trained model's shape, because its flash decode
//! supports a head size of 256 only, so that model is served on the CPU. When the Metal
//! decode accepts a head size of 64 this test fails, and it becomes the comparison of the
//! Metal greedy decode against the CPU one.

use super::*;
use crate::model::qwen35::first_model_fixture::{HEAD_DIM, write_first_model_checkpoint};

#[test]
fn first_model_shape_is_refused_by_the_metal_flash_decode() {
    let _gpu = gpu_test_lock();
    let enforce = std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_some();
    if Device::system_default().is_none() {
        assert!(
            !enforce,
            "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device present"
        );
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    write_first_model_checkpoint(dir.path()).expect("write checkpoint");
    let model = crate::model::qwen35::Qwen35Model::from_safetensors(dir.path())
        .expect("the first-model checkpoint loads");
    match MetalQwen35State::new(model.weights(), model.config(), 64) {
        Err(error) => assert_eq!(
            error,
            format!("Metal FlashAttention decode supports head_dim=256 only; got {HEAD_DIM}")
        ),
        Ok(_) => panic!(
            "the Metal forward now builds a state for head_dim {HEAD_DIM}: replace this test \
             with a greedy decode compared against the CPU decode"
        ),
    }
}
