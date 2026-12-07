use super::*;
use crate::weight_loading::drop_log;

/// The model releases its Metal pass before the storage the pass binds in place.
#[test]
fn drop_releases_the_metal_pass_before_the_storage_it_binds() {
    let _guard = gpu_test_lock();
    let config = crate::metal::test_fixtures::config();
    let owner = Box::new(crate::metal::test_fixtures::owned_weights(
        &config,
        0xD20B_0DE5,
    ));
    // SAFETY: the owner moves into the model with the pass; the model's `Drop`
    // order is what this test checks.
    let pass = unsafe { crate::metal::MetalForwardPass::with_owned_weights(&config, &owner, 8) };
    let pass = match pass {
        Ok(pass) => pass,
        Err(err) => {
            assert!(
                std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
                "LATTICE_METAL_TEST_ENFORCE=1 but pass construction failed: {err}"
            );
            eprintln!(
                "[METAL_TEST_SKIP] context=qwen_model_drop_order \
                 reason=forward_pass_construct_failed error={err}"
            );
            return;
        }
    };
    let mut model = build_cache_test_model(ModelInferenceConfig::default(), config.hidden_size);
    model.metal = Some(Mutex::new(pass));
    model._storage = ManuallyDrop::new(Some(owner));

    drop_log::take();
    drop(model);
    let events = drop_log::take();
    let pass_at = events
        .iter()
        .position(|e| *e == drop_log::METAL_PASS)
        .expect("the Metal pass is released");
    let storage_at: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| **e == drop_log::PROJECTION_STORAGE)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(storage_at.len(), 4 * config.num_hidden_layers, "{events:?}");
    assert!(storage_at.iter().all(|&i| i > pass_at), "{events:?}");
}
