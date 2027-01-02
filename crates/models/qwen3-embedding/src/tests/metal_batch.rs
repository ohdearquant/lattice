use super::*;

/// With a Metal pass, `encode_batch` runs its texts as one packed Metal forward and
/// gives the vectors `encode` gives one text at a time on the same pass.
#[test]
fn metal_encode_batch_packs_the_texts_and_matches_encode() {
    let _guard = gpu_test_lock();
    let config = crate::metal::test_fixtures::config();
    let owner = Box::new(crate::metal::test_fixtures::owned_weights(
        &config,
        0xBA7C_4ED5,
    ));
    // SAFETY: the owner moves into the model with the pass, and the model releases
    // the pass before the owner.
    let pass = unsafe { crate::metal::MetalForwardPass::with_owned_weights(&config, &owner, 32) };
    let pass = match pass {
        Ok(pass) => pass,
        Err(err) => {
            assert!(
                std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
                "LATTICE_METAL_TEST_ENFORCE=1 but pass construction failed: {err}"
            );
            eprintln!(
                "[METAL_TEST_SKIP] context=qwen_metal_encode_batch \
                 reason=forward_pass_construct_failed error={err}"
            );
            return;
        }
    };
    let mut model = build_cache_test_model(
        ModelInferenceConfig {
            eos_token_id: 1,
            rope_table_max_seq_len: 8,
            ..Default::default()
        },
        config.hidden_size,
    );
    // SAFETY: the views borrow the owner's heap storage, which the model keeps in
    // `_storage` and releases after the views.
    let weights: QwenWeights<'static> =
        unsafe { std::mem::transmute(owner.assemble_borrowed_weights()) };
    model.rope = RopeTable::new(config.head_dim, 8, config.rope_theta);
    model.config = config;
    model.tokenizer = Box::new(ForwardFixtureTokenizer);
    model.weights = ManuallyDrop::new(ModelWeights::F32(weights));
    model._storage = ManuallyDrop::new(Some(owner));
    model.metal = Some(pass.into());

    let texts = ["four", "one", "s5", "two", "s9", "one"];
    PACKED_FORWARD_TOKENS.with(|packs| packs.borrow_mut().clear());
    METAL_PACKED_FORWARDS.with(|count| count.set(0));
    let batch = model.encode_batch(&texts).expect("batch");
    assert_eq!(
        PACKED_FORWARD_TOKENS.with(|packs| packs.borrow().clone()),
        vec![4 + 1 + 8 + 2 + 8]
    );
    assert_eq!(METAL_PACKED_FORWARDS.with(std::cell::Cell::get), 1);
    assert_eq!(batch[1], batch[5]);

    let metal = model.metal.as_ref().unwrap();
    assert_eq!(metal.budget, 32);
    let cached = std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel();
        let model = &model;
        metal.pass.run(|_| {
            scope.spawn(move || {
                let _ = tx.send(model.encode_batch(&texts));
            });
            rx.recv_timeout(std::time::Duration::from_secs(30))
        })
    });
    assert_eq!(cached.expect("cache hits waited for Metal").unwrap(), batch);

    for (text, packed) in texts.iter().zip(&batch) {
        let (alone, backend) = model.encode_identified_uncached(text).expect("encode");
        assert_eq!(backend, QwenEmbeddingBackend::Metal);
        assert_eq!(packed.len(), alone.len());
        let gap = packed
            .iter()
            .zip(&alone)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(gap <= 1e-5, "{text}: packed and alone differ by {gap}");
    }
}
