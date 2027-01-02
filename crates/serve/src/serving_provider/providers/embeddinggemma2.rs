mod tests {
    use crate::serving_provider::{plan_claimed_text_embeddings, plan_text_embeddings};
    use lattice_arch::embedding_space::{EmbeddingSpaceIdentity, IdentityMode};
    use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
    use lattice_model_embeddinggemma2::test_support::write_checkpoint;

    #[test]
    fn a_checkpoint_directory_gives_the_vectors_and_the_space_of_the_model() {
        #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
        let _gpu = lattice_inference::measurement::gpu_test_lock();
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path()).unwrap();
        let input = ["a b c".to_string(), "d ab".to_string()];

        let service = plan_claimed_text_embeddings(dir.path())
            .unwrap()
            .expect("the model type names this provider")
            .load_identified()
            .unwrap();
        assert_eq!(
            service.representation().loader_format,
            "embeddinggemma2-safetensors"
        );
        assert_eq!(service.representation().dimensions, 768);
        assert_eq!(service.max_context(), 8192);
        let long = "a".repeat(8193);
        let count = service.count_batch(std::slice::from_ref(&long))[0];
        assert!(count.pre_truncation > service.max_context());
        assert_eq!(count.embedded, service.max_context());
        let err = crate::serve::embeddings::text_response(
            &service,
            vec![crate::serve::embeddings::NormalizedEmbeddingItem::Text(
                long,
            )],
            "local",
            false,
        )
        .unwrap_err();
        assert_eq!(err.code(), "context_length_exceeded");

        let model = EmbeddingGemma2Model::from_model_dir(dir.path()).unwrap();
        for (text, counts) in input.iter().zip(service.count_batch(&input)) {
            let ids = model.tokenize(text).unwrap();
            assert_eq!(
                (counts.pre_truncation, counts.embedded),
                (ids.len(), ids.len())
            );
        }
        let (vectors, identity, backend) = service.encode_batch_identified(&input).unwrap();
        assert!(
            matches!(identity, EmbeddingSpaceIdentity::Known(id) if id.mode() == IdentityMode::Full)
        );
        let expected = backend.expect("a batch names its backend");
        #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
        assert_eq!(expected, lattice_arch::family::Backend::Cpu);
        assert_eq!(vectors, service.encode_batch(&input).unwrap());
        for (text, vector) in input.iter().zip(&vectors) {
            let cpu = model.encode(text, None).unwrap();
            let gap = cpu
                .iter()
                .zip(vector)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(gap < 1e-5, "{text}: {gap} on {expected}");
        }
        assert_ne!(vectors[0], vectors[1]);
    }

    #[test]
    fn mean_is_the_only_pooling() {
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path()).unwrap();
        let error = plan_text_embeddings(dir.path(), Some("cls".to_string()))
            .unwrap()
            .load()
            .err()
            .expect("another pooling must be refused");
        assert_eq!(
            error,
            "invalid --embedding-pooling 'cls'; EmbeddingGemma 2 takes 'mean' only"
        );
    }
}
