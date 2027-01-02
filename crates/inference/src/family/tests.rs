use super::*;

#[test]
fn registry_contains_only_enabled_decoders() {
    let registry = registry().expect("valid decoder table");
    assert!(matches!(
        registry.resolve(ResolveKey::ModelType("bert")),
        Err(RegistryError::UnregisteredModelType { .. })
    ));
    assert!(matches!(
        registry.resolve(ResolveKey::Family("embeddinggemma2")),
        Err(RegistryError::UnavailableFamily { .. })
    ));
    #[cfg(not(feature = "qwen35"))]
    assert!(matches!(
        registry.resolve(ResolveKey::Family("qwen35")),
        Err(RegistryError::UnavailableFamily { .. })
    ));
    #[cfg(feature = "qwen35")]
    {
        let family = registry
            .resolve(ResolveKey::ModelType("qwen3_5_moe"))
            .unwrap();
        assert_eq!(family.name(), "qwen35");
        let metal = LoadRequest::new("/nonexistent").with_backend(Backend::Metal);
        assert!(matches!(
            family.load_decoder(&metal).map(|_| ()),
            Err(InferenceError::UnsupportedModel(message)) if message == "family qwen35 does not offer the metal backend"
        ));
        assert!(
            family
                .load_decoder(&LoadRequest::new("/nonexistent"))
                .is_err()
        );
    }
}
