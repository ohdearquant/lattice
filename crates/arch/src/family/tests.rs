use super::*;

fn decoder_loader(request: &LoadRequest) -> Result<Box<dyn DecoderModel>, InferenceError> {
    Err(InferenceError::ModelNotFound(format!(
        "decoder loader ran for {} on {}",
        request.model_dir().display(),
        request.backend()
    )))
}

static TEXT: FamilyDescriptor =
    FamilyDescriptor::decoder("text", &["text_a", "shared"], decoder_loader);
static BOTH: FamilyDescriptor = FamilyDescriptor::decoder("both", &["both_a"], decoder_loader)
    .with_backends(&[Backend::Cpu, Backend::Metal]);
static TEXT_AGAIN: FamilyDescriptor = FamilyDescriptor::decoder("text", &["other"], decoder_loader);
static TEXT_RIVAL: FamilyDescriptor =
    FamilyDescriptor::decoder("rival", &["text_a", "shared"], decoder_loader);
static SELF_CLAIM: FamilyDescriptor =
    FamilyDescriptor::decoder("twice", &["x", "x"], decoder_loader);

fn registry() -> Registry {
    Registry::new(&[&TEXT, &BOTH]).expect("a valid table")
}

fn loader_ran(result: Result<(), InferenceError>) -> bool {
    matches!(
        result,
        Err(InferenceError::ModelNotFound(message)) if message.contains(" loader ran for ")
    )
}

#[test]
fn loader_ran_ignores_a_model_not_found_no_stub_loader_wrote() {
    assert!(!loader_ran(Err(InferenceError::ModelNotFound(
        "model.safetensors not found".to_string()
    ))));
    assert!(!loader_ran(Ok(())));
}

#[test]
fn a_valid_table_keeps_its_order_and_resolves_aliases() {
    let registry = registry();
    let names: Vec<&str> = registry.entries().iter().map(|d| d.name()).collect();
    assert_eq!(names, ["text", "both"]);
    assert_eq!(
        registry
            .resolve(ResolveKey::ModelType("shared"))
            .map(FamilyDescriptor::name),
        Ok("text")
    );
    assert!(
        Registry::new(&[])
            .expect("an empty table")
            .entries()
            .is_empty()
    );
}

#[test]
fn duplicate_names_and_claims_are_refused_when_the_table_is_built() {
    assert_eq!(
        Registry::new(&[&TEXT, &BOTH, &TEXT_AGAIN]).map(|_| ()),
        Err(RegistryError::DuplicateFamily { name: "text" })
    );
    assert_eq!(
        Registry::new(&[&BOTH, &BOTH]).map(|_| ()),
        Err(RegistryError::DuplicateFamily { name: "both" })
    );
    assert_eq!(
        Registry::new(&[&TEXT_RIVAL, &BOTH, &TEXT]).map(|_| ()),
        Err(RegistryError::DuplicateClaim {
            model_type: "shared",
            families: vec!["rival", "text"],
        })
    );
    assert_eq!(
        Registry::new(&[&SELF_CLAIM]).map(|_| ()),
        Err(RegistryError::DuplicateClaim {
            model_type: "x",
            families: vec!["twice", "twice"],
        })
    );
    assert_eq!(
        Registry::new(&[&TEXT, &TEXT_RIVAL])
            .unwrap_err()
            .to_string(),
        "model_type shared is claimed for decoder by more than one family: rival, text"
    );
}

#[test]
fn resolution_distinguishes_unknown_names_from_unclaimed_model_types() {
    let registry = registry();
    assert_eq!(
        registry
            .resolve(ResolveKey::Family("both"))
            .map(FamilyDescriptor::name),
        Ok("both")
    );
    assert_eq!(
        registry
            .resolve(ResolveKey::Family("Text"))
            .map(FamilyDescriptor::name),
        Err(RegistryError::UnavailableFamily {
            name: "Text".into()
        })
    );
    assert_eq!(
        registry
            .resolve(ResolveKey::ModelType("text_"))
            .map(FamilyDescriptor::name),
        Err(RegistryError::UnregisteredModelType {
            model_type: "text_".into()
        })
    );
}

#[test]
fn loading_checks_the_backend_before_the_loader_runs() {
    let cpu = LoadRequest::new("/checkpoint");
    let metal = LoadRequest::new("/checkpoint").with_backend(Backend::Metal);
    assert_eq!(cpu.backend(), Backend::Cpu);
    assert_eq!(metal.model_dir(), Path::new("/checkpoint"));

    assert!(loader_ran(TEXT.load_decoder(&cpu).map(|_| ())));
    assert!(matches!(
        TEXT.load_decoder(&metal).map(|_| ()),
        Err(InferenceError::UnsupportedModel(message)) if message == "family text does not offer the metal backend"
    ));
    assert!(loader_ran(BOTH.load_decoder(&metal).map(|_| ())));
}

#[test]
fn descriptors_report_what_they_were_built_with() {
    assert_eq!(TEXT.backends(), &[Backend::Cpu]);
    assert_eq!(BOTH.backends(), &[Backend::Cpu, Backend::Metal]);
    assert_eq!(TEXT.model_types(), &["text_a", "shared"]);
    assert_eq!(TEXT.name(), "text");
}

#[test]
fn registry_errors_convert_by_cause() {
    assert!(matches!(
        InferenceError::from(RegistryError::DuplicateFamily { name: "a" }),
        InferenceError::InvalidInput(_)
    ));
    let miss = InferenceError::from(RegistryError::UnavailableFamily { name: "a".into() });
    assert!(
        matches!(&miss, InferenceError::UnsupportedModel(m) if m == "family a is not available in this registry"),
        "{miss}"
    );
    assert!(matches!(
        InferenceError::from(RegistryError::DuplicateClaim {
            model_type: "t",
            families: vec!["a", "b"],
        }),
        InferenceError::InvalidInput(_)
    ));
    assert!(matches!(
        InferenceError::from(RegistryError::UnregisteredModelType {
            model_type: "t".into()
        }),
        InferenceError::UnsupportedModel(_)
    ));
}
