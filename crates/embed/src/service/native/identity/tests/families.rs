use super::*;

fn bge_variant_service(
    dir: &Path,
    family: EmbeddingModel,
    mode: IdentityMode,
) -> NativeEmbeddingService {
    let mut service = NativeEmbeddingService::with_model(family)
        .with_identity_mode(mode)
        .unwrap();
    service.model_directory = Some(dir.to_path_buf());
    service
}

async fn variant_result(
    service: &NativeEmbeddingService,
    family: EmbeddingModel,
    role: EmbeddingRole,
) -> IdentifiedEmbeddings {
    service
        .embed_identified(&["hello".into()], family, role)
        .await
        .unwrap()
}

#[tokio::test]
async fn bge_base_large_report_full_identity_matches_small_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = Inputs::new(false, 0);
    inputs.write(dir.path());
    let small = NativeEmbeddingService::with_bge_small_directory(dir.path());
    let small_result = result(&small, EmbeddingRole::Generic).await;
    let small_golden = inputs.expected(IdentityMode::Full, "wordpiece-json", &inputs.reads());
    assert_eq!(known(&small_result.identity), small_golden);
    let mut ids = Vec::new();
    for (family, domain) in [
        (EmbeddingModel::BgeBaseEnV15, "bge-base-native-v1"),
        (EmbeddingModel::BgeLargeEnV15, "bge-large-native-v1"),
    ] {
        let service = bge_variant_service(dir.path(), family, IdentityMode::Full);
        let (generic, concurrent) = tokio::join!(
            variant_result(&service, family, EmbeddingRole::Generic),
            variant_result(&service, family, EmbeddingRole::Generic),
        );
        assert_eq!(generic.embeddings, concurrent.embeddings);
        assert!(generic.identity.known_match(&concurrent.identity));
        let query = variant_result(&service, family, EmbeddingRole::Query).await;
        let passage = variant_result(&service, family, EmbeddingRole::Passage).await;
        let expected = inputs.expected_for_family(
            IdentityMode::Full,
            "wordpiece-json",
            &inputs.reads(),
            expected_tokenizer_policy("wordpiece-json"),
            ExpectedFamily::Bge(domain),
        );
        assert_eq!(known(&generic.identity), expected);
        assert_eq!(known(&query.identity), expected);
        assert_eq!(known(&passage.identity), expected);
        assert_ne!(expected, small_golden);
        assert_eq!(generic.embeddings[0].len(), 4);
        assert!(generic.embeddings[0].iter().all(|value| value.is_finite()));
        let mut reference = BertModel::from_directory(dir.path()).unwrap();
        reference.set_pooling(lattice_compute::pool::BertPooling::CLS);
        assert_eq!(generic.embeddings[0], reference.encode("hello").unwrap());
        let query_text = format!("{}hello", family.query_instruction().unwrap());
        assert_eq!(query.embeddings[0], reference.encode(&query_text).unwrap());
        assert_eq!(passage.embeddings[0], reference.encode("hello").unwrap());
        let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
            panic!("expected BERT");
        };
        assert_eq!(model.pooling(), lattice_compute::pool::BertPooling::CLS);
        ids.push(expected);
        let header = variant_result(
            &bge_variant_service(dir.path(), family, IdentityMode::Header),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        assert!(matches!(
            header.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
    }
    assert_ne!(ids[0], ids[1]);
    assert_eq!(
        known(&result(&small, EmbeddingRole::Generic).await.identity),
        small_golden
    );
}

#[tokio::test]
async fn bge_variant_full_identity_tracks_each_consumed_input() {
    let baseline = Inputs::new(false, 0);
    for family in [EmbeddingModel::BgeBaseEnV15, EmbeddingModel::BgeLargeEnV15] {
        let dir = tempfile::tempdir().unwrap();
        baseline.write(dir.path());
        let first = variant_result(
            &bge_variant_service(dir.path(), family, IdentityMode::Full),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        for input in ["config", "tokenizer", "weights"] {
            let dir = tempfile::tempdir().unwrap();
            let mut changed = Inputs::new(input == "weights", 0);
            if input == "config" {
                changed.config.push(b' ');
            }
            if input == "tokenizer" {
                changed.tokenizer.push(b' ');
            }
            changed.write(dir.path());
            let other = variant_result(
                &bge_variant_service(dir.path(), family, IdentityMode::Full),
                family,
                EmbeddingRole::Generic,
            )
            .await;
            assert!(
                !first.identity.known_match(&other.identity),
                "{family:?} {input}"
            );
            assert_eq!(other.embeddings[0].len(), 4);
        }
    }
}

#[tokio::test]
async fn bge_variant_missing_config_returns_unavailable() {
    use lattice_inference::bert_pooling_fixture::write_checkpoint;
    let parent = tempfile::tempdir().unwrap();
    let dir = parent.path().join("checkpoint");
    write_checkpoint(&dir).unwrap();
    std::fs::remove_file(dir.join("config.json")).unwrap();
    for mode in [WeightDigestMode::Full, WeightDigestMode::Header] {
        let mut requests = 0;
        let model =
            BertModel::from_directory_with_digest_mode(&dir, mode, &mut |_| requests += 1).unwrap();
        assert!(model.load_report().is_none());
        assert_eq!(requests, 0, "{mode:?}");
    }
    for family in [EmbeddingModel::BgeBaseEnV15, EmbeddingModel::BgeLargeEnV15] {
        let model = bge_variant_service(&dir, family, IdentityMode::Full);
        let output = variant_result(&model, family, EmbeddingRole::Generic).await;
        assert!(matches!(
            output.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
        assert_eq!(output.embeddings[0].len(), 384);
    }
}

#[tokio::test]
async fn bge_variant_failed_load_returns_no_identified_vector() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    std::fs::remove_file(dir.path().join("model.safetensors")).unwrap();
    for family in [EmbeddingModel::BgeBaseEnV15, EmbeddingModel::BgeLargeEnV15] {
        let service = bge_variant_service(dir.path(), family, IdentityMode::Full);
        let result = service
            .embed_identified(&["hello".into()], family, EmbeddingRole::Generic)
            .await;
        assert!(result.is_err());
    }
}

fn e5_expected(inputs: &Inputs, family: &str) -> String {
    inputs.expected_for_family(
        IdentityMode::Full,
        "sentencepiece-json",
        &inputs.reads(),
        sentencepiece_policy(),
        ExpectedFamily::E5(family),
    )
}

#[tokio::test]
async fn e5_full_identity_uses_actual_sentencepiece_mean_and_role_policy() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = e5_inputs(false);
    inputs.write(dir.path());
    let mut ids = Vec::new();
    for (family, domain) in [
        (
            EmbeddingModel::MultilingualE5Small,
            "multilingual-e5-small-native-v1",
        ),
        (
            EmbeddingModel::MultilingualE5Base,
            "multilingual-e5-base-native-v2",
        ),
    ] {
        let service = bge_variant_service(dir.path(), family, IdentityMode::Full);
        let (generic, concurrent) = tokio::join!(
            variant_result(&service, family, EmbeddingRole::Generic),
            variant_result(&service, family, EmbeddingRole::Generic),
        );
        assert_eq!(generic.embeddings, concurrent.embeddings);
        assert!(generic.identity.known_match(&concurrent.identity));
        let query = variant_result(&service, family, EmbeddingRole::Query).await;
        let passage = variant_result(&service, family, EmbeddingRole::Passage).await;
        let expected = e5_expected(&inputs, domain);
        for output in [&generic, &query, &passage] {
            assert_eq!(known(&output.identity), expected);
            assert_eq!(output.embeddings[0].len(), 4);
            assert!(output.embeddings[0].iter().all(|v| v.is_finite()));
            assert_eq!(output.backends, vec![Some(EmbeddingBackend::Cpu)]);
        }
        let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
            panic!("expected BERT");
        };
        assert_eq!(model.pooling(), lattice_compute::pool::BertPooling::Mean);
        assert_eq!(
            model.load_report().unwrap().tokenizer_format(),
            "sentencepiece-json"
        );
        for (text, expected_ids) in [
            ("hello", &[4u32][..]),
            ("query: hello", &[2, 4][..]),
            ("passage: hello", &[3, 4][..]),
        ] {
            let tokens = model.tokenizer().tokenize(text);
            assert_eq!(&tokens.input_ids[..tokens.real_length], expected_ids);
        }
        let mut reference = BertModel::from_directory(dir.path()).unwrap();
        reference.set_pooling(lattice_compute::pool::BertPooling::Mean);
        assert_eq!(generic.embeddings[0], reference.encode("hello").unwrap());
        assert_eq!(
            query.embeddings[0],
            reference.encode("query: hello").unwrap()
        );
        assert_eq!(
            passage.embeddings[0],
            reference.encode("passage: hello").unwrap()
        );
        reference.set_pooling(lattice_compute::pool::BertPooling::CLS);
        assert_ne!(
            query.embeddings[0],
            reference.encode("query: hello").unwrap()
        );
        assert_ne!(generic.embeddings[0], query.embeddings[0]);
        assert_ne!(query.embeddings[0], passage.embeddings[0]);
        ids.push(expected);
        let header = variant_result(
            &bge_variant_service(dir.path(), family, IdentityMode::Header),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        assert!(matches!(
            header.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
    }
    assert_ne!(ids[0], ids[1]);
}

#[tokio::test]
async fn e5_full_identity_tracks_loaded_config_tokenizer_and_weights() {
    let baseline = e5_inputs(false);
    for (family, domain) in [
        (
            EmbeddingModel::MultilingualE5Small,
            "multilingual-e5-small-native-v1",
        ),
        (
            EmbeddingModel::MultilingualE5Base,
            "multilingual-e5-base-native-v2",
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        baseline.write(dir.path());
        let first = variant_result(
            &bge_variant_service(dir.path(), family, IdentityMode::Full),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        assert_eq!(known(&first.identity), e5_expected(&baseline, domain));
        for input in ["config", "tokenizer", "weights"] {
            let dir = tempfile::tempdir().unwrap();
            let mut changed = e5_inputs(input == "weights");
            if input == "config" {
                changed.config.push(b' ');
            }
            if input == "tokenizer" {
                changed.tokenizer.push(b' ');
            }
            changed.write(dir.path());
            let other = variant_result(
                &bge_variant_service(dir.path(), family, IdentityMode::Full),
                family,
                EmbeddingRole::Generic,
            )
            .await;
            assert_eq!(known(&other.identity), e5_expected(&changed, domain));
            assert!(
                !first.identity.known_match(&other.identity),
                "{family:?} {input}"
            );
        }
    }
}

#[tokio::test]
async fn e5_missing_config_or_report_is_unavailable_and_failed_load_is_error() {
    use lattice_inference::bert_pooling_fixture::write_checkpoint;
    let parent = tempfile::tempdir().unwrap();
    let dir = parent.path().join("checkpoint");
    write_checkpoint(&dir).unwrap();
    for family in [
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::MultilingualE5Base,
    ] {
        let service = NativeEmbeddingService::with_model(family);
        let loaded = load_with_acquisition(
            service.model_config,
            IdentityMode::Full,
            |_| BertModel::from_directory(&dir).map_err(|e| e.to_string()),
            identify,
        )
        .unwrap();
        assert!(service.model.set(Ok(loaded)).is_ok());
        let result = variant_result(&service, family, EmbeddingRole::Generic).await;
        assert!(matches!(
            result.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
    }
    std::fs::remove_file(dir.join("config.json")).unwrap();
    for family in [
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::MultilingualE5Base,
    ] {
        let service = bge_variant_service(&dir, family, IdentityMode::Full);
        let output = variant_result(&service, family, EmbeddingRole::Generic).await;
        assert!(matches!(
            output.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
        assert_eq!(output.embeddings[0].len(), 384);
    }
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    for family in [
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::MultilingualE5Base,
    ] {
        let result = bge_variant_service(&dir, family, IdentityMode::Full)
            .embed_identified(&["hello".into()], family, EmbeddingRole::Generic)
            .await;
        assert!(result.is_err());
    }
}

#[tokio::test]
#[ignore = "requires explicit real E5 small and base checkpoint directories"]
async fn e5_real_checkpoint_full_identity_gate() {
    for (env_name, family, dimension) in [
        (
            "LATTICE_E5_SMALL_MODEL_DIR",
            EmbeddingModel::MultilingualE5Small,
            384,
        ),
        (
            "LATTICE_E5_BASE_MODEL_DIR",
            EmbeddingModel::MultilingualE5Base,
            768,
        ),
    ] {
        let path = std::env::var_os(env_name)
            .unwrap_or_else(|| panic!("{env_name} is required; no skip permitted"));
        let dir = std::path::PathBuf::from(path);
        for name in ["config.json", "model.safetensors", "tokenizer.json"] {
            assert!(dir.join(name).is_file(), "{env_name} must contain {name}");
        }
        let service = bge_variant_service(&dir, family, IdentityMode::Full);
        let generic = variant_result(&service, family, EmbeddingRole::Generic).await;
        let query = variant_result(&service, family, EmbeddingRole::Query).await;
        let passage = variant_result(&service, family, EmbeddingRole::Passage).await;
        for output in [&generic, &query, &passage] {
            assert!(
                matches!(&output.identity, EmbeddingSpaceIdentity::Known(id) if id.mode() == IdentityMode::Full)
            );
            assert_eq!(output.embeddings[0].len(), dimension);
            assert!(output.embeddings[0].iter().all(|value| value.is_finite()));
            assert_eq!(output.backends, vec![Some(EmbeddingBackend::Cpu)]);
        }
        assert!(generic.identity.known_match(&query.identity));
        assert!(generic.identity.known_match(&passage.identity));
        println!("E5_IDENTITY_REAL_CHECKPOINT_OK {env_name} dimension={dimension}");
    }
}

#[test]
fn bge_and_e5_descriptors_reject_backend_key_in_witness() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let mut model = BertModel::from_directory_with_report(dir.path()).unwrap();
    for family in [
        EmbeddingModel::BgeSmallEnV15,
        EmbeddingModel::BgeBaseEnV15,
        EmbeddingModel::BgeLargeEnV15,
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::MultilingualE5Base,
    ] {
        model.set_pooling(family.bert_pooling().unwrap());
        let recipe = match family {
            EmbeddingModel::BgeSmallEnV15 => descriptor(&model, IdentityMode::Full),
            EmbeddingModel::BgeBaseEnV15 | EmbeddingModel::BgeLargeEnV15 => {
                bge_variant_descriptor(&model, IdentityMode::Full, family)
            }
            _ => e5_descriptor(&model, IdentityMode::Full, family).unwrap(),
        }
        .expect("reported producer descriptor");
        assert!(
            recipe.canonical_bytes().is_ok(),
            "{family:?} descriptor must encode"
        );
        assert!(
            backend_free(&recipe),
            "{family:?} descriptor contains backend key"
        );
        for key in ["backend", "backend.control"] {
            let mut mutant = recipe.clone();
            mutant.policy.push(PolicyEntry {
                key: key.into(),
                value: PolicyValue::String("control".into()),
            });
            assert!(!backend_free(&mutant), "control must reject {key}");
        }
    }
}

#[tokio::test]
async fn bge_identified_batch_reports_cpu_per_vector() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    for family in [
        EmbeddingModel::BgeSmallEnV15,
        EmbeddingModel::BgeBaseEnV15,
        EmbeddingModel::BgeLargeEnV15,
    ] {
        let model = bge_variant_service(dir.path(), family, IdentityMode::Full);
        let output = model
            .embed_identified(
                &["hello".into(), "hello hello".into()],
                family,
                EmbeddingRole::Generic,
            )
            .await
            .unwrap();
        assert!(matches!(output.identity, EmbeddingSpaceIdentity::Known(_)));
        assert_eq!(output.embeddings.len(), 2);
        assert!(
            output
                .embeddings
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
        assert_eq!(output.backends, vec![Some(EmbeddingBackend::Cpu); 2]);
    }
}

fn sentencepiece_policy() -> Vec<(String, Vec<u8>)> {
    let mut policy = Vec::new();
    policy.push((
        "tokenizer.effective.program".into(),
        string("sentencepiece-single-v2"),
    ));
    for (key, value) in [
        ("tokenizer.effective.max_seq_len", 8),
        ("tokenizer.effective.vocab_size", 6),
        ("tokenizer.effective.pad.value", 0),
        ("tokenizer.effective.unk.value", 1),
        ("tokenizer.effective.byte_fallback.count", 0),
        ("tokenizer.effective.added.count", 0),
    ] {
        policy.push((key.into(), unsigned(value)));
    }
    for (key, value) in [
        ("tokenizer.effective.add_bos", false),
        ("tokenizer.effective.add_eos", false),
        ("tokenizer.effective.dummy_prefix", true),
        ("tokenizer.effective.remove_extra_whitespaces", true),
        ("tokenizer.effective.escape_whitespaces", true),
        ("tokenizer.effective.pad.present", true),
        ("tokenizer.effective.unk.present", true),
        ("tokenizer.effective.bos.present", false),
        ("tokenizer.effective.eos.present", false),
    ] {
        policy.push((key.into(), boolean(value)));
    }
    policy.push(("tokenizer.effective.min_score".into(), float32(0.0)));
    policy
}

fn minilm_expected(inputs: &Inputs, family: &str, sentencepiece: bool) -> String {
    let (format, settings) = if sentencepiece {
        ("sentencepiece-json", sentencepiece_policy())
    } else {
        (
            "wordpiece-json",
            expected_tokenizer_policy("wordpiece-json"),
        )
    };
    inputs.expected_for_family(
        IdentityMode::Full,
        format,
        &inputs.reads(),
        settings,
        ExpectedFamily::MiniLm(family),
    )
}

fn minilm_cases() -> [(EmbeddingModel, &'static str, bool); 2] {
    [
        (
            EmbeddingModel::AllMiniLmL6V2,
            "all-minilm-l6-v2-native-v2",
            false,
        ),
        (
            EmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
            "paraphrase-multilingual-minilm-l12-v2-native-v2",
            true,
        ),
    ]
}

fn minilm_inputs(sentencepiece: bool, changed_weights: bool) -> Inputs {
    if sentencepiece {
        e5_inputs(changed_weights)
    } else {
        Inputs::new(changed_weights, 0)
    }
}

#[tokio::test]
async fn minilm_full_identity_binds_actual_loader_and_unprefixed_mean_vectors() {
    for (family, domain, sentencepiece) in minilm_cases() {
        let dir = tempfile::tempdir().unwrap();
        let inputs = minilm_inputs(sentencepiece, false);
        inputs.write(dir.path());
        let service = bge_variant_service(dir.path(), family, IdentityMode::Full);
        let text = if sentencepiece {
            "query: hello"
        } else {
            "hello hello"
        };
        let mut results = Vec::new();
        for role in [
            EmbeddingRole::Generic,
            EmbeddingRole::Query,
            EmbeddingRole::Passage,
        ] {
            let result = service
                .embed_identified(&[text.into()], family, role)
                .await
                .unwrap();
            assert_eq!(
                known(&result.identity),
                minilm_expected(&inputs, domain, sentencepiece)
            );
            assert_eq!(result.embeddings[0].len(), 4);
            assert!(result.embeddings[0].iter().all(|v| v.is_finite()));
            assert_eq!(result.backends, vec![Some(EmbeddingBackend::Cpu)]);
            results.push(result);
        }
        assert_eq!(results[0].embeddings, results[1].embeddings);
        assert_eq!(results[0].embeddings, results[2].embeddings);
        let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
            panic!("expected BERT")
        };
        assert_eq!(model.pooling(), lattice_compute::pool::BertPooling::Mean);
        assert_eq!(
            model.load_report().unwrap().tokenizer_format(),
            if sentencepiece {
                "sentencepiece-json"
            } else {
                "wordpiece-json"
            }
        );
        let tokens = model.tokenizer().tokenize(text);
        let expected_ids: &[u32] = if sentencepiece {
            &[2, 4]
        } else {
            &[2, 5, 5, 3]
        };
        assert_eq!(&tokens.input_ids[..tokens.real_length], expected_ids);
        let mut reference = BertModel::from_directory(dir.path()).unwrap();
        reference.set_pooling(lattice_compute::pool::BertPooling::Mean);
        assert_eq!(results[0].embeddings[0], reference.encode(text).unwrap());
        reference.set_pooling(lattice_compute::pool::BertPooling::CLS);
        assert_ne!(results[0].embeddings[0], reference.encode(text).unwrap());
        let header = variant_result(
            &bge_variant_service(dir.path(), family, IdentityMode::Header),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        assert!(matches!(
            header.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
    }
}

/// The loader refuses a weight that is not finite, but finite weights can overflow: the row of
/// "hello" and the row of its position add up to an infinity, and the layer norm makes NaN of it.
#[tokio::test]
async fn a_vector_with_a_nan_is_an_error_that_names_its_text() {
    let model = EmbeddingModel::AllMiniLmL6V2;
    let dir = tempfile::tempdir().unwrap();
    let mut inputs = Inputs::new(false, 0);
    // The word table has 6 rows of 4 values, and the position table follows it.
    for index in [5 * 4, 6 * 4 + 4] {
        let at = 8 + inputs.header.len() + index * size_of::<f32>();
        inputs.weights[at..][..4].copy_from_slice(&f32::MAX.to_le_bytes());
    }
    inputs.write(dir.path());
    let service = bge_variant_service(dir.path(), model, IdentityMode::Full);
    let role = EmbeddingRole::Generic;

    let good = ["x".to_owned(), "x x".to_owned()];
    let vectors = service.embed(&good, model).await.unwrap();
    assert!(vectors.iter().flatten().all(|v| v.is_finite()));

    let bad = ["x".to_owned(), "hello".to_owned()];
    for error in [
        service.embed(&bad, model).await.unwrap_err(),
        service
            .embed_with_report(&bad, model, role)
            .await
            .unwrap_err(),
        service
            .embed_identified(&bad, model, role)
            .await
            .unwrap_err(),
    ] {
        assert!(matches!(error, EmbedError::InferenceFailed(_)), "{error:?}");
        assert!(
            error.to_string().contains("the vector of text 1 "),
            "{error}"
        );
    }
}

#[tokio::test]
async fn minilm_full_identity_changes_with_each_consumed_content() {
    for (family, domain, sentencepiece) in minilm_cases() {
        let dir = tempfile::tempdir().unwrap();
        let baseline = minilm_inputs(sentencepiece, false);
        baseline.write(dir.path());
        let first = variant_result(
            &bge_variant_service(dir.path(), family, IdentityMode::Full),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        assert_eq!(
            known(&first.identity),
            minilm_expected(&baseline, domain, sentencepiece)
        );
        for input in ["config", "tokenizer", "weights"] {
            let changed_dir = tempfile::tempdir().unwrap();
            let mut changed = minilm_inputs(sentencepiece, input == "weights");
            if input == "config" {
                changed.config.push(b' ');
            }
            if input == "tokenizer" {
                changed.tokenizer.push(b' ');
            }
            changed.write(changed_dir.path());
            let other = variant_result(
                &bge_variant_service(changed_dir.path(), family, IdentityMode::Full),
                family,
                EmbeddingRole::Generic,
            )
            .await;
            assert_eq!(
                known(&other.identity),
                minilm_expected(&changed, domain, sentencepiece)
            );
            assert!(
                !first.identity.known_match(&other.identity),
                "{family:?} {input}"
            );
        }
    }
}

#[tokio::test]
async fn minilm_missing_config_or_report_is_unavailable_and_failed_load_is_error() {
    use lattice_inference::bert_pooling_fixture::write_checkpoint;
    let parent = tempfile::tempdir().unwrap();
    let dir = parent.path().join("checkpoint");
    write_checkpoint(&dir).unwrap();
    for (family, _, _) in minilm_cases() {
        let service = NativeEmbeddingService::with_model(family);
        let loaded = load_with_acquisition(
            service.model_config,
            IdentityMode::Full,
            |_| BertModel::from_directory(&dir).map_err(|e| e.to_string()),
            identify,
        )
        .unwrap();
        assert!(service.model.set(Ok(loaded)).is_ok());
        let result = variant_result(&service, family, EmbeddingRole::Generic).await;
        assert!(matches!(
            result.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
        assert_eq!(result.backends, vec![None]);
    }
    std::fs::remove_file(dir.join("config.json")).unwrap();
    for (family, _, _) in minilm_cases() {
        let result = variant_result(
            &bge_variant_service(&dir, family, IdentityMode::Full),
            family,
            EmbeddingRole::Generic,
        )
        .await;
        assert!(matches!(
            result.identity,
            EmbeddingSpaceIdentity::Unavailable
        ));
        assert_eq!(result.backends, vec![None]);
    }
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    for (family, _, _) in minilm_cases() {
        assert!(
            bge_variant_service(&dir, family, IdentityMode::Full)
                .embed_identified(&["hello".into()], family, EmbeddingRole::Generic)
                .await
                .is_err()
        );
    }
}

#[test]
fn minilm_descriptors_exclude_backend_keys_and_wrong_families() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let mut model = BertModel::from_directory_with_report(dir.path()).unwrap();
    model.set_pooling(lattice_compute::pool::BertPooling::Mean);
    let mut family_ids = Vec::new();
    for (family, _, _) in minilm_cases() {
        let recipe = minilm_descriptor(&model, IdentityMode::Full, family)
            .unwrap()
            .unwrap();
        family_ids.push(actual_id(&recipe));
        assert!(recipe.canonical_bytes().is_ok());
        assert!(backend_free(&recipe));
        for key in ["backend", "backend.control"] {
            let mut mutant = recipe.clone();
            mutant.policy.push(PolicyEntry {
                key: key.into(),
                value: PolicyValue::String("control".into()),
            });
            assert!(!backend_free(&mutant));
        }
    }
    assert_ne!(family_ids[0], family_ids[1]);
    assert!(
        minilm_descriptor(
            &model,
            IdentityMode::Full,
            EmbeddingModel::MultilingualE5Small
        )
        .unwrap()
        .is_none()
    );
}

#[tokio::test]
#[ignore = "requires explicit real MiniLM checkpoint directories"]
async fn minilm_real_checkpoint_full_identity_gate() {
    for (env_name, family) in [
        ("LATTICE_MINILM_MODEL_DIR", EmbeddingModel::AllMiniLmL6V2),
        (
            "LATTICE_MULTILINGUAL_MINILM_MODEL_DIR",
            EmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
        ),
    ] {
        let dir = std::path::PathBuf::from(
            std::env::var_os(env_name)
                .unwrap_or_else(|| panic!("{env_name} is required; no skip permitted")),
        );
        for name in ["config.json", "model.safetensors"] {
            assert!(dir.join(name).is_file(), "{env_name} must contain {name}");
        }
        assert!(
            dir.join("tokenizer.json").is_file() || dir.join("vocab.txt").is_file(),
            "{env_name} must contain a tokenizer"
        );
        let service = bge_variant_service(&dir, family, IdentityMode::Full);
        let generic = variant_result(&service, family, EmbeddingRole::Generic).await;
        let query = variant_result(&service, family, EmbeddingRole::Query).await;
        let passage = variant_result(&service, family, EmbeddingRole::Passage).await;
        for result in [&generic, &query, &passage] {
            assert!(
                matches!(&result.identity, EmbeddingSpaceIdentity::Known(id) if id.mode() == IdentityMode::Full)
            );
            assert_eq!(result.embeddings[0].len(), 384);
            assert!(result.embeddings[0].iter().all(|value| value.is_finite()));
            assert_eq!(result.backends, vec![Some(EmbeddingBackend::Cpu)]);
        }
        assert!(generic.identity.known_match(&query.identity));
        assert!(generic.identity.known_match(&passage.identity));
        assert_eq!(generic.embeddings, query.embeddings);
        assert_eq!(generic.embeddings, passage.embeddings);
        println!("MINILM_IDENTITY_REAL_CHECKPOINT_OK {env_name} dimension=384");
    }
}

#[test]
fn e5_and_minilm_role_policy_requires_both_keys() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    let original = descriptor(&model, IdentityMode::Full).unwrap();
    for family in [
        EmbeddingModel::MultilingualE5Small,
        EmbeddingModel::MultilingualE5Base,
        EmbeddingModel::AllMiniLmL6V2,
        EmbeddingModel::ParaphraseMultilingualMiniLmL12V2,
    ] {
        let mut valid = original.clone();
        set_role_policy(&mut valid, family).unwrap();
        for key in ["role.query", "role.passage"] {
            let mut missing = original.clone();
            missing.policy.retain(|entry| entry.key != key);
            let error = set_role_policy(&mut missing, family).unwrap_err();
            assert!(error.contains(key), "{family:?}: {error}");
        }
    }
}

#[test]
fn bert_output_revision_distinguishes_the_earlier_recipes() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let model = BertModel::from_directory_with_report(dir.path()).unwrap();
    let current = descriptor(&model, IdentityMode::Full).unwrap();
    assert_eq!(current.output_revision, "bert-native-output-v3");
    for earlier in ["bert-native-output-v1", "bert-native-output-v2"] {
        let mut previous = current.clone();
        previous.output_revision = earlier.into();
        assert_ne!(actual_id(&current), actual_id(&previous), "{earlier}");
    }
}
