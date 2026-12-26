use super::*;

#[tokio::test]
async fn ordered_l2_changes_the_loaded_bert_identity_and_freezes_at_load() {
    let dir = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(dir.path());
    let service = || NativeEmbeddingService::with_bge_small_directory(dir.path());
    let ordinary = service();
    let initial = result(&ordinary, EmbeddingRole::Generic).await;
    assert!(ordinary.load_with_ordered_l2().await.is_err());

    let ordered = service().load_with_ordered_l2().await.unwrap();
    let changed = result(&ordered, EmbeddingRole::Generic).await;
    assert_ne!(known(&initial.identity), known(&changed.identity));
    let LoadedModel::Bert { model, .. } = ordered.ensure_model().await.unwrap() else {
        panic!("BERT load arm required")
    };
    assert_eq!(
        model.normalization().policy_name(false),
        "l2-ordered-f64-v1"
    );
}

#[tokio::test]
async fn successful_native_once_lock_binds_frozen_inputs_and_roles() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = Inputs::new(false, 0);
    inputs.write(dir.path());
    let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
    assert!(service.model.get().is_none());
    assert_eq!(service.identity_mode, IdentityMode::Full);
    let (generic, query) = tokio::join!(
        result(&service, EmbeddingRole::Generic),
        result(&service, EmbeddingRole::Query)
    );
    let passage = result(&service, EmbeddingRole::Passage).await;
    let expected = inputs.expected(IdentityMode::Full, "wordpiece-json", &inputs.reads());
    for output in [&generic, &query, &passage] {
        assert_eq!(known(&output.identity), expected);
        assert_eq!(output.embeddings[0].len(), 4);
    }
    let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
        panic!("BERT load arm required")
    };
    assert_report(model, &inputs, IdentityMode::Full, &inputs.reads());
    let ordinary = service
        .encode_prepared(&["hello"], EmbeddingModel::BgeSmallEnV15)
        .await
        .unwrap();
    assert_eq!(generic.embeddings, ordinary);
    let replacement = Inputs::new(true, 0);
    let path = dir.path().join("replacement");
    std::fs::write(&path, &replacement.weights).unwrap();
    std::fs::rename(path, dir.path().join("model.safetensors")).unwrap();
    let retained = result(&service, EmbeddingRole::Generic).await;
    assert_eq!(known(&retained.identity), expected);
    assert_eq!(retained.embeddings, generic.embeddings);
    let fresh = NativeEmbeddingService::with_bge_small_directory(dir.path());
    let changed = result(&fresh, EmbeddingRole::Generic).await;
    assert_eq!(
        known(&changed.identity),
        replacement.expected(IdentityMode::Full, "wordpiece-json", &replacement.reads())
    );
    assert_ne!(changed.embeddings, generic.embeddings);
    assert_eq!(known(&generic.identity), expected);
}

#[tokio::test]
async fn tensor_data_only_edit_is_invisible_to_header_and_visible_to_default_full() {
    let a = Inputs::new(false, 0);
    let b = Inputs::new(true, 0);
    assert_eq!(a.header, b.header);
    assert_eq!(a.weights.len(), b.weights.len());
    assert_ne!(a.weights, b.weights);
    for mode in [IdentityMode::Full, IdentityMode::Header] {
        let da = tempfile::tempdir().unwrap();
        let db = tempfile::tempdir().unwrap();
        a.write(da.path());
        b.write(db.path());
        let sa = NativeEmbeddingService::with_bge_small_directory(da.path())
            .with_identity_mode(mode)
            .unwrap();
        let sb = NativeEmbeddingService::with_bge_small_directory(db.path())
            .with_identity_mode(mode)
            .unwrap();
        let ra = result(&sa, EmbeddingRole::Generic).await;
        let rb = result(&sb, EmbeddingRole::Generic).await;
        assert_eq!(
            known(&ra.identity),
            a.expected(mode, "wordpiece-json", &a.reads())
        );
        assert_eq!(
            known(&rb.identity),
            b.expected(mode, "wordpiece-json", &b.reads())
        );
        assert_eq!(
            ra.identity.known_match(&rb.identity),
            mode == IdentityMode::Header
        );
        assert_ne!(ra.embeddings, rb.embeddings);
    }
}

#[test]
fn digest_requests_and_same_open_replacements_bind_the_real_successful_model() {
    let original = Inputs::new(false, 0);
    for mode in [IdentityMode::Full, IdentityMode::Header] {
        for replacement in [Inputs::new(true, 0), Inputs::new(false, 2)] {
            let dir = tempfile::tempdir().unwrap();
            original.write(dir.path());
            let replacement_path = dir.path().join("next.safetensors");
            std::fs::write(&replacement_path, &replacement.weights).unwrap();
            let mut requests = Vec::new();
            let mut replaced = false;
            let model = BertModel::from_directory_with_digest_mode(
                dir.path(),
                weight_mode(mode),
                &mut |request: DigestRequest| {
                    let barrier = match mode {
                        IdentityMode::Full => DigestKind::SafetensorsContent,
                        IdentityMode::Header => DigestKind::SafetensorsRecipe,
                    };
                    if request.kind == barrier && !replaced {
                        std::fs::rename(&replacement_path, dir.path().join("model.safetensors"))
                            .unwrap();
                        replaced = true;
                    }
                    requests.push(request);
                },
            )
            .unwrap();
            assert!(replaced);
            assert_report(&model, &original, mode, &original.reads());
            let mut model = model;
            model.set_pooling(lattice_compute::pool::BertPooling::CLS);
            assert_eq!(
                known(&identify(&model, mode).unwrap()),
                original.expected(mode, "wordpiece-json", &original.reads())
            );
            let content: Vec<_> = requests
                .iter()
                .filter(|request| request.kind == DigestKind::SafetensorsContent)
                .collect();
            assert_eq!(content.len(), usize::from(mode == IdentityMode::Full));
            if let Some(request) = content.first() {
                assert_eq!(request.logical_identifier, "model.safetensors");
                assert_eq!(request.bytes, original.weights.len() as u64);
            }
            let exact: Vec<_> = requests
                .iter()
                .filter(|request| request.kind == DigestKind::ExactBytes)
                .map(|request| (request.logical_identifier.as_str(), request.bytes))
                .collect();
            assert_eq!(
                exact,
                vec![
                    ("config.json", original.config.len() as u64),
                    ("read.0/tokenizer.json", original.tokenizer.len() as u64),
                    ("read.1/tokenizer_config.json", original.cap.len() as u64)
                ]
            );
            assert_eq!(
                requests
                    .iter()
                    .filter(|request| request.kind == DigestKind::SafetensorsRecipe)
                    .count(),
                1
            );
        }
    }
}

#[test]
fn config_and_tokenizer_digest_requests_use_the_consumed_parse_buffers() {
    let inputs = Inputs::new(false, 0);
    for (request_name, file_name) in [
        ("config.json", "config.json"),
        ("read.0/tokenizer.json", "tokenizer.json"),
        ("read.1/tokenizer_config.json", "tokenizer_config.json"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        inputs.write(dir.path());
        let mut replaced = false;
        let mut model = BertModel::from_directory_with_digest_mode(
            dir.path(),
            WeightDigestMode::Full,
            &mut |request| {
                if request.kind == DigestKind::ExactBytes
                    && request.logical_identifier == request_name
                {
                    let path = dir.path().join(file_name);
                    let mut bytes = std::fs::read(&path).unwrap();
                    bytes.push(b' ');
                    let next = dir.path().join("replacement");
                    std::fs::write(&next, bytes).unwrap();
                    std::fs::rename(next, path).unwrap();
                    replaced = true;
                }
            },
        )
        .unwrap();
        assert!(replaced);
        assert_report(&model, &inputs, IdentityMode::Full, &inputs.reads());
        model.set_pooling(lattice_compute::pool::BertPooling::CLS);
        assert_eq!(
            known(&identify(&model, IdentityMode::Full).unwrap()),
            inputs.expected(IdentityMode::Full, "wordpiece-json", &inputs.reads())
        );
        let mut fresh = BertModel::from_directory_with_report(dir.path()).unwrap();
        assert_ne!(fresh.load_report().unwrap().config().digest(), [0; 32]);
        let fresh_bytes = std::fs::read(dir.path().join(file_name)).unwrap();
        assert_ne!(
            fresh_bytes,
            match file_name {
                "config.json" => inputs.config.clone(),
                "tokenizer.json" => inputs.tokenizer.clone(),
                _ => inputs.cap.clone(),
            }
        );
        let mut newer = inputs.clone();
        match file_name {
            "config.json" => newer.config.push(b' '),
            "tokenizer.json" => newer.tokenizer.push(b' '),
            _ => newer.cap.push(b' '),
        }
        fresh.set_pooling(lattice_compute::pool::BertPooling::CLS);
        assert_report(&fresh, &newer, IdentityMode::Full, &newer.reads());
        assert_eq!(
            known(&identify(&fresh, IdentityMode::Full).unwrap()),
            newer.expected(IdentityMode::Full, "wordpiece-json", &newer.reads())
        );
        assert_ne!(
            known(&identify(&fresh, IdentityMode::Full).unwrap()),
            inputs.expected(IdentityMode::Full, "wordpiece-json", &inputs.reads())
        );
    }
}

#[tokio::test]
async fn lazy_failed_loads_and_missing_origins_do_not_mint_known_recipes() {
    let dir = tempfile::tempdir().unwrap();
    let a = Inputs::new(false, 0);
    a.write(dir.path());
    let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
    let b = Inputs::new(true, 0);
    b.write(dir.path());
    let output = result(&service, EmbeddingRole::Generic).await;
    assert_eq!(
        known(&output.identity),
        b.expected(IdentityMode::Full, "wordpiece-json", &b.reads())
    );
    let missing = tempfile::tempdir().unwrap();
    let failed = NativeEmbeddingService::with_bge_small_directory(missing.path());
    assert!(
        failed
            .embed_identified(
                &["hello".into()],
                EmbeddingModel::BgeSmallEnV15,
                EmbeddingRole::Generic
            )
            .await
            .is_err()
    );
    a.write(missing.path());
    assert!(
        failed
            .embed_identified(
                &["hello".into()],
                EmbeddingModel::BgeSmallEnV15,
                EmbeddingRole::Generic
            )
            .await
            .is_err()
    );
    let repaired = NativeEmbeddingService::with_bge_small_directory(missing.path());
    assert_eq!(
        known(&result(&repaired, EmbeddingRole::Generic).await.identity),
        a.expected(IdentityMode::Full, "wordpiece-json", &a.reads())
    );
    let memory = BertModel::from_bytes(
        a.weights.clone(),
        std::str::from_utf8(&a.config).unwrap(),
        std::str::from_utf8(&a.tokenizer).unwrap(),
    )
    .unwrap();
    assert!(memory.load_report().is_none());
    assert!(matches!(
        identify(&memory, IdentityMode::Full).unwrap(),
        EmbeddingSpaceIdentity::Unavailable
    ));
}

#[tokio::test]
async fn valid_header_size_config_and_tokenizer_changes_have_independent_ids() {
    let original = Inputs::new(false, 0);
    for which in 0..4 {
        let mut changed = Inputs::new(false, if which == 0 { 1 } else { 0 });
        if which == 1 {
            changed.config.push(b' ');
        }
        if which == 2 {
            changed.tokenizer.push(b' ');
        }
        if which == 3 {
            changed.cap.extend_from_slice(b" ");
        }
        let dir = tempfile::tempdir().unwrap();
        changed.write(dir.path());
        let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
        let output = result(&service, EmbeddingRole::Generic).await;
        assert_eq!(
            known(&output.identity),
            changed.expected(IdentityMode::Full, "wordpiece-json", &changed.reads())
        );
        assert_ne!(
            known(&output.identity),
            original.expected(IdentityMode::Full, "wordpiece-json", &original.reads())
        );
        if which == 0 {
            assert_ne!(changed.header.len(), original.header.len());
            assert_ne!(changed.weights.len(), original.weights.len());
        }
    }
}

#[tokio::test]
async fn raw_header_reformatting_and_ignored_cap_reads_are_consumed_inputs() {
    let original = Inputs::new(false, 0);
    let mut header_changed = original.clone();
    assert_eq!(header_changed.header.first(), Some(&b'{'));
    assert_eq!(header_changed.header.pop(), Some(b' '));
    header_changed.header.insert(1, b' ');
    let header_end = 8 + header_changed.header.len();
    header_changed.weights[8..header_end].copy_from_slice(&header_changed.header);
    assert_ne!(header_changed.header, original.header);
    assert_eq!(header_changed.weights.len(), original.weights.len());
    assert_eq!(header_changed.header.len(), original.header.len());
    for mode in [IdentityMode::Full, IdentityMode::Header] {
        let dir = tempfile::tempdir().unwrap();
        header_changed.write(dir.path());
        let service = NativeEmbeddingService::with_bge_small_directory(dir.path())
            .with_identity_mode(mode)
            .unwrap();
        let output = result(&service, EmbeddingRole::Generic).await;
        assert_eq!(
            known(&output.identity),
            header_changed.expected(mode, "wordpiece-json", &header_changed.reads())
        );
        assert_ne!(
            known(&output.identity),
            original.expected(mode, "wordpiece-json", &original.reads())
        );
    }
    let mut outputs = Vec::new();
    let mut ids = Vec::new();
    for ignored in [
        b"{".as_slice(),
        b"[".as_slice(),
        b"\xff".as_slice(),
        b"\xfe".as_slice(),
    ] {
        let mut inputs = original.clone();
        inputs.cap = ignored.to_vec();
        let dir = tempfile::tempdir().unwrap();
        inputs.write(dir.path());
        let reads = vec![
            ("tokenizer.json".into(), inputs.tokenizer.clone()),
            ("tokenizer_config.json".into(), inputs.cap.clone()),
            ("config.json".into(), inputs.config.clone()),
        ];
        let service = NativeEmbeddingService::with_bge_small_directory(dir.path());
        let output = result(&service, EmbeddingRole::Generic).await;
        assert_eq!(
            known(&output.identity),
            inputs.expected(IdentityMode::Full, "wordpiece-json", &reads)
        );
        let LoadedModel::Bert { model, .. } = service.model.get().unwrap().as_ref().unwrap() else {
            panic!("BERT required")
        };
        assert_report(model, &inputs, IdentityMode::Full, &reads);
        ids.push(known(&output.identity));
        outputs.push(output.embeddings);
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[2], outputs[3]);
    assert_ne!(ids[0], ids[1]);
    assert_ne!(ids[2], ids[3]);
}

#[test]
fn canceled_queued_initialization_freezes_identity_mode_at_start() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let blocker = runtime.spawn_blocking(move || {
        started_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    started_rx.recv().unwrap();

    let directory = tempfile::tempdir().unwrap();
    let inputs = Inputs::new(false, 0);
    inputs.write(directory.path());
    let service = NativeEmbeddingService::with_bge_small_directory(directory.path());
    let polled_pending = runtime.block_on(async {
        let mut load = Box::pin(service.ensure_loaded());
        std::future::poll_fn(|context| {
            std::task::Poll::Ready(std::future::Future::poll(load.as_mut(), context).is_pending())
        })
        .await
    });
    let unpublished = service.model.get().is_none();
    // The consuming builder drops its input on error; this handle observes the
    // original cell without manufacturing another model or report.
    let observer = NativeEmbeddingService {
        model: service.model.clone(),
        model_config: service.model_config,
        identity_mode: service.identity_mode,
        initialization_started: std::sync::atomic::AtomicBool::new(true),
        model_directory: service.model_directory.clone(),
        restore_saved_embeddings: service.restore_saved_embeddings,
    };
    let change = service.with_identity_mode(IdentityMode::Header);
    let rejected = change.is_err();

    release_tx.send(()).unwrap();
    let (blocker_result, original_output) = runtime.block_on(async {
        let blocker_result = blocker.await;
        let output = observer
            .embed_identified(
                &["hello".into()],
                EmbeddingModel::BgeSmallEnV15,
                EmbeddingRole::Generic,
            )
            .await;
        (blocker_result, output)
    });
    let changed_output = change.ok().map(|changed| {
        runtime.block_on(async {
            changed
                .embed_identified(
                    &["hello".into()],
                    EmbeddingModel::BgeSmallEnV15,
                    EmbeddingRole::Generic,
                )
                .await
        })
    });

    assert!(blocker_result.is_ok());
    assert!(polled_pending);
    assert!(unpublished);
    assert!(
        rejected,
        "mode selection must freeze before queued initialization"
    );
    assert!(changed_output.is_none());
    let original_output = original_output.unwrap();
    assert_eq!(
        known(&original_output.identity),
        inputs.expected(IdentityMode::Full, "wordpiece-json", &inputs.reads())
    );
    assert_eq!(original_output.embeddings[0].len(), 4);

    let before_start = NativeEmbeddingService::with_bge_small_directory(directory.path())
        .with_identity_mode(IdentityMode::Header)
        .unwrap();
    let header = runtime.block_on(result(&before_start, EmbeddingRole::Generic));
    assert_eq!(
        known(&header.identity),
        inputs.expected(IdentityMode::Header, "wordpiece-json", &inputs.reads())
    );
    assert!(before_start.with_identity_mode(IdentityMode::Full).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cached_identity_is_computed_once_per_loaded_service_and_used_by_concurrent_calls() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let directory = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(directory.path());
    let builds = std::sync::Arc::new(AtomicUsize::new(0));
    let sentinel = EmbeddingSpaceIdentity::Known(KnownEmbeddingSpaceId::from_digest(
        IdentityMode::Full,
        [0x5a; 32],
    ));
    let service = std::sync::Arc::new(NativeEmbeddingService::with_bge_small_directory(
        directory.path(),
    ));
    let loaded = load_model_sync_with_bert_acquisition(
        service.model_config,
        service.identity_mode,
        None,
        |_| {
            BertModel::from_directory_with_report(directory.path())
                .map_err(|error| error.to_string())
        },
        |model, mode| {
            builds.fetch_add(1, Ordering::SeqCst);
            assert_eq!(mode, IdentityMode::Full);
            assert_eq!(model.pooling(), lattice_compute::pool::BertPooling::CLS);
            Ok(sentinel.clone())
        },
    )
    .unwrap();
    assert!(service.model.set(Ok(loaded)).is_ok());
    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(8));
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let service = service.clone();
        let barrier = barrier.clone();
        tasks.push(tokio::spawn(async move {
            barrier.wait().await;
            service
                .embed_identified(
                    &["hello".into()],
                    EmbeddingModel::BgeSmallEnV15,
                    EmbeddingRole::Generic,
                )
                .await
                .unwrap()
                .identity
        }));
    }
    for task in tasks {
        let identity = task.await.unwrap();
        assert!(identity.known_match(&sentinel));
    }
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    let fresh = NativeEmbeddingService::with_bge_small_directory(directory.path());
    let fresh_output = result(&fresh, EmbeddingRole::Generic).await;
    assert!(!fresh_output.identity.known_match(&sentinel));
}

#[tokio::test]
async fn identity_error_is_retained_without_failing_ordinary_embedding() {
    let directory = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(directory.path());
    let service = NativeEmbeddingService::with_bge_small_directory(directory.path());
    let loaded = load_model_sync_with_bert_acquisition(
        service.model_config,
        service.identity_mode,
        None,
        |_| {
            BertModel::from_directory_with_report(directory.path())
                .map_err(|error| error.to_string())
        },
        |_, _| Err("identity test failure".into()),
    )
    .unwrap();
    assert!(service.model.set(Ok(loaded)).is_ok());
    service.ensure_loaded().await.unwrap();
    service
        .embed(&["hello".into()], EmbeddingModel::BgeSmallEnV15)
        .await
        .unwrap();
    for _ in 0..2 {
        let error = service
            .embed_identified(
                &["hello".into()],
                EmbeddingModel::BgeSmallEnV15,
                EmbeddingRole::Generic,
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(error, EmbedError::InferenceFailed(ref message) if message == "identity test failure")
        );
    }
}

#[tokio::test]
async fn concurrent_initialization_publishes_one_identity() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let directory = tempfile::tempdir().unwrap();
    let inputs = Inputs::new(false, 0);
    inputs.write(directory.path());
    let service = NativeEmbeddingService::with_bge_small_directory(directory.path());
    let barrier = std::sync::Barrier::new(8);
    let builds = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                barrier.wait();
                let loaded = service.model.get_or_init(|| {
                    load_model_sync_with_bert_acquisition(
                        service.model_config,
                        service.identity_mode,
                        None,
                        |_| {
                            BertModel::from_directory_with_report(directory.path())
                                .map_err(|error| error.to_string())
                        },
                        |model, mode| {
                            builds.fetch_add(1, Ordering::SeqCst);
                            identify(model, mode)
                        },
                    )
                });
                assert!(loaded.is_ok());
            });
        }
    });
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    let output = result(&service, EmbeddingRole::Generic).await;
    assert_eq!(
        known(&output.identity),
        inputs.expected(IdentityMode::Full, "wordpiece-json", &inputs.reads())
    );
}

#[tokio::test]
async fn service_without_a_load_report_retains_unavailable_identity() {
    let directory = tempfile::tempdir().unwrap();
    Inputs::new(false, 0).write(directory.path());
    let service = NativeEmbeddingService::with_bge_small_directory(directory.path());
    let loaded = load_model_sync_with_bert_acquisition(
        service.model_config,
        service.identity_mode,
        None,
        |_| BertModel::from_directory(directory.path()).map_err(|error| error.to_string()),
        identify,
    )
    .unwrap();
    assert!(service.model.set(Ok(loaded)).is_ok());
    let output = result(&service, EmbeddingRole::Generic).await;
    assert!(matches!(
        output.identity,
        EmbeddingSpaceIdentity::Unavailable
    ));
}
