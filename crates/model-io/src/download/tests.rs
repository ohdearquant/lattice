use super::*;

const MODEL_FIXTURE: &[u8] = b"model fixture";
const MODEL_FIXTURE_SHA256: &str =
    "21249a290a4255a0f3ee6685ff7933bffa241c3e35bb13a52dc0c7a679bed3b2";
const TOKENIZER_FIXTURE: &[u8] = b"tokenizer fixture";
const TOKENIZER_FIXTURE_SHA256: &str =
    "c882d95b612f23378308ac1207596a83cf97ed59d57e1b18e12a7085a10bf8e2";
const TOKENIZER_CASES: [(&str, &str); 7] = [
    ("bge-small-en-v1.5", "vocab.txt"),
    ("bge-base-en-v1.5", "vocab.txt"),
    ("bge-large-en-v1.5", "vocab.txt"),
    ("multilingual-e5-small", "tokenizer.json"),
    ("multilingual-e5-base", "tokenizer.json"),
    ("all-minilm-l6-v2", "vocab.txt"),
    ("paraphrase-multilingual-minilm-l12-v2", "tokenizer.json"),
];

#[test]
fn cache_presence_requires_each_models_tokenizer() {
    let root = tempfile::tempdir().unwrap();
    for (name, required) in TOKENIZER_CASES {
        assert_eq!(tokenizer_filename(name), Some(required), "{name}");
        assert_eq!(
            expected_checksums(name).tokenizer.unwrap().0,
            required,
            "{name}"
        );
        let wrong = if required == "vocab.txt" {
            "tokenizer.json"
        } else {
            "vocab.txt"
        };
        let directory = root.path().join(name);
        std::fs::create_dir(&directory).unwrap();
        assert_eq!(
            pinned_tokenizer_filename(&directory),
            Some(required),
            "{name}"
        );
        assert!(
            !has_cached_model_files(&directory),
            "{name}: empty directory"
        );
        std::fs::write(directory.join("model.safetensors"), MODEL_FIXTURE).unwrap();
        assert!(!has_cached_model_files(&directory), "{name}: no tokenizer");
        std::fs::write(directory.join(wrong), TOKENIZER_FIXTURE).unwrap();
        assert!(
            !has_cached_model_files(&directory),
            "{name}: wrong tokenizer alone"
        );
        std::fs::write(directory.join(required), TOKENIZER_FIXTURE).unwrap();
        assert!(
            has_cached_model_files(&directory),
            "{name}: both tokenizers"
        );
        std::fs::remove_file(directory.join(wrong)).unwrap();
        assert!(
            has_cached_model_files(&directory),
            "{name}: correct tokenizer alone"
        );
        for file in ["model.safetensors", required] {
            let marker = directory.join(file);
            std::fs::remove_file(&marker).unwrap();
            std::fs::create_dir(&marker).unwrap();
            assert!(
                !has_cached_model_files(&directory),
                "{name}: {file} is a directory"
            );
            assert!(matches!(
                ensure_model_files_inner(name, root.path(), true),
                Err(InferenceError::ModelNotFound(_))
            ));
            std::fs::remove_dir(&marker).unwrap();
            std::fs::write(&marker, []).unwrap();
            assert!(has_cached_model_files(&directory), "{name}: empty {file}");
            #[cfg(unix)]
            {
                let target = marker.with_extension("target");
                std::fs::rename(&marker, &target).unwrap();
                std::os::unix::fs::symlink(&target, &marker).unwrap();
                assert!(has_cached_model_files(&directory), "{name}: linked {file}");
            }
        }
        std::fs::remove_file(directory.join("model.safetensors")).unwrap();
        assert!(
            !has_cached_model_files(&directory),
            "{name}: missing weights"
        );
    }
}

#[test]
fn unknown_cache_names_do_not_inherit_a_tokenizer_choice() {
    let root = tempfile::tempdir().unwrap();
    for name in [
        "custom-model",
        "custom-e5-model",
        "custom-multilingual-model",
        "prefix-bge-small-en-v1.5",
        "bge-small-en-v1.5-copy",
        "BGE-small-en-v1.5",
        "bge-small-en-v1.5/custom",
        "all-MiniLM-L6-v2",
    ] {
        let directory = root.path().join(name);
        std::fs::create_dir_all(&directory).unwrap();
        for file in ["model.safetensors", "vocab.txt", "tokenizer.json"] {
            std::fs::write(directory.join(file), b"present").unwrap();
        }
        assert!(!has_cached_model_files(&directory), "{name}");
        assert!(
            matches!(
                ensure_model_files_inner(name, root.path(), true),
                Err(InferenceError::UnsupportedModel(_))
            ),
            "{name}"
        );
    }
}

#[test]
fn wrong_tokenizer_is_an_offline_cache_miss_before_checksum_verification() {
    let root = tempfile::tempdir().unwrap();
    for (name, required, wrong) in [
        ("bge-small-en-v1.5", "vocab.txt", "tokenizer.json"),
        ("multilingual-e5-small", "tokenizer.json", "vocab.txt"),
    ] {
        let directory = root.path().join(name);
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join("model.safetensors"), MODEL_FIXTURE).unwrap();
        std::fs::write(directory.join(wrong), TOKENIZER_FIXTURE).unwrap();
        let expected = ExpectedChecksums {
            model_safetensors: Some(MODEL_FIXTURE_SHA256),
            tokenizer: Some((required, TOKENIZER_FIXTURE_SHA256)),
        };
        let result = ensure_model_files_inner_with_checksums(name, root.path(), true, expected);
        assert!(
            matches!(result, Err(InferenceError::ModelNotFound(_))),
            "{name}: wrong tokenizer must take the offline cache-miss branch, got {result:?}"
        );
        assert!(!directory.join(required).exists());
        assert_eq!(
            std::fs::read(directory.join(wrong)).unwrap(),
            TOKENIZER_FIXTURE
        );
        std::fs::rename(directory.join(wrong), directory.join(required)).unwrap();
        assert_eq!(
            ensure_model_files_inner_with_checksums(name, root.path(), true, expected).unwrap(),
            directory,
            "{name}: correct tokenizer must remain a verified offline hit"
        );
    }
}

#[cfg(unix)]
#[test]
fn non_utf8_cache_paths_are_not_hits() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let directory = Path::new(OsStr::from_bytes(b"bge-small-en-v1.5\xff"));
    assert!(directory.file_name().unwrap().to_str().is_none());
    assert!(!has_cached_model_files(directory));
}

// The macOS CI filesystem rejects these names before the cache predicate runs.
#[cfg(target_os = "linux")]
#[test]
fn non_utf8_cache_names_are_not_hits() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let root = tempfile::tempdir().unwrap();
    let directory = root
        .path()
        .join(OsString::from_vec(b"bge-small-en-v1.5\xff".to_vec()));
    std::fs::create_dir(&directory).unwrap();
    for file in ["model.safetensors", "vocab.txt", "tokenizer.json"] {
        std::fs::write(directory.join(file), b"present").unwrap();
    }
    assert!(!has_cached_model_files(&directory));
}

#[cfg(unix)]
#[test]
fn cache_model_names_are_lexical_even_for_directory_symlinks() {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("custom-target");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("model.safetensors"), MODEL_FIXTURE).unwrap();
    std::fs::write(target.join("vocab.txt"), TOKENIZER_FIXTURE).unwrap();
    for (name, expected) in [
        ("bge-small-en-v1.5", true),
        ("multilingual-e5-small", false),
        ("custom-link", false),
    ] {
        let link = root.path().join(name);
        symlink(&target, &link).unwrap();
        assert_eq!(has_cached_model_files(&link), expected, "{name}");
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn every_supported_model_downloads_from_a_pinned_commit_with_checksums() {
    for (name, tokenizer) in TOKENIZER_CASES {
        assert_eq!(canonical_model_name(name).expect("supported"), name);
        let (repo, revision) = hf_source(name).expect("source");
        assert_eq!(canonical_model_name(repo).expect("repo alias"), name);
        assert!(
            revision.len() == 40
                && revision
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "{name}: revision {revision:?} is not a commit id"
        );
        let checksums = expected_checksums(name);
        assert!(
            checksums.model_safetensors.is_some(),
            "{name}: no model checksum"
        );
        assert!(
            checksums.tokenizer.is_some(),
            "{name}: no tokenizer checksum"
        );
        assert_eq!(checksums.tokenizer.unwrap().0, tokenizer, "{name}");
    }
    assert!(hf_source("not-a-model").is_err());
}

#[cfg(all(unix, feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_paths_are_not_group_writable_under_a_group_writable_umask() {
    use std::os::unix::fs::PermissionsExt;
    const ROOT_ENV: &str = "LATTICE_DOWNLOAD_UMASK_CHILD_ROOT";
    if let Some(root) = std::env::var_os(ROOT_ENV) {
        // SAFETY: `umask` has no preconditions; this branch runs only in the child
        // process spawned below, so no other test observes the changed mask.
        unsafe { libc::umask(0o002) };
        let root = PathBuf::from(root);
        let model_dir = root.join("cache").join("all-minilm-l6-v2");
        create_model_dir(&model_dir).expect("create model dir");
        let stale = model_dir.join("model.part");
        std::fs::write(&stale, b"stale").expect("write stale part");
        std::fs::set_permissions(&stale, std::fs::Permissions::from_mode(0o664))
            .expect("make stale part group-writable");
        let (stage, file) = create_download_target(&model_dir.join("model.safetensors"))
            .expect("create download target");
        drop(file);
        let snapshot = root.join(FIXTURE_SNAPSHOT.slug);
        FIXTURE_SNAPSHOT
            .install(&root, |url| {
                Ok(if url.ends_with("/tokenizer.json") {
                    TOKENIZER_FIXTURE
                } else {
                    MODEL_FIXTURE
                })
            })
            .unwrap();
        for path in [
            root.join("cache"),
            model_dir.clone(),
            stage.path.clone(),
            snapshot.join("model.safetensors"),
            snapshot,
        ] {
            let mode = std::fs::metadata(&path).expect("stat").permissions().mode();
            assert_eq!(
                mode & 0o022,
                0,
                "{} is mode {:o}",
                path.display(),
                mode & 0o777
            );
        }
        assert_eq!(std::fs::metadata(&stage.path).expect("stat").len(), 0);
        assert!(!stale.exists());
        let stage_path = stage.path.clone();
        drop(stage);
        assert!(!stage_path.exists());
        return;
    }
    let temp = tempfile::tempdir().expect("tempdir");
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            child_test_name(&download_paths_are_not_group_writable_under_a_group_writable_umask),
            "--nocapture",
            "--test-threads=1",
        ])
        .env(ROOT_ENV, temp.path())
        .output()
        .expect("spawn child test");
    assert_one_child_test_passed(output);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn child_test_name<T>(test: &T) -> &'static str {
    let full_name = std::any::type_name_of_val(test);
    let (_, test_name) = full_name
        .split_once("::")
        .expect("crate-qualified test function");
    test_name
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn assert_one_child_test_passed(output: std::process::Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success()
            && stdout
                .lines()
                .any(|line| line.starts_with("test result: ok. 1 passed;")),
        "child failed: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixture_checksums() -> ExpectedChecksums {
    ExpectedChecksums {
        model_safetensors: Some(MODEL_FIXTURE_SHA256),
        tokenizer: Some(("vocab.txt", TOKENIZER_FIXTURE_SHA256)),
    }
}

fn write_fixture_cache(model: &[u8], tokenizer: &[u8]) -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().expect("create temp cache dir");
    let model_dir = tmp.path().join("all-minilm-l6-v2");
    std::fs::create_dir(&model_dir).expect("create temp model dir");
    std::fs::write(model_dir.join("model.safetensors"), model).expect("write safetensors fixture");
    std::fs::write(model_dir.join("vocab.txt"), tokenizer).expect("write vocab fixture");
    (tmp, model_dir)
}

/// Offline mode + cache miss must error immediately, never attempting a download.
#[test]
fn offline_cache_miss_errors_without_download() {
    let tmp = tempfile::tempdir().expect("create temp root");
    let res = ensure_model_files_inner("all-minilm-l6-v2", &tmp.path().join("missing"), true);
    assert!(
        matches!(res, Err(InferenceError::ModelNotFound(_))),
        "offline + cache miss must return ModelNotFound, got {res:?}"
    );
}

/// Serializes tests in this module that mutate `LATTICE_OFFLINE` in the real
/// process environment. `set_var`/`remove_var` are `unsafe` because they can race
/// with a read on another thread; this is the same per-variable lock convention
/// `forward/metal_qwen35/inner/tests.rs`'s `with_self_spec_env` uses for
/// `LATTICE_SELF_SPEC`. Restores
/// the prior value (including "was unset") on the way out, even if `f` panics.
fn with_lattice_offline_env<R>(value: &str, f: impl FnOnce() -> R) -> R {
    use std::sync::Mutex;
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prior = std::env::var("LATTICE_OFFLINE").ok();
    // SAFETY: serialized by `ENV_LOCK` above — this lock only guards writers of
    // LATTICE_OFFLINE against each other; it does not stop other tests from
    // reading the environment concurrently.
    unsafe {
        std::env::set_var("LATTICE_OFFLINE", value);
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    // SAFETY: see above.
    unsafe {
        match &prior {
            Some(v) => std::env::set_var("LATTICE_OFFLINE", v),
            None => std::env::remove_var("LATTICE_OFFLINE"),
        }
    }
    match result {
        Ok(r) => r,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// `ensure_model_files` reads `LATTICE_OFFLINE` through `env_switch_enabled`, by
/// value, not presence (#1614): `=0` must mean "downloads are fine", not enable
/// fail-closed offline mode by merely being present. `cache_dir` here is a plain
/// file, not a directory, so a cache miss that falls through to the download
/// attempt fails immediately and deterministically at `create_dir_all` — no
/// network access is made either way, so the test cannot hang or flake on it.
#[test]
fn lattice_offline_is_read_by_value_not_presence() {
    let tmp = tempfile::tempdir().expect("create temp root");
    let not_a_dir = tmp.path().join("not-a-directory");
    std::fs::write(&not_a_dir, b"not a directory").expect("write stand-in file");

    let res = with_lattice_offline_env("0", || ensure_model_files("all-minilm-l6-v2", &not_a_dir));

    match res {
        Err(InferenceError::ModelNotFound(msg)) if msg.contains("LATTICE_OFFLINE") => {
            panic!("LATTICE_OFFLINE=0 must not enable offline mode by presence, got: {msg}");
        }
        Err(_) => {
            // Any other error (here: an Io error from the broken cache_dir) proves
            // the offline branch was not taken, which is what this test checks.
        }
        Ok(_) => panic!("a broken cache_dir must not report success"),
    }
}

/// Offline mode still serves a populated cache — it blocks the network, not cache reads.
#[test]
fn verified_offline_cache_hit_succeeds() {
    let (tmp, model_dir) = write_fixture_cache(MODEL_FIXTURE, TOKENIZER_FIXTURE);
    let res = ensure_model_files_inner_with_checksums(
        "all-minilm-l6-v2",
        tmp.path(),
        true,
        fixture_checksums(),
    );
    assert_eq!(
        res.expect("verified offline cache hit must succeed"),
        model_dir
    );
}

#[test]
fn corrupt_cached_model_fails_before_online_download() {
    let (tmp, model_dir) = write_fixture_cache(b"corrupt model fixture", TOKENIZER_FIXTURE);
    let model_path = model_dir.join("model.safetensors");
    let res = ensure_model_files_inner_with_checksums(
        "all-minilm-l6-v2",
        tmp.path(),
        false,
        fixture_checksums(),
    );
    assert!(
        matches!(res, Err(InferenceError::ChecksumMismatch { .. })),
        "corrupt cache hit must fail before download, got {res:?}"
    );
    assert!(
        model_path.exists(),
        "cache-hit verification must preserve caller-managed artifacts"
    );
}

#[test]
fn corrupt_cached_tokenizer_fails_offline_without_deleting_it() {
    let (tmp, model_dir) = write_fixture_cache(MODEL_FIXTURE, b"corrupt tokenizer fixture");
    let tokenizer_path = model_dir.join("vocab.txt");
    let res = ensure_model_files_inner_with_checksums(
        "all-minilm-l6-v2",
        tmp.path(),
        true,
        fixture_checksums(),
    );
    assert!(
        matches!(res, Err(InferenceError::ChecksumMismatch { .. })),
        "corrupt offline cache hit must fail closed, got {res:?}"
    );
    assert!(
        tokenizer_path.exists(),
        "offline verification must preserve the prefetched artifact"
    );
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn downloaded_checksum_mismatch_removes_artifact() {
    let (_tmp, model_dir) = write_fixture_cache(b"corrupt model fixture", TOKENIZER_FIXTURE);
    let model_path = model_dir.join("model.safetensors");
    let res = verify_file_checksum(
        &model_path,
        MODEL_FIXTURE_SHA256,
        ChecksumFailureAction::Remove,
    );
    assert!(
        matches!(res, Err(InferenceError::ChecksumMismatch { .. })),
        "corrupt downloaded artifact must fail verification, got {res:?}"
    );
    assert!(
        !model_path.exists(),
        "failed download verification must retain its self-healing cleanup"
    );
}

#[test]
fn full_cache_missing_pins_refuse_without_removing_artifacts() {
    for expected in [
        ExpectedChecksums {
            model_safetensors: None,
            ..fixture_checksums()
        },
        ExpectedChecksums {
            tokenizer: None,
            ..fixture_checksums()
        },
    ] {
        let temp = tempfile::tempdir().unwrap();
        let model_dir = temp.path().join("all-minilm-l6-v2");
        std::fs::create_dir(&model_dir).unwrap();
        std::fs::write(model_dir.join("model.safetensors"), MODEL_FIXTURE).unwrap();
        std::fs::write(model_dir.join("vocab.txt"), TOKENIZER_FIXTURE).unwrap();
        for offline in [false, true] {
            let result = ensure_model_files_inner_with_checksums(
                "all-minilm-l6-v2",
                temp.path(),
                offline,
                expected,
            );
            assert!(
                matches!(result, Err(InferenceError::Download(_))),
                "{result:?}"
            );
            assert_eq!(
                std::fs::read(model_dir.join("model.safetensors")).unwrap(),
                MODEL_FIXTURE
            );
            assert_eq!(
                std::fs::read(model_dir.join("vocab.txt")).unwrap(),
                TOKENIZER_FIXTURE
            );
        }
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn rejected_download_never_publishes_unverified_bytes() {
    for (filename, expected, rejected) in [
        ("model.safetensors", MODEL_FIXTURE_SHA256, TOKENIZER_FIXTURE),
        ("vocab.txt", TOKENIZER_FIXTURE_SHA256, MODEL_FIXTURE),
        ("tokenizer.json", TOKENIZER_FIXTURE_SHA256, MODEL_FIXTURE),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join(filename);
        let sentinel = temp.path().join("unrelated");
        std::fs::write(&sentinel, b"keep").unwrap();
        let sync_calls = std::cell::Cell::new(0);
        let result = download_with_sync(
            &path,
            expected,
            || Ok(std::io::Cursor::new(rejected)),
            |file| {
                sync_calls.set(sync_calls.get() + 1);
                file.sync_all()
            },
        );
        assert!(
            !path.exists(),
            "rejected bytes were published at the final artifact path"
        );
        assert_eq!(
            sync_calls.get(),
            0,
            "verification must precede synchronization"
        );
        match result {
            Err(InferenceError::ChecksumMismatch {
                file,
                expected: reported,
                actual,
            }) => {
                assert_eq!(file, path.display().to_string());
                assert_eq!(reported, expected);
                assert_eq!(actual, fixture_digest(rejected));
            }
            other => panic!("expected a staged checksum refusal, got {other:?}"),
        }
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep");
        assert_download_entries(temp.path(), &[sentinel, download_lock_path(&path).unwrap()]);
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_sync_failure_prevents_publication_and_cleans_stage() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let sentinel = temp.path().join("unrelated");
    std::fs::write(&sentinel, b"keep").unwrap();
    let sync_calls = std::cell::Cell::new(0);
    let result = download_with_sync(
        &path,
        MODEL_FIXTURE_SHA256,
        || Ok(std::io::Cursor::new(MODEL_FIXTURE)),
        |file| {
            sync_calls.set(sync_calls.get() + 1);
            assert_eq!(file.metadata()?.len(), MODEL_FIXTURE.len() as u64);
            Err(std::io::Error::other(
                "injected file synchronization failure",
            ))
        },
    );
    assert!(
        !path.exists(),
        "a synchronization failure published the final artifact"
    );
    assert_eq!(sync_calls.get(), 1, "synchronization must be attempted");
    match result {
        Err(InferenceError::Io(error)) => {
            assert_eq!(error.to_string(), "injected file synchronization failure")
        }
        other => panic!("expected the synchronization error, got {other:?}"),
    }
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep");
    assert_download_entries(temp.path(), &[sentinel, download_lock_path(&path).unwrap()]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn existing_download_is_verified_without_fetching() {
    for expected in [MODEL_FIXTURE_SHA256, TOKENIZER_FIXTURE_SHA256] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model.safetensors");
        std::fs::write(&path, MODEL_FIXTURE).unwrap();
        let fetches = std::cell::Cell::new(0);
        let result = download_with(&path, expected, || {
            fetches.set(fetches.get() + 1);
            Ok(std::io::Cursor::new(MODEL_FIXTURE))
        });
        assert_eq!(
            fetches.get(),
            0,
            "an existing artifact must not trigger a fetch"
        );
        if expected == MODEL_FIXTURE_SHA256 {
            result.unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), MODEL_FIXTURE);
        } else {
            assert!(
                matches!(result, Err(InferenceError::ChecksumMismatch { .. })),
                "an existing artifact bypassed its pin: {result:?}"
            );
            assert!(
                !path.exists(),
                "partial-cache mismatch must retain removal policy"
            );
        }
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn existing_nonregular_download_target_is_not_a_fetch_candidate() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    std::fs::create_dir(&path).unwrap();
    let fetches = std::cell::Cell::new(0);
    let result = download_with(&path, MODEL_FIXTURE_SHA256, || {
        fetches.set(fetches.get() + 1);
        Ok(std::io::Cursor::new(MODEL_FIXTURE))
    });
    assert_eq!(fetches.get(), 0);
    assert!(matches!(result, Err(InferenceError::Io(_))), "{result:?}");
    assert!(path.is_dir());
}

#[cfg(all(feature = "download", unix, not(target_arch = "wasm32")))]
#[test]
fn dangling_download_target_is_replaced_with_verified_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let missing = temp.path().join("missing");
    std::os::unix::fs::symlink(&missing, &path).unwrap();
    let fetches = std::cell::Cell::new(0);
    let result = download_with(&path, MODEL_FIXTURE_SHA256, || {
        fetches.set(fetches.get() + 1);
        Ok(std::io::Cursor::new(MODEL_FIXTURE))
    });
    result.unwrap();
    assert_eq!(fetches.get(), 1);
    assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
    assert_eq!(std::fs::read(&path).unwrap(), MODEL_FIXTURE);
    assert!(!missing.exists());
    assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap(), path]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn partial_cache_rejects_corrupt_model_before_tokenizer_fetch() {
    let temp = tempfile::tempdir().unwrap();
    let model_dir = temp.path().join("all-minilm-l6-v2");
    std::fs::create_dir(&model_dir).unwrap();
    let model_path = model_dir.join("model.safetensors");
    std::fs::write(&model_path, b"corrupt model").unwrap();
    let mut visited = Vec::new();
    let fetches = std::cell::Cell::new(0);
    let result = ensure_partial_cache_with(
        "all-minilm-l6-v2",
        &model_dir,
        fixture_checksums(),
        |_, path, pin| {
            visited.push(path.to_owned());
            download_with(path, pin, || {
                fetches.set(fetches.get() + 1);
                Ok(std::io::Cursor::new(TOKENIZER_FIXTURE))
            })
        },
    );
    assert!(
        matches!(result, Err(InferenceError::ChecksumMismatch { .. })),
        "{result:?}"
    );
    assert_eq!(visited, std::slice::from_ref(&model_path));
    assert_eq!(
        fetches.get(),
        0,
        "corrupt partial model must fail before fetching its missing tokenizer"
    );
    assert!(!model_path.exists());
    assert!(!model_dir.join("vocab.txt").exists());
    assert_download_entries(&model_dir, &[download_lock_path(&model_path).unwrap()]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn partial_cache_rejects_non_files_before_repair() {
    let name = "all-minilm-l6-v2";
    for (invalid, other) in [
        ("vocab.txt", "model.safetensors"),
        ("model.safetensors", "vocab.txt"),
    ] {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join(name);
        let marker = dir.join(invalid);
        let peer = dir.join(other);
        std::fs::create_dir_all(&marker).unwrap();
        std::fs::write(&peer, b"corrupt").unwrap();
        let before = sha256_hex(&peer).unwrap();
        let mut called = false;
        let result = ensure_partial_cache_with(name, &dir, fixture_checksums(), |_, _, _| {
            called = true;
            Ok(())
        });
        assert!(!called, "repair started with a directory at {invalid}");
        let error = result.unwrap_err().to_string();
        assert!(error.contains(&marker.display().to_string()), "{error}");
        assert!(marker.is_dir());
        assert_eq!(sha256_hex(&peer).unwrap(), before);
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn partial_cache_downloads_with_each_artifacts_own_pin() {
    for (model_name, tokenizer_name) in TOKENIZER_CASES {
        let temp = tempfile::tempdir().unwrap();
        let model_dir = temp.path().join(model_name);
        let expected = ExpectedChecksums {
            model_safetensors: Some(MODEL_FIXTURE_SHA256),
            tokenizer: Some((tokenizer_name, TOKENIZER_FIXTURE_SHA256)),
        };
        let mut visits = Vec::new();
        let mut fetches = 0;
        ensure_partial_cache_with(model_name, &model_dir, expected, |url, path, pin| {
            visits.push((url.to_owned(), path.to_owned(), pin.to_owned()));
            let payload = if path.file_name().unwrap() == "model.safetensors" {
                MODEL_FIXTURE
            } else {
                TOKENIZER_FIXTURE
            };
            download_with(path, pin, || {
                fetches += 1;
                Ok(std::io::Cursor::new(payload))
            })
        })
        .unwrap();
        let (repo, revision) = hf_source(model_name).unwrap();
        let expected_visits: Vec<_> = [
            ("model.safetensors", MODEL_FIXTURE_SHA256),
            (tokenizer_name, TOKENIZER_FIXTURE_SHA256),
        ]
        .into_iter()
        .map(|(name, pin)| {
            (
                format!("https://huggingface.co/{repo}/resolve/{revision}/{name}"),
                model_dir.join(name),
                pin.to_owned(),
            )
        })
        .collect();
        assert_eq!(visits, expected_visits);
        assert_eq!(fetches, 2);
        assert_eq!(
            std::fs::read(model_dir.join("model.safetensors")).unwrap(),
            MODEL_FIXTURE
        );
        assert_eq!(
            std::fs::read(model_dir.join(tokenizer_name)).unwrap(),
            TOKENIZER_FIXTURE
        );
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn partial_cache_removes_corrupt_tokenizer_after_verified_model_download() {
    let temp = tempfile::tempdir().unwrap();
    let model_dir = temp.path().join("all-minilm-l6-v2");
    std::fs::create_dir(&model_dir).unwrap();
    std::fs::write(model_dir.join("vocab.txt"), b"corrupt tokenizer").unwrap();
    let mut fetches = Vec::new();
    let result = ensure_partial_cache_with(
        "all-minilm-l6-v2",
        &model_dir,
        fixture_checksums(),
        |_, path, pin| {
            download_with(path, pin, || {
                fetches.push(path.to_owned());
                Ok(std::io::Cursor::new(MODEL_FIXTURE))
            })
        },
    );
    assert!(
        matches!(result, Err(InferenceError::ChecksumMismatch { .. })),
        "{result:?}"
    );
    assert_eq!(fetches, [model_dir.join("model.safetensors")]);
    assert_eq!(
        std::fs::read(model_dir.join("model.safetensors")).unwrap(),
        MODEL_FIXTURE
    );
    assert!(!model_dir.join("vocab.txt").exists());
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn missing_download_pins_refuse_before_fetch_or_publication() {
    for expected in [
        ExpectedChecksums {
            model_safetensors: None,
            ..fixture_checksums()
        },
        ExpectedChecksums {
            tokenizer: None,
            ..fixture_checksums()
        },
    ] {
        let temp = tempfile::tempdir().unwrap();
        let model_dir = temp.path().join("all-minilm-l6-v2");
        let mut downloads = 0;
        let result =
            ensure_partial_cache_with("all-minilm-l6-v2", &model_dir, expected, |_, _, _| {
                downloads += 1;
                Ok(())
            });
        assert!(
            matches!(result, Err(InferenceError::Download(_))),
            "{result:?}"
        );
        assert_eq!(downloads, 0);
        assert!(!model_dir.exists());
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_agent_keeps_the_connect_timeout_and_redirect_limit_ureq_2_had() {
    let agent = download_agent();
    let config = agent.config();
    assert_eq!(
        config.timeouts().connect,
        Some(std::time::Duration::from_secs(30)),
        "a stalled connect must give up after 30 s, not wait for the OS"
    );
    assert_eq!(config.max_redirects(), 5);
}

#[cfg(all(feature = "download", target_vendor = "apple"))]
#[test]
fn download_agent_uses_native_tls_with_mozilla_roots_on_apple() {
    let agent = download_agent();
    let tls = agent.config().tls_config();
    assert_eq!(
        tls.provider(),
        ureq::tls::TlsProvider::NativeTls,
        "only native-tls is compiled in on Apple targets; the rustls default fails every HTTPS request"
    );
    assert!(matches!(tls.root_certs(), ureq::tls::RootCerts::WebPki));
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn serve_loopback(response: Vec<u8>) -> u16 {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") {
                match stream.read(&mut byte) {
                    Ok(1) => request.push(byte[0]),
                    _ => break,
                }
            }
            let _ = stream.write_all(&response);
        }
    });
    port
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn loopback_reply(status: &str, body: &[u8]) -> Vec<u8> {
    let mut reply = format!(
        "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    reply.extend_from_slice(body);
    reply
}

#[test]
fn file_checksum_matches_sha2_0_10_and_the_fips_180_2_vector() {
    use sha2::{Digest, Sha256};
    let dir = tempfile::tempdir().unwrap();
    let abc = dir.path().join("abc");
    std::fs::write(&abc, b"abc").unwrap();
    assert_eq!(
        sha256_hex(&abc).unwrap(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // Around the block and padding boundaries and the 64 KiB read buffer.
    for len in [
        0usize, 1, 55, 56, 63, 64, 65, 65_535, 65_536, 65_537, 200_003,
    ] {
        let bytes: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
        let path = dir.path().join(format!("f{len}"));
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(
            sha256_hex(&path).unwrap(),
            lattice_inference_core::hex_lower(&Sha256::digest(&bytes)),
            "length {len}"
        );
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn fixture_digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    lattice_inference_core::hex_lower(&Sha256::digest(bytes))
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn assert_download_entries(dir: &Path, expected: &[PathBuf]) {
    let mut actual: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    actual.sort();
    let mut expected = expected.to_vec();
    expected.sort();
    assert_eq!(actual, expected, "unexpected download directory entries");
}

/// Checkpoint files run to gigabytes, far past the 10 MB the HTTP client's
/// own buffered readers stop at, so the body is streamed to disk whole.
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_file_writes_a_body_past_ten_megabytes_whole() {
    let body = vec![b'x'; 11 * 1024 * 1024];
    let port = serve_loopback(loopback_reply("200 OK", &body));
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("model.safetensors");
    download_file(
        &format!("http://127.0.0.1:{port}/model"),
        &path,
        &fixture_digest(&body),
    )
    .expect("download");
    let written = std::fs::read(&path).expect("downloaded file");
    assert_eq!(written.len(), body.len());
    assert!(written == body);
    assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap(), path]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn different_targets_have_independent_live_stages() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let legacy = path.with_extension("part");
    std::fs::write(&legacy, b"legacy stage").unwrap();
    let (first, first_file) = create_download_target(&path).unwrap();
    let (second, second_file) =
        create_download_target(&temp.path().join("tokenizer.json")).unwrap();
    drop(first_file);
    drop(second_file);
    let first_path = first.path.clone();
    let second_path = second.path.clone();
    assert_ne!(first_path, second_path);
    assert!(first_path.exists());
    assert!(second_path.exists());
    assert!(!legacy.exists());
    drop(first);
    assert!(!first_path.exists());
    assert!(second_path.exists());
    drop(second);
    assert!(!second_path.exists());
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 2);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
struct PausedDownloadReader {
    bytes: &'static [u8],
    offset: usize,
    ready: Option<std::sync::mpsc::Sender<()>>,
    resume: std::sync::mpsc::Receiver<()>,
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
impl std::io::Read for PausedDownloadReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if buffer.is_empty() || self.offset == self.bytes.len() {
            return Ok(0);
        }
        if self.offset != 0
            && let Some(ready) = self.ready.take()
        {
            ready.send(()).map_err(std::io::Error::other)?;
            self.resume
                .recv_timeout(std::time::Duration::from_secs(30))
                .map_err(std::io::Error::other)?;
        }
        let count = buffer
            .len()
            .min(self.bytes.len() - self.offset)
            .min(if self.offset == 0 { 3 } else { usize::MAX });
        buffer[..count].copy_from_slice(&self.bytes[self.offset..self.offset + count]);
        self.offset += count;
        Ok(count)
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn concurrent_downloads_publish_only_their_own_complete_bodies() {
    use std::sync::mpsc::channel;
    use std::time::Duration;

    const FIRST: &[u8] = b"first complete download";
    const SECOND: &[u8] = b"second complete download";
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let (first_ready_tx, first_ready_rx) = channel();
    let (second_ready_tx, second_ready_rx) = channel();
    let (first_resume_tx, first_resume_rx) = channel();
    let (second_resume_tx, second_resume_rx) = channel();
    let (first_done_tx, first_done_rx) = channel();
    let first_path = path.clone();
    let first = std::thread::spawn(move || {
        let result = write_download_body(
            PausedDownloadReader {
                bytes: FIRST,
                offset: 0,
                ready: Some(first_ready_tx),
                resume: first_resume_rx,
            },
            &first_path,
        );
        let _ = first_done_tx.send(());
        result
    });
    let first_ready = first_ready_rx.recv_timeout(Duration::from_secs(30));
    let second_path = path.clone();
    let second = std::thread::spawn(move || {
        write_download_body(
            PausedDownloadReader {
                bytes: SECOND,
                offset: 0,
                ready: Some(second_ready_tx),
                resume: second_resume_rx,
            },
            &second_path,
        )
    });
    let contended = download_lock_path(&path).and_then(|lock_path| {
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(lock_path)?;
        Ok(matches!(
            probe.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ))
    });
    let _ = first_resume_tx.send(());
    let first_done = first_done_rx.recv_timeout(Duration::from_secs(30));
    let second_ready = second_ready_rx.recv_timeout(Duration::from_secs(30));
    let first_published = std::fs::read(&path);
    let _ = second_resume_tx.send(());
    let first_result = first.join();
    let second_result = second.join();

    assert!(contended.unwrap(), "live writer must hold the target lock");
    assert!(first_ready.is_ok(), "first writer did not pause");
    assert!(second_ready.is_ok(), "second writer did not pause");
    assert!(first_done.is_ok(), "first writer did not finish");
    first_result.unwrap().unwrap();
    assert_eq!(first_published.unwrap(), FIRST);
    second_result.unwrap().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), SECOND);
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 2);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn interrupted_download_removes_only_its_own_stage() {
    struct Interrupted(bool);
    impl std::io::Read for Interrupted {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if buffer.is_empty() {
                return Ok(0);
            }
            if self.0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "interrupted fixture",
                ));
            }
            self.0 = true;
            buffer[0] = b'x';
            Ok(1)
        }
    }
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let legacy = path.with_extension("part");
    std::fs::write(&path, b"existing artifact").unwrap();
    std::fs::write(&legacy, b"legacy stage").unwrap();
    let (other, other_file) = create_download_target(&temp.path().join("tokenizer.json")).unwrap();
    drop(other_file);
    let result = write_download_body(Interrupted(false), &path);
    assert!(
        matches!(result, Err(InferenceError::Io(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof)
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"existing artifact");
    assert!(!legacy.exists());
    assert!(other.path.exists());
    assert_download_entries(
        temp.path(),
        &[
            path.clone(),
            download_lock_path(&path).unwrap(),
            download_lock_path(&temp.path().join("tokenizer.json")).unwrap(),
            other.path.clone(),
        ],
    );
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn failed_download_publication_removes_its_stage() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    std::fs::create_dir(&path).unwrap();
    std::fs::write(path.join("keep"), b"existing directory").unwrap();
    let result = write_download_body(&b"complete body"[..], &path);
    assert!(matches!(result, Err(InferenceError::Io(_))));
    assert_eq!(
        std::fs::read(path.join("keep")).unwrap(),
        b"existing directory"
    );
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 2);
}

// The macOS CI filesystem rejects this invalid UTF-8 name before staging runs.
#[cfg(all(feature = "download", target_os = "linux"))]
#[test]
fn non_utf8_download_destination_is_preserved() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let temp = tempfile::tempdir().unwrap();
    let path = temp
        .path()
        .join(OsStr::from_bytes(b"model\xff.safetensors"));
    write_download_body(&b"complete body"[..], &path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"complete body");
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 2);
}

/// An error status is a failed download, never a file holding the error page.
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_file_refuses_an_error_status_and_writes_nothing() {
    let port = serve_loopback(loopback_reply("404 Not Found", b"missing"));
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("model.safetensors");
    let result = download_file(
        &format!("http://127.0.0.1:{port}/model"),
        &path,
        MODEL_FIXTURE_SHA256,
    );
    assert!(
        matches!(result, Err(InferenceError::Download(_))),
        "{result:?}"
    );
    assert!(!path.exists());
    assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap()]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn verified_download_waiter_checks_the_published_digest() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    for waiter_pin in [MODEL_FIXTURE_SHA256, TOKENIZER_FIXTURE_SHA256] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model.safetensors");
        let calls = Arc::new(AtomicUsize::new(0));
        let sync_calls = Arc::new(AtomicUsize::new(0));
        let (ready_tx, ready_rx) = channel();
        let (resume_tx, resume_rx) = channel();
        let (event_tx, event_rx) = channel();
        let first_path = path.clone();
        let first_calls = Arc::clone(&calls);
        let first_sync_calls = Arc::clone(&sync_calls);
        let first = std::thread::spawn(move || {
            download_with_sync(
                &first_path,
                MODEL_FIXTURE_SHA256,
                || {
                    first_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(std::io::Cursor::new(MODEL_FIXTURE))
                },
                |file| {
                    first_sync_calls.fetch_add(1, Ordering::SeqCst);
                    ready_tx.send(()).map_err(std::io::Error::other)?;
                    resume_rx
                        .recv_timeout(Duration::from_secs(30))
                        .map_err(std::io::Error::other)?;
                    file.sync_all()
                },
            )
        });
        let ready = ready_rx.recv_timeout(Duration::from_secs(30));
        let second_path = path.clone();
        let second_calls = Arc::clone(&calls);
        let second = std::thread::spawn(move || {
            let observer_tx = event_tx.clone();
            staging::test_support::observe_next_lock(move |contended| {
                let _ = observer_tx.send(WaiterEvent::Contention(contended));
            });
            download_with(&second_path, waiter_pin, || {
                second_calls.fetch_add(1, Ordering::SeqCst);
                let _ = event_tx.send(WaiterEvent::Fetch);
                Ok(std::io::Cursor::new(MODEL_FIXTURE))
            })
        });
        let event = event_rx.recv_timeout(Duration::from_secs(30));
        let final_visible_before_sync = path.exists();
        let stage_payloads = (|| -> std::io::Result<Vec<Vec<u8>>> {
            let mut payloads = Vec::new();
            for entry in std::fs::read_dir(temp.path())? {
                let entry = entry?;
                if entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".model.safetensors.part-")
                {
                    payloads.push(std::fs::read(entry.path())?);
                }
            }
            Ok(payloads)
        })();
        let calls_before_release = calls.load(Ordering::SeqCst);
        let _ = resume_tx.send(());
        let first_result = first.join();
        let second_result = second.join();

        assert!(
            ready.is_ok(),
            "verified stage did not reach synchronization"
        );
        assert!(
            matches!(event, Ok(WaiterEvent::Contention(true))),
            "waiter must observe contention during finalization"
        );
        assert!(
            !final_visible_before_sync,
            "final artifact became visible before synchronization completed"
        );
        assert_eq!(
            stage_payloads.unwrap(),
            [MODEL_FIXTURE.to_vec()],
            "synchronization must see the complete staged artifact"
        );
        assert_eq!(
            sync_calls.load(Ordering::SeqCst),
            1,
            "successful publication requires real file synchronization"
        );
        assert_eq!(calls_before_release, 1);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "waiter must verify the published artifact without refetching"
        );
        first_result.unwrap().unwrap();
        let second_result = second_result.unwrap();
        let mut entries = vec![download_lock_path(&path).unwrap()];
        if waiter_pin == MODEL_FIXTURE_SHA256 {
            second_result.unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), MODEL_FIXTURE);
            entries.push(path);
        } else {
            match second_result {
                Err(InferenceError::ChecksumMismatch {
                    file,
                    expected,
                    actual,
                }) => {
                    assert_eq!(file, path.display().to_string());
                    assert_eq!(expected, waiter_pin);
                    assert_eq!(actual, MODEL_FIXTURE_SHA256);
                }
                other => panic!("waiter accepted a publication with the wrong pin: {other:?}"),
            }
            assert!(!path.exists());
        }
        assert_download_entries(temp.path(), &entries);
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
enum WaiterEvent {
    Contention(bool),
    Fetch,
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
const CONTENDED_FIRST_BODY: &[u8] = b"first complete response";

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
const CONTENDED_SECOND_BODY: &[u8] = b"second complete response";

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn contended_download_observations() -> (bool, usize, usize, Vec<u8>) {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    assert_ne!(
        CONTENDED_FIRST_BODY, CONTENDED_SECOND_BODY,
        "contenders must have distinct fixture bodies"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let calls = Arc::new(AtomicUsize::new(0));
    let (ready_tx, ready_rx) = channel();
    let (resume_tx, resume_rx) = channel();
    let (event_tx, event_rx) = channel();
    let first_path = path.clone();
    let first_calls = Arc::clone(&calls);
    let first = std::thread::spawn(move || {
        download_with(&first_path, &fixture_digest(CONTENDED_FIRST_BODY), || {
            first_calls.fetch_add(1, Ordering::SeqCst);
            Ok(PausedDownloadReader {
                bytes: CONTENDED_FIRST_BODY,
                offset: 0,
                ready: Some(ready_tx),
                resume: resume_rx,
            })
        })
    });
    let ready = ready_rx.recv_timeout(Duration::from_secs(30));
    let second_path = path.clone();
    let second_calls = Arc::clone(&calls);
    let second = std::thread::spawn(move || {
        let observer_tx = event_tx.clone();
        staging::test_support::observe_next_lock(move |contended| {
            let _ = observer_tx.send(WaiterEvent::Contention(contended));
        });
        download_with(&second_path, &fixture_digest(CONTENDED_FIRST_BODY), || {
            second_calls.fetch_add(1, Ordering::SeqCst);
            let _ = event_tx.send(WaiterEvent::Fetch);
            Ok(std::io::Cursor::new(CONTENDED_SECOND_BODY))
        })
    });
    let event = event_rx.recv_timeout(Duration::from_secs(30));
    let before_release = calls.load(Ordering::SeqCst);
    let _ = resume_tx.send(());
    let first_result = first.join();
    let second_result = second.join();

    assert!(
        ready.is_ok(),
        "first body did not reach its held-lock pause"
    );
    let event = event.expect("waiter must report contention or an early fetch");
    first_result.unwrap().unwrap();
    second_result.unwrap().unwrap();
    let contended_before_fetch = matches!(event, WaiterEvent::Contention(true));
    let count = calls.load(Ordering::SeqCst);
    let published = std::fs::read(&path).unwrap();
    (contended_before_fetch, before_release, count, published)
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn assert_first_contender_published(published: &[u8]) {
    assert_eq!(
        published, CONTENDED_FIRST_BODY,
        "publication must preserve the first contender's body"
    );
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn same_target_waiter_skips_fetch_after_publication() {
    let (contended, _, calls, published) = contended_download_observations();
    assert!(
        contended,
        "waiter must observe WouldBlock while the first body is held"
    );
    assert_eq!(
        calls, 1,
        "the waiter must reuse the first complete publication"
    );
    assert_first_contender_published(&published);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_request_starts_only_after_target_lock() {
    let (contended, before_release, calls, published) = contended_download_observations();
    assert_eq!(
        before_release, 1,
        "a second fetch began before the first released its target lock"
    );
    assert!(
        contended,
        "the independently opened waiter handle must report WouldBlock"
    );
    assert_eq!(calls, 1);
    assert_first_contender_published(&published);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn successful_download_reclaims_stale_unique_and_legacy_stages() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    for name in [
        ".model.safetensors.part-999999-0",
        ".model.safetensors.part-2-17",
        "model.part",
    ] {
        std::fs::write(temp.path().join(name), b"stale body").unwrap();
    }
    write_download_body(&b"new complete body"[..], &path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"new complete body");
    assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap(), path]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn successful_download_preserves_other_targets_and_nonnumeric_decoys() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let names = [
        ".tokenizer.json.part-43-2",
        "tokenizer.part",
        ".model.bin.part-43-2",
        ".model.safetensors.part-abc",
        ".model.safetensors.part-1-",
        ".model.safetensors.part--2",
        ".model.safetensors.part-1-2-3",
        ".model.safetensors.part-1-2x",
        "model.partial",
    ];
    for name in names {
        std::fs::write(temp.path().join(name), b"keep me").unwrap();
    }
    write_download_body(&b"new body"[..], &path).unwrap();
    let mut expected = vec![download_lock_path(&path).unwrap(), path];
    for name in names {
        let survivor = temp.path().join(name);
        assert_eq!(std::fs::read(&survivor).unwrap(), b"keep me", "{name}");
        expected.push(survivor);
    }
    assert_download_entries(temp.path(), &expected);
}

#[cfg(all(feature = "download", unix, not(target_arch = "wasm32")))]
#[test]
fn stale_stage_symlinks_are_unlinked_without_touching_their_targets() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let victim = outside.path().join("keep");
    std::fs::write(&victim, b"outside data").unwrap();
    symlink(&victim, temp.path().join(".model.safetensors.part-3-4")).unwrap();
    symlink(outside.path(), temp.path().join("model.part")).unwrap();
    let path = temp.path().join("model.safetensors");
    write_download_body(&b"new body"[..], &path).unwrap();
    assert_eq!(std::fs::read(victim).unwrap(), b"outside data");
    assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap(), path]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn stale_stage_removal_error_preserves_the_destination() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    std::fs::write(&path, b"existing model").unwrap();
    let stale = temp.path().join(".model.safetensors.part-3-4");
    std::fs::create_dir(&stale).unwrap();
    std::fs::write(stale.join("keep"), b"nested data").unwrap();
    assert!(matches!(
        write_download_body(&b"new body"[..], &path),
        Err(InferenceError::Io(_))
    ));
    assert_eq!(std::fs::read(&path).unwrap(), b"existing model");
    assert_eq!(std::fs::read(stale.join("keep")).unwrap(), b"nested data");
    assert_download_entries(
        temp.path(),
        &[download_lock_path(&path).unwrap(), path, stale],
    );
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_target_lock_contends_across_processes_and_releases_on_drop() {
    const ROOT: &str = "LATTICE_DOWNLOAD_LOCK_CHILD_ROOT";
    const HELD: &str = "LATTICE_DOWNLOAD_LOCK_CHILD_HELD";
    if let Some(root) = std::env::var_os(ROOT) {
        let path = PathBuf::from(root).join("model.safetensors");
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(download_lock_path(&path).unwrap())
            .unwrap();
        if std::env::var_os(HELD).is_some() {
            assert!(matches!(
                probe.try_lock(),
                Err(std::fs::TryLockError::WouldBlock)
            ));
        } else {
            probe.try_lock().unwrap();
            drop(probe);
            write_download_body(&b"child complete body"[..], &path).unwrap();
        }
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let (stage, mut file) = create_download_target(&path).unwrap();
    std::io::Write::write_all(&mut file, b"live parent stage").unwrap();
    drop(file);
    let run_child = |held| {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                child_test_name(
                    &download_target_lock_contends_across_processes_and_releases_on_drop,
                ),
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(ROOT, temp.path())
            .env_remove(HELD);
        if held {
            command.env(HELD, "1");
        }
        assert_one_child_test_passed(command.output().unwrap());
    };
    run_child(true);
    assert_eq!(std::fs::read(&stage.path).unwrap(), b"live parent stage");
    drop(stage);
    run_child(false);
    assert_eq!(std::fs::read(&path).unwrap(), b"child complete body");
    assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap(), path]);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
const PROXY_CHILD_PORT: &str = "LATTICE_DOWNLOAD_PROXY_CHILD_PORT";

/// Proxy settings in the environment are not applied to downloads. The check
/// runs in a child process so the variables are set only there. In the child,
/// a client built with the library's default configuration must fail through
/// the dead proxy, which shows the variables were read.
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn download_file_ignores_proxy_settings_in_the_environment() {
    if let Ok(port) = std::env::var(PROXY_CHILD_PORT) {
        let url = format!("http://127.0.0.1:{port}/model");
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("model.safetensors");
        download_file(&url, &path, &fixture_digest(b"weights"))
            .expect("download through the proxy settings");
        assert_eq!(std::fs::read(&path).expect("downloaded file"), b"weights");
        assert!(
            ureq::Agent::new_with_defaults().get(&url).call().is_err(),
            "a default client reached the server, so the proxy variables were not read"
        );
        return;
    }
    let port = serve_loopback(loopback_reply("200 OK", b"weights"));
    let dead_proxy = "http://127.0.0.1:9";
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            child_test_name(&download_file_ignores_proxy_settings_in_the_environment),
            "--exact",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(PROXY_CHILD_PORT, port.to_string())
        .env("ALL_PROXY", dead_proxy)
        .env("HTTP_PROXY", dead_proxy)
        .env("http_proxy", dead_proxy)
        .env_remove("NO_PROXY")
        .env_remove("no_proxy")
        .output()
        .expect("child test process");
    assert_one_child_test_passed(output);
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
mod transport_idle {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};

    const IDLE: Duration = Duration::from_millis(120);
    const SLACK: Duration = Duration::from_millis(150);
    const INTERVAL: Duration = Duration::from_millis(20);
    const BODY: &[u8] = b"0123456789abcdefghijklmn";

    struct IdleOverride(Option<Duration>);

    impl Drop for IdleOverride {
        fn drop(&mut self) {
            DOWNLOAD_BODY_IDLE_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }

    fn with_idle<T>(f: impl FnOnce() -> T) -> T {
        let old = DOWNLOAD_BODY_IDLE_OVERRIDE.with(|slot| slot.replace(Some(IDLE)));
        let _restore = IdleOverride(old);
        f()
    }

    #[derive(Debug)]
    struct Prefix {
        request: String,
        at: Instant,
    }

    struct Server {
        url: String,
        stop: Arc<AtomicBool>,
        sockets: Arc<Mutex<Vec<TcpStream>>>,
        prefixes: mpsc::Receiver<Prefix>,
        worker: std::thread::JoinHandle<std::io::Result<Vec<Instant>>>,
    }

    impl Server {
        fn start(trickle: bool) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let stop = Arc::new(AtomicBool::new(false));
            let sockets = Arc::new(Mutex::new(Vec::new()));
            let (prefix_tx, prefixes) = mpsc::channel();
            let thread_stop = Arc::clone(&stop);
            let thread_sockets = Arc::clone(&sockets);
            let worker = std::thread::spawn(move || {
                let mut held = Vec::new();
                let mut writes = Vec::new();
                while !thread_stop.load(Ordering::SeqCst) {
                    let (mut stream, _) = match listener.accept() {
                        Ok(accepted) => accepted,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1));
                            continue;
                        }
                        Err(e) => return Err(e),
                    };
                    {
                        let mut owned = thread_sockets.lock().unwrap();
                        if thread_stop.load(Ordering::SeqCst) {
                            let _ = stream.shutdown(Shutdown::Both);
                            break;
                        }
                        owned.push(stream.try_clone()?);
                    }
                    // Accepted sockets inherit the listener's non-blocking mode on macOS and the BSDs.
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(Duration::from_millis(40)))?;
                    stream.set_write_timeout(Some(Duration::from_millis(40)))?;
                    stream.set_nodelay(true)?;
                    let header_deadline = Instant::now() + Duration::from_millis(200);
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        if request.len() >= 4096 || Instant::now() >= header_deadline {
                            return Err(std::io::Error::other("fixture request header bound"));
                        }
                        let mut byte = [0];
                        stream.read_exact(&mut byte)?;
                        request.push(byte[0]);
                    }
                    stream.write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            BODY.len()
                        )
                        .as_bytes(),
                    )?;
                    stream.write_all(&BODY[..1])?;
                    stream.flush()?;
                    let at = Instant::now();
                    writes.push(at);
                    let _ = prefix_tx.send(Prefix {
                        request: String::from_utf8_lossy(&request).into_owned(),
                        at,
                    });
                    if trickle {
                        for byte in &BODY[1..] {
                            let next = Instant::now() + INTERVAL;
                            while Instant::now() < next {
                                if thread_stop.load(Ordering::SeqCst) {
                                    return Ok(writes);
                                }
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            stream.write_all(&[*byte])?;
                            stream.flush()?;
                            writes.push(Instant::now());
                        }
                    }
                    // Keep the socket open until outcomes are captured before teardown.
                    held.push(stream);
                }
                Ok(writes)
            });
            Self {
                url,
                stop,
                sockets,
                prefixes,
                worker,
            }
        }

        fn finish(self) -> std::thread::Result<std::io::Result<Vec<Instant>>> {
            self.stop.store(true, Ordering::SeqCst);
            for socket in self.sockets.lock().unwrap().iter() {
                let _ = socket.shutdown(Shutdown::Both);
            }
            self.worker.join()
        }
    }

    fn receive_until<T>(rx: &mpsc::Receiver<T>, deadline: Instant) -> Option<T> {
        rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .ok()
    }

    fn assert_body_timeout(result: &Result<(), InferenceError>) {
        let timeout = match result {
            Err(InferenceError::Io(error)) => error
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<ureq::Error>()),
            _ => None,
        };
        assert!(
            matches!(timeout, Some(ureq::Error::Timeout(ureq::Timeout::RecvBody))),
            "transport_idle: expected stock receive-body timeout, got {result:?}"
        );
    }

    #[test]
    fn agent_sets_transport_idle_without_total_cap() {
        let check_default = || {
            let agent = download_agent();
            let timeouts = agent.config().timeouts();
            assert_eq!(timeouts.recv_body, Some(Duration::from_secs(60)));
            assert_eq!(timeouts.global, None);
            assert_eq!(timeouts.per_call, None);
            assert_eq!(timeouts.recv_response, None);
        };
        check_default();
        with_idle(|| assert_eq!(download_agent().config().timeouts().recv_body, Some(IDLE)));
        check_default();
    }

    #[test]
    fn stalled_holder_and_contended_waiter_timeout_and_join() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model.safetensors");
        let server = Server::start(false);
        let (holder_gate_tx, holder_gate_rx) = mpsc::channel();
        let (waiter_gate_tx, waiter_gate_rx) = mpsc::channel();
        let (holder_tx, holder_rx) = mpsc::channel();
        let (waiter_tx, waiter_rx) = mpsc::channel();
        let (contention_tx, contention_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let holder_ready = ready_tx.clone();
        let holder_path = path.clone();
        let holder_url = format!("{}/holder", server.url);
        let holder = std::thread::spawn(move || {
            let _ = holder_ready.send(());
            let Ok(()) = holder_gate_rx.recv() else {
                return;
            };
            let result =
                with_idle(|| download_file(&holder_url, &holder_path, &fixture_digest(BODY)));
            let _ = holder_tx.send((Instant::now(), result));
        });
        let waiter_path = path.clone();
        let waiter_url = format!("{}/waiter", server.url);
        let waiter = std::thread::spawn(move || {
            let _ = ready_tx.send(());
            let Ok(()) = waiter_gate_rx.recv() else {
                return;
            };
            staging::test_support::observe_next_lock(move |contended| {
                let _ = contention_tx.send(contended);
            });
            let result =
                with_idle(|| download_file(&waiter_url, &waiter_path, &fixture_digest(BODY)));
            let _ = waiter_tx.send((Instant::now(), result));
        });
        let ready_first = ready_rx.recv_timeout(Duration::from_millis(100)).is_ok();
        let ready_second = ready_rx.recv_timeout(Duration::from_millis(100)).is_ok();
        let start = Instant::now();
        let _ = holder_gate_tx.send(());
        let first_prefix = receive_until(&server.prefixes, start + SLACK);
        let _ = waiter_gate_tx.send(());
        let contention = receive_until(&contention_rx, start + IDLE + SLACK);
        let holder_result = receive_until(&holder_rx, start + IDLE + SLACK);
        let second_prefix = receive_until(&server.prefixes, start + 2 * IDLE + SLACK);
        let waiter_result = receive_until(&waiter_rx, start + 2 * IDLE + SLACK);
        let extra_prefix = server.prefixes.try_recv().ok();
        // Missing outcomes stay missing even if forced shutdown subsequently yields EOF.
        let server_result = server.finish();
        let holder_join = holder.join();
        let waiter_join = waiter.join();

        holder_join.unwrap();
        assert!(ready_first && ready_second, "fixture: caller readiness");
        waiter_join.unwrap();
        let first_prefix = first_prefix.expect("fixture: holder response prefix");
        assert!(first_prefix.request.starts_with("GET /holder HTTP/1.1\r\n"));
        assert_eq!(
            contention,
            Some(true),
            "fixture: waiter must actually encounter the held lock"
        );
        let writes = server_result
            .unwrap()
            .expect("fixture: stalled server failed");
        assert!(!writes.is_empty(), "fixture: no stalled response was sent");
        assert!(
            holder_result.is_some() && waiter_result.is_some(),
            "transport_idle: production timeout missing before teardown; holder={} waiter={}",
            holder_result.is_some(),
            waiter_result.is_some()
        );
        let (holder_at, holder_result) = holder_result.unwrap();
        let (waiter_at, waiter_result) = waiter_result.unwrap();
        assert_body_timeout(&holder_result);
        assert_body_timeout(&waiter_result);
        assert!(
            holder_at.duration_since(start) <= IDLE + SLACK,
            "holder deadline"
        );
        assert!(
            waiter_at.duration_since(start) <= 2 * IDLE + SLACK,
            "waiter deadline"
        );
        let second_prefix = second_prefix.expect("waiter must perform its own failed fetch");
        assert!(
            second_prefix
                .request
                .starts_with("GET /waiter HTTP/1.1\r\n")
        );
        assert!(second_prefix.at > first_prefix.at);
        assert!(extra_prefix.is_none(), "unexpected third fetch");
        assert_eq!(writes.len(), 2, "exactly two response prefixes");
        assert!(!path.exists(), "failed bodies must never publish");
        assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap()]);
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(download_lock_path(&path).unwrap())
            .unwrap();
        lock.try_lock()
            .expect("both callers released the target lock");
        lock.unlock().unwrap();
    }

    #[test]
    fn healthy_transport_trickle_outlives_three_idle_intervals() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model.safetensors");
        let server = Server::start(true);
        let url = format!("{}/healthy", server.url);
        let client_path = path.clone();
        let (tx, rx) = mpsc::channel();
        let client = std::thread::spawn(move || {
            let result = with_idle(|| download_file(&url, &client_path, &fixture_digest(BODY)));
            let _ = tx.send(result);
        });
        let result = rx.recv_timeout(Duration::from_millis(900)).ok();
        let prefix = server.prefixes.try_recv().ok();
        let server_result = server.finish();
        let client_join = client.join();

        client_join.unwrap();
        assert!(
            matches!(result, Some(Ok(()))),
            "transport_idle: healthy trickle must complete before teardown: {result:?}"
        );
        let writes = server_result.unwrap().unwrap();
        assert_eq!(
            writes.len(),
            BODY.len(),
            "fixture must send every positive chunk"
        );
        assert!(
            writes.last().unwrap().duration_since(writes[0]) > 3 * IDLE,
            "fixture did not outlive a total cap"
        );
        assert!(
            writes
                .windows(2)
                .all(|pair| pair[1].duration_since(pair[0]) < IDLE),
            "fixture exceeded the input-idle budget"
        );
        assert!(
            prefix
                .unwrap()
                .request
                .starts_with("GET /healthy HTTP/1.1\r\n")
        );
        assert_eq!(std::fs::read(&path).unwrap(), BODY);
        assert_download_entries(temp.path(), &[download_lock_path(&path).unwrap(), path]);
    }
}

const FIXTURE_SNAPSHOT: Snapshot = Snapshot {
    slug: "test-1.0",
    repo: "fixture/snapshot",
    revision: "revision",
    files: &[
        (
            "tokenizer.json",
            TOKENIZER_FIXTURE.len() as u64,
            TOKENIZER_FIXTURE_SHA256,
        ),
        (
            "model.safetensors",
            MODEL_FIXTURE.len() as u64,
            MODEL_FIXTURE_SHA256,
        ),
    ],
};

#[test]
fn snapshot_presence_requires_every_pinned_file() {
    use std::fs;

    let root = tempfile::tempdir().unwrap();
    for snapshot in SNAPSHOTS {
        let slug = snapshot.slug;
        let dir = root.path().join(slug);
        fs::create_dir(&dir).unwrap();
        for &(name, _, _) in snapshot.files {
            fs::write(dir.join(name), []).unwrap();
        }
        assert!(has_cached_model_files(&dir), "{slug}");
        assert_eq!(pinned_tokenizer_filename(&dir), None);
        assert!(canonical_model_name(slug).is_err());
        let extra = dir.join("extra.part");
        fs::write(&extra, []).unwrap();
        assert!(has_cached_model_files(&dir), "{slug} with extra file");
        for &(name, _, _) in snapshot.files {
            let path = dir.join(name);
            fs::remove_file(&path).unwrap();
            assert!(!has_cached_model_files(&dir), "{slug} missing {name}");
            fs::create_dir(&path).unwrap();
            assert!(!has_cached_model_files(&dir), "{slug} directory {name}");
            fs::remove_dir(&path).unwrap();
            fs::write(path, []).unwrap();
        }
        #[cfg(unix)]
        {
            let marker = dir.join("config.json");
            fs::remove_file(&marker).unwrap();
            std::os::unix::fs::symlink("extra.part", marker).unwrap();
            assert!(has_cached_model_files(&dir), "{slug} file link");
            fs::remove_file(&extra).unwrap();
            assert!(!has_cached_model_files(&dir), "{slug} broken link");
            fs::write(extra, []).unwrap();
        }
        let copy = root.path().join(format!("{slug}-copy"));
        fs::rename(&dir, &copy).unwrap();
        assert!(!has_cached_model_files(&copy));
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::ffi::OsStringExt;
            let mut name = slug.as_bytes().to_vec();
            name.push(0xff);
            let path = root.path().join(std::ffi::OsString::from_vec(name));
            fs::rename(copy, &path).unwrap();
            assert!(!has_cached_model_files(&path));
        }
    }
}

#[test]
fn snapshot_catalog_is_closed() {
    for slug in [
        "",
        "qwen3.5-0.8b/..",
        "Qwen/Qwen3.5-0.8B",
        "decider-0.8B",
        "Mapika/decider-0.8b",
        "bge-small-en-v1.5",
        "https://hf.co",
    ] {
        assert!(matches!(
            ensure_pinned_snapshot(slug),
            Err(InferenceError::UnsupportedModel(_))
        ));
        assert!(matches!(
            cached_pinned_snapshot(slug),
            Err(InferenceError::UnsupportedModel(_))
        ));
    }
    let mut slugs = std::collections::HashSet::new();
    for model in SNAPSHOTS {
        assert!(slugs.insert(model.slug));
        assert_eq!(model.revision.len(), 40);
        assert!(model.revision.bytes().all(|b| b.is_ascii_hexdigit()));
        let mut files = std::collections::HashSet::new();
        for &(name, bytes, digest) in model.files {
            assert!(files.insert(name));
            assert_eq!(Path::new(name).file_name().unwrap(), name);
            if name.ends_with(".safetensors") {
                assert!(!name.contains(['/', '\\']), "{name}");
            }
            assert!(bytes > 0);
            assert_eq!(digest.len(), 64);
            assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        assert!(files.contains("config.json") && files.contains("tokenizer.json"));
        assert_ne!(
            files.contains("model.safetensors"),
            files.contains("model.safetensors.index.json")
        );
    }
    assert_eq!(slugs.len(), 6);
}

#[test]
fn decider_snapshot_requires_its_config_offline() {
    const SIZE: u64 = MODEL_FIXTURE.len() as u64;
    let decider = SNAPSHOTS.iter().find(|s| s.slug == "decider-0.8b").unwrap();
    assert_eq!(decider.repo, "Mapika/decider-0.8b");
    assert_eq!(decider.revision, "a0a01d6f8135298f400a8c856b355793012ae971");
    assert_eq!(decider.files.len(), 4);
    assert!(decider.files.iter().any(|f| f.0 == "model.safetensors"));
    assert!(decider.files.contains(&(
        "decider_config.json",
        341,
        "a817fa20524b2c062753f59fd5fae02207f1eff4808b729db6e0aa8d1bc3cce2",
    )));

    let fixture = Snapshot {
        files: &[("decider_config.json", SIZE, MODEL_FIXTURE_SHA256)],
        ..*decider
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("decider_config.json");
    assert!(fixture.cached(dir.path(), true).is_err());
    std::fs::write(&path, MODEL_FIXTURE).unwrap();
    assert!(fixture.cached(dir.path(), true).unwrap());
    let altered = b"Model fixture";
    std::fs::write(&path, altered).unwrap();
    assert!(fixture.cached(dir.path(), true).is_err());
    assert_eq!(std::fs::read(path).unwrap(), altered);
}

#[test]
fn snapshot_cache_rechecks_pins_even_offline_and_preserves_existing_entries() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join(FIXTURE_SNAPSHOT.slug);
    assert!(!FIXTURE_SNAPSHOT.cached(&dir, false).unwrap());
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).is_err());
    assert!(!dir.exists());
    std::fs::create_dir(&dir).unwrap();
    let model = dir.join("model.safetensors");
    std::fs::write(&model, MODEL_FIXTURE).unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).is_err());
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER_FIXTURE).unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(&dir, false).unwrap());
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).unwrap());

    let finder = dir.join(".DS_Store");
    let meta = dir.join(".cache");
    std::fs::write(&finder, b"finder").unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).unwrap());
    std::fs::create_dir(&meta).unwrap();
    std::fs::write(meta.join("state"), b"cache").unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).unwrap());
    let extra = dir.join("model.safetensors.index.json");
    std::fs::write(&extra, b"shadow").unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(&dir, false).is_err());
    assert_eq!(std::fs::read(&extra).unwrap(), b"shadow");
    std::fs::remove_file(extra).unwrap();
    for bad in [b"truncated".as_slice(), b"Model fixture"] {
        std::fs::write(&model, bad).unwrap();
        for offline in [false, true] {
            assert!(FIXTURE_SNAPSHOT.cached(&dir, offline).is_err());
            assert_eq!(std::fs::read(&model).unwrap(), bad);
        }
    }
    assert_eq!(std::fs::read(finder).unwrap(), b"finder");
    assert_eq!(std::fs::read(meta.join("state")).unwrap(), b"cache");
}

/// A cache left by an earlier download with files outside the pinned set, or with
/// a damaged pinned file, is refused with the change that repairs it, and making
/// that change repairs it.
#[test]
fn snapshot_refusals_name_the_repair_and_the_repair_works() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join(FIXTURE_SNAPSHOT.slug);
    std::fs::create_dir(&dir).unwrap();
    let model = dir.join("model.safetensors");
    std::fs::write(&model, MODEL_FIXTURE).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER_FIXTURE).unwrap();
    let old = dir.join("vocab.json");
    std::fs::write(&old, b"{}").unwrap();

    let error = FIXTURE_SNAPSHOT
        .cached(&dir, false)
        .unwrap_err()
        .to_string();
    let redownload = format!("remove {} to download it again", dir.display());
    assert!(error.contains("unexpected snapshot entry"), "{error}");
    assert!(error.contains(&old.display().to_string()), "{error}");
    assert!(
        error.contains(&format!(
            "it is not one of the 2 pinned files: remove it, or {redownload}"
        )),
        "{error}"
    );
    std::fs::remove_file(&old).unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).unwrap());

    std::fs::write(&model, b"truncated").unwrap();
    let error = FIXTURE_SNAPSHOT
        .cached(&dir, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains(&model.display().to_string()), "{error}");
    assert!(error.ends_with(&redownload), "{error}");
    std::fs::remove_file(&model).unwrap();
    let error = FIXTURE_SNAPSHOT
        .cached(&dir, false)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!("cannot verify {}: ", model.display())),
        "{error}"
    );
    assert!(error.ends_with(&redownload), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!FIXTURE_SNAPSHOT.cached(&dir, false).unwrap());
}

#[test]
fn snapshot_metadata_exceptions_require_the_expected_kind() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER_FIXTURE).unwrap();
    std::fs::write(dir.join("model.safetensors"), MODEL_FIXTURE).unwrap();
    std::fs::create_dir(dir.join(".DS_Store")).unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(dir, false).is_err());
    std::fs::remove_dir(dir.join(".DS_Store")).unwrap();
    std::fs::write(dir.join(".cache"), b"").unwrap();
    assert!(FIXTURE_SNAPSHOT.cached(dir, false).is_err());
    #[cfg(unix)]
    {
        std::fs::remove_file(dir.join(".cache")).unwrap();
        std::os::unix::fs::symlink(".", dir.join(".cache")).unwrap();
        assert!(FIXTURE_SNAPSHOT.cached(dir, false).is_err());
        std::fs::remove_file(dir.join(".cache")).unwrap();
        let link = dir.join("model.safetensors");
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink("tokenizer.json", link).unwrap();
        assert!(FIXTURE_SNAPSHOT.cached(dir, false).is_err());
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn snapshot_limits_before_checksum_and_publishes_only_complete_directories() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join(FIXTURE_SNAPSHOT.slug);
    let legacy = dir.with_extension("part");
    std::fs::write(&legacy, b"unrelated").unwrap();
    for (bad, mismatch) in [
        (b"model fixtur".as_slice(), false),
        (b"model fixture!".as_slice(), false),
        (b"Model fixture".as_slice(), true),
    ] {
        let err = FIXTURE_SNAPSHOT
            .install(root.path(), |url| {
                assert!(!dir.exists());
                Ok(if url.ends_with("/tokenizer.json") {
                    TOKENIZER_FIXTURE
                } else {
                    bad
                })
            })
            .unwrap_err();
        match err {
            InferenceError::ChecksumMismatch { .. } => assert!(mismatch),
            InferenceError::Download(message) => {
                assert!(!mismatch && message.contains("expected exactly"))
            }
            other => panic!("{other}"),
        }
        assert!(!dir.exists());
        assert!(!root.path().read_dir().unwrap().any(|e| {
            let name = e.unwrap().file_name();
            name != legacy.file_name().unwrap() && is_partial_download_file(&name)
        }));
    }
    let mut sink = Vec::new();
    let mut body = b"123456".as_slice();
    assert!(copy_exact(&mut body, &mut sink, 3, "test").is_err());
    assert_eq!(sink, b"123");
    assert_eq!(body, b"56");

    let mut requests = Vec::new();
    FIXTURE_SNAPSHOT
        .install(root.path(), |url| {
            assert!(!dir.exists());
            requests.push(url.to_owned());
            Ok(if url.ends_with("/tokenizer.json") {
                TOKENIZER_FIXTURE
            } else {
                MODEL_FIXTURE
            })
        })
        .unwrap();
    assert_eq!(
        requests,
        [
            "https://huggingface.co/fixture/snapshot/resolve/revision/tokenizer.json",
            "https://huggingface.co/fixture/snapshot/resolve/revision/model.safetensors"
        ]
    );
    assert!(FIXTURE_SNAPSHOT.cached(&dir, true).unwrap());
    FIXTURE_SNAPSHOT
        .install::<&[u8]>(root.path(), |_| panic!("refetched"))
        .unwrap();
    assert_eq!(std::fs::read(legacy).unwrap(), b"unrelated");
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn snapshot_interruption_and_late_destination_leave_no_visible_download() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join(FIXTURE_SNAPSHOT.slug);
    for raced in [false, true] {
        let err = FIXTURE_SNAPSHOT
            .install(root.path(), |url| {
                if url.ends_with("/tokenizer.json") {
                    return Ok(TOKENIZER_FIXTURE);
                }
                if !raced {
                    return Err(InferenceError::Download("connection lost".into()));
                }
                std::fs::create_dir(&dir).unwrap();
                Ok(MODEL_FIXTURE)
            })
            .unwrap_err();
        assert!(matches!(err, InferenceError::Download(_)));
        assert_eq!(dir.exists(), raced);
        assert!(!dir.join("tokenizer.json").exists());
        assert!(
            !root
                .path()
                .read_dir()
                .unwrap()
                .any(|e| is_partial_download_file(&e.unwrap().file_name()))
        );
    }
    assert!(dir.read_dir().unwrap().next().is_none());
    assert!(
        FIXTURE_SNAPSHOT
            .install::<&[u8]>(root.path(), |_| panic!("overwrote"))
            .is_err()
    );
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[test]
fn snapshot_redirects_are_checked_before_connecting() {
    use std::io::Read;
    use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};
    use ureq::unversioned::transport::{
        Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, Transport,
    };

    #[derive(Debug)]
    struct Answers(&'static str);
    impl Resolver for Answers {
        fn resolve(
            &self,
            uri: &ureq::http::Uri,
            _: &ureq::config::Config,
            _: NextTimeout,
        ) -> Result<ResolvedSocketAddrs, ureq::Error> {
            let mut addrs = self.empty();
            let ips = if uri.path() == "/start" {
                "1.1.1.1"
            } else {
                assert_ne!(self.0, "never", "resolved an untrusted URL {uri}");
                self.0
            };
            for ip in ips.split_whitespace() {
                addrs.push(std::net::SocketAddr::new(ip.parse().unwrap(), 443));
            }
            Ok(addrs)
        }
    }

    #[derive(Debug)]
    struct Hop(&'static str, bool);
    #[derive(Debug)]
    struct Reply(LazyBuffers, String);

    impl Connector for Hop {
        type Out = Reply;
        fn connect(
            &self,
            details: &ConnectionDetails<'_>,
            _: Option<()>,
        ) -> Result<Option<Reply>, ureq::Error> {
            assert!(details.config.proxy().is_none());
            let response = if details.uri.path() == "/start" {
                format!(
                    "HTTP/1.1 302 Found\r\nLocation: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    self.0
                )
            } else {
                assert!(self.1, "connected to {}", details.uri);
                assert_eq!(details.addrs.len(), 1);
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_string()
            };
            Ok(Some(Reply(LazyBuffers::new(4096, 4096), response)))
        }
    }
    impl Transport for Reply {
        fn buffers(&mut self) -> &mut dyn Buffers {
            &mut self.0
        }
        fn transmit_output(&mut self, amount: usize, _: NextTimeout) -> Result<(), ureq::Error> {
            let request = String::from_utf8_lossy(&self.0.output()[..amount]);
            assert!(!request.to_ascii_lowercase().contains("authorization:"));
            Ok(())
        }
        fn await_input(&mut self, _: NextTimeout) -> Result<bool, ureq::Error> {
            let bytes = self.1.as_bytes();
            if bytes.is_empty() {
                return Ok(false);
            }
            self.0.input_append_buf()[..bytes.len()].copy_from_slice(bytes);
            self.0.input_appended(bytes.len());
            self.1.clear();
            Ok(true)
        }
        fn is_open(&mut self) -> bool {
            !self.1.is_empty()
        }
        fn is_tls(&self) -> bool {
            true
        }
    }

    let run = |url, addresses, success| {
        let agent = snapshot_agent(Hop(url, success), Answers(addresses));
        assert_eq!(agent.config().max_redirects(), 5);
        let response = download_body(&agent, "https://huggingface.co/start");
        if success {
            let mut text = String::new();
            response.unwrap().read_to_string(&mut text).unwrap();
            assert_eq!(text, "ok");
        } else {
            assert!(response.is_err(), "{url} {addresses}");
        }
    };
    for url in [
        "http://hf.co/file",
        "https://hf.co.invalid/file",
        "https://fakehf.co/file",
        "https://127.0.0.1/file",
        "https://10.0.0.1/file",
        "https://[::1]/file",
        "https://user@hf.co/file",
        "https://hf.co:8080/file",
        "https://a..hf.co/file",
    ] {
        run(url, "never", false);
    }
    let cdn = "https://us.aws.cdn.hf.co/file";
    // IANA IPv4 and IPv6 Special-Purpose Address Space, snapshot 2026-12-14.
    // Test the enclosing blocks outside their exceptions. Retired blocks and
    // Teredo have no affirmative global flag and stay excluded.
    let registry = [
        ("0.0.0.1", false),            // 0.0.0.0/8 Current network (RFC 791)
        ("0.0.0.0", false),            // 0.0.0.0/32 Current host (RFC 1122)
        ("10.0.0.1", false),           // 10.0.0.0/8 Private (RFC 1918)
        ("100.64.0.1", false),         // 100.64.0.0/10 Shared (RFC 6598)
        ("127.0.0.1", false),          // 127.0.0.0/8 Loopback (RFC 1122)
        ("169.254.0.1", false),        // 169.254.0.0/16 Link local (RFC 3927)
        ("172.31.255.255", false),     // 172.16.0.0/12 Private (RFC 1918)
        ("192.0.0.11", false),         // 192.0.0.0/24 IETF protocols (RFC 6890)
        ("192.0.0.1", false),          // 192.0.0.0/29 Service continuity (RFC 7335)
        ("192.0.0.8", false),          // 192.0.0.8/32 Dummy address (RFC 7600)
        ("192.0.0.9", true),           // 192.0.0.9/32 PCP anycast (RFC 7723)
        ("192.0.0.10", true),          // 192.0.0.10/32 TURN anycast (RFC 8155)
        ("192.0.0.170", false),        // 192.0.0.170/32 NAT64 discovery (RFC 8880, 7050)
        ("192.0.0.171", false),        // 192.0.0.171/32 NAT64 discovery (RFC 8880, 7050)
        ("192.0.2.1", false),          // 192.0.2.0/24 TEST-NET-1 (RFC 5737)
        ("192.31.196.1", true),        // 192.31.196.0/24 AS112 (RFC 7535)
        ("192.52.193.1", true),        // 192.52.193.0/24 AMT (RFC 7450)
        ("192.88.99.1", false),        // 192.88.99.0/24 Retired 6to4 relay (RFC 7526)
        ("192.88.99.2", false),        // 192.88.99.2/32 6a44 relay (RFC 6751)
        ("192.168.0.1", false),        // 192.168.0.0/16 Private (RFC 1918)
        ("192.175.48.1", true),        // 192.175.48.0/24 AS112 delegation (RFC 7534)
        ("198.18.0.1", false),         // 198.18.0.0/15 Benchmarking (RFC 2544)
        ("198.51.100.1", false),       // 198.51.100.0/24 TEST-NET-2 (RFC 5737)
        ("203.0.113.1", false),        // 203.0.113.0/24 TEST-NET-3 (RFC 5737)
        ("240.0.0.1", false),          // 240.0.0.0/4 Reserved (RFC 1112)
        ("255.255.255.255", false),    // 255.255.255.255/32 Limited broadcast (RFC 8190, 919)
        ("::1", false),                // ::1/128 Loopback (RFC 4291)
        ("::", false),                 // ::/128 Unspecified (RFC 4291)
        ("64:ff9b:1:101::1", false),   // 64:ff9b:1::/48 Local translation (RFC 8215)
        ("64:ff9b:1::808:808", false), // A public tail cannot identify the translation prefix.
        ("100::1", false),             // 100::/64 Discard (RFC 6666)
        ("100:0:0:1::1", false),       // 100:0:0:1::/64 Dummy prefix (RFC 9780)
        ("2001:1::4", false),          // 2001::/23 IETF protocols (RFC 2928)
        ("2001::1", false),            // 2001::/32 Teredo (RFC 4380, 8190)
        ("2001:1::1", true),           // 2001:1::1/128 PCP anycast (RFC 7723)
        ("2001:1::2", true),           // 2001:1::2/128 TURN anycast (RFC 8155)
        ("2001:1::3", true),           // 2001:1::3/128 DNS-SD anycast (RFC 9665)
        ("2001:2::1", false),          // 2001:2::/48 Benchmarking (RFC 5180, erratum 1752)
        ("2001:3::1", true),           // 2001:3::/32 AMT (RFC 7450)
        ("2001:4:112::1", true),       // 2001:4:112::/48 AS112 (RFC 7535)
        ("2001:10::1", false),         // 2001:10::/28 Retired ORCHID (RFC 4843)
        ("2001:20::1", true),          // 2001:20::/28 ORCHIDv2 (RFC 7343)
        ("2001:3f::1", true),          // 2001:30::/28 Drone IDs (RFC 9374)
        ("2001:db8::1", false),        // 2001:db8::/32 Documentation (RFC 3849)
        ("2620:4f:8000::1", true),     // 2620:4f:8000::/48 AS112 delegation (RFC 7534)
        ("3fff:fff::1", false),        // 3fff::/20 Documentation (RFC 9637)
        ("5f00::1", false),            // 5f00::/16 SRv6 (RFC 9602)
        ("fc00::1", false),            // fc00::/7 Unique local (RFC 4193, 8190)
        ("fe80::1", false),            // fe80::/10 Link local (RFC 4291)
    ];
    // ADR-103 uses the embedded IPv4 decision even when the outer flag is
    // false (mapped), true (well-known NAT64) or unspecified (6to4).
    // The compatible form is covered by the same rule outside the registry.
    let embedded = [
        ("::ffff:127.0.0.1", false), // ::ffff:0:0/96 IPv4-mapped (RFC 4291)
        ("::ffff:8.8.8.8", true),
        ("::127.0.0.1", false), // ::/96 IPv4-compatible (RFC 4291)
        ("::8.8.8.8", true),
        ("64:ff9b::7f00:1", false), // 64:ff9b::/96 NAT64 (RFC 6052)
        ("64:ff9b::808:808", true),
        ("2002:a00:1::", false), // 2002::/16 6to4 (RFC 3056)
        ("2002:808:808::", true),
    ];
    for (ip, allowed) in registry.into_iter().chain(embedded) {
        assert_eq!(global_unicast(ip.parse().unwrap()), allowed, "{ip}");
        run(cdn, ip, allowed);
    }
    run(cdn, "224.0.0.1", false);
    run(cdn, "ff02::1", false);
    run(cdn, "8.8.8.8 127.0.0.1", false);
    run(cdn, "1.1.1.1", true);
    run(cdn, "2606:4700:4700::1111", true);
    run("https://HF.CO:443/file", "8.8.8.8", true);
    run("https://cdn.huggingface.co/file", "1.1.1.1", true);
}

#[test]
fn streamed_checksum_handles_short_reads_and_errors() {
    use std::io::{self, ErrorKind, Read};
    struct Bytes<'a> {
        rest: &'a [u8],
        first: bool,
        fail: bool,
    }
    impl Read for Bytes<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if std::mem::take(&mut self.first) {
                return Err(ErrorKind::Interrupted.into());
            }
            if self.rest.is_empty() && self.fail {
                return Err(ErrorKind::UnexpectedEof.into());
            }
            let n = buf.len().min(3);
            self.rest.read(&mut buf[..n])
        }
    }
    let run = |fail| Bytes {
        rest: MODEL_FIXTURE,
        first: true,
        fail,
    };
    let (n, hash) = sha256_reader(run(false)).unwrap();
    assert_eq!(n, MODEL_FIXTURE.len() as u64);
    assert_eq!(hash, MODEL_FIXTURE_SHA256);
    assert_eq!(
        sha256_reader(run(true)).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    let mut long = &b"model fixture!"[..];
    assert_eq!(sha256_reader((&mut long).take(n)).unwrap(), (n, hash));
    assert_eq!(long, b"!");
    assert_eq!(sha256_reader(&b"model fixture!"[..]).unwrap().0, n + 1);
}
