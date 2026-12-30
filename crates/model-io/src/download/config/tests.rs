use super::*;
use std::cell::Cell;
use std::io::{Cursor, Error, ErrorKind};
use std::path::PathBuf;

const GOOD: &[u8] = br#"{"hidden_size":384}"#;
const BAD: &[u8] = br#"{"hidden_size":768}"#;

fn digest(bytes: &[u8]) -> String {
    lattice_inference_core::hex_lower(&Sha256::digest(bytes))
}

fn reader(bytes: &'static [u8]) -> Result<Box<dyn Read>, InferenceError> {
    Ok(Box::new(Cursor::new(bytes)))
}

fn list_entries(dir: &Path) -> Vec<PathBuf> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    entries.sort();
    entries
}

#[test]
fn pending_and_malformed_pins_refuse_before_fetch_or_publication() {
    let dir = tempfile::tempdir().unwrap();
    let called = Cell::new(false);
    for pin in [None, Some("not-a-sha256")] {
        let result = materialize_with(dir.path(), pin, false, || {
            called.set(true);
            reader(GOOD)
        });
        assert!(result.is_err());
        assert!(!called.get());
        assert!(list_entries(dir.path()).is_empty());
    }
    let names: Vec<_> = CONFIG_SHA256.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        [
            "bge-small-en-v1.5",
            "bge-base-en-v1.5",
            "bge-large-en-v1.5",
            "multilingual-e5-small",
            "multilingual-e5-base",
            "all-minilm-l6-v2",
            "paraphrase-multilingual-minilm-l12-v2"
        ]
    );
    for (name, pin) in CONFIG_SHA256 {
        assert!(canonical_model_name(name).is_ok());
        if let Some(pin) = pin {
            assert!(
                pin.len() == 64
                    && pin
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            );
        }
    }
}

#[test]
fn verified_config_is_created_and_existing_verified_file_works_offline() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("config.json");
    let hash = digest(GOOD);
    let result = materialize_with(dir.path(), Some(&hash), false, || {
        assert!(
            !target.exists(),
            "target must remain absent until verification"
        );
        reader(GOOD)
    })
    .unwrap();
    assert_eq!(result, ConfigMaterialization::Created);
    assert_eq!(fs::read(&target).unwrap(), GOOD);
    assert_eq!(
        list_entries(dir.path()),
        vec![dir.path().join(".config.json.lock"), target.clone()]
    );
    let result =
        materialize_with(dir.path(), Some(&hash), true, || panic!("offline fetch")).unwrap();
    assert_eq!(result, ConfigMaterialization::AlreadyVerified);
    assert_eq!(fs::read(&target).unwrap(), GOOD);
}

#[test]
fn mismatched_existing_or_download_never_overwrites_or_publishes() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("config.json");
    let hash = digest(GOOD);
    let result = materialize_with(dir.path(), Some(&hash), false, || reader(BAD));
    assert!(matches!(
        result,
        Err(InferenceError::ChecksumMismatch { .. })
    ));
    assert_eq!(
        list_entries(dir.path()),
        vec![dir.path().join(".config.json.lock")]
    );
    fs::write(&target, BAD).unwrap();
    let result = materialize_with(dir.path(), Some(&hash), false, || panic!("existing fetch"));
    assert!(matches!(
        result,
        Err(InferenceError::ChecksumMismatch { .. })
    ));
    assert_eq!(fs::read(target).unwrap(), BAD);
}

#[test]
fn managed_config_check_accepts_absence_and_refuses_unpinned_bytes() {
    let cache = tempfile::tempdir().unwrap();
    let model_dir = cache.path().join("bge-small-en-v1.5");
    fs::create_dir(&model_dir).unwrap();
    assert!(!verify_pinned_config("bge-small-en-v1.5", cache.path()).unwrap());

    let target = model_dir.join("config.json");
    fs::write(&target, GOOD).unwrap();
    for name in ["bge-small-en-v1.5", "BAAI/bge-small-en-v1.5"] {
        assert!(matches!(
            verify_pinned_config(name, cache.path()),
            Err(InferenceError::ChecksumMismatch { .. })
        ));
    }
    assert_eq!(fs::read(&target).unwrap(), GOOD, "a refused file stays");
    assert!(verify_existing(&target, &digest(GOOD)).unwrap());

    fs::remove_file(&target).unwrap();
    fs::create_dir(&target).unwrap();
    assert!(verify_pinned_config("bge-small-en-v1.5", cache.path()).is_err());

    assert!(matches!(
        verify_pinned_config("local-bert", cache.path()),
        Err(InferenceError::UnsupportedModel(_))
    ));
}

#[test]
fn every_managed_name_accepts_an_empty_directory() {
    let cache = tempfile::tempdir().unwrap();
    for (canonical, alias) in [
        ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5"),
        ("bge-base-en-v1.5", "BAAI/bge-base-en-v1.5"),
        ("bge-large-en-v1.5", "BAAI/bge-large-en-v1.5"),
        ("multilingual-e5-small", "intfloat/multilingual-e5-small"),
        ("multilingual-e5-base", "intfloat/multilingual-e5-base"),
        ("all-minilm-l6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
        (
            "paraphrase-multilingual-minilm-l12-v2",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
    ] {
        assert!(
            valid_pin(pinned_config_sha256(canonical)).is_ok(),
            "{canonical}"
        );
        fs::create_dir(cache.path().join(canonical)).unwrap();
        for name in [canonical, alias] {
            assert_eq!(canonical_model_name(name).unwrap(), canonical);
            assert!(!verify_pinned_config(name, cache.path()).unwrap(), "{name}");
        }
    }
    assert_eq!(
        fs::read_dir(cache.path()).unwrap().count(),
        CONFIG_SHA256.len()
    );
}

#[test]
fn unpinned_check_refuses_only_a_present_file() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("config.json");
    for pin in [None, Some("not-a-sha256")] {
        assert!(!verify_present(&target, pin).unwrap());
    }
    fs::write(&target, GOOD).unwrap();
    for pin in [None, Some("not-a-sha256")] {
        assert!(verify_present(&target, pin).is_err());
    }
    assert_eq!(fs::read(&target).unwrap(), GOOD);
    assert!(verify_present(&target, Some(&digest(GOOD))).unwrap());
}

#[test]
fn config_stage_cleanup_waits_for_verified_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let target_stage = dir.path().join(".config.json.part-99-1");
    let other_stage = dir.path().join(".config.bin.part-99-1");
    fs::write(&target_stage, b"old JSON stage").unwrap();
    fs::write(&other_stage, b"old binary stage").unwrap();
    let pin = digest(GOOD);

    let result = materialize_with(dir.path(), Some(&pin), false, || {
        Err(InferenceError::Download("simulated fetch failure".into()))
    });
    assert!(matches!(result, Err(InferenceError::Download(_))));
    assert_eq!(fs::read(&target_stage).unwrap(), b"old JSON stage");

    let result = materialize_with(dir.path(), Some(&pin), false, || reader(BAD));
    assert!(matches!(
        result,
        Err(InferenceError::ChecksumMismatch { .. })
    ));
    assert_eq!(fs::read(&target_stage).unwrap(), b"old JSON stage");

    let result = materialize_with(dir.path(), Some(&pin), false, || reader(GOOD)).unwrap();
    assert_eq!(result, ConfigMaterialization::Created);
    assert!(!target_stage.exists());
    assert_eq!(fs::read(&other_stage).unwrap(), b"old binary stage");
}

#[test]
fn offline_missing_config_never_fetches() {
    let dir = tempfile::tempdir().unwrap();
    let result = materialize_with(dir.path(), Some(&digest(GOOD)), true, || {
        panic!("offline fetch")
    });
    assert!(result.is_err());
    assert!(list_entries(dir.path()).is_empty());
}

struct PartialReader {
    first: bool,
}
impl Read for PartialReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.first {
            self.first = false;
            buf[0] = b'{';
            Ok(1)
        } else {
            Err(Error::new(
                ErrorKind::UnexpectedEof,
                "simulated interrupted body",
            ))
        }
    }
}

#[test]
fn interrupted_and_oversize_bodies_leave_no_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let hash = digest(GOOD);
    let partial = materialize_with(dir.path(), Some(&hash), false, || {
        Ok(Box::new(PartialReader { first: true }))
    });
    assert!(partial.is_err());
    assert_eq!(
        list_entries(dir.path()),
        vec![dir.path().join(".config.json.lock")]
    );
    let over = materialize_with(dir.path(), Some(&hash), false, || {
        Ok(Box::new(std::io::repeat(b'x')))
    });
    assert!(over.is_err());
    assert_eq!(
        list_entries(dir.path()),
        vec![dir.path().join(".config.json.lock")]
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn waiting_config_rechecks_verified_publication_before_fetch() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    enum Event {
        Contention(bool),
        Fetch,
    }
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().to_owned();
    let calls = Arc::new(AtomicUsize::new(0));
    let (ready_tx, ready_rx) = channel();
    let (resume_tx, resume_rx) = channel();
    let (event_tx, event_rx) = channel();
    let first_dir = model_dir.clone();
    let first_calls = Arc::clone(&calls);
    let first = std::thread::spawn(move || {
        materialize_with(&first_dir, Some(&digest(GOOD)), false, || {
            first_calls.fetch_add(1, Ordering::SeqCst);
            ready_tx.send(()).map_err(std::io::Error::other)?;
            resume_rx
                .recv_timeout(Duration::from_secs(30))
                .map_err(std::io::Error::other)?;
            reader(GOOD)
        })
    });
    let ready = ready_rx.recv_timeout(Duration::from_secs(30));
    let second_dir = model_dir.clone();
    let second_calls = Arc::clone(&calls);
    let second = std::thread::spawn(move || {
        let observer_tx = event_tx.clone();
        staging::test_support::observe_next_lock(move |contended| {
            let _ = observer_tx.send(Event::Contention(contended));
        });
        materialize_with(&second_dir, Some(&digest(GOOD)), false, || {
            second_calls.fetch_add(1, Ordering::SeqCst);
            let _ = event_tx.send(Event::Fetch);
            reader(GOOD)
        })
    });
    let event = event_rx.recv_timeout(Duration::from_secs(30));
    let _ = resume_tx.send(());
    let first_result = first.join();
    let second_result = second.join();

    assert!(
        ready.is_ok(),
        "first config fetch did not pause with its lock held"
    );
    assert!(
        matches!(event, Ok(Event::Contention(true))),
        "waiter did not observe lock contention before fetching"
    );
    assert_eq!(
        first_result.unwrap().unwrap(),
        ConfigMaterialization::Created
    );
    assert_eq!(
        second_result.unwrap().unwrap(),
        ConfigMaterialization::AlreadyVerified
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "published config must be reverified instead of fetched again"
    );
    assert_eq!(fs::read(model_dir.join("config.json")).unwrap(), GOOD);
}

#[test]
fn competing_writer_is_never_overwritten() {
    for (winner, succeeds) in [(GOOD, true), (BAD, false)] {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("config.json");
        let hash = digest(GOOD);
        let result = materialize_with(dir.path(), Some(&hash), false, || {
            fs::write(&target, winner).unwrap();
            reader(GOOD)
        });
        if succeeds {
            assert_eq!(result.unwrap(), ConfigMaterialization::AlreadyVerified);
        } else {
            assert!(matches!(
                result,
                Err(InferenceError::ChecksumMismatch { .. })
            ));
        }
        assert_eq!(fs::read(&target).unwrap(), winner);
        assert_eq!(
            list_entries(dir.path()),
            vec![dir.path().join(".config.json.lock"), target]
        );
    }
}

#[test]
fn missing_model_directory_refuses_before_fetch() {
    let dir = tempfile::tempdir().unwrap();
    let absent = dir.path().join("missing");
    let result = materialize_with(&absent, Some(&digest(GOOD)), false, || {
        panic!("missing directory fetch")
    });
    assert!(result.is_err());
    assert!(!absent.exists());
}

#[test]
fn legacy_offline_cache_without_config_remains_a_valid_hit() {
    let root = tempfile::tempdir().unwrap();
    let model_dir = root.path().join("all-minilm-l6-v2");
    fs::create_dir(&model_dir).unwrap();
    fs::write(model_dir.join("model.safetensors"), b"test weights").unwrap();
    fs::write(model_dir.join("vocab.txt"), b"test vocab").unwrap();
    let expected = super::super::ExpectedChecksums {
        model_safetensors: Some("058255880913fc0dc1dea54fbd018719894cc4a9b512eaa586447d91dc2da104"),
        tokenizer: Some((
            "vocab.txt",
            "e6aaecc4138726212adc9899b54fa7cd09aaad6ba28be0d26346620361f8ae26",
        )),
    };
    let result = super::super::ensure_model_files_inner_with_checksums(
        "all-minilm-l6-v2",
        root.path(),
        true,
        expected,
    );
    assert_eq!(result.unwrap(), model_dir);
    assert!(!model_dir.join("config.json").exists());
}

#[test]
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn actual_http_reader_is_verified_before_publication() {
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0u8; 1024];
        let _ = stream.read(&mut request).unwrap();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            GOOD.len()
        )
        .unwrap();
        stream.write_all(GOOD).unwrap();
    });
    let dir = tempfile::tempdir().unwrap();
    let hash = digest(GOOD);
    let url = format!("http://{address}/config.json");
    let result = materialize_with(dir.path(), Some(&hash), false, || fetch_config(&url));
    server.join().unwrap();
    assert_eq!(result.unwrap(), ConfigMaterialization::Created);
    assert_eq!(fs::read(dir.path().join("config.json")).unwrap(), GOOD);
}

#[test]
fn every_managed_model_has_a_well_formed_config_pin() {
    for (name, pin) in CONFIG_SHA256 {
        let pin = pin.unwrap_or_else(|| panic!("{name} has no config pin"));
        assert_eq!(pin.len(), 64, "{name}");
        assert!(
            pin.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "{name}"
        );
        assert!(canonical_model_name(name).is_ok(), "{name}");
    }
}

#[test]
#[cfg(unix)]
fn existing_symlink_is_refused_and_preserved() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("user-config.json");
    fs::write(&original, GOOD).unwrap();
    let target = dir.path().join("config.json");
    symlink(&original, &target).unwrap();
    let result = materialize_with(dir.path(), Some(&digest(GOOD)), false, || {
        panic!("symlink fetch")
    });
    assert!(result.is_err());
    assert!(
        fs::symlink_metadata(&target)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(original).unwrap(), GOOD);
}

#[test]
fn verified_config_reclaims_stale_stages_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        ".config.json.part-99-1",
        "config.part",
        ".tokenizer.json.part-99-2",
    ] {
        fs::write(dir.path().join(name), b"old stage").unwrap();
    }
    let result = materialize_with(dir.path(), Some(&digest(GOOD)), false, || reader(GOOD));
    assert_eq!(result.unwrap(), ConfigMaterialization::Created);
    assert_eq!(fs::read(dir.path().join("config.json")).unwrap(), GOOD);
    assert_eq!(
        fs::read(dir.path().join(".tokenizer.json.part-99-2")).unwrap(),
        b"old stage"
    );
    assert_eq!(
        list_entries(dir.path()),
        vec![
            dir.path().join(".config.json.lock"),
            dir.path().join(".tokenizer.json.part-99-2"),
            dir.path().join("config.json"),
        ]
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn lock_path_directory_is_refused_before_fetch() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("config.json");
    let lock = staging::lock_path(&target).unwrap();
    fs::create_dir(&lock).unwrap();
    let fetched = Cell::new(false);
    let result = materialize_with(dir.path(), Some(&digest(GOOD)), false, || {
        fetched.set(true);
        reader(GOOD)
    });
    assert!(!fetched.get());
    assert!(!target.exists());
    assert!(lock.is_dir());
    assert!(fs::read_dir(&lock).unwrap().next().is_none());
    let error = result.unwrap_err();
    assert!(matches!(&error, InferenceError::Io(error) if error.kind() == ErrorKind::InvalidInput));
    assert!(
        error
            .to_string()
            .contains("staging lock is not a regular file")
    );
}

#[test]
#[cfg(all(unix, not(target_arch = "wasm32")))]
fn lock_path_symlinks_are_refused_without_touching_targets() {
    use std::os::unix::fs::symlink;
    for existing in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("config.json");
        let referent = dir.path().join("user-owned-file");
        if existing {
            fs::write(&referent, b"unchanged user bytes").unwrap();
        }
        let lock = staging::lock_path(&target).unwrap();
        symlink(&referent, &lock).unwrap();
        let fetched = Cell::new(false);
        let result = materialize_with(dir.path(), Some(&digest(GOOD)), false, || {
            fetched.set(true);
            reader(GOOD)
        });
        let referent_exists = referent.exists();
        let referent_bytes = existing.then(|| fs::read(&referent).unwrap());
        let link_preserved = fs::symlink_metadata(&lock)
            .unwrap()
            .file_type()
            .is_symlink();
        let target_exists = target.exists();
        drop(dir);
        if existing {
            assert_eq!(referent_bytes.unwrap(), b"unchanged user bytes");
        } else {
            assert!(!referent_exists, "dangling lock symlink target was created");
        }
        assert!(link_preserved);
        assert!(!fetched.get());
        assert!(!target_exists);
        let error = result.unwrap_err();
        assert!(
            matches!(&error, InferenceError::Io(error) if error.kind() == ErrorKind::InvalidInput)
        );
        assert!(
            error
                .to_string()
                .contains("staging lock is not a regular file")
        );
    }
}
