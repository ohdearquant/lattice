use super::*;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

const LEDGER: [u8; 32] = [2; 32];

fn spec() -> ShardSpec {
    ShardSpec {
        vocab_size: 32,
        eos_id: 9,
        controls: vec![9],
        tokenizer_sha256: [1; 32],
    }
}

fn expect(digest: [u8; 32]) -> ShardExpectation {
    ShardExpectation {
        spec: spec(),
        ledger_sha256: LEDGER,
        shard_sha256: digest,
    }
}

fn build(dir: &Path, name: &str, docs: &[&[u32]]) -> (PathBuf, ShardReader) {
    let mut writer =
        ShardWriter::create(&dir.join(format!("{name}.spool")), spec()).expect("spool");
    for doc in docs {
        writer.push_doc(doc).expect("push");
    }
    let path = dir.join(name);
    let reader = writer.finish(LEDGER, &path).expect("finish");
    (path, reader)
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .open(&path)
        .expect("create");
    file.write_all(bytes).expect("write");
    path
}

/// Recompute the trailer of a shard image and return the new digest.
fn reseal(bytes: &mut [u8]) -> [u8; 32] {
    let trailer = bytes.len() - DIGEST;
    let digest: [u8; 32] = Sha256::digest(&bytes[..trailer]).into();
    bytes[trailer..].copy_from_slice(&digest);
    digest
}

fn kind(result: Result<ShardReader, ShardError>) -> ShardErrorKind {
    result.expect_err("the shard is refused").kind
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn the_codec_fixture_has_the_specified_length_and_trailer() {
    let dir = tempfile::tempdir().expect("dir");
    let (path, reader) = build(dir.path(), "fixture", &[&[10, 11, 12, 13, 14, 15]]);
    let bytes = std::fs::read(&path).expect("read");
    assert_eq!(bytes.len(), 204);
    assert_eq!(
        hex(&bytes[172..]),
        "5810d250c66305f773299aa14c55a35c0d16b0bb7e2a0708cb0e921245ab2927"
    );
    assert_eq!(reader.shard_sha256().as_slice(), &bytes[172..]);
    assert_eq!((reader.documents(), reader.tokens()), (1, 7));
    assert_eq!(&bytes[..8], b"LATTOK01");
    assert_eq!(le_u64(&bytes, 128), 0);
    assert_eq!(le_u64(&bytes, 136), 7);
    assert!(
        !dir.path().join("fixture.spool").exists(),
        "the spool is removed"
    );
}

#[test]
fn documents_round_trip_with_their_separators() {
    let dir = tempfile::tempdir().expect("dir");
    let docs: [&[u32]; 3] = [&[10, 11], &[31], &[4, 5, 6, 7, 8]];
    let (path, reader) = build(dir.path(), "three", &docs);
    assert_eq!((reader.documents(), reader.tokens()), (3, 11));
    assert_eq!(reader.document(0), Some(0..3));
    assert_eq!(reader.document(1), Some(3..5));
    assert_eq!(reader.document(2), Some(5..11));
    assert_eq!(reader.document(3), None);
    let mut all = vec![0u32; 11];
    reader.copy_tokens(0, &mut all).expect("copy");
    assert_eq!(all, [10, 11, 9, 31, 9, 4, 5, 6, 7, 8, 9]);
    let mut window = [0u32; 4];
    reader.copy_tokens(3, &mut window).expect("copy");
    assert_eq!(window, [31, 9, 4, 5]);
    assert_eq!(
        reader
            .copy_tokens(8, &mut window)
            .expect_err("past the end")
            .kind,
        ShardErrorKind::OutOfRange { start: 8, end: 12 }
    );

    let again = ShardReader::open(&path, &expect(reader.shard_sha256())).expect("reopen");
    assert_eq!(again.shard_sha256(), reader.shard_sha256());
}

#[test]
fn verify_hashes_the_mapping_again() {
    let dir = tempfile::tempdir().expect("dir");
    let (_, mut reader) = build(dir.path(), "verify", &[&[10, 11], &[12]]);
    reader.verify().expect("unchanged");
    reader.shard_sha256[0] ^= 1;
    let error = reader.verify().expect_err("the checked digest differs");
    assert_eq!(error.kind, ShardErrorKind::ShardDigestMismatch);
    assert_eq!(error.offset, Some(reader.map.len() as u64 - DIGEST as u64));
}

#[test]
fn the_finished_shard_is_read_only_for_its_owner_alone() {
    let dir = tempfile::tempdir().expect("dir");
    let (path, _) = build(dir.path(), "mode", &[&[10, 11]]);
    let mode = std::fs::metadata(&path).expect("stat").permissions().mode();
    assert_eq!(mode & 0o777, 0o400);
}

#[test]
fn the_spool_is_readable_by_its_owner_alone() {
    let dir = tempfile::tempdir().expect("dir");
    let spool = dir.path().join("mode.spool");
    let mut writer = ShardWriter::create(&spool, spec()).expect("spool");
    writer.push_doc(&[10, 11]).expect("push");
    let mode = std::fs::metadata(&spool)
        .expect("stat")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[test]
fn every_truncation_and_appended_junk_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let (path, reader) = build(dir.path(), "whole", &[&[10, 11, 12, 13, 14, 15]]);
    let bytes = std::fs::read(&path).expect("read");
    let expected = expect(reader.shard_sha256());
    for cut in 0..bytes.len() {
        let cut_path = write_file(dir.path(), &format!("cut-{cut}"), &bytes[..cut]);
        let refused = kind(ShardReader::open(&cut_path, &expected));
        if cut < HEADER {
            assert_eq!(refused, ShardErrorKind::Truncated { found: cut as u64 });
        } else {
            assert_eq!(
                refused,
                ShardErrorKind::LengthMismatch {
                    expected: 204,
                    found: cut as u64
                }
            );
        }
    }
    let mut longer = bytes.clone();
    longer.push(0);
    let junk = write_file(dir.path(), "junk", &longer);
    assert_eq!(
        kind(ShardReader::open(&junk, &expected)),
        ShardErrorKind::LengthMismatch {
            expected: 204,
            found: 205
        }
    );
}

#[test]
fn a_flipped_byte_in_each_region_is_refused_for_its_own_reason() {
    let dir = tempfile::tempdir().expect("dir");
    let (path, reader) = build(dir.path(), "whole", &[&[10, 11, 12, 13, 14, 15]]);
    let bytes = std::fs::read(&path).expect("read");
    let expected = expect(reader.shard_sha256());
    let cases = [
        (0, ShardErrorKind::BadMagic),
        (8, ShardErrorKind::UnsupportedVersion(0)),
        (10, ShardErrorKind::BadHeaderLength(129)),
        (12, ShardErrorKind::NonZeroFlags(1)),
        (16, ShardErrorKind::NoDocuments),
        (
            24,
            ShardErrorKind::LengthMismatch {
                expected: 200,
                found: 204,
            },
        ),
        (
            32,
            ShardErrorKind::VocabMismatch {
                expected: 32,
                found: 33,
            },
        ),
        (
            36,
            ShardErrorKind::EosMismatch {
                expected: 9,
                found: 8,
            },
        ),
        (50, ShardErrorKind::TokenizerMismatch),
        (90, ShardErrorKind::LedgerMismatch),
        (110, ShardErrorKind::NonZeroReserved),
        (130, ShardErrorKind::TrailerMismatch),
        (150, ShardErrorKind::TrailerMismatch),
        (190, ShardErrorKind::TrailerMismatch),
    ];
    for (at, want) in cases {
        let mut flipped = bytes.clone();
        flipped[at] ^= 1;
        let flipped_path = write_file(dir.path(), &format!("flip-{at}"), &flipped);
        assert_eq!(
            kind(ShardReader::open(&flipped_path, &expected)),
            want,
            "byte {at}"
        );
    }
}

#[test]
fn malformed_offsets_and_ids_are_refused_after_a_valid_trailer() {
    let dir = tempfile::tempdir().expect("dir");
    let (path, _) = build(dir.path(), "two", &[&[10, 11], &[12, 13]]);
    let bytes = std::fs::read(&path).expect("read");
    let index = HEADER;
    let payload = HEADER + 8 * 3;
    let set_u64 = |image: &mut Vec<u8>, at: usize, value: u64| {
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    let set_u32 = |image: &mut Vec<u8>, at: usize, value: u32| {
        image[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };

    let mut cases: Vec<(&str, Vec<u8>, ShardErrorKind, u64)> = Vec::new();
    let mut image = bytes.clone();
    set_u64(&mut image, index, 1);
    cases.push((
        "first offset",
        image,
        ShardErrorKind::BadOffset { index: 0, value: 1 },
        128,
    ));
    let mut image = bytes.clone();
    set_u64(&mut image, index + 8, 1);
    cases.push((
        "short document",
        image,
        ShardErrorKind::BadOffset { index: 1, value: 1 },
        136,
    ));
    let mut image = bytes.clone();
    set_u64(&mut image, index + 16, 5);
    cases.push((
        "last offset",
        image,
        ShardErrorKind::BadOffset { index: 2, value: 5 },
        144,
    ));
    let mut image = bytes.clone();
    set_u32(&mut image, payload + 8, 13);
    cases.push((
        "separator",
        image,
        ShardErrorKind::MissingSeparator {
            document: 0,
            id: 13,
        },
        (payload + 8) as u64,
    ));
    let mut image = bytes.clone();
    set_u32(&mut image, payload + 20, 13);
    cases.push((
        "final separator",
        image,
        ShardErrorKind::MissingSeparator {
            document: 1,
            id: 13,
        },
        (payload + 20) as u64,
    ));
    let mut image = bytes.clone();
    set_u32(&mut image, payload + 12, 9);
    cases.push((
        "control inside",
        image,
        ShardErrorKind::IdOutOfPlace { position: 3, id: 9 },
        (payload + 12) as u64,
    ));
    let mut image = bytes.clone();
    set_u32(&mut image, payload + 4, 32);
    cases.push((
        "out of range",
        image,
        ShardErrorKind::IdOutOfPlace {
            position: 1,
            id: 32,
        },
        (payload + 4) as u64,
    ));

    for (name, mut image, want, offset) in cases {
        let digest = reseal(&mut image);
        let bad = write_file(dir.path(), name, &image);
        let error = ShardReader::open(&bad, &expect(digest)).expect_err(name);
        assert_eq!((error.kind, error.offset), (want, Some(offset)), "{name}");
    }
}

#[test]
fn a_wrong_tokenizer_a_swapped_shard_and_writable_storage_are_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let (first, first_reader) = build(dir.path(), "first", &[&[10, 11]]);
    let (_, second_reader) = build(dir.path(), "second", &[&[12, 13]]);

    let mut other = expect(first_reader.shard_sha256());
    other.spec.tokenizer_sha256 = [3; 32];
    assert_eq!(
        kind(ShardReader::open(&first, &other)),
        ShardErrorKind::TokenizerMismatch
    );
    assert_eq!(
        kind(ShardReader::open(
            &first,
            &expect(second_reader.shard_sha256())
        )),
        ShardErrorKind::ShardDigestMismatch
    );

    std::fs::set_permissions(&first, std::fs::Permissions::from_mode(0o666)).expect("chmod");
    assert!(matches!(
        kind(ShardReader::open(
            &first,
            &expect(first_reader.shard_sha256())
        )),
        ShardErrorKind::Untrusted(_)
    ));
}

#[test]
fn the_writer_refuses_bad_documents_and_never_replaces_a_file() {
    let dir = tempfile::tempdir().expect("dir");
    let mut writer = ShardWriter::create(&dir.path().join("w.spool"), spec()).expect("spool");
    for (doc, want) in [
        (&[][..], ShardErrorKind::EmptyDocument),
        (&[10, 9][..], ShardErrorKind::IdNotOrdinary { id: 9 }),
        (&[32][..], ShardErrorKind::IdNotOrdinary { id: 32 }),
    ] {
        assert_eq!(writer.push_doc(doc).expect_err("refused").kind, want);
    }
    assert_eq!(writer.documents(), 0);
    assert_eq!(
        writer
            .finish(LEDGER, &dir.path().join("empty"))
            .expect_err("no documents")
            .kind,
        ShardErrorKind::NoDocuments
    );
    assert!(!dir.path().join("empty").exists());

    let existing = write_file(dir.path(), "existing", b"keep me");
    let mut writer = ShardWriter::create(&dir.path().join("x.spool"), spec()).expect("spool");
    writer.push_doc(&[10]).expect("push");
    assert!(matches!(
        writer.finish(LEDGER, &existing).expect_err("exists").kind,
        ShardErrorKind::Io(_)
    ));
    assert_eq!(std::fs::read(&existing).expect("read"), b"keep me");

    let bad = ShardSpec {
        controls: vec![],
        ..spec()
    };
    assert_eq!(
        ShardWriter::create(&dir.path().join("y.spool"), bad)
            .expect_err("bad spec")
            .kind,
        ShardErrorKind::BadSpec("the controls do not hold the end-of-text id")
    );
}
