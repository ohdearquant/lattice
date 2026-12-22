use super::*;
use crate::pretrain::checkpoint::{ExecutionPlan, RunIdentity, load_checkpoint, save_checkpoint};
use crate::pretrain::model::{ModelShape, PretrainModel};
use crate::pretrain::sampler::PackedSampler;
use crate::pretrain::shard::{ShardSpec, ShardWriter};
use crate::pretrain::trainer::{TrainConfig, Trainer};
use lattice_backward::block::BlockShape;
use lattice_backward::seq::Tile;
use std::path::Path;

const PREFIX: &str = "*** START OF THIS SYNTHETIC EDITION ***\r\n";
const SUFFIX: &str = "*** END OF THIS SYNTHETIC EDITION ***\r\n";
const NOTICE: &[u8] =
    b"This synthetic edition is in the public domain in every jurisdiction listed.\n";
const TOKENIZER: &[u8] = b"{\"model\":{\"type\":\"BPE\"}}\n";
const BODIES: [&str; 2] = [
    "It was a dark night.\r\nThe lamp went out.\r",
    "Caf\u{e9} au lait, \"no\" sugar.\r\n",
];
const CLEANED: [&str; 2] = [
    "It was a dark night.\nThe lamp went out.\n",
    "Caf\u{e9} au lait, \"no\" sugar.\n",
];
const DOCS: [&[u32]; 2] = [&[10, 11, 12, 13, 14, 15], &[20, 21, 22, 23, 24, 25]];
const OTHER_DOCS: [&[u32]; 2] = [&[16, 17, 18, 19, 26, 27], &[28, 29, 30, 31, 3, 4]];

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn uses() -> Vec<String> {
    strings(&[
        "tokenizer-fitting",
        "training",
        "evaluation",
        "redistribution",
    ])
}

pub(in crate::pretrain) fn policy() -> AdmissionPolicy {
    AdmissionPolicy {
        bases: vec![RightsBasis::PublicDomain, RightsBasis::Cc0],
        uses: uses(),
        jurisdictions: strings(&["US", "DE"]),
        transformation_version: "clean-v1".to_owned(),
    }
}

fn original(body: &str) -> Vec<u8> {
    format!("{PREFIX}{body}{SUFFIX}").into_bytes()
}

pub(in crate::pretrain) fn row(
    ordinal: u64,
    edition: &str,
    body: &str,
    interval: (u64, u64),
) -> LedgerRow {
    let original = original(body);
    let start = PREFIX.len() as u64;
    let ranges = vec![(start, start + body.len() as u64)];
    let cleaned = clean(&original, &ranges).expect("clean");
    LedgerRow {
        ordinal,
        edition_id: edition.to_owned(),
        source_url: format!("https://example.org/editions/{edition}"),
        collection_revision: "rev-1".to_owned(),
        author: "A. Writer".to_owned(),
        title: format!("Synthetic {edition}"),
        publication_evidence: "first printed 1850; author died 1890".to_owned(),
        acquired_on: "2026-12-01".to_owned(),
        original_sha256: sha256(&original),
        cleaned_sha256: sha256(cleaned.as_bytes()),
        retained_ranges: ranges,
        transformation_version: "clean-v1".to_owned(),
        notice_sha256: sha256(NOTICE),
        rights_basis: RightsBasis::PublicDomain,
        jurisdictions: strings(&["US", "DE"]),
        uses: uses(),
        exclusions: strings(&["the edition's preamble and closing lines"]),
        findings: Vec::new(),
        reviewer: "reviewer-1".to_owned(),
        attested_on: "2026-12-02".to_owned(),
        family: format!("family-{edition}"),
        split: Split::Train,
        token_start: interval.0,
        token_end: interval.1,
    }
}

/// Two documents of six ids each: token intervals [0, 7) and [7, 14).
fn ledger(shard: &str, editions: [&str; 2]) -> Ledger {
    Ledger {
        shard: shard.to_owned(),
        rows: vec![
            row(0, editions[0], BODIES[0], (0, 7)),
            row(1, editions[1], BODIES[1], (7, 14)),
        ],
    }
}

fn spec() -> ShardSpec {
    ShardSpec {
        vocab_size: 32,
        eos_id: 9,
        controls: vec![9],
        tokenizer_sha256: sha256(TOKENIZER),
    }
}

fn write_shard(dir: &Path, file: &str, ledger: &Ledger, docs: [&[u32]; 2]) -> ShardReader {
    let mut writer =
        ShardWriter::create(&dir.join(format!("{file}.spool")), spec()).expect("spool");
    for doc in docs {
        writer.push_doc(doc).expect("push");
    }
    writer
        .finish(ledger.sha256(), &dir.join(file))
        .expect("finish")
}

type Edit = Box<dyn Fn(&mut LedgerRow, &mut AdmissionPolicy)>;

fn edit(f: impl Fn(&mut LedgerRow, &mut AdmissionPolicy) + 'static) -> Edit {
    Box::new(f)
}

fn row_fault(result: Result<(), LedgerError>) -> RowFault {
    match result {
        Err(LedgerError::Row { fault, .. }) => fault,
        other => panic!("expected a row fault, got {other:?}"),
    }
}

fn shard_fault(result: Result<(), LedgerError>) -> ShardFault {
    match result {
        Err(LedgerError::Shard { fault, .. }) => fault,
        other => panic!("expected a shard fault, got {other:?}"),
    }
}

#[test]
fn an_attested_public_domain_fixture_is_admitted() {
    let dir = tempfile::tempdir().expect("dir");
    let ledger = ledger("s0", ["e0", "e1"]);
    let reader = write_shard(dir.path(), "s0.tok", &ledger, DOCS);
    assert_eq!(reader.ledger_sha256(), ledger.sha256());
    check_shard(&ledger, "s0", &reader, Split::Train, &policy()).expect("admitted");
    for (index, row) in ledger.rows.iter().enumerate() {
        let cleaned = verify_source(row, &original(BODIES[index]), NOTICE).expect("source");
        assert_eq!(cleaned, CLEANED[index]);
    }
    let bytes = ledger.to_bytes();
    let text = std::str::from_utf8(&bytes).expect("utf8");
    assert!(
        text.starts_with(
            "{\"rows\":[{\"acquired_on\":\"2026-12-01\",\"attested_on\":\"2026-12-02\",\"author\":\"A. Writer\","
        )
    );
    assert!(text.ends_with("\"uses\":[\"tokenizer-fitting\",\"training\",\"evaluation\",\"redistribution\"]}],\"schema\":\"lattice-pretrain-ledger/1\",\"shard\":\"s0\"}\n"));
    assert!(text.contains("\"retained_ranges\":[[41,82]],"));
    assert!(text.contains("\"token_end\":14,\"token_start\":7,"));
    assert_eq!(Ledger::parse(&bytes), Ok(ledger));
}

#[test]
fn a_row_the_review_did_not_clear_is_refused() {
    let base = row(0, "e0", BODIES[0], (0, 7));
    check_row(&base, &policy()).expect("base");
    let cases: Vec<(&str, Edit, RowFault)> = vec![
        (
            "no reviewer",
            edit(|r, _| r.reviewer.clear()),
            RowFault::Unattested,
        ),
        (
            "no attestation date",
            edit(|r, _| r.attested_on.clear()),
            RowFault::Unattested,
        ),
        (
            "an impossible attestation date",
            edit(|r, _| r.attested_on = "2026-02-29".to_owned()),
            RowFault::BadDate("attested_on"),
        ),
        (
            "a reformatted acquisition date",
            edit(|r, _| r.acquired_on = "2026-12-1".to_owned()),
            RowFault::BadDate("acquired_on"),
        ),
        (
            "a conflicting in-book permission notice",
            edit(|r, _| {
                r.findings = strings(&["the edition carries a permission-only notice"]);
            }),
            RowFault::Finding("the edition carries a permission-only notice".to_owned()),
        ),
        (
            "unclear editorial additions",
            edit(|r, _| r.findings = strings(&["editorial additions of unclear origin"])),
            RowFault::Finding("editorial additions of unclear origin".to_owned()),
        ),
        (
            "an unapproved rental region",
            edit(|_, p| p.jurisdictions.push("FI".to_owned())),
            RowFault::MissingJurisdiction("FI".to_owned()),
        ),
        (
            "an unapproved use",
            edit(|r, _| r.uses.retain(|u| u != "redistribution")),
            RowFault::MissingUse("redistribution".to_owned()),
        ),
        (
            "a basis the run does not accept",
            edit(|r, p| {
                r.rights_basis = RightsBasis::Cc0;
                p.bases = vec![RightsBasis::PublicDomain];
            }),
            RowFault::Basis("cc0"),
        ),
        (
            "another transformation",
            edit(|r, _| r.transformation_version = "clean-v2".to_owned()),
            RowFault::Transformation {
                expected: "clean-v1".to_owned(),
                found: "clean-v2".to_owned(),
            },
        ),
        (
            "no publication evidence",
            edit(|r, _| r.publication_evidence = "  ".to_owned()),
            RowFault::Empty("publication_evidence"),
        ),
        (
            "no retained range",
            edit(|r, _| r.retained_ranges.clear()),
            RowFault::Ranges,
        ),
        (
            "overlapping ranges",
            edit(|r, _| r.retained_ranges = vec![(0, 10), (9, 12)]),
            RowFault::Ranges,
        ),
        (
            "an empty range",
            edit(|r, _| r.retained_ranges = vec![(4, 4)]),
            RowFault::Ranges,
        ),
    ];
    for (what, edit, expected) in cases {
        let mut changed = base.clone();
        let mut run = policy();
        edit(&mut changed, &mut run);
        assert_eq!(row_fault(check_row(&changed, &run)), expected, "{what}");
    }
    assert_eq!(
        row_fault(check_row(
            &base,
            &AdmissionPolicy {
                bases: Vec::new(),
                ..policy()
            }
        )),
        RowFault::Basis("public-domain")
    );
}

#[test]
fn changed_bytes_and_a_stale_notice_are_refused() {
    let row = row(0, "e0", BODIES[0], (0, 7));
    let source = original(BODIES[0]);
    let mut changed = source.clone();
    changed[PREFIX.len() + 3] ^= 0x20;
    assert_eq!(
        row_fault(verify_source(&row, &changed, NOTICE).map(drop)),
        RowFault::ChangedOriginal
    );
    let mut notice = NOTICE.to_vec();
    notice.extend_from_slice(b"Permission is required for commercial use.\n");
    assert_eq!(
        row_fault(verify_source(&row, &source, &notice).map(drop)),
        RowFault::StaleNotice
    );
    let mut wider = row.clone();
    wider.retained_ranges = vec![(0, source.len() as u64)];
    assert_eq!(
        row_fault(verify_source(&wider, &source, NOTICE).map(drop)),
        RowFault::ChangedCleaned
    );
    let mut past = row.clone();
    past.retained_ranges = vec![(0, source.len() as u64 + 1)];
    assert_eq!(
        row_fault(verify_source(&past, &source, NOTICE).map(drop)),
        RowFault::RangePastEnd(source.len() as u64)
    );

    assert_eq!(clean(b"a\r\nb\rc\r", &[(0, 7)]), Ok("a\nb\nc\n".to_owned()));
    assert_eq!(clean(b"a\r\nb", &[(0, 2), (2, 4)]), Ok("a\nb".to_owned()));
    assert_eq!(clean(b"a \t b\n\n", &[(0, 7)]), Ok("a \t b\n\n".to_owned()));
    let accented = "caf\u{e9}".as_bytes();
    assert_eq!(clean(accented, &[(0, 4)]), Err(RowFault::Utf8));
    assert_eq!(clean(accented, &[(0, 3), (4, 5)]), Err(RowFault::Utf8));
    assert_eq!(clean(accented, &[(0, 5)]), Ok("caf\u{e9}".to_owned()));
    assert_eq!(clean(b"\xff", &[(0, 1)]), Err(RowFault::Utf8));
}

#[test]
fn the_shard_ids_must_be_the_encoded_cleaned_text() {
    let dir = tempfile::tempdir().expect("dir");
    let ledger = ledger("s0", ["e0", "e1"]);
    let reader = write_shard(dir.path(), "s0.tok", &ledger, DOCS);
    for (row, encoded) in ledger.rows.iter().zip(DOCS) {
        verify_tokens(row, &reader, encoded).expect("ids");
    }
    let second = &ledger.rows[1];
    let mut changed = DOCS[1].to_vec();
    changed[2] = 26;
    assert_eq!(
        row_fault(verify_tokens(second, &reader, &changed)),
        RowFault::ChangedIds { position: 9 }
    );
    assert_eq!(
        row_fault(verify_tokens(second, &reader, &DOCS[1][..5])),
        RowFault::ChangedIds { position: 12 }
    );
    let longer: Vec<u32> = DOCS[1].iter().copied().chain([26]).collect();
    assert_eq!(
        row_fault(verify_tokens(second, &reader, &longer)),
        RowFault::ChangedIds { position: 13 }
    );
    assert_eq!(
        row_fault(verify_tokens(&ledger.rows[0], &reader, DOCS[1])),
        RowFault::ChangedIds { position: 0 }
    );
    let mut shifted = second.clone();
    shifted.token_end = 13;
    assert_eq!(
        row_fault(verify_tokens(&shifted, &reader, DOCS[1])),
        RowFault::Interval {
            expected: (7, 14),
            found: (7, 13)
        }
    );
    let mut missing = second.clone();
    missing.ordinal = 2;
    assert_eq!(
        row_fault(verify_tokens(&missing, &reader, DOCS[1])),
        RowFault::NoDocument
    );
}

#[test]
fn every_document_resolves_to_exactly_one_row() {
    let dir = tempfile::tempdir().expect("dir");
    let run = policy();
    let base = ledger("s0", ["e0", "e1"]);
    let mut index = 0;
    let mut check = |ledger: &Ledger, name: &str, split: Split| {
        index += 1;
        let reader = write_shard(dir.path(), &format!("case-{index}.tok"), ledger, DOCS);
        check_shard(ledger, name, &reader, split, &run)
    };
    check(&base, "s0", Split::Train).expect("base");

    let mut gap = base.clone();
    gap.rows[1].ordinal = 2;
    assert_eq!(
        shard_fault(check(&gap, "s0", Split::Train)),
        ShardFault::Gap(1)
    );
    let mut repeated = base.clone();
    repeated.rows[1].ordinal = 0;
    assert_eq!(
        shard_fault(check(&repeated, "s0", Split::Train)),
        ShardFault::DuplicateOrdinal(0)
    );
    let mut short = base.clone();
    short.rows.pop();
    assert_eq!(
        shard_fault(check(&short, "s0", Split::Train)),
        ShardFault::Gap(1)
    );
    let mut long = base.clone();
    long.rows.push(row(2, "e2", BODIES[0], (14, 21)));
    assert_eq!(
        shard_fault(check(&long, "s0", Split::Train)),
        ShardFault::Count {
            rows: 3,
            documents: 2
        }
    );
    let mut twice = base.clone();
    twice.rows[1].edition_id = "e0".to_owned();
    assert_eq!(
        shard_fault(check(&twice, "s0", Split::Train)),
        ShardFault::DuplicateEdition("e0".to_owned())
    );
    assert_eq!(
        shard_fault(check(&base, "s1", Split::Train)),
        ShardFault::Name("s0".to_owned())
    );
    let mut wrong_split = base.clone();
    wrong_split.rows[1].split = Split::Test;
    assert_eq!(
        row_fault(check(&wrong_split, "s0", Split::Train)),
        RowFault::WrongSplit {
            expected: "train",
            found: "test"
        }
    );
    assert_eq!(
        row_fault(check(&base, "s0", Split::Validation)),
        RowFault::WrongSplit {
            expected: "validation",
            found: "train"
        }
    );
    let mut moved = base.clone();
    moved.rows[1].token_end = 13;
    assert_eq!(
        row_fault(check(&moved, "s0", Split::Train)),
        RowFault::Interval {
            expected: (7, 14),
            found: (7, 13)
        }
    );
    let mut flagged = base.clone();
    flagged.rows[1].findings = strings(&["a translation"]);
    assert_eq!(
        row_fault(check(&flagged, "s0", Split::Train)),
        RowFault::Finding("a translation".to_owned())
    );

    let reader = write_shard(dir.path(), "bound.tok", &base, DOCS);
    let mut rebound = base.clone();
    rebound.rows[0].title.push('!');
    assert_eq!(
        shard_fault(check_shard(&rebound, "s0", &reader, Split::Train, &run)),
        ShardFault::Digest
    );
}

#[test]
fn the_ledger_has_one_byte_form() {
    let ledger = ledger("s0", ["e0", "e1"]);
    let text = String::from_utf8(ledger.to_bytes()).expect("utf8");
    assert_eq!(Ledger::parse(text.as_bytes()), Ok(ledger.clone()));
    let digest = canon_hex(&ledger.rows[0].original_sha256);
    let variants = [
        ("another schema", text.replace("ledger/1", "ledger/2")),
        (
            "an unknown basis",
            text.replacen("\"public-domain\"", "\"copyleft\"", 1),
        ),
        (
            "an unknown split",
            text.replacen("\"split\":\"train\"", "\"split\":\"dev\"", 1),
        ),
        (
            "an extra key",
            text.replacen("{\"acquired_on\"", "{\"a\":\"x\",\"acquired_on\"", 1),
        ),
        (
            "a missing key",
            text.replacen("\"family\":\"family-e0\",", "", 1),
        ),
        (
            "an uppercase digest",
            text.replacen(&digest, &digest.to_uppercase(), 1),
        ),
        (
            "a range of three",
            text.replacen("[[41,82]]", "[[41,82,90]]", 1),
        ),
        (
            "a quoted counter",
            text.replacen("\"ordinal\":0", "\"ordinal\":\"0\"", 1),
        ),
        (
            "a key out of order",
            text.replacen(
                "\"schema\":\"lattice-pretrain-ledger/1\",\"shard\":\"s0\"",
                "\"shard\":\"s0\",\"schema\":\"lattice-pretrain-ledger/1\"",
                1,
            ),
        ),
        ("a space", text.replacen("\"rows\":", "\"rows\": ", 1)),
        ("a CRLF ending", format!("{}\r\n", text.trim_end())),
    ];
    for (what, variant) in &variants {
        assert_ne!(variant, &text, "{what} changed nothing");
        assert!(Ledger::parse(variant.as_bytes()).is_err(), "{what}");
    }
}

fn canon_hex(bytes: &[u8]) -> String {
    crate::pretrain::canon::hex(bytes)
}

#[test]
fn a_withdrawal_reaches_the_shards_manifests_and_checkpoints_built_on_them() {
    let dir = tempfile::tempdir().expect("dir");
    let first = ledger("s0", ["e0", "e1"]);
    let second = ledger("s1", ["e2", "e3"]);
    let split = vec![
        write_shard(dir.path(), "s0.tok", &first, DOCS),
        write_shard(dir.path(), "s1.tok", &second, OTHER_DOCS),
    ];
    let digests: Vec<[u8; 32]> = split.iter().map(ShardReader::shard_sha256).collect();

    const SERVING: &[u8] = br#"{"model_type":"qwen3_5_text","vocab_size":32,"num_hidden_layers":1,"hidden_size":8,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"intermediate_size":12,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.5},"max_position_embeddings":4,"tie_word_embeddings":true,"layer_types":["full_attention"],"mtp_num_hidden_layers":0}
"#;
    let shape = ModelShape {
        vocab: 32,
        layers: 1,
        block: BlockShape {
            dim: 8,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            rope_dim: 2,
            ffn: 12,
            eps: 1e-6,
        },
        context: 4,
        theta: 1e4,
    };
    let train = TrainConfig {
        group: 1,
        budget: 6,
        warmup: 1,
        peak_lr: 0.01,
        final_lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.1,
        clip: 1.0,
        tile: Tile { rows: 2, cols: 5 },
    };
    let mut bound = PackedSampler::<4>::new(7, 4)
        .expect("sampler")
        .bind(&split, 0)
        .expect("bind");
    let run = RunIdentity {
        shape,
        init_seed: 7,
        init_std: 0.02,
        train,
        plan: ExecutionPlan {
            source_revision: "rev".to_owned(),
            build: "test".to_owned(),
            cpu_features: "none".to_owned(),
            math_mode: "strict".to_owned(),
        },
        sampler_seed: 7,
        seq_len: 4,
        windows: bound.windows(),
        shards: digests.clone(),
        tokenizer_sha256: sha256(TOKENIZER),
        config_sha256: sha256(SERVING),
    };
    let model = PretrainModel::new(shape).expect("model");
    let params = model.init(7, 0.02).expect("init");
    let mut trainer = Trainer::new(model, params, train, &bound).expect("trainer");
    trainer.step(&mut bound).expect("step").expect("one update");
    let parent = dir.path().join("checkpoints");
    std::fs::create_dir(&parent).expect("parent");
    let cursor = bound.cursor(train.budget).expect("cursor");
    save_checkpoint(
        &parent, "g1", &run, &trainer, &cursor, &split, SERVING, TOKENIZER,
    )
    .expect("save");
    let restored = load_checkpoint(&parent, &run).expect("load");

    let shards = [
        TracedShard {
            name: "s0",
            ledger: &first,
            shard_sha256: digests[0],
        },
        TracedShard {
            name: "s1",
            ledger: &second,
            shard_sha256: digests[1],
        },
    ];
    let only_second = [digests[1]];
    let dependents = [
        Dependent {
            name: "train-split manifest",
            shards: &digests,
        },
        Dependent {
            name: "checkpoint g1",
            shards: &restored.cursor.shards,
        },
        Dependent {
            name: "s1-only manifest",
            shards: &only_second,
        },
    ];
    assert_eq!(
        trace_withdrawal(&["e1"], &shards, &dependents),
        Withdrawal {
            shards: strings(&["s0"]),
            dependents: strings(&["checkpoint g1", "train-split manifest"]),
            unmatched: Vec::new(),
        }
    );
    assert_eq!(
        trace_withdrawal(&["e3", "e9"], &shards, &dependents),
        Withdrawal {
            shards: strings(&["s1"]),
            dependents: strings(&["checkpoint g1", "s1-only manifest", "train-split manifest"]),
            unmatched: strings(&["e9"]),
        }
    );
    assert_eq!(
        trace_withdrawal(&["e9"], &shards, &dependents),
        Withdrawal {
            shards: Vec::new(),
            dependents: Vec::new(),
            unmatched: strings(&["e9"]),
        }
    );
}
