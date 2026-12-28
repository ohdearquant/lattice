use super::*;
use crate::pretrain::encode::byte_ends;
use lattice_tokenizer::{BpeTokenizer, SpecialTokens, check_byte_bpe_v1, train_bpe};
use std::cell::Cell;

#[derive(Debug, PartialEq, Eq)]
enum Stop {
    Review(usize),
    Tokenizer,
    Ledger(LedgerError),
}

#[test]
fn the_sampler_only_sees_reviewed_reencoded_documents() {
    let bodies = ["abababab\r\n<|endoftext|>", "Caf\u{e9}\rabab"];
    let originals = bodies.map(original);
    let reviews = [
        row(0, "e0", bodies[0], (0, 19)),
        row(1, "e1", bodies[1], (19, 28)),
    ];
    let clean = |i: usize| {
        check_row(&reviews[i], &policy()).expect("review");
        verify_source(&reviews[i], &originals[i], NOTICE).expect("source")
    };
    let texts = [clean(0), clean(1)];
    assert_eq!(texts, ["abababab\n<|endoftext|>", "Caf\u{e9}\nabab"]);
    let fit =
        |docs: &[&str]| train_bpe(docs.iter().copied(), 261, SpecialTokens::v1()).expect("fit");
    let json = fit(&[&texts[0], &texts[1]]);
    let other = fit(&["xyxyxy"]);
    for file in [&json, &other] {
        assert_eq!(
            check_byte_bpe_v1(file).expect("profile"),
            SpecialTokens::v1()
        );
    }
    let spec = ShardSpec {
        vocab_size: 261,
        eos_id: 2,
        controls: vec![0, 1, 2, 3],
        tokenizer_sha256: sha256(json.as_bytes()),
    };
    let ledger = Ledger {
        shard: "s0".into(),
        rows: reviews.to_vec(),
    };

    let dir = tempfile::tempdir().expect("dir");
    let write = |name: &str, change: bool| {
        let tokenizer = BpeTokenizer::from_tokenizer_json_str(&json).expect("reload");
        let spool = dir.path().join(format!("{name}.spool"));
        let mut writer = ShardWriter::create(&spool, spec.clone()).expect("writer");
        for (i, text) in texts.iter().enumerate() {
            let mut ids = tokenizer.encode_ordinary(text).expect("encode");
            if change && i == 1 {
                ids[0] += 1;
            }
            writer.push_doc(&ids).expect("document");
        }
        writer
            .finish(ledger.sha256(), &dir.path().join(name))
            .expect("shard")
    };
    let good = write("good", false);
    let changed = write("changed", true);
    assert_ne!(good.shard_sha256(), changed.shard_sha256());

    let offsets: [&[u64]; 2] = [
        &[
            2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 22,
        ],
        &[1, 2, 3, 4, 5, 6, 8, 10, 10],
    ];
    let binds = Cell::new(0);
    let admit =
        |reader: &ShardReader, approved: &[LedgerRow], source: &[Vec<u8>; 2], file: &str| {
            reader.verify().expect("digest");
            check_shard(&ledger, "s0", reader, Split::Train, &policy()).expect("ledger");
            if sha256(file.as_bytes()) != reader.spec().tokenizer_sha256 {
                return Err(Stop::Tokenizer);
            }
            let tokenizer = BpeTokenizer::from_tokenizer_json_str(file).expect("reload");
            let vocab = tokenizer.vocab_bytes(261).expect("vocab");
            for (i, row) in ledger.rows.iter().enumerate() {
                if approved.get(i) != Some(row) {
                    return Err(Stop::Review(i));
                }
                let text = verify_source(row, &source[i], NOTICE).map_err(Stop::Ledger)?;
                let ids = tokenizer.encode_ordinary(&text).expect("encode");
                let ends = byte_ends(&text, &ids, &vocab, reader.spec()).expect("bytes");
                assert_eq!(ends, offsets[i]);
                verify_tokens(row, reader, &ids).map_err(Stop::Ledger)?;
            }

            binds.set(binds.get() + 1);
            let sampler = PackedSampler::<4>::new(7, 4).expect("sampler");
            let bound = sampler.bind(std::slice::from_ref(reader), 0).expect("bind");
            let mut stream = [0; 28];
            for q in 0..bound.windows() {
                let start = 4 * bound.source_window(q).expect("ordinal") as usize;
                stream[start..start + 4].copy_from_slice(&bound.window(q).expect("window"));
            }
            Ok(stream)
        };

    assert_eq!(
        admit(&changed, &reviews, &originals, &json),
        Err(Stop::Ledger(
            reviews[1].fault(RowFault::ChangedIds { position: 19 })
        ))
    );
    assert_eq!(
        admit(&good, &reviews[..1], &originals, &json),
        Err(Stop::Review(1))
    );
    let mut stale = originals.clone();
    stale[1][PREFIX.len()] = b'D';
    assert_eq!(
        admit(&good, &reviews, &stale, &json),
        Err(Stop::Ledger(reviews[1].fault(RowFault::ChangedOriginal)))
    );
    assert_eq!(
        admit(&good, &reviews, &originals, &other),
        Err(Stop::Tokenizer)
    );
    assert_eq!(binds.get(), 0);
    assert_eq!(
        admit(&good, &reviews, &originals, &json),
        Ok([
            260, 260, 260, 260, 14, 64, 128, 105, 114, 104, 115, 106, 120, 105, 124, 120, 128, 66,
            2, 71, 101, 106, 199, 173, 14, 260, 260, 2
        ])
    );
    assert_eq!(binds.get(), 1);
}
