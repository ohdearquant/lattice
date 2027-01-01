//! Tests of the optional converted file from outside the standalone crate.
use lattice_encoder_embeddinggemma2::{
    Error, MAX_INPUT_BYTES, MAX_PIECES, RequestError, Role, Sha256, StrictEncoder, WordStorage, pin,
};
use sha2::Digest;
use std::fs::File;
use std::io::Write;

#[derive(Default)]
struct Hash(sha2::Sha256);

impl Sha256 for Hash {
    fn update(&mut self, b: &[u8]) {
        self.0.update(b);
    }
    fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

#[test]
#[ignore = "requires EG2_TOKENIZER pointing to the pinned tokenizer.json"]
fn byte_budget_covers_literal_space_markers_and_added_tokens() {
    #[derive(serde::Deserialize)]
    struct Tokenizer {
        model: Bpe,
        added_tokens: Vec<Mark>,
    }
    #[derive(serde::Deserialize)]
    struct Bpe {
        vocab: std::collections::HashMap<String, u32>,
    }
    #[derive(serde::Deserialize)]
    struct Mark {
        content: String,
    }
    let path = std::env::var_os("EG2_TOKENIZER").unwrap();
    use std::io::Read;
    const SIZE: usize = 32_170_510;
    let mut bytes = Vec::with_capacity(SIZE + 1);
    File::open(path)
        .unwrap()
        .take((SIZE + 1) as u64)
        .read_to_end(&mut bytes)
        .unwrap();
    assert_eq!(bytes.len(), SIZE);
    let digest: [u8; 32] = sha2::Sha256::digest(&bytes).into();
    assert_eq!(digest, pin(0, [0; 32]).tokenizer);
    let t: Tokenizer = serde_json::from_slice(&bytes).unwrap();
    let vocab = &t.model.vocab;
    assert_eq!(vocab.len(), 262_144);
    assert_eq!(t.added_tokens.len(), 24);
    // Literal U+2581 is already in the normalized alphabet. Only an ASCII space costs one byte.
    assert!(vocab.contains_key(&"▁".repeat(31)));
    let longest = vocab.keys().map(String::len).max().unwrap();
    assert_eq!(longest, 93);
    assert_eq!(
        t.added_tokens.iter().map(|m| m.content.len()).max(),
        Some(16)
    );
    assert_eq!(MAX_INPUT_BYTES, (MAX_PIECES - 2) * longest);
}

#[test]
fn refuses_another_encoder_and_wrong_extents_before_reading_tables() {
    for (version, count) in [(1, 1u32), (2, 0), (2, u32::MAX), (2, 1)] {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"LATTENC").unwrap();
        file.write_all(&[version]).unwrap();
        file.write_all(&count.to_le_bytes()).unwrap();
        let e = StrictEncoder::open(
            file,
            pin(12, [0; 32]),
            WordStorage::PrivateFile,
            Hash::default(),
        );
        let expected = match (version, count) {
            (1, _) => "expected EmbeddingGemma 2 version 2",
            (_, 1) => "wrong length or model manifest",
            _ => "invalid alphabet size",
        };
        assert!(matches!(e,Err(Error::File(reason))if reason==expected));
    }
}

#[test]
#[ignore = "requires the pinned converted file and its independent SHA-256"]
fn real_file_checks_roles_count_mean_and_retry() {
    let path = std::env::var_os("EG2_CONVERTED").unwrap();
    let hex = std::env::var("EG2_SHA256").unwrap();
    assert_eq!(hex.len(), 64);
    let expected = std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..][..2], 16).unwrap());
    let file = File::open(path).unwrap();
    let size = file.metadata().unwrap().len();
    let model = StrictEncoder::open(
        file,
        pin(size, expected),
        WordStorage::PrivateFile,
        Hash::default(),
    )
    .unwrap();
    assert_eq!(model.identity().dimension, 512);
    let text = "team dinner Friday";
    let ids = model.tokenize(Role::Query, text).unwrap();
    assert_eq!(
        ids,
        [
            2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 2434, 12441, 7672, 1
        ]
    );
    assert_ne!(ids, model.tokenize(Role::Passage, text).unwrap());
    for role in [Role::Query, Role::Passage] {
        let prefix = model.count(role, "<pad>").unwrap() - 1;
        let exact = "<pad>".repeat(MAX_PIECES - prefix);
        assert_eq!(model.tokenize(role, &exact).unwrap().len(), MAX_PIECES);
        let long = exact + "<eos>";
        assert_eq!(model.count(role, &long).unwrap(), MAX_PIECES + 1);
        assert!(
            matches!(model.embed(role,&[text,&long],||false),Err(RequestError::TooLong{index:1,actual,limit:MAX_PIECES,..})if actual==MAX_PIECES+1)
        );
    }
    let raw = format!("<pad>{}", "▁".repeat(31)).repeat(1_010);
    assert_eq!(raw.len(), 98_980);
    // tokenizers 0.22.2 with the same marked text and role prefixes.
    for (role, count) in [(Role::Query, 2_030), (Role::Passage, 2_029)] {
        assert_eq!(model.count(role, &raw).unwrap(), count);
        assert_eq!(model.tokenize(role, &raw).unwrap().len(), count);
    }
    let mut blank = " ".repeat(MAX_INPUT_BYTES);
    assert!(matches!(
        model.count(Role::Passage, &blank),
        Err(RequestError::Empty { index: 0 })
    ));
    blank.push(' ');
    let over = "é".repeat(MAX_INPUT_BYTES / 2) + "x";
    for role in [Role::Query, Role::Passage] {
        let too_many = |e: RequestError, position: usize| {
            let RequestError::TooManyBytes {
                index,
                actual,
                limit,
                ..
            } = e
            else {
                panic!("expected a byte length error, got {e:?}")
            };
            assert_eq!(
                (index, actual, limit),
                (position, MAX_INPUT_BYTES + 1, MAX_INPUT_BYTES)
            );
        };
        too_many(model.count(role, &blank).unwrap_err(), 0);
        too_many(model.tokenize(role, &over).unwrap_err(), 0);
        too_many(model.embed(role, &[text, &over], || false).unwrap_err(), 1);
        too_many(model.means(role, &[&over], || false).unwrap_err(), 0);
    }
    let mut polls = 0;
    let before = model.embed(Role::Query, &[text], || false).unwrap();
    assert!(matches!(
        model.embed(Role::Query, &[text], || {
            polls += 1;
            polls == 26
        }),
        Err(RequestError::Stopped)
    ));
    assert_eq!(polls, 26);
    let after = model.embed(Role::Query, &[text], || false).unwrap();
    let means = model.means(Role::Query, &[text], || false).unwrap();
    let mean = &means.rows[0].values;
    assert_eq!(
        (before.rows[0].tokens, means.rows[0].tokens, mean.len()),
        (12, 12, 512)
    );
    let length = mean
        .iter()
        .fold(0., |s, &x| s + f64::from(x) * f64::from(x))
        .sqrt();
    assert!(length.is_finite() && length > 0.);
    for (i, &m) in mean.iter().enumerate() {
        let bits = ((f64::from(m) / length) as f32).to_bits();
        assert_eq!(bits, before.rows[0].vector[i].to_bits());
        assert_eq!(bits, after.rows[0].vector[i].to_bits());
    }
}
