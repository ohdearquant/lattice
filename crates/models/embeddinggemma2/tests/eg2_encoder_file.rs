//! Tests of the optional converted file from outside the standalone crate.
use lattice_encoder_embeddinggemma2::{
    Error, MAX_PIECES, RequestError, Role, Sha256, StrictEncoder, WordStorage, pin,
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
