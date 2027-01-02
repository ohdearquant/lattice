//! Tests of the optional converted file from outside the standalone crate.
use lattice_encoder_embeddinggemma2::{
    Error, MAX_INPUT_BYTES, MAX_PIECES, RequestError, Role, Sha256, StrictEncoder, WordStorage,
    Workers, pin,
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

fn open() -> StrictEncoder {
    let path = std::env::var_os("EG2_CONVERTED").unwrap();
    let hex = std::env::var("EG2_SHA256").unwrap();
    assert_eq!(hex.len(), 64);
    let expected = std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..][..2], 16).unwrap());
    let file = File::open(path).unwrap();
    let size = file.metadata().unwrap().len();
    StrictEncoder::open(
        file,
        pin(size, expected),
        WordStorage::PrivateFile,
        Hash::default(),
    )
    .unwrap()
}

#[test]
#[ignore = "requires the pinned converted file and its independent SHA-256"]
fn real_file_checks_roles_count_mean_and_retry() {
    let model = open();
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
        let host = Loan {
            width: 2,
            refuse: false,
        };
        too_many(model.embed_parallel(role, &[&over], &host).unwrap_err(), 0);
        too_many(
            model
                .means_parallel(role, &[text, &over], &host)
                .unwrap_err(),
            1,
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

#[test]
#[ignore = "requires the published checkpoint and the converted file with its SHA-256"]
fn the_published_checkpoint_gives_the_bits_of_the_converted_file() {
    use lattice_model_embeddinggemma2::model::{
        EmbeddingGemma2Model, EmbeddingGemma2Part, EmbeddingGemma2Task,
    };

    let converted = open();
    let directory = std::env::var_os("EG2_MODEL_DIR").unwrap();
    let model = EmbeddingGemma2Model::from_model_dir(directory.as_ref()).unwrap();
    let long = "The release moved to next week, so the dinner on Friday stays. ".repeat(60);
    let texts = [
        "team dinner Friday",
        "What did Anna say about moving the release to next week?",
        "换行\n和标记<eos> 🐈",
        "fn main() { println!(\"{}\", 6 * 7); }",
        &long,
    ];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (role, task) in [
        (Role::Query, EmbeddingGemma2Task::Query),
        (Role::Passage, EmbeddingGemma2Task::Document),
    ] {
        let vectors = converted.embed(role, &texts, || false).unwrap();
        let means = converted.means(role, &texts, || false).unwrap();
        let mut batch = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let text = task.format(text);
            let ids = model.tokenize(&text).unwrap();
            assert_eq!(ids, converted.tokenize(role, texts[i]).unwrap());
            let all = model
                .encode_parts_at_widths(
                    &[EmbeddingGemma2Part::Text(text)],
                    &[512, 768],
                    &mut || false,
                )
                .unwrap();
            let want = bits(&vectors.rows[i].vector);
            assert_eq!(bits(&all.embeddings[0]), want);
            assert_eq!(
                bits(&all.pre_normalization[..512]),
                bits(&means.rows[i].values)
            );
            assert_eq!(bits(&model.encode_ids(&ids, Some(512)).unwrap()), want);
            assert_eq!(
                bits(&model.encode_ids(&ids, None).unwrap()),
                bits(&all.embeddings[1])
            );
            batch.push(ids);
        }
        for (row, want) in model
            .encode_ids_batch(&batch, 512)
            .unwrap()
            .iter()
            .zip(&vectors.rows)
        {
            assert_eq!(bits(row), bits(&want.vector));
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
#[test]
#[ignore = "requires the published checkpoint and a Metal device"]
fn the_gpu_agrees_with_the_processor_with_the_published_weights() {
    use lattice_model_embeddinggemma2::metal::MetalEmbeddingGemma2State;
    use lattice_model_embeddinggemma2::model::{EmbeddingGemma2Model, EmbeddingGemma2Task};

    let _gpu = lattice_metal_runtime::measurement::gpu_test_lock();
    let directory = std::env::var_os("EG2_MODEL_DIR").unwrap();
    let model = EmbeddingGemma2Model::from_model_dir(directory.as_ref()).unwrap();
    let mut gpu = MetalEmbeddingGemma2State::new(&model).unwrap();
    let sentence = "The release moved to next week, so the dinner on Friday stays. ";
    let batch: Vec<_> = [0, 1, 2, 7, 40, 200]
        .into_iter()
        .map(|n| {
            let text = format!("{}换行\n和标记<eos> 🐈", sentence.repeat(n));
            model
                .tokenize(&EmbeddingGemma2Task::Document.format(&text))
                .unwrap()
        })
        .collect();
    // The fifth takes the quick form. The last is longer than the rows that one command takes.
    assert!((256..=2048).contains(&batch[4].len()) && batch[5].len() > 2048);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let agrees = |got: &[f32], want: &[f32], tokens: usize, what: &str| {
        if (256..=2048).contains(&tokens) {
            let far = got.iter().zip(want).map(|(x, y)| (x - y).abs());
            let far = far.fold(0f32, f32::max);
            println!("{what}, {tokens} tokens: {far:.2e}");
            assert!(far <= 2e-6, "{what}, {tokens} tokens: {far:e}");
        } else {
            assert_eq!(bits(got), bits(want), "{what}, {tokens} tokens");
        }
    };
    for width in [512, 768] {
        let cpu = model.encode_ids_batch(&batch, width).unwrap();
        let together = model
            .encode_ids_batch_metal(&mut gpu, &batch, width)
            .unwrap();
        for ((ids, want), row) in batch.iter().zip(&cpu).zip(&together) {
            agrees(row, want, ids.len(), "in a batch");
            let alone = model
                .encode_ids_at_widths_metal(&mut gpu, ids, &[width])
                .unwrap();
            agrees(&alone[0], want, ids.len(), "alone");
            assert_eq!(bits(&alone[0]), bits(row), "{} tokens", ids.len());
        }
    }
    // Repeated pieces give nearly equal rows, where the errors of a sum all have one sign. One piece
    // alone takes the layers with the bits of the processor.
    for piece in [3, 107, 50_000, 255_999] {
        for (tokens, other) in [(512, piece), (512, 108), (1024, 108), (2048, 108)] {
            let mut ids = [piece, other].repeat(tokens / 2);
            (ids[0], ids[tokens - 1]) = (2, 1);
            let got = model
                .encode_ids_at_widths_metal(&mut gpu, &ids, &[512, 768])
                .unwrap();
            for (width, got) in [512, 768].into_iter().zip(&got) {
                let want = model.encode_ids(&ids, Some(width)).unwrap();
                if other == piece {
                    assert_eq!(bits(got), bits(&want), "piece {piece}, {width} columns");
                } else {
                    let what = format!("piece {piece}, {width} columns");
                    agrees(got, &want, tokens, &what);
                }
            }
        }
    }
}

struct Loan {
    width: usize,
    refuse: bool,
}

impl Workers for Loan {
    fn width(&self) -> usize {
        self.width
    }
    fn running(&self) -> bool {
        true
    }
    fn start<'s, 'e: 's>(
        &self,
        scope: &'s std::thread::Scope<'s, 'e>,
        action: &'s mut (dyn FnMut() + Send),
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'s, ()>> {
        assert!(self.width > 1);
        if self.refuse {
            return Err(std::io::ErrorKind::WouldBlock.into());
        }
        std::thread::Builder::new().spawn_scoped(scope, action)
    }
}

#[test]
#[ignore = "requires the pinned converted file and its independent SHA-256"]
fn real_file_same_means_and_vectors_with_lent_or_refused_threads() {
    let model = open();
    let texts = [
        "team dinner Friday",
        "What did Anna say about moving the release to next week?",
        "换行\n和标记<eos> 🐈",
    ];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for role in [Role::Query, Role::Passage] {
        let ordinary = model.embed(role, &texts, || false).unwrap();
        let means = model.means(role, &texts, || false).unwrap();
        for (width, refuse) in [(1, false), (2, false), (4, false), (3, true)] {
            let host = Loan { width, refuse };
            let batch = model.embed_parallel(role, &texts, &host).unwrap();
            let raw = model.means_parallel(role, &texts, &host).unwrap();
            assert_eq!(batch.identity, ordinary.identity);
            assert_eq!(raw.identity, means.identity);
            for i in 0..texts.len() {
                assert_eq!(batch.rows[i].tokens, ordinary.rows[i].tokens);
                assert_eq!(raw.rows[i].tokens, means.rows[i].tokens);
                assert_eq!(bits(&batch.rows[i].vector), bits(&ordinary.rows[i].vector));
                assert_eq!(bits(&raw.rows[i].values), bits(&means.rows[i].values));
            }
        }
    }
    let empty = Loan {
        width: 0,
        refuse: false,
    };
    assert!(matches!(
        model.embed_parallel(Role::Query, &texts, &empty),
        Err(RequestError::Stopped)
    ));
}
