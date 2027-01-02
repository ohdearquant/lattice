#[path = "../examples/convert_encoder/convert.rs"]
mod convert;

use lattice_compute::pool::BertPooling;
use lattice_encoder_e5_small::{Encoder, Role};
use lattice_model_bert::BertModel;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

fn synthetic() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    // 256 little-endian double-array units. Root offset 1, 'A' at 64,
    // value 0 at 65, replacement pool "B\0".
    let map = format!("AAQAAAAE{}BBBQ{}BCAA==", "A".repeat(338), "A".repeat(1020));
    let vocab = [
        "<s>",
        "<pad>",
        "</s>",
        "<unk>",
        "▁",
        "▁query:",
        "▁passage:",
        "▁hello",
        "▁world",
        "A",
        "B",
        "中",
        "文",
        "\u{301}",
        "\n",
        "<mask>",
    ];
    let pieces: Vec<_> = vocab.iter().map(|s| (*s, -1.0)).collect();
    let tokenizer = json!({
        "model":{"type":"Unigram","unk_id":3,"byte_fallback":false,"vocab":pieces},
        "added_tokens":[{"id":15,"content":"<mask>"},{"id":0,"content":"<s>"}],
        "normalizer":{"type":"Sequence","normalizers":[
            {"type":"Precompiled","precompiled_charsmap":map},
            {"type":"Replace","pattern":{"Regex":" {2,}"},"content":" "}
        ]},
        "post_processor":{"type":"TemplateProcessing","single":[
            {"SpecialToken":{"id":"<s>"}},{"Sequence":{"id":"A"}},
            {"SpecialToken":{"id":"</s>"}}
        ],"special_tokens":{"<s>":{"ids":[0]},"</s>":{"ids":[2]}}}
    });
    fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();

    const D: usize = 32;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut seed = 7u32;
    let mut tensor = |name: &str, shape: &[usize]| {
        let start = data.len();
        // At 1.0 the next larger binary16 number is 1/1024 away.
        let (scale, steps) = if name.ends_with("LayerNorm.weight") {
            (1.0, 1024.0)
        } else {
            (0.0, 2048.0)
        };
        for _ in 0..shape.iter().product::<usize>() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = scale + ((seed >> 24) as f32 - 128.0) / steps;
            data.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            name.to_owned(),
            json!({
                "dtype":"F32", "shape":shape, "data_offsets":[start,data.len()]
            }),
        );
    };
    tensor("embeddings.word_embeddings.weight", &[vocab.len(), D]);
    tensor("embeddings.position_embeddings.weight", &[514, D]);
    tensor("embeddings.token_type_embeddings.weight", &[2, D]);
    tensor("embeddings.LayerNorm.weight", &[D]);
    tensor("embeddings.LayerNorm.bias", &[D]);
    for i in 0..2 {
        for (name, rows, cols) in [
            ("attention.self.query", D, D),
            ("attention.self.key", D, D),
            ("attention.self.value", D, D),
            ("attention.output.dense", D, D),
            ("intermediate.dense", 2 * D, D),
            ("output.dense", D, 2 * D),
        ] {
            tensor(&format!("encoder.layer.{i}.{name}.weight"), &[rows, cols]);
            tensor(&format!("encoder.layer.{i}.{name}.bias"), &[rows]);
        }
        for name in ["attention.output.LayerNorm", "output.LayerNorm"] {
            for part in ["weight", "bias"] {
                tensor(&format!("encoder.layer.{i}.{name}.{part}"), &[D]);
            }
        }
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    dir
}

fn sha(path: &Path) -> String {
    let file = File::open(path).unwrap();
    lattice_model_io::download::sha256_reader(file).unwrap().1
}

fn identical(a: &Path, b: &Path) -> (usize, String) {
    let mut h = Sha256::new();
    let mut a = File::open(a).unwrap();
    let mut b = File::open(b).unwrap();
    assert_eq!(a.metadata().unwrap().len(), b.metadata().unwrap().len());
    let mut x = [0; 16384];
    let mut y = [0; 16384];
    let mut at = 0;
    loop {
        let n = a.read(&mut x).unwrap();
        if n == 0 {
            break;
        }
        b.read_exact(&mut y[..n]).unwrap();
        assert!(x[..n] == y[..n], "ENCODER_BYTES chunk at {at}");
        h.update(&x[..n]);
        at += n;
    }
    assert!(at > 0);
    (at, lattice_inference_core::hex_lower(&h.finalize()))
}

#[derive(serde::Deserialize)]
struct Reference {
    input: String,
    prompt_prefix: String,
    input_ids: Vec<u32>,
    embedding: Vec<f32>,
}

fn compare(dir: &Path, revision: &str, width: usize, rows: Vec<Reference>) -> (usize, String) {
    let outputs = tempfile::tempdir().unwrap();
    let a = outputs.path().join("a");
    let b = outputs.path().join("b");
    convert::convert(dir, &a, revision).unwrap();
    convert::convert(dir, &b, revision).unwrap();
    let (bytes, file_sha) = identical(&a, &b);
    let sources = format!(
        "model.safetensors sha256={}\ntokenizer.json sha256={}",
        sha(&dir.join("model.safetensors")),
        sha(&dir.join("tokenizer.json"))
    );
    let encoder = Encoder::open(File::open(&a).unwrap()).unwrap();
    assert_eq!(encoder.sources(), sources, "ENCODER_SOURCES");
    assert_eq!(
        encoder.space(),
        format!("multilingual-e5-small@{revision} mean l2 {width} f32 v1"),
        "ENCODER_SPACE"
    );
    let mut max_error = 0.0_f32;
    let mut worst_row = 0;
    let mut worst_index = 0;
    let mut bits = Sha256::new();
    for (row, sample) in rows.into_iter().enumerate() {
        let Reference {
            input,
            prompt_prefix,
            input_ids: ids,
            embedding: vector,
        } = sample;
        let prefix = prompt_prefix.as_str();
        let text = input.as_str();
        let role = match prefix {
            "query: " => Role::Query,
            "passage: " => Role::Passage,
            other => panic!("unexpected prefix {other:?}"),
        };
        let actual = encoder.tokenize(role, text).unwrap();
        assert_eq!(actual, ids, "ENCODER_IDS row {row} {prefix}");
        bits.update((actual.len() as u32).to_le_bytes());
        for id in actual {
            bits.update(id.to_le_bytes());
        }
        let got = encoder.encode(role, text).unwrap();
        assert_eq!(got.len(), width);
        assert_eq!(vector.len(), width);
        let mut local = 0.0_f32;
        for (i, (&x, &y)) in got.iter().zip(&vector).enumerate() {
            bits.update(x.to_bits().to_le_bytes());
            let error = (x - y).abs();
            assert!(
                error.is_finite(),
                "ENCODER_VECTOR row {row} {prefix} component {i}: {x} vs {y}"
            );
            local = local.max(error);
            if error > max_error {
                max_error = error;
                worst_row = row;
                worst_index = i;
            }
        }
        eprintln!("E5_GAP row={row} width={width} prefix={prefix:?} max={local:e}");
    }
    eprintln!(
        "ENCODER_COMPARE width={width} max_abs={max_error:e} sha256={file_sha} ids_and_f32={}",
        lattice_inference_core::hex_lower(&bits.finalize())
    );
    assert!(
        max_error <= 1e-6,
        "ENCODER_VECTOR max={max_error:e} row={worst_row} component={worst_index}"
    );
    (bytes, file_sha)
}

#[test]
fn synthetic_encoder_matches_bert() {
    let directory = synthetic();
    let dir = directory.path();
    let long = " hello".repeat(530);
    let mut reference = BertModel::from_directory(dir).unwrap();
    reference.set_pooling(BertPooling::Mean);
    let width = reference.dimensions();
    let mut rows = Vec::new();
    for prefix in ["query: ", "passage: "] {
        for text in [
            "",
            "hello   world",
            "中文 A B",
            "e\u{301}\r\nA",
            "©\u{200D}ℹ\u{301}",
            "\u{915}\u{94d}\u{958}\u{301}",
            "A<mask>hello<s>中文",
            long.as_str(),
        ] {
            let prompt = format!("{prefix}{text}");
            let tokens = reference.tokenizer().tokenize(&prompt);
            if text == long {
                assert!(tokens.pre_truncation_len > 512);
                assert_eq!(tokens.real_length, 512);
                assert_eq!(tokens.input_ids[511], 2);
            }
            let ids = tokens.input_ids[..tokens.real_length].to_vec();
            rows.push(Reference {
                prompt_prefix: prefix.into(),
                input: text.into(),
                input_ids: ids,
                embedding: reference.encode(&prompt).unwrap(),
            });
        }
    }
    drop(reference);

    compare(dir, "fixture", width, rows);
}

#[test]
fn strict_encoder_names_the_file_and_accepts_512_tokens() {
    struct FileHash(Sha256);

    impl lattice_encoder_e5_small::Sha256 for FileHash {
        fn update(&mut self, bytes: &[u8]) {
            self.0.update(bytes);
        }

        fn finish(self) -> [u8; 32] {
            self.0.finalize().into()
        }
    }

    let dir = synthetic();
    let path = dir.path().join("toy.lattice");
    convert::convert(dir.path(), &path, "fixture").unwrap();
    let bytes = fs::read(&path).unwrap();
    let digest = |name: &str| Sha256::digest(fs::read(dir.path().join(name)).unwrap()).into();
    let pin = lattice_encoder_e5_small::Pin {
        bytes: bytes.len() as u64,
        sha256: Sha256::digest(&bytes).into(),
        weights: digest("model.safetensors"),
        tokenizer: digest("tokenizer.json"),
        label: "multilingual-e5-small@fixture mean l2 32 f32 v1",
        dimension: 32,
        query_prefix: "query: ",
        passage_prefix: "passage: ",
    };
    let encoder = lattice_encoder_e5_small::StrictEncoder::open(
        File::open(&path).unwrap(),
        pin,
        lattice_encoder_e5_small::WordStorage::PrivateFile,
        FileHash(Sha256::new()),
    )
    .unwrap();
    assert_eq!(
        encoder.identity().model,
        format!(
            "{} lattice-encoder/cpu-v1 mean-f32 l2-ordered-f64-v1 sha256={}",
            pin.label,
            lattice_inference_core::hex_lower(&pin.sha256)
        ),
        "ENCODER_FILE_ID"
    );

    // One prefix piece and two marks leave space for 509 words.
    let text = "hello ".repeat(508) + "hello";
    let role = Role::Query;
    assert_eq!(encoder.count(role, &text).unwrap(), 512);
    let batch = encoder
        .means(role, &[&text], || false)
        .expect("ENCODER_512");
    assert_eq!(batch.rows[0].tokens, 512);
    assert!(matches!(
        encoder.means(role, &["hello", &(text + " hello")], || false),
        Err(lattice_encoder_e5_small::RequestError::TooLong {
            index: 1,
            actual: 513,
            limit: 512
        })
    ));
}

#[test]
fn refuses_invalid_revision_and_preserves_existing_output() {
    let source = synthetic();
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("target");
    for bad in ["", "one two", "A\nB", "A\0B"] {
        assert!(
            convert::convert(source.path(), &output, bad).is_err(),
            "ENCODER_REVISION"
        );
        assert!(!output.exists());
    }
    fs::write(&output, b"sentinel").unwrap();
    assert!(
        convert::convert(source.path(), &output, "fixture").is_err(),
        "ENCODER_EXISTS"
    );
    assert_eq!(fs::read(&output).unwrap(), b"sentinel");
    #[cfg(unix)]
    {
        // A dangling link passes try_exists. Publication still has to refuse the name.
        let link = dir.path().join("link");
        std::os::unix::fs::symlink("absent", &link).unwrap();
        assert!(
            convert::convert(source.path(), &link, "fixture").is_err(),
            "ENCODER_LINK"
        );
        assert_eq!(link.read_link().unwrap(), Path::new("absent"));
        assert!(!dir.path().join("absent").exists());
    }
    assert_eq!(
        fs::read_dir(dir.path()).unwrap().count(),
        if cfg!(unix) { 2 } else { 1 }
    );
}

fn published_rows(name: &str, digest: &str, prefix: &str) -> Vec<Reference> {
    let data = fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(name)).unwrap();
    assert_eq!(
        lattice_inference_core::hex_lower(&Sha256::digest(&data)),
        digest,
        "{name}"
    );
    let rows: Vec<Reference> = serde_json::from_slice(&data).unwrap();
    assert_eq!(rows.len(), 5, "{name}");
    assert!(rows.iter().all(|r| r.prompt_prefix == prefix), "{name}");
    rows
}

#[test]
#[ignore = "set LATTICE_E5_DIR to the published E5 checkpoint in a repository checkout"]
fn real_encoder_matches_published() {
    let dir = std::env::var_os("LATTICE_E5_DIR").expect("set LATTICE_E5_DIR");
    let dir = Path::new(&dir);
    assert_eq!(
        sha(&dir.join("model.safetensors")),
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
    );
    assert_eq!(
        sha(&dir.join("tokenizer.json")),
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
    );
    // EMB0001 D2: both crates have to give the published vectors.
    let mut rows = published_rows(
        "../../embed/tests/fixtures/embed_parity_v1/multilingual_e5_small.json",
        "6a039c1fcd14f6621dd45f85ed13934b1ffd9c9e7a1e3df06108f6f42f9f8c97",
        "passage: ",
    );
    // The query reference uses transformers 4.57.6 and torch 2.8.0 CPU eager in f32,
    // with mean pooling and normalization in f64 before rounding to f32.
    rows.extend(published_rows(
        "tests/fixtures/multilingual_e5_small_query.json",
        "a146ee26ebf04758f196ca43d6570318a8e61ff84dd85902fc34fca20057b24f",
        "query: ",
    ));
    let mut bert = BertModel::from_directory(dir).unwrap();
    bert.set_pooling(BertPooling::Mean);
    for row in &rows {
        let prompt = format!("{}{}", row.prompt_prefix, row.input);
        let got = bert.encode(&prompt).unwrap();
        assert_eq!(got.len(), row.embedding.len());
        for (x, y) in got.iter().zip(&row.embedding) {
            assert!((x - y).abs() <= 1e-6, "BERT_VECTOR {prompt:?}: {x} vs {y}");
        }
    }
    drop(bert);

    let (bytes, sha256) = compare(dir, "614241f6", 384, rows);
    assert_eq!(bytes, 246_827_263);
    assert_eq!(
        sha256,
        "3bb5914710e9ad4b10d5b97ce579fdd05bc49cf869b46675847b8e5307c80c1e"
    );
}
