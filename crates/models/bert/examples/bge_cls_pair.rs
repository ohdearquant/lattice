//! Compare CPU BGE-small CLS encodings over fixed prefixes of a JSON batch.
use lattice_compute::pool::BertPooling;
use lattice_model_bert::BertModel;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::{self, Read};
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Group = (String, String, String, Vec<String>);

const INPUT_32: &str = "55567544e17f151e90b4272fc8b99e6da1ce9e559c4f4e5ccd8dfb777ee776df";
const INPUT_128: &str = "a4bc95cf41cd1d0e04e3c940a7b717fa374b65e41b0d4213ae7217fdb2578fb6";
const GROUPS: &str = "5c68b171a863986704898a9e5fc9e79cae2488bcbe674a49cb7bc86530b0a8dc";
const PREFIXES: [(usize, usize); 5] = [(1, 12), (16, 661), (17, 720), (32, 1497), (128, 6166)];
const CONFIG: &str = "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750";
const VOCAB: &str = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3";
const WEIGHTS: &str = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad";

fn hex(bytes: [u8; 32]) -> Result<String> {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for byte in bytes {
        write!(s, "{byte:02x}")?;
    }
    Ok(s)
}

fn load(dir: &Path) -> Result<BertModel> {
    // Another tokenizer file can change what the general directory reader consumes.
    for file in std::fs::read_dir(dir)? {
        let file = file?;
        let size = match file.file_name().to_str() {
            Some("config.json") => 743,
            Some("vocab.txt") => 231_508,
            Some("model.safetensors") => 133_466_304,
            _ => return Err("extra model input".into()),
        };
        if file.path().metadata()?.len() != size {
            return Err("unexpected model input length".into());
        }
    }
    let mut model = BertModel::from_directory_with_report(dir)?;
    let report = model.load_report().ok_or("missing BERT input evidence")?;
    let [(c, config), (v, vocab)] = report.tokenizer() else {
        return Err("expected config and vocabulary only".into());
    };
    let b = model.config();
    if c != "read.0/config.json"
        || v != "read.1/vocab.txt"
        || config.digest() != report.config().digest()
        || hex(config.digest())? != CONFIG
        || hex(vocab.digest())? != VOCAB
        || report.tokenizer_format() != "wordpiece-vocab-txt"
        || hex(report
            .weights()
            .content_digest()
            .ok_or("missing full weight digest")?)?
            != WEIGHTS
        || b.hidden_size != 384
        || b.intermediate_size != 1536
        || b.num_hidden_layers != 12
        || b.num_attention_heads != 12
        || b.vocab_size != 30522
        || b.type_vocab_size != 2
        || b.position_offset != 0
        || b.max_positions() != 512
        || model.tokenizer().max_seq_len() != 512
    {
        return Err("expected BGE-small-en-v1.5 with the pinned WordPiece inputs".into());
    }
    model.set_pooling(BertPooling::CLS);
    Ok(model)
}

fn digest(rows: &[Vec<f32>], n: usize) -> Result<String> {
    if rows.len() != n
        || rows
            .iter()
            .any(|r| r.len() != 384 || !r.iter().all(|x| x.is_finite()))
    {
        return Err("invalid batch shape or nonfinite embedding".into());
    }
    let mut h = Sha256::new();
    for x in rows.iter().flatten() {
        h.update(x.to_bits().to_le_bytes());
    }
    Ok(format!("{:x}", h.finalize()))
}

fn verify(got: &[Vec<f32>], expected: &[Vec<f32>]) -> Result<()> {
    if got.len() != expected.len()
        || got.iter().zip(expected).any(|(a, b)| {
            a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())
        })
    {
        return Err("embedding bits changed".into());
    }
    Ok(())
}

fn reference(
    model: &BertModel,
    texts: &[&str],
    label: &str,
    expected: Option<usize>,
) -> Result<Vec<Vec<f32>>> {
    let mut counts = Vec::with_capacity(texts.len());
    let rows = model.encode_batch_reporting(texts, |c| {
        counts.push((c.before_truncation, c.embedded));
        Ok(())
    })?;
    let tokens: usize = counts.iter().map(|&(_, n)| n).sum();
    if counts.len() != texts.len()
        || expected.is_some_and(|n| n != tokens)
        || counts.iter().zip(texts).any(|(&pair, text)| {
            let c = model.embedding_token_counts(text);
            pair != (c.before_truncation, c.embedded)
        })
    {
        return Err("unexpected token counts".into());
    }
    let sha = digest(&rows, texts.len())?;
    verify(&model.encode_batch(texts)?, &rows)?;
    println!(
        "BGE_REF group={label} rows={} tokens={tokens} sha={sha}",
        texts.len()
    );
    Ok(rows)
}

fn prefixes(model: &BertModel, input: &[String], measure: bool) -> Result<()> {
    let texts: Vec<_> = input.iter().map(String::as_str).collect();
    let mut batches = Vec::new();
    for (rows, tokens) in PREFIXES {
        if let Some(batch) = texts.get(..rows) {
            batches.push((batch, reference(model, batch, "prefix", Some(tokens))?));
        }
    }
    if measure {
        // Rotate the start so every size occupies every position exactly once.
        let mut readings = Vec::with_capacity(batches.len() * batches.len());
        for sweep in 0..batches.len() {
            for (batch, expected) in &batches {
                let start = Instant::now();
                let encoded = model.encode_batch(batch)?;
                let ns = start.elapsed().as_nanos();
                verify(&encoded, expected)?;
                readings.push((sweep, batch.len(), ns));
            }
            batches.rotate_left(1);
        }
        for (sweep, rows, ns) in readings {
            println!("BGE_NS sweep={sweep} rows={rows} ns={ns}");
        }
    }
    Ok(())
}

fn check(model: &BertModel, raw: &[u8]) -> Result<()> {
    let cases: Vec<Group> = serde_json::from_slice(raw)?;
    let mut seen = 0;
    for (name, _, prefix, texts) in &cases {
        let rows: Vec<_> = texts.iter().map(|s| format!("{prefix}{s}")).collect();
        let refs: Vec<_> = rows.iter().map(String::as_str).collect();
        reference(model, &refs, name, None)?;
        seen += refs.len();
    }
    let input = cases
        .iter()
        .find(|(name, _, _, _)| name == "pair-128")
        .ok_or("missing full batch")?;
    if cases.len() != 7 || seen != 179 || input.3.len() != 128 {
        return Err("unexpected group inventory".into());
    }
    prefixes(model, &input.3, false)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let dir = match args.as_slice() {
        [] => lattice_model_io::default_cache_dir()?.join("bge-small-en-v1.5"),
        [flag, dir] if flag == "--model-dir" && !dir.is_empty() => std::path::PathBuf::from(dir),
        _ => return Err("expected no arguments or --model-dir DIR".into()),
    };
    let mut raw = Vec::new();
    io::stdin().lock().take(51_343).read_to_end(&mut raw)?;
    let id = format!("{:x}", Sha256::digest(&raw));
    let n = match (raw.len(), id.as_str()) {
        (9330, INPUT_32) => 32,
        (38694, INPUT_128) => 128,
        (51342, GROUPS) => 0,
        _ => return Err("unexpected stdin".into()),
    };
    let model = load(&dir)?;
    println!(
        "BGE_INPUT sha={id} arch={} os={}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    if n == 0 {
        check(&model, &raw)?;
    } else {
        let texts: Vec<String> = serde_json::from_slice(&raw)?;
        if texts.len() != n {
            return Err("unexpected number of texts".into());
        }
        prefixes(&model, &texts, true)?;
    }
    println!("BGE_END rows={n}");
    Ok(())
}
