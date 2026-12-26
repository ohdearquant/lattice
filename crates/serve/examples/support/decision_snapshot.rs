use lattice_arch::qwen35_config::Qwen35Config;
use lattice_arch::qwen35_tensors::{LANGUAGE_MODEL_EMBED, qwen_required_tensor_names};
use lattice_inference::option_scoring::DecisionLabelTable;
use lattice_model_qwen35::model::qwen35::bf16_store_holds_as_bits;
use lattice_serve::serve::systemone::{DeciderConfig, parse_decider_config, resolve_labels};
use lattice_tokenizer::BpeTokenizer;
use lattice_weights::{SafetensorsFile, consumed::WeightDigestMode};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fmt::Write;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Inputs = (PathBuf, DeciderConfig, DecisionLabelTable, SafetensorsFile);
const REV: &str = "a0a01d6f8135298f400a8c856b355793012ae971";
const WEIGHTS: &str = "6926f82ef7e9ea408ad881555204daa6bb694ca82509c4d1514b7be2e713563d";
pub(super) const DOWN: &str = "model.language_model.layers.23.mlp.down_proj.weight";

fn checked_text(dir: &Path, name: &str, bytes: u64, sha: &str) -> Result<String> {
    let mut s = String::new();
    File::open(dir.join(name))?
        .take(bytes + 1)
        .read_to_string(&mut s)?;
    if s.len() as u64 != bytes || format!("{:x}", Sha256::digest(s.as_bytes())) != sha {
        return Err(format!("wrong snapshot input {name}").into());
    }
    Ok(s)
}

pub(super) fn admit() -> Result<Inputs> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [flag, path] = args.as_slice() else {
        return Err("expected --model-dir PATH".into());
    };
    if flag != "--model-dir" {
        return Err("expected --model-dir PATH".into());
    }
    let dir = PathBuf::from(path);
    let config = Qwen35Config::from_config_json_str_validated(&checked_text(
        &dir,
        "config.json",
        1_790,
        "3f56b6210db3c52e0bafb50da005eb52b6d340ab4ad980091879b397743675fc",
    )?)?;
    let decision = parse_decider_config(&checked_text(
        &dir,
        "decider_config.json",
        341,
        "a817fa20524b2c062753f59fd5fae02207f1eff4808b729db6e0aa8d1bc3cce2",
    )?)?;
    let tokenizer = BpeTokenizer::from_tokenizer_json_str(&checked_text(
        &dir,
        "tokenizer.json",
        19_989_325,
        "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    )?)?;
    let labels = resolve_labels(&tokenizer, decision.max_options)?;
    if config.num_hidden_layers != 24
        || config.hidden_size != 1024
        || config.intermediate_size != 3584
        || config.vocab_size != 248_320
        || config.is_moe()
        || !config.tie_word_embeddings
        || decision.version != "0.8b-v1"
        || labels.ids.len() != 255
        || labels.labels.len() != 255
        || labels.open_ids.is_empty()
        || labels
            .ids
            .iter()
            .chain(&labels.open_ids)
            .any(|&id| id as usize >= config.vocab_size)
    {
        return Err("unexpected model geometry, head or decision table".into());
    }
    let path = dir.join("model.safetensors");
    let info = fs::metadata(&path)?;
    if !info.is_file()
        || info.len() != 1_504_827_608
        || dir.join("model.safetensors.index.json").try_exists()?
    {
        return Err("expected the single-file decision checkpoint".into());
    }
    let (weights, report) = SafetensorsFile::open_with_report(
        &path,
        "model.safetensors",
        WeightDigestMode::Full,
        &mut |_| {},
    )?;
    let digest = report.content_digest().ok_or("missing weight digest")?;
    let mut hex = String::with_capacity(64);
    for b in digest {
        write!(hex, "{b:02x}")?;
    }
    // The safetensors loader already requires disjoint contiguous payloads.
    let expected = qwen_required_tensor_names(&config);
    if hex != WEIGHTS
        || report.file_size() != info.len()
        || weights.tensor_names_iter().count() != 320
        || expected.len() != 320
        || expected
            .iter()
            .any(|k| weights.tensor_dtype(k) != Some("BF16"))
        || expected
            .iter()
            .filter(|k| bf16_store_holds_as_bits(k))
            .count()
            != 151
        || weights.has_tensor("lm_head.weight")
        || weights.tensor_shape(LANGUAGE_MODEL_EMBED)
            != Some(&[config.vocab_size, config.hidden_size][..])
        || weights.tensor_shape(DOWN) != Some(&[config.hidden_size, config.intermediate_size][..])
        || weights.raw_payload(DOWN, "BF16")?.len() != 7 * 1024 * 1024
    {
        return Err("unexpected snapshot, tensor inventory or layout".into());
    }
    println!(
        "DEC_CHECK revision={REV} weights_sha256={WEIGHTS} tensors=320 bf16=320 layers=24 hidden=1024 intermediate=3584"
    );
    println!(
        "DEC_TENSOR name={DOWN} dtype=BF16 shape=1024x3584 aliases=0 tied_head=true lm_head=false embedding={LANGUAGE_MODEL_EMBED}"
    );
    println!(
        "DEC_CONFIG version={} temperature={} max_state_tokens={} isolated_levels={} options=255 open={:?}",
        decision.version,
        decision.temperature,
        decision.max_state_tokens,
        decision.isolated_levels,
        labels.open_ids
    );
    for (i, chunk) in labels.labels.chunks(17).enumerate() {
        let start = 17 * i;
        let row: Vec<_> = chunk
            .iter()
            .zip(&labels.ids[start..])
            .map(|(label, id)| format!("{label}={id}"))
            .collect();
        println!("DEC_OPTIONS start={start} {}", row.join(" "));
    }
    Ok((dir, decision, labels, weights))
}
