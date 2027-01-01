//! Convert the two pinned Hugging Face files for the standalone text encoder.
use lattice_encoder_embeddinggemma2::{
    pin,
    write::{self, Tensor},
};
use lattice_weights::{SafetensorsFile, consumed::WeightDigestMode};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

#[derive(Deserialize)]
struct Tokenizer {
    model: Bpe,
}

#[derive(Deserialize)]
struct Bpe {
    vocab: HashMap<String, u32>,
    merges: Vec<[String; 2]>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: convert_embeddinggemma2_encoder MODEL_DIR OUTPUT";
    let mut args = std::env::args_os().skip(1);
    let (Some(dir), Some(dest), None) = (args.next(), args.next(), args.next()) else {
        return Err(USAGE.into());
    };
    convert(Path::new(&dir), Path::new(&dest))
}

fn convert(dir: &Path, dest: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if dest.try_exists()? {
        return Err(format!("output already exists: {}", dest.display()).into());
    }
    let expected = pin(0, [0; 32]);
    let model = {
        const SIZE: usize = 32_170_510;
        let mut bytes = Vec::with_capacity(SIZE + 1);
        File::open(dir.join("tokenizer.json"))?
            .take((SIZE + 1) as u64)
            .read_to_end(&mut bytes)?;
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        if bytes.len() != SIZE || hash != expected.tokenizer {
            return Err("wrong tokenizer.json for EmbeddingGemma 2".into());
        }
        serde_json::from_slice::<Tokenizer>(&bytes)?.model
    };
    let (file, report) = SafetensorsFile::open_with_report(
        &dir.join("model.safetensors"),
        "model.safetensors",
        WeightDigestMode::Full,
        &mut |_| {},
    )?;
    if report.content_digest() != Some(expected.weights) {
        return Err("wrong model.safetensors for EmbeddingGemma 2".into());
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    write::write(tmp.as_file_mut(), &model.vocab, &model.merges, |name| {
        Some(Tensor {
            dtype: file.tensor_dtype(name)?,
            shape: file.tensor_shape(name)?,
            bytes: file.raw_payload(name, "BF16").ok()?,
        })
    })?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(dest).map_err(|e| e.error)?;
    Ok(())
}
