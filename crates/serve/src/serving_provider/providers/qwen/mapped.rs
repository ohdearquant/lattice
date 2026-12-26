//! `--mapped-weights`: serve a dense BF16 checkpoint from a private copy, read in place.
//!
//! The operator pins the checkpoint with a `sha256sum` listing. Everything the listing or the
//! directory can get wrong is refused before a byte is copied; the copy is then checked against
//! the pinned digests, and the configuration, the tokenizer and the weights are all read from it.
use super::cpu::{PreparedLoad, prepare_mapped};
use crate::serve::systemone::{DeciderConfig, parse_decider_config};
use lattice_inference::model::qwen35_config::Qwen35Config;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use lattice_weights::__internal::{Pin, Snapshot, SnapshotRoot};
use lattice_weights::bounded_read::{BoundedReadError, read_bytes_bounded};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

#[cfg(test)]
mod tests;

const REQUIRED: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];
const DECIDER: &str = "decider_config.json";
/// Four lines take fewer than 400 bytes.
const MAX_LISTING_BYTES: u64 = 4096;
const MAX_DECIDER_CONFIG_BYTES: usize = 1 << 20;
const DIGEST_CHARS: usize = 64;

type Listed = (&'static str, [u8; 32]);

/// What the private copy gave before any weight is read.
pub(super) struct MappedLoad {
    pub(super) decider: Option<(DeciderConfig, BpeTokenizer)>,
    pub(super) load: PreparedLoad,
}

/// Copy the files `listing` pins out of `directory`, check them, and prepare a load that reads
/// the large matrices in place.
pub(super) fn prepare(
    directory: &Path,
    listing: &Path,
    cache_root: &Path,
    requested: Option<CpuWeightStore>,
) -> Result<MappedLoad, String> {
    let refused = |why: String| format!("--mapped-weights {}: {why}", listing.display());
    let (snapshot, has_decider) =
        stage(directory, listing, cache_root, requested).map_err(refused)?;
    let config = has_decider
        .then(|| decider_config(&snapshot))
        .transpose()
        .map_err(refused)?;
    let (load, tokenizer) = prepare_mapped(snapshot).map_err(|error| refused(error.to_string()))?;
    Ok(MappedLoad {
        decider: config.map(|config| (config, tokenizer)),
        load,
    })
}

fn decider_config(snapshot: &Snapshot) -> Result<DeciderConfig, String> {
    let bytes = snapshot
        .read(DECIDER, MAX_DECIDER_CONFIG_BYTES)
        .map_err(|error| error.to_string())?;
    let text = String::from_utf8(bytes).map_err(|error| format!("{DECIDER}: {error}"))?;
    parse_decider_config(&text).map_err(|error| error.to_string())
}

/// The verified copy, and whether it holds a decider configuration.
fn stage(
    directory: &Path,
    listing: &Path,
    cache_root: &Path,
    requested: Option<CpuWeightStore>,
) -> Result<(Snapshot, bool), String> {
    if requested == Some(CpuWeightStore::F32) {
        return Err("the weights are read as bf16, so --cpu-weight-store f32 cannot apply".into());
    }
    let bytes = read_bytes_bounded(listing, MAX_LISTING_BYTES).map_err(|error| match error {
        BoundedReadError::NotRegularFile => "not a regular file".to_owned(),
        BoundedReadError::TooLarge { cap, .. } => {
            format!("longer than {cap} bytes, so it is not a listing of one checkpoint")
        }
        BoundedReadError::Io(error) => format!("could not be read: {error}"),
    })?;
    let listed = parse(&bytes)?;
    let source = directory
        .canonicalize()
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    let lengths = check_source(&source, &listed)?;
    let pins: Vec<_> = listed
        .iter()
        .zip(&lengths)
        .map(|(&(name, digest), &len)| Pin { name, len, digest })
        .collect();

    let started = Instant::now();
    let root = SnapshotRoot::open(cache_root)
        .map_err(|error| format!("private copies under {}: {error}", cache_root.display()))?;
    let snapshot = root
        .stage(&source, &revision(&bytes), &pins)
        .map_err(|error| error.to_string())?;
    eprintln!(
        "[lattice serve] mapped weights: copied and checked {} files ({} bytes) in {:.2} s under {}",
        pins.len(),
        lengths.iter().sum::<u64>(),
        started.elapsed().as_secs_f64(),
        cache_root.join("weight-snapshots").display()
    );
    Ok((snapshot, listed.iter().any(|(name, _)| *name == DECIDER)))
}

/// The listing's own digest names the pinned revision.
fn revision(listing: &[u8]) -> String {
    let mut text = String::with_capacity(DIGEST_CHARS);
    for byte in Sha256::digest(listing) {
        // Writing to a string cannot fail.
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// Read a listing whose every line is a lower-case SHA-256, two spaces and a bare file name.
fn parse(listing: &[u8]) -> Result<Vec<Listed>, String> {
    let lines = listing.strip_suffix(b"\n").unwrap_or(listing);
    if lines.is_empty() {
        return Err("line 1: the listing is empty".into());
    }
    let mut listed: Vec<Listed> = Vec::with_capacity(REQUIRED.len() + 1);
    for (index, line) in lines.split(|byte| *byte == b'\n').enumerate() {
        let at = |why: String| format!("line {}: {why}", index + 1);
        let entry = line
            .split_at_checked(DIGEST_CHARS)
            .and_then(|(hex, rest)| Some((digest(hex)?, rest.strip_prefix(b"  ")?)))
            .and_then(|(digest, name)| Some((digest, std::str::from_utf8(name).ok()?)))
            .filter(|(_, name)| !name.is_empty());
        let Some((digest, name)) = entry else {
            return Err(at(
                "expected a lower-case SHA-256, two spaces and a file name".into(),
            ));
        };
        if name.contains(['/', '\\']) {
            return Err(at(format!(
                "{name:?} is a path; run sha256sum inside the checkpoint directory to list bare names"
            )));
        }
        let known = REQUIRED.into_iter().chain([DECIDER]).find(|n| *n == name);
        let Some(name) = known else {
            return Err(at(format!(
                "{name:?} is not read by this mode, which reads {}, and {DECIDER} where there is one",
                REQUIRED.join(", ")
            )));
        };
        if listed.iter().any(|(earlier, _)| *earlier == name) {
            return Err(at(format!("{name} is listed twice")));
        }
        listed.push((name, digest));
    }
    match REQUIRED
        .iter()
        .find(|name| listed.iter().all(|(listed, _)| listed != *name))
    {
        Some(missing) => Err(format!("{missing} is not listed")),
        None => Ok(listed),
    }
}

fn digest(hex: &[u8]) -> Option<[u8; 32]> {
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0; 32];
    for (byte, pair) in bytes.iter_mut().zip(hex.chunks_exact(2)) {
        *byte = nibble(pair[0])? << 4 | nibble(pair[1])?;
    }
    Some(bytes)
}

/// Refuse a directory this mode cannot serve, or give the length of each listed file.
fn check_source(source: &Path, listed: &[Listed]) -> Result<Vec<u64>, String> {
    let decider = listed.iter().any(|(name, _)| *name == DECIDER);
    if !decider && source.join(DECIDER).symlink_metadata().is_ok() {
        return Err(format!(
            "the checkpoint has a {DECIDER}, and it is not listed"
        ));
    }
    let lengths = listed
        .iter()
        .map(|(name, _)| {
            let path = source.join(name);
            let meta = path
                .symlink_metadata()
                .map_err(|error| format!("{}: {error}", path.display()))?;
            if !meta.is_file() || meta.len() == 0 {
                return Err(format!(
                    "{} is a link, empty or not a regular file; a mapped checkpoint needs its files in the directory itself",
                    path.display()
                ));
            }
            Ok(meta.len())
        })
        .collect::<Result<_, _>>()?;
    let config = Qwen35Config::from_model_dir(source).map_err(|error| error.to_string())?;
    if config.is_moe() {
        return Err("mixture-of-experts checkpoints cannot be mapped".into());
    }
    Ok(lengths)
}
