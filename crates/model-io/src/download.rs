//! Model-file ensure/download flow, canonical model names, checksum verification, and download helper.
use lattice_inference_core::InferenceError;
use std::path::{Path, PathBuf};

mod config;
mod staging;
pub use config::{ConfigMaterialization, materialize_pinned_config, verify_pinned_config};
pub use staging::is_partial_download_file;
#[cfg(all(test, feature = "download", not(target_arch = "wasm32")))]
use test_support::{
    DOWNLOAD_BODY_IDLE_OVERRIDE, create_download_target, download_lock_path, write_download_body,
};

/// Whether a known model directory has its required cache files.
///
/// Encoders require `model.safetensors` and their checksum entry's tokenizer as regular files.
/// Pinned snapshots require every file in the snapshot catalog, including shards.
/// This checks presence only. It follows marker symlinks and ignores extra files,
/// sizes and contents. Unknown or non-UTF8 directory basenames return false.
/// The name comes from the directory path itself, never a symlink target.
pub fn has_cached_model_files(model_dir: &Path) -> bool {
    let Some(tokenizer) = pinned_tokenizer_filename(model_dir) else {
        let Some(slug) = model_dir.file_name() else {
            return false;
        };
        return SNAPSHOTS.iter().any(|snapshot| {
            slug == snapshot.slug
                && snapshot
                    .files
                    .iter()
                    .all(|&(file, _, _)| model_dir.join(file).is_file())
        });
    };
    model_dir.join("model.safetensors").is_file() && model_dir.join(tokenizer).is_file()
}

/// **Unstable**: the tokenizer file that a managed model's checksum entry pins.
///
/// Only canonical encoder basenames have a checksum entry here.
/// Pinned snapshots, unknown names and non-UTF8 basenames return `None`.
/// This is the only tokenizer file whose checksum the managed download path
/// verifies, so a loader for a managed directory reads it and no other.
pub fn pinned_tokenizer_filename(model_dir: &Path) -> Option<&'static str> {
    model_dir
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(tokenizer_filename)
}

fn tokenizer_filename(model_name: &str) -> Option<&'static str> {
    expected_checksums(model_name)
        .tokenizer
        .map(|(filename, _)| filename)
}

/// **Unstable**: model file caching and conditional download; download feature flag and supported
/// model list are subject to change.
///
/// Ensure that the model files exist locally, downloading them if needed.
/// Cached artifacts are checksum-verified even when automatic download is unavailable.
pub fn ensure_model_files(model_name: &str, cache_dir: &Path) -> Result<PathBuf, InferenceError> {
    // Offline gate: when LATTICE_OFFLINE is enabled, never touch the network — a cache
    // miss fails fast instead of implicitly fetching from Hugging Face. Downstream
    // consumers (khive CI, sandboxed builds) set this. Reading the env here keeps the
    // public signature stable while `ensure_model_files_inner` stays env-free and
    // unit-testable. By value, not presence: `LATTICE_OFFLINE=0` must mean "downloads
    // are fine", not silently enable fail-closed offline mode.
    let offline = crate::env_switch_enabled("LATTICE_OFFLINE");
    ensure_model_files_inner(model_name, cache_dir, offline)
}

fn ensure_model_files_inner(
    model_name: &str,
    cache_dir: &Path,
    offline: bool,
) -> Result<PathBuf, InferenceError> {
    let model_name = canonical_model_name(model_name)?;
    ensure_model_files_inner_with_checksums(
        model_name,
        cache_dir,
        offline,
        expected_checksums(model_name),
    )
}

fn ensure_model_files_inner_with_checksums(
    model_name: &str,
    cache_dir: &Path,
    offline: bool,
    expected: ExpectedChecksums,
) -> Result<PathBuf, InferenceError> {
    let model_dir = cache_dir.join(model_name);

    if has_cached_model_files(&model_dir) {
        // Prefetched caches may be offline or read-only, so reject corrupt bytes
        // without deleting the caller-managed artifact.
        verify_checksums(
            model_name,
            &model_dir,
            ChecksumFailureAction::Preserve,
            expected,
        )?;
        lattice_inference_core::debug!(path = %model_dir.display(), "model files already cached");
        return Ok(model_dir);
    }

    // Offline mode blocks the network entirely: a cache miss is a hard, clear error
    // rather than a download attempt. Applies whether or not the `download` feature
    // is compiled in.
    if offline {
        return Err(missing_files(&model_dir, true));
    }

    // Downloads are unavailable when the `download` feature is off, and also on
    // wasm32 even with the feature on: this crate gates its ureq/rustls/ring stack
    // to non-wasm targets (Cargo.toml), so the fetch path below is compiled out
    // there. This complementary gate is what makes a wasm consumer that forwards
    // `lattice-inference/download` resolve download-free instead of failing.
    #[cfg(not(all(feature = "download", not(target_arch = "wasm32"))))]
    {
        Err(missing_files(&model_dir, false))
    }

    #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
    {
        ensure_partial_cache_with(model_name, &model_dir, expected, download_file)?;
        Ok(model_dir)
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn ensure_partial_cache_with(
    model_name: &str,
    model_dir: &Path,
    expected: ExpectedChecksums,
    mut download: impl FnMut(&str, &Path, &str) -> Result<(), InferenceError>,
) -> Result<(), InferenceError> {
    let model_sha = expected.model_safetensors.ok_or_else(|| {
        InferenceError::Download(format!(
            "No checksum available for model '{model_name}' model.safetensors. \
             Cannot verify integrity. Add the SHA-256 hash to expected_checksums()."
        ))
    })?;
    let (_, tokenizer_sha) = expected.tokenizer.ok_or_else(|| {
        InferenceError::Download(format!(
            "No checksum available for model '{model_name}' tokenizer. \
             Cannot verify integrity. Add the SHA-256 hash to expected_checksums()."
        ))
    })?;
    let tokenizer_file = tokenizer_filename(model_name)
        .ok_or_else(|| InferenceError::UnsupportedModel(model_name.to_owned()))?;
    let files = [
        ("model.safetensors", model_sha),
        (tokenizer_file, tokenizer_sha),
    ]
    .map(|(name, sha)| (name, model_dir.join(name), sha));
    // Repairing one file can remove corrupt bytes before the other path is checked.
    for (_, path, _) in &files {
        match path.metadata() {
            Ok(meta) if !meta.is_file() => {
                let message = format!("not a regular file: {}", path.display());
                return Err(InferenceError::Download(message));
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    create_model_dir(model_dir)?;
    let (hf_model_id, revision) = hf_source(model_name)?;
    let base_url = format!("https://huggingface.co/{hf_model_id}/resolve/{revision}");
    for (filename, path, expected_sha) in files {
        download(&format!("{base_url}/{filename}"), &path, expected_sha)?;
    }
    Ok(())
}

// The Hugging Face repository and pinned commit for each supported model.
// Each revision is the commit whose files match `expected_checksums`. Fetching a
// branch name instead would turn any upstream change into a checksum refusal on
// first download, so a revision moves only together with its checksums.
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn hf_source(model_name: &str) -> Result<(&'static str, &'static str), InferenceError> {
    match model_name {
        "bge-small-en-v1.5" => Ok((
            "BAAI/bge-small-en-v1.5",
            "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        )),
        "bge-base-en-v1.5" => Ok((
            "BAAI/bge-base-en-v1.5",
            "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        )),
        "bge-large-en-v1.5" => Ok((
            "BAAI/bge-large-en-v1.5",
            "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
        )),
        "multilingual-e5-small" => Ok((
            "intfloat/multilingual-e5-small",
            "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        )),
        "multilingual-e5-base" => Ok((
            "intfloat/multilingual-e5-base",
            "d128750597153bb5987e10b1c3493a34e5a4502a",
        )),
        "all-minilm-l6-v2" => Ok((
            "sentence-transformers/all-MiniLM-L6-v2",
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        )),
        "paraphrase-multilingual-minilm-l12-v2" => Ok((
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        )),
        other => Err(InferenceError::UnsupportedModel(other.to_string())),
    }
}

fn missing_files(dir: &Path, offline: bool) -> InferenceError {
    let cause = if offline {
        "LATTICE_OFFLINE is set (offline mode: no download attempted). Pre-fetch the model into \
         the cache, or unset LATTICE_OFFLINE to allow downloading."
    } else {
        "automatic download is unavailable in this build (the `download` feature is off, or this \
         is a wasm target). Pre-fetch the model files into the cache."
    };
    InferenceError::ModelNotFound(format!(
        "model files not found at {} and {cause}",
        dir.display()
    ))
}

struct Snapshot {
    slug: &'static str,
    repo: &'static str,
    revision: &'static str,
    files: &'static [(&'static str, u64, &'static str)],
}

const SNAPSHOTS: &[Snapshot] = &[
    Snapshot {
        slug: "qwen3.5-0.8b",
        repo: "Qwen/Qwen3.5-0.8B",
        revision: "2fc06364715b967f1860aea9cf38778875588b17",
        files: &[
            (
                "preprocessor_config.json",
                390,
                "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
            ),
            (
                "config.json",
                2_907,
                "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
            ),
            (
                "tokenizer_config.json",
                16_709,
                "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
            ),
            (
                "model.safetensors.index.json",
                50_900,
                "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
            ),
            (
                "tokenizer.json",
                12_807_982,
                "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
            ),
            (
                "model.safetensors-00001-of-00001.safetensors",
                1_746_942_600,
                "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
            ),
        ],
    },
    Snapshot {
        slug: "qwen3.5-2b",
        repo: "Qwen/Qwen3.5-2B",
        revision: "15852e8c16360a2fea060d615a32b45270f8a8fc",
        files: &[
            (
                "preprocessor_config.json",
                390,
                "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
            ),
            (
                "config.json",
                2_908,
                "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
            ),
            (
                "tokenizer_config.json",
                16_709,
                "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
            ),
            (
                "model.safetensors.index.json",
                64_460,
                "aca8afed9da75b0f050b408d270766fd77627f1af401e240f61c3b47d0db02f9",
            ),
            (
                "tokenizer.json",
                12_807_982,
                "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
            ),
            (
                "model.safetensors-00001-of-00001.safetensors",
                4_548_221_488,
                "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",
            ),
        ],
    },
    Snapshot {
        slug: "embeddinggemma-2",
        repo: "google/embeddinggemma-2",
        revision: "f9972ac22e696a105c482202646979e33e4b5a1e",
        files: &[
            (
                "preprocessor_config.json",
                511,
                "ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78",
            ),
            (
                "tokenizer_config.json",
                1_599,
                "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874",
            ),
            (
                "config.json",
                4_455,
                "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3",
            ),
            (
                "tokenizer.json",
                32_170_510,
                "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
            ),
            (
                "model.safetensors",
                1_488_915_288,
                "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79",
            ),
        ],
    },
    Snapshot {
        slug: "qwen3-embedding-0.6b",
        repo: "Qwen/Qwen3-Embedding-0.6B",
        revision: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        files: &[
            (
                "config.json",
                727,
                "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
            ),
            (
                "tokenizer_config.json",
                9_706,
                "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
            ),
            (
                "tokenizer.json",
                11_423_705,
                "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
            ),
            (
                "model.safetensors",
                1_191_586_416,
                "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
            ),
        ],
    },
    Snapshot {
        slug: "qwen3-embedding-4b",
        repo: "Qwen/Qwen3-Embedding-4B",
        revision: "5cf2132abc99cad020ac570b19d031efec650f2b",
        files: &[
            (
                "config.json",
                727,
                "78d2861cbbfd80eee05839200c5a3b7ed64c789f6c1cab4fbb84cc4eae33eaf5",
            ),
            (
                "tokenizer_config.json",
                7_256,
                "2f58f4bbd7bbce15d683f525954ef3a92cd82f5e06415a9c513859bf8ab72436",
            ),
            (
                "model.safetensors.index.json",
                30_431,
                "9d130c7f24fa1f9a2a7e19fad42c7d6d2d6fea31b180bdf3e8aac1924c26c39a",
            ),
            (
                "tokenizer.json",
                11_422_947,
                "83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d",
            ),
            (
                "model-00002-of-00002.safetensors",
                3_077_765_624,
                "ed1b87c8e9eb7e535a1a155e4fd00d9f4dba80e58a6db48a4c9f82cede7079c1",
            ),
            (
                "model-00001-of-00002.safetensors",
                4_965_826_464,
                "e70bfe3c970523fb7ef4eddffed2254ce3f1e7150c3de2af4342de129dd756f8",
            ),
        ],
    },
    Snapshot {
        slug: "decider-0.8b",
        repo: "Mapika/decider-0.8b",
        revision: "a0a01d6f8135298f400a8c856b355793012ae971",
        files: &[
            (
                "config.json",
                1_790,
                "3f56b6210db3c52e0bafb50da005eb52b6d340ab4ad980091879b397743675fc",
            ),
            (
                "decider_config.json",
                341,
                "a817fa20524b2c062753f59fd5fae02207f1eff4808b729db6e0aa8d1bc3cce2",
            ),
            (
                "model.safetensors",
                1_504_827_608,
                "6926f82ef7e9ea408ad881555204daa6bb694ca82509c4d1514b7be2e713563d",
            ),
            (
                "tokenizer.json",
                19_989_325,
                "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
            ),
        ],
    },
];

/// Verify or install a complete directory from the pinned Hugging Face catalog.
///
/// Only canonical snapshot slugs are accepted. An existing directory must
/// verify in place, even offline. No model is loaded and explicit model
/// directory overrides are never installation targets.
#[doc(hidden)]
pub fn ensure_pinned_snapshot(slug: &str) -> Result<PathBuf, InferenceError> {
    let snapshot = pinned_snapshot(slug)?;
    let cache = crate::default_cache_dir()?;
    let offline = crate::env_switch_enabled("LATTICE_OFFLINE");
    let dir = cache.join(slug);
    if snapshot.cached(&dir, offline)? {
        return Ok(dir);
    }
    #[cfg(not(all(feature = "download", not(target_arch = "wasm32"))))]
    {
        Err(missing_files(&dir, false))
    }
    #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
    {
        let agent = snapshot_agent(
            ureq::unversioned::transport::DefaultConnector::default(),
            ureq::unversioned::resolver::DefaultResolver::default(),
        );
        snapshot.install(&cache, |url| download_body(&agent, url))?;
        Ok(dir)
    }
}

fn pinned_snapshot(slug: &str) -> Result<&'static Snapshot, InferenceError> {
    SNAPSHOTS
        .iter()
        .find(|s| s.slug == slug)
        .ok_or_else(|| InferenceError::UnsupportedModel(slug.to_owned()))
}

/// Verify a pinned snapshot in the local cache without downloading or installing it.
/// Only an absent directory for a known slug returns `None`. Unknown slugs and
/// entries that fail verification return errors.
#[doc(hidden)]
pub fn cached_pinned_snapshot(slug: &str) -> Result<Option<PathBuf>, InferenceError> {
    let snapshot = pinned_snapshot(slug)?;
    let dir = crate::default_cache_dir()?.join(slug);
    Ok(snapshot.cached(&dir, false)?.then_some(dir))
}

impl Snapshot {
    fn cached(&self, dir: &Path, offline: bool) -> Result<bool, InferenceError> {
        let meta = match dir.symlink_metadata() {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return if offline {
                    Err(missing_files(dir, true))
                } else {
                    Ok(false)
                };
            }
            Err(e) => return Err(e.into()),
        };
        // A download never replaces an existing directory, so every refusal names
        // the change that lets the snapshot verify or download again.
        let invalid = |file: &Path, repair: String| {
            InferenceError::Download(format!(
                "unexpected snapshot entry for {} at revision {}: {}; {repair}",
                self.repo,
                self.revision,
                file.display()
            ))
        };
        let redownload = || format!("remove {} to download it again", dir.display());
        if !meta.is_dir() {
            return Err(invalid(dir, redownload()));
        }
        // An extra single-file checkpoint can take precedence over a pinned shard index.
        for entry in dir.read_dir()? {
            let entry = entry?;
            let name = entry.file_name();
            if (name == ".DS_Store" && entry.file_type()?.is_file())
                || (name == ".cache" && entry.file_type()?.is_dir())
            {
                continue;
            }
            if !self.files.iter().any(|(pin, _, _)| name == *pin) {
                return Err(invalid(
                    &entry.path(),
                    format!(
                        "it is not one of the {} pinned files: remove it, or {}",
                        self.files.len(),
                        redownload()
                    ),
                ));
            }
        }
        for &(filename, size, sha256) in self.files {
            let path = dir.join(filename);
            let meta = path.symlink_metadata().map_err(|e| {
                InferenceError::Download(format!(
                    "cannot verify {}: {e}; {}",
                    path.display(),
                    redownload()
                ))
            })?;
            if !meta.is_file() || meta.len() != size {
                return Err(invalid(&path, redownload()));
            }
            verify_file_checksum(&path, sha256, ChecksumFailureAction::Preserve)?;
        }
        Ok(true)
    }

    #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
    fn install<R: std::io::Read>(
        &self,
        cache: &Path,
        mut fetch: impl FnMut(&str) -> Result<R, InferenceError>,
    ) -> Result<(), InferenceError> {
        create_model_dir(cache)?;
        let target = cache.join(self.slug);
        let lock = staging::lock_target(&target)?;
        if self.cached(&target, false)? {
            return Ok(());
        }
        let stage = lock.stage_directory()?;
        let result = (|| {
            for &(filename, size, digest) in self.files {
                let path = stage.join(filename);
                let url = format!(
                    "https://huggingface.co/{}/resolve/{}/{}",
                    self.repo, self.revision, filename
                );
                let mut file = staging::create_file(&path)?;
                copy_exact(fetch(&url)?, &mut file, size, filename)?;
                file.sync_all()?;
                drop(file);
                verify_file_checksum(&path, digest, ChecksumFailureAction::Preserve)?;
            }
            if target.try_exists()? {
                return Err(InferenceError::Download(format!(
                    "refusing to replace {}",
                    target.display()
                )));
            }
            std::fs::rename(&stage, &target)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_dir_all(&stage);
        }
        result
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn copy_exact(
    mut body: impl std::io::Read,
    mut writer: impl std::io::Write,
    bytes: u64,
    name: &str,
) -> Result<(), InferenceError> {
    use std::io;
    let count = io::copy(&mut io::Read::take(&mut body, bytes), &mut writer)?;
    if count != bytes || io::copy(&mut io::Read::take(body, 1), &mut io::sink())? != 0 {
        return Err(InferenceError::Download(format!(
            "{name}: expected exactly {bytes} bytes"
        )));
    }
    writer.flush()?;
    Ok(())
}

fn canonical_model_name(model_name: &str) -> Result<&str, InferenceError> {
    match model_name {
        "bge-small-en-v1.5" | "BAAI/bge-small-en-v1.5" => Ok("bge-small-en-v1.5"),
        "bge-base-en-v1.5" | "BAAI/bge-base-en-v1.5" => Ok("bge-base-en-v1.5"),
        "bge-large-en-v1.5" | "BAAI/bge-large-en-v1.5" => Ok("bge-large-en-v1.5"),
        "multilingual-e5-small" | "intfloat/multilingual-e5-small" => Ok("multilingual-e5-small"),
        "multilingual-e5-base" | "intfloat/multilingual-e5-base" => Ok("multilingual-e5-base"),
        "all-minilm-l6-v2" | "sentence-transformers/all-MiniLM-L6-v2" => Ok("all-minilm-l6-v2"),
        "paraphrase-multilingual-minilm-l12-v2"
        | "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" => {
            Ok("paraphrase-multilingual-minilm-l12-v2")
        }
        other => Err(InferenceError::UnsupportedModel(other.to_string())),
    }
}

#[derive(Clone, Copy)]
enum ChecksumFailureAction {
    Preserve,
    #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
    Remove,
}

impl ChecksumFailureAction {
    fn removes_file(self) -> bool {
        #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
        {
            matches!(self, Self::Remove)
        }
        #[cfg(not(all(feature = "download", not(target_arch = "wasm32"))))]
        {
            let _ = self;
            false
        }
    }
}

fn verify_checksums(
    model_name: &str,
    model_dir: &Path,
    failure_action: ChecksumFailureAction,
    expected: ExpectedChecksums,
) -> Result<(), InferenceError> {
    if let Some(expected_model_sha) = expected.model_safetensors {
        verify_file_checksum(
            &model_dir.join("model.safetensors"),
            expected_model_sha,
            failure_action,
        )?;
    } else {
        // Refuse to proceed without a checksum -- silent acceptance of unverified
        // downloads is a supply-chain risk. When the real SHA-256 is obtained from
        // Hugging Face, add it to `expected_checksums()`.
        return Err(InferenceError::Download(format!(
            "No checksum available for model '{model_name}' model.safetensors. \
             Cannot verify integrity. Add the SHA-256 hash to expected_checksums()."
        )));
    }

    if let Some((tokenizer_file, expected_sha)) = expected.tokenizer {
        verify_file_checksum(
            &model_dir.join(tokenizer_file),
            expected_sha,
            failure_action,
        )?;
    } else {
        return Err(InferenceError::Download(format!(
            "No checksum available for model '{model_name}' tokenizer. \
             Cannot verify integrity. Add the SHA-256 hash to expected_checksums()."
        )));
    }

    Ok(())
}

fn verify_file_checksum(
    path: &Path,
    expected: &str,
    failure_action: ChecksumFailureAction,
) -> Result<(), InferenceError> {
    let actual = sha256_hex(path)?;
    if actual != expected {
        if failure_action.removes_file() {
            let _ = std::fs::remove_file(path);
        }
        return Err(InferenceError::ChecksumMismatch {
            file: path.display().to_string(),
            expected: expected.to_string(),
            actual,
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ExpectedChecksums {
    model_safetensors: Option<&'static str>,
    /// vocab.txt for WordPiece models (BGE), tokenizer.json for SentencePiece models (E5).
    tokenizer: Option<(&'static str, &'static str)>, // (filename, sha256)
}

fn expected_checksums(model_name: &str) -> ExpectedChecksums {
    match model_name {
        // model.safetensors SHA-256 from the Hugging Face LFS pointer.
        // vocab.txt SHA-256 computed from the raw file.
        "bge-small-en-v1.5" => ExpectedChecksums {
            model_safetensors: Some(
                "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
            ),
            tokenizer: Some((
                "vocab.txt",
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            )),
        },
        "bge-base-en-v1.5" => ExpectedChecksums {
            model_safetensors: Some(
                "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
            ),
            tokenizer: Some((
                "vocab.txt",
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            )),
        },
        "bge-large-en-v1.5" => ExpectedChecksums {
            model_safetensors: Some(
                "45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7",
            ),
            tokenizer: Some((
                "vocab.txt",
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            )),
        },
        "multilingual-e5-small" => ExpectedChecksums {
            model_safetensors: Some(
                "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
            ),
            tokenizer: Some((
                "tokenizer.json",
                "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            )),
        },
        "multilingual-e5-base" => ExpectedChecksums {
            model_safetensors: Some(
                "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7",
            ),
            tokenizer: Some((
                "tokenizer.json",
                "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
            )),
        },
        "all-minilm-l6-v2" => ExpectedChecksums {
            model_safetensors: Some(
                "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
            ),
            tokenizer: Some((
                "vocab.txt",
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            )),
        },
        "paraphrase-multilingual-minilm-l12-v2" => ExpectedChecksums {
            model_safetensors: Some(
                "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
            ),
            tokenizer: Some((
                "tokenizer.json",
                "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
            )),
        },
        _ => ExpectedChecksums {
            model_safetensors: None,
            tokenizer: None,
        },
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
const DOWNLOAD_INPUT_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
const USER_AGENT: &str = concat!("lattice-model-io/", env!("CARGO_PKG_VERSION"));

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
const SNAPSHOT_DOMAINS: [&str; 2] = ["huggingface.co", "hf.co"];

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn global_unicast(ip: std::net::IpAddr) -> bool {
    use std::net::{IpAddr, Ipv4Addr};

    // ADR-103, pinned snapshots. The IANA special-purpose registries include
    // globally reachable exceptions inside otherwise excluded allocations.
    let v4 = match ip {
        IpAddr::V4(v4) => v4,
        IpAddr::V6(v6) => match v6.segments() {
            [0, 0, 0, 0, 0, 0 | 0xffff, a, b]
            | [0x64, 0xff9b, 0, 0, 0, 0, a, b]
            | [0x2002, a, b, ..] => Ipv4Addr::from_bits((u32::from(a) << 16) | u32::from(b)),
            [0x2001, 1, 0, 0, 0, 0, 0, 1..=3]
            | [0x2001, 3 | 0x20..=0x3f, ..]
            | [0x2001, 4, 0x112, ..] => return true,
            [0x2001, 0..=0x1ff | 0xdb8, ..] | [0x3fff, 0..=0xfff, ..] => return false,
            [0x2000..=0x3fff, ..] => return true,
            _ => return false,
        },
    };
    match v4.octets() {
        [192, 0, 0, 9 | 10] => true,
        [0 | 10 | 127 | 224..=255, ..]
        | [100, 64..=127, ..]
        | [169, 254, ..]
        | [172, 16..=31, ..]
        | [192, 0, 0 | 2, _]
        | [192, 88, 99, _]
        | [192, 168, ..]
        | [198, 18 | 19, ..]
        | [198, 51, 100, _]
        | [203, 0, 113, _] => false,
        _ => true,
    }
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
#[derive(Debug)]
struct SnapshotResolver<R>(R);

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
impl<R: ureq::unversioned::resolver::Resolver> ureq::unversioned::resolver::Resolver
    for SnapshotResolver<R>
{
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: ureq::unversioned::transport::NextTimeout,
    ) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let host = uri.host().unwrap_or_default().to_ascii_lowercase();
        if uri.scheme_str() != Some("https")
            || !uri.authority().is_some_and(|a| {
                a.as_str().eq_ignore_ascii_case(&host)
                    || a.as_str()
                        .strip_suffix(":443")
                        .is_some_and(|s| s.eq_ignore_ascii_case(&host))
            })
            || host.len() > 253
            || !host.split('.').all(|label| {
                !label.is_empty()
                    && label.len() <= 63
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'-')
            })
            || !SNAPSHOT_DOMAINS.iter().any(|domain| {
                host == *domain || host.strip_suffix(*domain).is_some_and(|s| s.ends_with('.'))
            })
        {
            return Err(ureq::Error::BadUri("untrusted snapshot origin".into()));
        }

        // The direct connector receives these exact addresses, including on
        // redirects. A separate preflight lookup would leave a DNS race.
        let addrs = self.0.resolve(uri, config, timeout)?;
        if addrs.is_empty()
            || addrs.iter().any(|addr| {
                addr.port() != 443
                    || !global_unicast(addr.ip())
                    || matches!(addr, std::net::SocketAddr::V6(v6) if v6.scope_id() != 0)
            })
        {
            return Err(ureq::Error::BadUri("non-public snapshot address".into()));
        }
        Ok(addrs)
    }
}

/// The client ureq 2 gave this module by default: no proxy from the
/// environment, a 30 s connect timeout, and at most 5 redirects. ureq 3
/// reads proxies from the environment, has no connect timeout and follows
/// 10 redirects unless told otherwise.
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_config() -> ureq::config::Config {
    let idle_timeout = DOWNLOAD_INPUT_IDLE_TIMEOUT;
    #[cfg(test)]
    let idle_timeout = DOWNLOAD_BODY_IDLE_OVERRIDE.with(|slot| slot.get().unwrap_or(idle_timeout));
    let config = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_recv_body(Some(idle_timeout))
        .max_redirects(5);
    #[cfg(target_vendor = "apple")]
    let config = config.tls_config(
        ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::NativeTls)
            .build(),
    );
    config.build()
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn snapshot_agent(
    connector: impl ureq::unversioned::transport::Connector,
    resolver: impl ureq::unversioned::resolver::Resolver,
) -> ureq::Agent {
    ureq::Agent::with_parts(download_config(), connector, SnapshotResolver(resolver))
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_agent() -> ureq::Agent {
    download_config().into()
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_body(
    agent: &ureq::Agent,
    url: &str,
) -> Result<ureq::BodyReader<'static>, InferenceError> {
    lattice_inference_core::info!(%url, "downloading model artifact");
    let response = agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .call()
        .map_err(|e| InferenceError::Download(format!("{url}: {e}")))?;
    if !response.status().is_success() {
        return Err(InferenceError::Download(format!(
            "{url}: unexpected HTTP {}",
            response.status()
        )));
    }
    Ok(response.into_body().into_reader())
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_file(url: &str, path: &Path, expected: &str) -> Result<(), InferenceError> {
    download_with(path, expected, || download_body(&download_agent(), url))
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_with<R: std::io::Read>(
    path: &Path,
    expected: &str,
    fetch: impl FnOnce() -> Result<R, InferenceError>,
) -> Result<(), InferenceError> {
    download_with_sync(path, expected, fetch, std::fs::File::sync_all)
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_with_sync<R: std::io::Read>(
    path: &Path,
    expected: &str,
    fetch: impl FnOnce() -> Result<R, InferenceError>,
    sync: impl FnOnce(&std::fs::File) -> std::io::Result<()>,
) -> Result<(), InferenceError> {
    let lock = staging::lock_target(path)?;
    match std::fs::metadata(path) {
        Ok(_) => return verify_file_checksum(path, expected, ChecksumFailureAction::Remove),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(InferenceError::Io(error)),
    }
    let reader = fetch()?;
    write_download_body_locked(reader, path, lock, |stage, file| {
        match verify_file_checksum(stage, expected, ChecksumFailureAction::Preserve) {
            Err(InferenceError::ChecksumMismatch {
                expected, actual, ..
            }) => {
                return Err(InferenceError::ChecksumMismatch {
                    file: path.display().to_string(),
                    expected,
                    actual,
                });
            }
            result => result?,
        }
        sync(file)?;
        Ok(())
    })
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn write_download_body_locked(
    mut reader: impl std::io::Read,
    path: &Path,
    lock: staging::TargetLock,
    finalize: impl FnOnce(&Path, &std::fs::File) -> Result<(), InferenceError>,
) -> Result<(), InferenceError> {
    use std::io::Write;

    let (stage, mut file) = lock.create_stage()?;
    let written = std::io::copy(&mut reader, &mut file).and_then(|_| file.flush());
    let finalized = written
        .map_err(InferenceError::Io)
        .and_then(|_| finalize(&stage.path, &file));
    drop(file);
    finalized?;
    stage.replace(path)?;
    Ok(())
}

// The mmap trust gate refuses a checkpoint whose file or any ancestor directory is
// group- or other-writable. The default creation modes (0o777 and 0o666 minus the
// umask) produce exactly that under a group-writable umask such as 0002, so the
// download would be refused by the loader it was fetched for.
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn model_dir_builder() -> std::fs::DirBuilder {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o755);
        builder
    }
    #[cfg(not(unix))]
    std::fs::DirBuilder::new()
}

#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn create_model_dir(dir: &Path) -> std::io::Result<()> {
    model_dir_builder().recursive(true).create(dir)
}

fn sha256_hex(path: &Path) -> Result<String, InferenceError> {
    Ok(sha256_reader(std::fs::File::open(path)?)?.1)
}

/// Read through EOF once, returning the byte count and lowercase SHA-256.
/// A caller that expects a fixed length can limit the reader to one extra byte.
///
/// # Errors
/// Propagates read failures and rejects a byte count that would overflow.
#[doc(hidden)]
pub fn sha256_reader(mut input: impl std::io::Read) -> std::io::Result<(u64, String)> {
    use sha2::{Digest, Sha256};
    use std::io::{Error, ErrorKind};
    let mut hash = Sha256::new();
    let mut count = 0_u64;
    let mut block = [0; 64 * 1024];
    loop {
        let n = match input.read(&mut block) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        count = count
            .checked_add(n as u64)
            .ok_or_else(|| Error::other("byte count overflow"))?;
        hash.update(&block[..n]);
    }
    Ok((count, lattice_inference_core::hex_lower(&hash.finalize())))
}

#[cfg(all(test, feature = "download", not(target_arch = "wasm32")))]
mod test_support {
    pub(super) use super::staging::{
        lock_path as download_lock_path, test_support::create_target as create_download_target,
    };
    use super::{InferenceError, Path, staging, write_download_body_locked};

    thread_local! {
        pub(super) static DOWNLOAD_BODY_IDLE_OVERRIDE: std::cell::Cell<Option<std::time::Duration>> =
            const { std::cell::Cell::new(None) };
    }

    pub(super) fn write_download_body(
        reader: impl std::io::Read,
        path: &Path,
    ) -> Result<(), InferenceError> {
        write_download_body_locked(reader, path, staging::lock_target(path)?, |_, file| {
            file.sync_all().map_err(InferenceError::Io)
        })
    }
}

#[cfg(test)]
mod tests;
