//! CLI tool for generating text and image embeddings using lattice-embed.
//!
//! # Usage
//!
//! ```text
//! embed --model bge-small-en-v1.5 --text "hello" --text "world" [--json]
//! ```
//!
//! When `--json` is set, emits a single `@@lattice {"ev":"embed_done",...}` line
//! to stdout in addition to the human-readable summary.
//!
//! This is a native terminal tool built on a multi-threaded async runtime
//! (`#[tokio::main]`), which is categorically unsupported on
//! `wasm32-unknown-unknown` (no OS threads). It has no browser equivalent, so
//! the whole CLI is gated to native targets; wasm32 gets a no-op `main` below
//! so the crate's bin target still links (`required-features` can't exclude
//! a target, only a feature set, and `native` stays on by default).

#[cfg(not(target_arch = "wasm32"))]
mod cli {
    use std::process::ExitCode;
    use std::str::FromStr;
    use std::time::Instant;

    use lattice_embed::vision::{PoolingStrategy, VisionEmbeddingModel};
    use lattice_embed::{EmbeddingModel, EmbeddingService, NativeEmbeddingService};
    use lattice_inference_core::InferenceError;
    use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
    use lattice_model_embeddinggemma2::image::EmbeddingGemma2Rgb8Image;
    use lattice_model_embeddinggemma2::model::EmbeddingGemma2Part;

    const USAGE: &str = "\
usage: embed [--model <NAME>] --text <TEXT> [--text <TEXT> ...] [--json]
       embed --model <NAME> --download-only [--json]
       embed --image <PATH> [--image <PATH> ...] --vision-model-dir <DIR>
             [--prompt <TEXT>] [--pooling mean_visual|last_token] [--metal] [--json]
       embed --model embeddinggemma-2 --vision-model-dir <DIR> --image <PATH>
             [--image <PATH> ...] [--prompt <TEXT>] [--json]

Generate embeddings for one or more text strings, or one or more images.
--image and --text are mutually exclusive.

text options:
  --model <NAME>   Embedding model to use. Default: bge-small-en-v1.5
                   Accepted: bge-small-en-v1.5, bge-base-en-v1.5, bge-large-en-v1.5,
                   multilingual-e5-small, multilingual-e5-base, all-minilm-l6-v2,
                   paraphrase-multilingual-minilm-l12-v2, qwen3-embedding-0.6b,
                   qwen3-embedding-4b, embeddinggemma-2
                   Also accepts HuggingFace IDs like BAAI/bge-small-en-v1.5.
  --text <TEXT>    Text to embed. Repeat for multiple texts.
  --download-only  Install or verify cached files. Also accepts qwen3.5-0.8b, qwen3.5-2b
                   and decider-0.8b. Snapshot verification does not load a model.
                   Emits @@lattice {\"ev\":\"download_done\",\"ok\":bool} with --json.

image options:
  --image <PATH>         Path to a PNG or JPEG file to embed. Repeat for multiple images.
  --vision-model-dir <DIR>  Local checkpoint directory. The default is Qwen3.5.
  --model embeddinggemma-2  CPU only. Up to 64 MiB per image. Omit --metal and --pooling.
  --prompt <TEXT>        For EmbeddingGemma 2, nonempty text goes before each image.
                         For Qwen3.5, text is assembled around the image. Default: empty.
  --pooling <STRATEGY>   mean_visual (default) or last_token.
  --metal                Run the ViT forward pass on the Metal GPU instead of the CPU.
                         Fails with a clear error (no silent CPU fallback) if no Metal
                         device is available on this build/machine.

common options:
  --json           Emit a structured @@lattice {\"ev\":\"embed_done\",...} line to stdout.
  -h, --help       Print this help and exit.
";

    #[tokio::main]
    pub(crate) async fn main() -> ExitCode {
        run().await.unwrap_or_else(|message| {
            eprintln!("ERROR: {message}\n\n{USAGE}");
            ExitCode::FAILURE
        })
    }

    async fn run() -> Result<ExitCode, String> {
        let mut model_name: Option<String> = None;
        let mut texts: Vec<String> = Vec::new();
        let mut images: Vec<String> = Vec::new();
        let mut vision_model_dir: Option<String> = None;
        let mut prompt = String::new();
        let mut pooling_arg: Option<String> = None;
        let mut use_metal = false;
        let mut emit_json = false;
        let mut download_only = false;

        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("{flag} requires an argument"))
            };
            match flag.as_str() {
                "--model" => model_name = Some(value()?),
                "--text" => texts.push(value()?),
                "--image" => images.push(value()?),
                "--vision-model-dir" => vision_model_dir = Some(value()?),
                "--prompt" => prompt = value()?,
                "--pooling" => pooling_arg = Some(value()?),
                "--metal" => use_metal = true,
                "--json" => emit_json = true,
                "--download-only" => download_only = true,
                "--help" | "-h" => {
                    eprintln!("{USAGE}");
                    return Ok(ExitCode::SUCCESS);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }

        if !images.is_empty()
            && (download_only
                || matches!(model_name.as_deref(), Some("qwen3.5-0.8b" | "qwen3.5-2b")))
        {
            return Err("--image cannot be combined with a download or a chat model slug".into());
        }
        if !images.is_empty() && !texts.is_empty() {
            return Err("--image and --text are mutually exclusive".into());
        }
        if !images.is_empty() && vision_model_dir.is_none() {
            return Err("--vision-model-dir is required with --image".into());
        }
        if images.is_empty() && vision_model_dir.is_some() {
            return Err("--vision-model-dir requires --image".into());
        }
        let pooling = match pooling_arg.as_deref() {
            None | Some("mean_visual") => PoolingStrategy::MeanVisualTokens,
            Some("last_token") => PoolingStrategy::LastToken,
            Some(other) => {
                return Err(format!(
                    "--pooling must be 'mean_visual' or 'last_token', got '{other}'"
                ));
            }
        };

        if let Some(dir) = vision_model_dir.as_deref() {
            if model_name.as_deref() == Some("embeddinggemma-2") {
                if pooling_arg.is_some() || use_metal {
                    return Err("EmbeddingGemma 2 images do not accept --pooling or --metal".into());
                }
                return Ok(match gemma_images(&images, dir, &prompt, emit_json) {
                    Ok(status) => status,
                    Err(err) => {
                        eprintln!("ERROR: EmbeddingGemma 2 image embedding failed: {err}");
                        ExitCode::FAILURE
                    }
                });
            }
            return Ok(run_image_mode(
                &images, dir, &prompt, pooling, use_metal, emit_json,
            ));
        }

        if !download_only && texts.is_empty() {
            return Err("at least one --text argument is required".into());
        }

        let model = model_name
            .as_deref()
            .map_or_else(|| Ok(EmbeddingModel::default()), EmbeddingModel::from_str);
        if download_only {
            let (slug, result) = match model {
                Ok(encoder) if encoder.bert_pooling().is_some() => (
                    encoder.to_string(),
                    NativeEmbeddingService::with_model(encoder)
                        .ensure_loaded()
                        .await
                        .map_err(|e| e.to_string()),
                ),
                parsed => {
                    let slug =
                        parsed.map_or_else(|_| model_name.unwrap_or_default(), |m| m.to_string());
                    let verified = lattice_model_io::download::ensure_pinned_snapshot(&slug)
                        .map(|_| ())
                        .map_err(|e| e.to_string());
                    (slug, verified)
                }
            };
            let mut receipt = serde_json::json!({
                "ev": "download_done", "model": slug, "ok": result.is_ok(),
            });
            let status = match result {
                Ok(()) => {
                    eprintln!("Verified model files for {slug}.");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("ERROR: model download/load failed: {error}");
                    receipt["error"] = error.into();
                    ExitCode::FAILURE
                }
            };
            if emit_json {
                println!("@@lattice {receipt}");
            }
            return Ok(status);
        }

        let Ok(model) = model else {
            return Err(format!(
                "--model '{}' is not a recognised embedding model",
                model_name.unwrap_or_default()
            ));
        };

        eprintln!("Model:      {model}");
        eprintln!("Dimensions: {}", model.dimensions());
        eprintln!("Texts:      {}", texts.len());
        eprintln!();
        eprintln!("Generating embeddings (model loads on first call)...");

        let service = NativeEmbeddingService::with_model(model);

        let t0 = Instant::now();
        let embeddings = match service.embed(&texts, model).await {
            Ok(e) => e,
            Err(err) => {
                eprintln!("ERROR: embedding failed: {err}");
                return Ok(ExitCode::FAILURE);
            }
        };
        let elapsed_ms = t0.elapsed().as_millis();

        Ok(report(model, &embeddings, elapsed_ms, false, emit_json))
    }

    fn report(
        model: impl std::fmt::Display,
        embeddings: &[Vec<f32>],
        elapsed_ms: u128,
        images: bool,
        emit_json: bool,
    ) -> ExitCode {
        let Some(first) = embeddings.first() else {
            eprintln!("ERROR: service returned zero embeddings");
            return ExitCode::FAILURE;
        };

        let dims = first.len();
        let count = embeddings.len();

        // Build NxN pairwise cosine matrix.
        let cosine: Vec<Vec<_>> = embeddings
            .iter()
            .map(|a| {
                embeddings
                    .iter()
                    .map(|b| lattice_embed::utils::cosine_similarity(a, b))
                    .collect()
            })
            .collect();

        eprintln!("=== Embedding Results ===");
        eprintln!("Dims:    {dims}");
        eprintln!("Count:   {count}");
        eprintln!("Elapsed: {elapsed_ms}ms");
        eprintln!();
        eprintln!("Pairwise cosine similarity:");
        for (i, row) in cosine.iter().enumerate() {
            let vals: Vec<String> = row.iter().map(|v| format!("{v:.4}")).collect();
            eprintln!("  [{i}] {}", vals.join("  "));
        }

        if emit_json {
            // Build preview: first 8 dims of each vector.
            let preview: Vec<_> = embeddings.iter().map(|row| &row[..dims.min(8)]).collect();
            let mut obj = serde_json::json!({
                "ev": "embed_done",
                "model": model.to_string(),
                "dims": dims,
                "count": count,
                "cosine": cosine,
                "preview": preview,
                "ms": elapsed_ms,
            });
            if images {
                obj["images"] = count.into();
            }
            println!("@@lattice {obj}");
        }

        ExitCode::SUCCESS
    }

    fn read_gemma_image(path: &str) -> Result<EmbeddingGemma2Rgb8Image, InferenceError> {
        use std::io::Read;

        const LIMIT: u64 = 64 * 1024 * 1024;
        let invalid =
            |err: std::io::Error| InferenceError::InvalidInput(format!("reading '{path}': {err}"));
        let too_large = || InferenceError::InvalidInput(format!("image '{path}' exceeds 64 MiB"));
        let file = std::fs::File::open(path).map_err(invalid)?;
        let len = file.metadata().map_err(invalid)?.len();
        if len > LIMIT {
            return Err(too_large());
        }
        let mut bytes = Vec::with_capacity(len as usize + 1);
        file.take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(invalid)?;
        if bytes.len() as u64 > LIMIT {
            return Err(too_large());
        }
        EmbeddingGemma2Rgb8Image::from_encoded(&bytes)
    }

    fn gemma_images(
        images: &[String],
        dir: &str,
        prompt: &str,
        emit_json: bool,
    ) -> Result<ExitCode, InferenceError> {
        eprintln!("Loading EmbeddingGemma 2 checkpoint from {dir}...");
        let model = EmbeddingGemma2Model::from_model_dir(std::path::Path::new(dir))?;
        let dims = model.dimensions();
        eprintln!("Dimensions: {dims}");
        eprintln!("Images:     {}\n", images.len());
        let t0 = Instant::now();
        let mut parts = Vec::with_capacity(2);
        if !prompt.is_empty() {
            parts.push(EmbeddingGemma2Part::Text(prompt.to_owned()));
        }
        let mut embeddings = Vec::with_capacity(images.len());
        for path in images {
            parts.push(EmbeddingGemma2Part::Image(read_gemma_image(path)?));
            let mut rows = model
                .encode_parts_at_widths(&parts, &[dims], &mut || false)?
                .embeddings;
            parts.pop();
            if rows.len() != 1 || rows[0].len() != dims {
                return Err(InferenceError::Inference(
                    "unexpected EmbeddingGemma 2 image output shape".into(),
                ));
            }
            embeddings.append(&mut rows);
        }
        let elapsed_ms = t0.elapsed().as_millis();
        Ok(report(dir, &embeddings, elapsed_ms, true, emit_json))
    }

    /// `--image` mode: pool one embedding per image through a loaded
    /// vision-language checkpoint. Kept synchronous (unlike the text path's
    /// `NativeEmbeddingService`, which downloads over the network) since
    /// checkpoint loading and pooled inference here are local, CPU/GPU-bound
    /// work with nothing to `.await`.
    fn run_image_mode(
        images: &[String],
        vision_model_dir: &str,
        prompt: &str,
        pooling: PoolingStrategy,
        use_metal: bool,
        emit_json: bool,
    ) -> ExitCode {
        eprintln!("Loading vision-language checkpoint from {vision_model_dir}...");
        let model =
            match VisionEmbeddingModel::from_directory(std::path::Path::new(vision_model_dir)) {
                Ok(m) => m,
                Err(err) => {
                    eprintln!("ERROR: failed to load vision-language checkpoint: {err}");
                    return ExitCode::FAILURE;
                }
            };
        let dims = model.dimensions();
        eprintln!("Dimensions: {dims}");
        eprintln!("Images:     {}", images.len());
        eprintln!();

        let t0 = Instant::now();
        let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(images.len());
        for path in images {
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("ERROR: failed to read image '{path}': {err}");
                    return ExitCode::FAILURE;
                }
            };
            let result = if use_metal {
                model.embed_image_metal(&bytes, prompt, pooling)
            } else {
                model.embed_image(&bytes, prompt, pooling)
            };
            let embedding = match result {
                Ok(v) => v,
                Err(err) if use_metal => {
                    eprintln!(
                        "ERROR: Metal embedding failed for '{path}': {err}\n\
                         Falling back to the CPU path is not automatic -- rerun without \
                         --metal if that is what you want."
                    );
                    return ExitCode::FAILURE;
                }
                Err(err) => {
                    eprintln!("ERROR: embedding failed for '{path}': {err}");
                    return ExitCode::FAILURE;
                }
            };
            embeddings.push(embedding);
        }
        let elapsed_ms = t0.elapsed().as_millis();
        report(vision_model_dir, &embeddings, elapsed_ms, true, emit_json)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::process::ExitCode {
    cli::main()
}

// wasm32 has no terminal environment for this CLI to run in (see module doc
// comment above); the crate's wasm-facing surface is the `wasm` feature's
// wasm-bindgen bindings instead. This no-op keeps the bin target linkable.
#[cfg(target_arch = "wasm32")]
fn main() {}
