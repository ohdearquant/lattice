//! CLI tool for generating text and image embeddings using lattice-embed.
//!
//! # Usage
//!
//! ```text
//! embed --model bge-small-en-v1.5 --text "hello" --text "world" [--json]
//! ```
//!
//! When `--json` is set, emits a single `@@lattice {"ev":"embed_done",...}` line
//! to stdout in addition to the human-readable summary. Add `--identity` to
//! request the declared space of this batch. Full verification can read all weights.
//! For text, `--json --token-counts` reports input and embedded lengths in row order.
//! `--vectors <PATH>` writes every embedding to a JSON Lines file, one row per input.
//!
//! This is a native terminal tool built on an async runtime that loads models on
//! a blocking thread pool, which is categorically unsupported on
//! `wasm32-unknown-unknown` (no OS threads). It has no browser equivalent, so
//! the whole CLI is gated to native targets; wasm32 gets a no-op `main` below
//! so the crate's bin target still links (`required-features` can't exclude
//! a target, only a feature set, and `native` stays on by default).

#[cfg(not(target_arch = "wasm32"))]
#[path = "embed/limits.rs"]
mod limits;

#[cfg(not(target_arch = "wasm32"))]
mod cli {
    use std::io::Read;
    use std::process::ExitCode;
    use std::str::FromStr;
    use std::time::Instant;

    use super::limits::{INPUT_JSON_BYTES, INPUT_JSON_MIB};
    use lattice_embed::service::{EmbeddingSpaceIdentity, IdentifiedEmbeddings, IdentityMode};
    use lattice_embed::vision::{PoolingStrategy, VisionEmbeddingModel};
    use lattice_embed::{
        DEFAULT_MAX_BATCH_SIZE, EmbedError, EmbeddingModel, EmbeddingRole, EmbeddingService,
        NativeEmbeddingService,
    };
    use lattice_inference_core::InferenceError;
    use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
    use lattice_model_embeddinggemma2::image::EmbeddingGemma2Rgb8Image;
    use lattice_model_embeddinggemma2::model::EmbeddingGemma2Part;

    fn usage() -> String {
        format!(
            "\
usage: embed [--model <NAME>] (--text <TEXT> [--text <TEXT> ...] | --input-json)
             [--json [--identity | --token-counts]] [--vectors <PATH>]
       embed --model <NAME> --download-only [--json]
       embed --image <PATH> [--image <PATH> ...] --vision-model-dir <DIR>
             [--prompt <TEXT> | --input-json] [--pooling mean_visual|last_token] [--metal] [--json [--identity]]
       embed --model embeddinggemma-2 --vision-model-dir <DIR> --image <PATH>
             [--image <PATH> ...] [--prompt <TEXT> | --input-json] [--json [--identity]]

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
                   Up to {DEFAULT_MAX_BATCH_SIZE} texts per call with --text or --input-json.
  --token-counts   With --json, include token_counts in text order. Each row gives
                   before_truncation and embedded, including special tokens.
                   A smaller embedded count means the input was cut.
  --download-only  Install or verify cached files. Also accepts qwen3.5-0.8b, qwen3.5-2b
                   and decider-0.8b. Snapshot verification does not load a model.
                   Emits @@lattice {{\"ev\":\"download_done\",\"ok\":bool}} with --json.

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
  --input-json     Read one UTF-8 JSON document from stdin to EOF (up to {INPUT_JSON_MIB} MiB).
                   Use a nonempty array of strings for text or one string for the
                   shared image prompt. Keep image paths in --image. Omit --text,
                   --prompt and --download-only.
  --json           Emit a structured @@lattice {{\"ev\":\"embed_done\",...}} line to stdout.
  --identity       With --json, include the batch space (Full v1 or unavailable).
                   May read all weights. Not valid with --download-only.
  --vectors <PATH> Write every embedding to PATH as JSON Lines: line n is the array
                   of floats for input n. The pairwise similarity table is then
                   not printed. Not valid with --download-only.
  -h, --help       Print this help and exit. Use embed --help --json for capabilities.
"
        )
    }

    #[derive(Default)]
    struct Output {
        json: bool,
        identity: bool,
        space: Option<EmbeddingSpaceIdentity>,
        counts: Option<Vec<lattice_embed::TokenCount>>,
        vectors: Option<std::path::PathBuf>,
    }

    impl Output {
        fn bind(
            &mut self,
            batch: IdentifiedEmbeddings,
            count: usize,
        ) -> lattice_embed::Result<Vec<Vec<f32>>> {
            if batch.embeddings.len() != count || batch.backends.len() != count {
                return Err(EmbedError::InferenceFailed(
                    "identity batch count mismatch".into(),
                ));
            }
            self.space = Some(match &self.space {
                Some(previous) if !previous.known_match(&batch.identity) => {
                    EmbeddingSpaceIdentity::Unavailable
                }
                _ => batch.identity,
            });
            Ok(batch.embeddings)
        }

        fn space_json(&self) -> serde_json::Value {
            match &self.space {
                Some(EmbeddingSpaceIdentity::Known(id)) if id.mode() == IdentityMode::Full => {
                    serde_json::json!({"status": "known", "id": id.to_string()})
                }
                _ => serde_json::json!({"status": "unavailable"}),
            }
        }
    }

    fn failure(message: impl std::fmt::Display) -> ExitCode {
        eprintln!("ERROR: {message}");
        ExitCode::FAILURE
    }

    #[expect(
        clippy::expect_used,
        reason = "without a runtime the process cannot do any work"
    )]
    pub(crate) fn main() -> ExitCode {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("Failed building the Runtime")
            .block_on(run())
            .unwrap_or_else(|message| failure(format_args!("{message}\n\n{}", usage())))
    }

    fn input_document<T: serde::de::DeserializeOwned>(expected: &str) -> Result<T, String> {
        let mut bytes = Vec::new();
        std::io::stdin()
            .lock()
            .take(INPUT_JSON_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("reading --input-json: {e}"))?;
        if bytes.len() > INPUT_JSON_BYTES {
            return Err(format!("--input-json exceeds {INPUT_JSON_MIB} MiB"));
        }
        serde_json::from_slice(&bytes).map_err(|_| format!("--input-json expects {expected}"))
    }

    async fn run() -> Result<ExitCode, String> {
        let mut model_name: Option<String> = None;
        let mut texts: Vec<String> = Vec::new();
        let mut images: Vec<String> = Vec::new();
        let mut vision_model_dir: Option<String> = None;
        let mut prompt = None;
        let mut input_json = false;
        let mut pooling_arg: Option<String> = None;
        let mut use_metal = false;
        let mut output = Output::default();
        let mut download_only = false;
        let mut token_counts = false;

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
                "--prompt" => prompt = Some(value()?),
                "--input-json" => input_json = true,
                "--pooling" => pooling_arg = Some(value()?),
                "--metal" => use_metal = true,
                "--json" => output.json = true,
                "--identity" => output.identity = true,
                "--token-counts" => token_counts = true,
                "--vectors" => output.vectors = Some(value()?.into()),
                "--download-only" => download_only = true,
                "--help" | "-h" => {
                    eprintln!("{}", usage());
                    return Ok(ExitCode::SUCCESS);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }

        if input_json && (download_only || !texts.is_empty() || prompt.is_some()) {
            return Err(
                "--input-json cannot be combined with --text, --prompt or --download-only".into(),
            );
        }
        if token_counts && (!output.json || output.identity || download_only || !images.is_empty())
        {
            return Err(
                "--token-counts requires --json and text. Omit --identity, --image and \
                 --download-only."
                    .into(),
            );
        }
        if output.vectors.is_some() && download_only {
            return Err("--vectors cannot be used with --download-only".into());
        }
        if output.identity && (!output.json || download_only) {
            return Err(
                "--identity requires --json and cannot be used with --download-only".into(),
            );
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
            let gemma = model_name.as_deref() == Some("embeddinggemma-2");
            if gemma && (pooling_arg.is_some() || use_metal) {
                return Err("EmbeddingGemma 2 images do not accept --pooling or --metal".into());
            }
            let prompt = if input_json {
                input_document("one JSON string for the image prompt")?
            } else {
                prompt.unwrap_or_default()
            };
            if gemma {
                return Ok(
                    gemma_images(&images, dir, &prompt, output).unwrap_or_else(|err| {
                        failure(format_args!(
                            "EmbeddingGemma 2 image embedding failed: {err}"
                        ))
                    }),
                );
            }
            return Ok(
                run_image_mode(&images, dir, &prompt, pooling, use_metal, output)
                    .unwrap_or_else(failure),
            );
        }

        if input_json {
            texts = input_document("a JSON array of strings for text")?;
            if texts.is_empty() {
                return Err("--input-json requires a nonempty array for text".into());
            }
        } else if !download_only && texts.is_empty() {
            return Err("at least one --text argument is required".into());
        }

        if !download_only && texts.len() > DEFAULT_MAX_BATCH_SIZE {
            return Err(format!("too many texts (maximum {DEFAULT_MAX_BATCH_SIZE})"));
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
            if output.json {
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
        let result = if output.identity {
            service
                .embed_identified(&texts, model, EmbeddingRole::Generic)
                .await
                .and_then(|batch| output.bind(batch, texts.len()))
        } else if token_counts {
            service
                .embed_with_report(&texts, model, EmbeddingRole::Generic)
                .await
                .and_then(|batch| {
                    let counts = batch.token_counts;
                    if batch.embeddings.len() != texts.len()
                        || counts.len() != texts.len()
                        || counts.iter().any(|c| c.embedded > c.before_truncation)
                    {
                        return Err(EmbedError::InferenceFailed("invalid token report".into()));
                    }
                    output.counts = Some(counts);
                    Ok(batch.embeddings)
                })
        } else {
            service.embed(&texts, model).await
        };
        let embeddings = match result {
            Ok(rows) => rows,
            Err(err) => return Ok(failure(format_args!("embedding failed: {err}"))),
        };
        let elapsed_ms = t0.elapsed().as_millis();

        Ok(report(model, &embeddings, elapsed_ms, false, output))
    }

    fn report(
        model: impl std::fmt::Display,
        embeddings: &[Vec<f32>],
        elapsed_ms: u128,
        images: bool,
        output: Output,
    ) -> ExitCode {
        let Some(first) = embeddings.first() else {
            return failure("service returned zero embeddings");
        };

        let dims = first.len();
        if (output.identity || output.counts.is_some() || output.vectors.is_some())
            && (dims == 0 || embeddings.iter().any(|row| row.len() != dims))
        {
            return failure("inconsistent embedding dimensions");
        }
        let count = embeddings.len();
        if let Some(path) = &output.vectors
            && let Err(err) = write_vectors(path, embeddings)
        {
            return failure(format_args!(
                "writing --vectors '{}': {err}",
                path.display()
            ));
        }

        // Build the NxN pairwise cosine matrix only where it is printed or returned: with
        // --vectors and no --json nothing reads it, and its cost grows with the square of
        // the batch.
        let cosine: Vec<Vec<_>> = if output.vectors.is_none() || output.json {
            embeddings
                .iter()
                .map(|a| {
                    embeddings
                        .iter()
                        .map(|b| lattice_embed::utils::cosine_similarity(a, b))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };

        eprintln!("=== Embedding Results ===");
        eprintln!("Dims:    {dims}");
        eprintln!("Count:   {count}");
        eprintln!("Elapsed: {elapsed_ms}ms");
        eprintln!();
        if let Some(path) = &output.vectors {
            eprintln!("Vectors: {count} rows written to {}", path.display());
        } else {
            eprintln!("Pairwise cosine similarity:");
            for (i, row) in cosine.iter().enumerate() {
                let vals: Vec<String> = row.iter().map(|v| format!("{v:.4}")).collect();
                eprintln!("  [{i}] {}", vals.join("  "));
            }
        }

        if output.json {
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
            if output.identity {
                obj["space"] = output.space_json();
            }
            if let Some(counts) = output.counts {
                obj["token_counts"] = counts.into_iter().map(|c| {
                    serde_json::json!({"before_truncation": c.before_truncation, "embedded": c.embedded})
                }).collect();
            }
            println!("@@lattice {obj}");
        }

        ExitCode::SUCCESS
    }

    /// One JSON array per line, in input order. A non-finite value is refused rather than
    /// written, because JSON has no spelling for it.
    fn write_vectors(path: &std::path::Path, rows: &[Vec<f32>]) -> std::io::Result<()> {
        use std::io::Write;

        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "an embedding holds a non-finite value",
            ));
        }
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        for row in rows {
            serde_json::to_writer(&mut out, row)?;
            out.write_all(b"\n")?;
        }
        out.flush()
    }

    fn read_gemma_image(path: &str) -> Result<EmbeddingGemma2Rgb8Image, InferenceError> {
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
        output: Output,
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
        Ok(report(dir, &embeddings, elapsed_ms, true, output))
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
        mut output: Output,
    ) -> Result<ExitCode, String> {
        eprintln!("Loading vision-language checkpoint from {vision_model_dir}...");
        let dir = std::path::Path::new(vision_model_dir);
        let model = if output.identity {
            VisionEmbeddingModel::from_directory_identified(dir)
        } else {
            VisionEmbeddingModel::from_directory(dir)
        }
        .map_err(|err| format!("failed to load vision-language checkpoint: {err}"))?;
        let dims = model.dimensions();
        eprintln!("Dimensions: {dims}");
        eprintln!("Images:     {}\n", images.len());

        let t0 = Instant::now();
        let mut embeddings = Vec::with_capacity(images.len());
        for path in images {
            let bytes = std::fs::read(path)
                .map_err(|err| format!("failed to read image '{path}': {err}"))?;
            let failed = |err| {
                if use_metal {
                    format!(
                        "Metal embedding failed for '{path}': {err}\n\
                         Falling back to the CPU path is not automatic -- rerun without \
                         --metal if that is what you want."
                    )
                } else {
                    format!("embedding failed for '{path}': {err}")
                }
            };
            if output.identity {
                let batch = if use_metal {
                    model.embed_image_metal_identified(&bytes, prompt, pooling)
                } else {
                    model.embed_image_identified(&bytes, prompt, pooling)
                }
                .map_err(failed)?;
                let rows = output.bind(batch, 1).map_err(|err| err.to_string())?;
                if rows[0].len() != dims {
                    return Err(format!("unexpected image output width for '{path}'"));
                }
                embeddings.extend(rows);
            } else {
                let row = if use_metal {
                    model.embed_image_metal(&bytes, prompt, pooling)
                } else {
                    model.embed_image(&bytes, prompt, pooling)
                }
                .map_err(failed)?;
                embeddings.push(row);
            }
        }
        let elapsed_ms = t0.elapsed().as_millis();
        Ok(report(
            vision_model_dir,
            &embeddings,
            elapsed_ms,
            true,
            output,
        ))
    }

    #[test]
    fn only_consistent_full_batches_report_a_space() {
        use EmbeddingSpaceIdentity::{Known, Unavailable};
        use lattice_arch::embedding_space::KnownEmbeddingSpaceId;
        let id = KnownEmbeddingSpaceId::from_digest(IdentityMode::Full, [1; 32]);
        let other = KnownEmbeddingSpaceId::from_digest(IdentityMode::Full, [2; 32]);
        let header = KnownEmbeddingSpaceId::from_digest(IdentityMode::Header, [1; 32]);
        let batch = |identity| IdentifiedEmbeddings {
            embeddings: vec![vec![1.0]],
            identity,
            backends: vec![None],
        };
        let request = || Output {
            json: true,
            identity: true,
            ..Output::default()
        };
        let missing = serde_json::json!({"status":"unavailable"});
        let known = serde_json::json!({"status":"known","id":id.to_string()});
        for (ids, expected) in [
            (vec![], &missing),
            (vec![Unavailable, Unavailable], &missing),
            (vec![Known(header)], &missing),
            (vec![Known(id), Known(id)], &known),
            (vec![Known(id), Known(other), Known(id)], &missing),
            (vec![Known(id), Unavailable, Known(id)], &missing),
            (vec![Unavailable, Known(id)], &missing),
        ] {
            let mut output = request();
            for next in ids {
                assert_eq!(output.bind(batch(next), 1).unwrap(), [vec![1.0]]);
            }
            assert_eq!(&output.space_json(), expected);
        }
        let mut output = request();
        assert!(output.bind(batch(Known(id)), 2).is_err());
        assert!(output.bind(batch(Known(id)), 0).is_err());
        let mut bad = batch(Known(id));
        bad.backends.clear();
        assert!(output.bind(bad, 1).is_err());
        assert!(output.space.is_none());
        for rows in [vec![], vec![vec![]], vec![vec![1.0], vec![]]] {
            assert_eq!(
                report("test", &rows, 0, false, request()),
                ExitCode::FAILURE
            );
        }
    }

    #[test]
    fn vectors_round_trip_bit_for_bit_in_row_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.jsonl");
        let rows = vec![
            vec![1.0f32, -0.0, 3.0e-7, f32::MIN_POSITIVE],
            vec![-2.5, 1.0 / 3.0, f32::MAX, 0.1],
            vec![7.0, 6.0, 5.0, 4.0],
        ];
        write_vectors(&path, &rows).unwrap();
        let written = std::fs::read_to_string(&path).unwrap();
        assert!(written.ends_with('\n'));
        let read: Vec<Vec<f32>> = written
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
            rows.iter()
                .map(|row| row.iter().map(|v| v.to_bits()).collect())
                .collect()
        };
        assert_eq!(bits(&read), bits(&rows));

        let refused = dir.path().join("refused.jsonl");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = write_vectors(&refused, &[vec![1.0], vec![bad]]).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(!refused.exists());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::process::ExitCode {
    // Answer before starting the runtime. Neither models nor standard input are needed.
    let flags = std::env::args_os().skip(1);
    if flags.len() == 2 && flags.eq(["--help", "--json"].map(std::ffi::OsString::from)) {
        println!(
            "{}",
            serde_json::json!({
                "schema": "lattice.embed/1",
                "version": env!("CARGO_PKG_VERSION"),
                "features": ["input-json", "token-counts", "identity", "embeddinggemma-2-images"]
            })
        );
        return std::process::ExitCode::SUCCESS;
    }
    cli::main()
}

// wasm32 has no terminal environment for this CLI to run in (see module doc
// comment above); the crate's wasm-facing surface is the `wasm` feature's
// wasm-bindgen bindings instead. This no-op keeps the bin target linkable.
#[cfg(target_arch = "wasm32")]
fn main() {}
