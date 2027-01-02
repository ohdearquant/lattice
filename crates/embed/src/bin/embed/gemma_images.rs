//! `--image` with EmbeddingGemma 2.

use super::{Output, report};
use lattice_inference_core::InferenceError;
use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
use lattice_model_embeddinggemma2::image::EmbeddingGemma2Rgb8Image;
use lattice_model_embeddinggemma2::model::EmbeddingGemma2Part;
use std::io::Read;
use std::process::ExitCode;
use std::time::Instant;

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

pub(super) fn run(
    images: &[String],
    dir: &str,
    prompt: &str,
    output: Output,
) -> Result<ExitCode, String> {
    embed(images, dir, prompt, output)
        .map_err(|err| format!("EmbeddingGemma 2 image embedding failed: {err}"))
}

fn embed(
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
