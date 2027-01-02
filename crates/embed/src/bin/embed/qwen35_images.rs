//! `--image` with Qwen3.5.

use super::{Output, report};
use lattice_embed::vision::{PoolingStrategy, VisionEmbeddingModel};
use std::process::ExitCode;
use std::time::Instant;

/// `--image` mode: pool one embedding per image through a loaded
/// vision-language checkpoint. Kept synchronous (unlike the text path's
/// `NativeEmbeddingService`, which downloads over the network) since
/// checkpoint loading and pooled inference here are local, CPU/GPU-bound
/// work with nothing to `.await`.
pub(super) fn run(
    images: &[String],
    vision_model_dir: &str,
    prompt: &str,
    last_token: bool,
    use_metal: bool,
    mut output: Output,
) -> Result<ExitCode, String> {
    let pooling = if last_token {
        PoolingStrategy::LastToken
    } else {
        PoolingStrategy::MeanVisualTokens
    };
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
        let bytes =
            std::fs::read(path).map_err(|err| format!("failed to read image '{path}': {err}"))?;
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
