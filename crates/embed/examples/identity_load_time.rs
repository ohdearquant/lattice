//! Wall time of one model load under a chosen identity mode, in a fresh process.
//!
//! Usage:
//!   cargo build --release --locked -p lattice-embed --example identity_load_time
//!   target/release/examples/identity_load_time <model> <model-dir> <full|header>
//!
//! `<model>` is any name `EmbeddingModel` parses, for example `qwen3-embedding-0.6b` or
//! `qwen3-embedding-4b`. The service reads `<model-dir>` only and does not restore saved
//! embeddings, so the timed call is the load alone: `ensure_loaded`, with no encode. Full
//! mode digests every consumed weight file during that load; Header mode does not. The
//! example prints one `LOAD` line with the model, the mode and the elapsed milliseconds.
//! Run each mode in its own process, and alternate the order of the modes across pairs.

use lattice_embed::service::IdentityMode;
use lattice_embed::{EmbeddingModel, NativeEmbeddingService};
use std::time::Instant;

const USAGE: &str = "usage: identity_load_time <model> <model-dir> <full|header>";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model: EmbeddingModel = args.next().ok_or(USAGE)?.parse()?;
    let dir = args.next().ok_or(USAGE)?;
    let (mode, mode_name) = match args.next().as_deref() {
        Some("full") => (IdentityMode::Full, "full"),
        Some("header") => (IdentityMode::Header, "header"),
        _ => return Err(USAGE.into()),
    };
    if args.next().is_some() {
        return Err(USAGE.into());
    }

    let service = NativeEmbeddingService::with_model_directory(model, dir)
        .without_saved_embeddings()?
        .with_identity_mode(mode)?;
    let start = Instant::now();
    service.ensure_loaded().await?;
    let elapsed = start.elapsed();
    println!(
        "LOAD model={model} mode={mode_name} ms={:.3}",
        elapsed.as_secs_f64() * 1e3
    );
    Ok(())
}
