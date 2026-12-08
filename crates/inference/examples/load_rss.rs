//! Resident memory of a Qwen3 embedding model at three points in one fresh process: before
//! the load, after the load, and after one encode.
//!
//! Usage:
//!   cargo build --release --locked -p lattice-inference --example load_rss
//!   /usr/bin/time -l target/release/examples/load_rss <model-dir>
//!
//! `/usr/bin/time -l` adds the process peaks (maximum resident set size, peak memory
//! footprint) to the three samples this example prints. With `metal-gpu` on macOS the load
//! builds the Metal forward pass, so the run holds the shared GPU test lock from before the
//! load until it exits.

use lattice_inference::QwenModel;
use std::path::Path;
use std::time::Instant;

fn rss_bytes() -> u64 {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("/bin/ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .expect("ps failed");
    let text = String::from_utf8_lossy(&out.stdout);
    let kib: u64 = text
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("unparseable ps rss {:?}: {e}", text.trim()));
    kib * 1024
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: load_rss <model-dir>");
    let before = rss_bytes();
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    let t0 = Instant::now();
    let model = QwenModel::from_directory(Path::new(&dir)).expect("load failed");
    let load_ms = t0.elapsed().as_millis();
    let loaded = rss_bytes();
    let embedding = model
        .encode("The quick brown fox jumps over the lazy dog.")
        .expect("encode failed");
    let encoded = rss_bytes();
    println!(
        "LOAD_RSS before_bytes={before} after_load_bytes={loaded} after_encode_bytes={encoded} \
         load_ms={load_ms} dims={}",
        embedding.len()
    );
}
