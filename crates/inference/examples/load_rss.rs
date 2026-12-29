//! Resident memory of a Qwen3 embedding model at three points in one fresh process: before
//! the load, after the load, and after one encode; then, on request, the time of uncached
//! encodes and a dump of the embeddings.
//!
//! Usage:
//!   cargo build --release --locked -p lattice-inference --example load_rss
//!   /usr/bin/time -l target/release/examples/load_rss <model-dir> [f32|bf16] [rounds] [dump-file]
//!
//! For CPU retention, use `load_rss --model-dir PATH --tokens 1024` or replace 1024 with 2048.
//! This runs an uncached f32 encode at that length, then at 16 tokens. Each row
//! reports encode time after token-count validation, live RSS and the SHA-256
//! of the little-endian f32 values.
//!
//! `/usr/bin/time -l` adds the process peaks (maximum resident set size, peak memory
//! footprint) to the samples this example prints. The second argument picks the CPU weight
//! store, `f32` by default. With `rounds` above zero, each round encodes every text in `TEXTS`
//! once, bypassing the embedding cache, and prints one `ENCODE_ROUND` line. A dump file
//! receives one line per text holding the embedding's values separated by spaces, each
//! printed so that it parses back to the same `f32`. With `metal-gpu` on macOS the load
//! builds the Metal forward pass, so the run holds the shared GPU test lock from before the
//! load until it exits; the bf16 store runs the layers on the CPU only, so such a build
//! needs `LATTICE_NO_GPU=1` for it.

use lattice_inference::QwenModel;
use lattice_model_qwen3_embedding::{CpuWeightStore, QwenEmbeddingBackend};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

const TEXTS: [&str; 3] = [
    "The quick brown fox jumps over the lazy dog.",
    "Embedding models map a sentence to a fixed-length vector, so that texts with related \
     meanings land near each other and a nearest-neighbour search over the vectors returns \
     the passages that answer a query.",
    "A weight store decides how a model keeps its matrices in memory between requests. \
     Holding them as sixteen-bit brain floating point values halves the bytes those matrices \
     occupy, at the price of widening each block back to thirty-two bits before it is \
     multiplied. Whether that trade is worth making depends on how much memory the host can \
     spare, how long the inputs are, and how many requests arrive at once, which is why the \
     choice is left to whoever loads the model rather than made for every caller.",
];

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

fn retention(model: &QwenModel, long: usize, loaded: u64) {
    assert!(!model.has_gpu(), "retention requires a CPU model");
    let results = [long, 16].map(|n| {
        // Each " a" is one token for Qwen3. Reserve one position for EOS.
        let text = " a".repeat(n - 1);
        let counts = model.embedding_token_counts(&text);
        assert_eq!((counts.before_truncation, counts.embedded), (n, n));

        let start = Instant::now();
        let (row, backend) = model
            .encode_identified_uncached(&text)
            .expect("encode failed");
        let ns = start.elapsed().as_nanos();
        let rss = rss_bytes();
        assert_eq!(backend, QwenEmbeddingBackend::Cpu);
        assert_eq!(row.len(), model.dimensions());
        assert!(!row.is_empty() && row.iter().all(|x| x.is_finite()));
        (n, ns, rss, row)
    });

    // Formatting and hashing must not affect either RSS sample.
    for (tokens, ns, rss, row) in results {
        let mut hash = Sha256::new();
        for value in &row {
            hash.update(value.to_le_bytes());
        }
        println!(
            "RETENTION tokens={tokens} ns={ns} after_load_bytes={loaded} after_encode_bytes={rss} \
             dims={} sha256={}",
            row.len(),
            lattice_inference_core::hex_lower(&hash.finalize())
        );
    }
}

fn input(args: &mut impl Iterator<Item = String>) -> (String, Option<usize>) {
    let first = args
        .next()
        .expect("usage: load_rss <model-dir> [f32|bf16] [rounds] [dump-file]");
    if !matches!(first.as_str(), "--tokens" | "--model-dir") {
        return (first, None);
    }
    const USAGE: &str = "usage: load_rss --model-dir PATH --tokens 1024|2048";
    let [first_value, flag, second_value]: [_; 3] =
        std::array::from_fn(|_| args.next().expect(USAGE));
    let (dir, count) = match (first.as_str(), flag.as_str()) {
        ("--model-dir", "--tokens") => (first_value, second_value),
        ("--tokens", "--model-dir") => (second_value, first_value),
        _ => panic!("{USAGE}"),
    };
    assert!(!dir.is_empty() && args.next().is_none(), "{USAGE}");
    let tokens = match count.as_str() {
        "1024" => 1024,
        "2048" => 2048,
        _ => panic!("{USAGE}"),
    };
    (dir, Some(tokens))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (dir, tokens) = input(&mut args);
    let store = match args.next().as_deref() {
        None | Some("f32") => CpuWeightStore::F32,
        Some("bf16") => CpuWeightStore::Bf16,
        Some(other) => panic!("the store is f32 or bf16, not {other:?}"),
    };
    let rounds: usize = args.next().map_or(0, |value| {
        value
            .parse()
            .unwrap_or_else(|e| panic!("rounds {value:?}: {e}"))
    });
    let dump = args.next();

    let before = rss_bytes();
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
    let t0 = Instant::now();
    let model = QwenModel::from_directory_with_cpu_weight_store(Path::new(&dir), store)
        .expect("load failed");
    let load_ms = t0.elapsed().as_millis();
    let loaded = rss_bytes();
    if let Some(long) = tokens {
        retention(&model, long, loaded);
        return;
    }
    let embedding = model
        .encode("The quick brown fox jumps over the lazy dog.")
        .expect("encode failed");
    let encoded = rss_bytes();
    println!(
        "LOAD_RSS before_bytes={before} after_load_bytes={loaded} after_encode_bytes={encoded} \
         load_ms={load_ms} dims={} store={store}",
        embedding.len()
    );
    println!("CPU_STORE {}", model.cpu_weight_load_report());

    for round in 0..rounds {
        let start = Instant::now();
        let mut backend = None;
        for text in TEXTS {
            let (_, used) = model
                .encode_identified_uncached(text)
                .expect("encode failed");
            backend = Some(used);
        }
        println!(
            "ENCODE_ROUND store={store} round={round} texts={} ns={} backend={backend:?}",
            TEXTS.len(),
            start.elapsed().as_nanos()
        );
    }
    if rounds > 0 {
        println!(
            "ROUNDS_RSS store={store} after_rounds_bytes={}",
            rss_bytes()
        );
    }

    if let Some(path) = dump {
        let mut file = std::io::BufWriter::new(
            std::fs::File::create(&path)
                .unwrap_or_else(|e| panic!("create dump file {path:?}: {e}")),
        );
        for text in TEXTS {
            let (values, _) = model
                .encode_identified_uncached(text)
                .expect("encode failed");
            let line: Vec<String> = values.iter().map(f32::to_string).collect();
            writeln!(file, "{}", line.join(" ")).expect("write dump file");
        }
        file.flush().expect("flush dump file");
        println!("DUMP store={store} texts={} path={path}", TEXTS.len());
    }
}

#[test]
fn named_input_accepts_both_orders_and_leaves_positional_options_alone() {
    for (flags, tokens) in [
        (["--tokens", "1024", "--model-dir", "model path"], 1024),
        (["--model-dir", "model path", "--tokens", "2048"], 2048),
    ] {
        let mut args = flags.into_iter().map(str::to_owned);
        assert_eq!(input(&mut args), ("model path".to_owned(), Some(tokens)));
        assert!(args.next().is_none());
    }
    let mut args = ["model path", "bf16", "3", "dump"]
        .into_iter()
        .map(str::to_owned);
    assert_eq!(input(&mut args), ("model path".to_owned(), None));
    assert!(args.eq(["bf16", "3", "dump"]));
}
