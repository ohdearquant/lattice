//! Benchmark: Uncached end-to-end Metal embeddings for Qwen3-Embedding-0.6B vs CPU.
//!
//! Usage:
//!   cargo run --locked --release -p lattice-inference --example bench_metal --features "f16,metal-gpu,qwen3,test-utils"

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
use lattice_model_qwen3_embedding::QwenEmbeddingBackend as Backend;

fn main() {
    #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
    {
        eprintln!("This binary requires macOS + the 'metal-gpu' feature.");
        std::process::exit(1);
    }

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    run_bench();
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run_bench() {
    use lattice_model_qwen3_embedding::QwenModel;
    use std::path::Path;
    use std::time::Instant;

    let _gpu_guard = lattice_inference::measurement::gpu_test_lock();
    let home = std::env::var("HOME").unwrap();
    let model_dir = format!("{home}/.lattice/models/qwen3-embedding-0.6b");
    let dir = Path::new(&model_dir);

    if !dir.join("model.safetensors").exists() {
        eprintln!("Model not found at {model_dir}");
        eprintln!(
            "Download: huggingface-cli download Qwen/Qwen3-Embedding-0.6B --local-dir {model_dir}"
        );
        std::process::exit(1);
    }

    println!("=== Qwen3-Embedding-0.6B CPU and Metal Embeddings ===\n");

    // Load CPU model.
    println!("Loading CPU model...");
    let t0 = Instant::now();
    let cpu_model = QwenModel::load_cpu_fixture(dir).unwrap();
    let cpu_load_ms = t0.elapsed().as_millis();
    let t0 = Instant::now();
    let metal = QwenModel::from_directory(dir).unwrap();
    let metal_load_ms = t0.elapsed().as_millis();
    let cpu_has_gpu = cpu_model.has_gpu();
    let metal_available = metal.has_gpu();
    let dim = cpu_model.dimensions();
    let metal_dim = metal.dimensions();
    assert!(
        !cpu_has_gpu && metal_available && dim == metal_dim,
        "require CPU-only and Metal models with matching output widths"
    );
    println!("Model load in ms (excluded)  CPU {cpu_load_ms}  Metal {metal_load_ms}");

    // Test texts.
    let short = "hello world";
    let medium = "The Qwen3 embedding model uses a decoder-only transformer architecture \
                  with grouped query attention, rotary position embeddings, SwiGLU FFN, \
                  and RMS normalization for efficient multilingual text representation.";
    let long_text = "The Qwen3 embedding model uses a decoder-only transformer architecture \
                     with grouped query attention and rotary position embeddings for efficient \
                     multilingual text representation. "
        .repeat(5);
    let very_long = "The Qwen3 embedding model uses a decoder-only transformer architecture \
                     with grouped query attention, rotary position embeddings, SwiGLU FFN, \
                     and RMS normalization for efficient multilingual text representation. \
                     It supports Matryoshka output dimension truncation and last-token pooling. "
        .repeat(10);

    let batch_refs = [
        "hello world",
        "The quick brown fox jumps over the lazy dog",
        "Machine learning enables computers to learn from data and make predictions",
        "Rust programming language provides memory safety without garbage collection",
        "Neural network transformer architecture with multi-head attention mechanism",
        "Database indexing and query optimization for high-performance data retrieval",
        "Cloud computing provides scalable on-demand infrastructure and platform services",
        "Version control systems like git enable distributed collaborative software development",
        "RESTful API design principles for building robust and maintainable web services",
        "Container orchestration with kubernetes enables automated deployment and scaling",
    ];

    let mut rows = Vec::new();
    let mut group_ms = 0.;
    for (label, texts, rounds) in [
        ("short", [short].as_slice(), 10),
        ("medium", &[medium], 5),
        ("long", &[long_text.as_str()], 3),
        ("very_long", &[very_long.as_str()], 3),
        ("group", &batch_refs, 10),
    ] {
        let mut totals = Vec::with_capacity(texts.len());
        for &text in texts {
            // The effective ID sequences include the model's EOS policy.
            let left = cpu_model.prepare_cpu_embedding(text).unwrap();
            let right = metal.prepare_cpu_embedding(text).unwrap();
            assert_eq!(
                left.token_ids(),
                right.token_ids(),
                "different effective inputs"
            );
            totals.push((left.token_ids().len(), 0., 0., 1_f64));
        }
        for round in 0..=rounds {
            for (i, &text) in texts.iter().enumerate() {
                let start = Instant::now();
                let (cpu, a) = cpu_model.encode_identified_uncached(text).unwrap();
                let cpu_ms = start.elapsed().as_secs_f64() * 1e3;
                let start = Instant::now();
                let (gpu, b) = metal.encode_identified_uncached(text).unwrap();
                let metal_ms = start.elapsed().as_secs_f64() * 1e3;

                let Some(cosine) = checked_cosine(&cpu, &gpu, dim, a, b) else {
                    panic!(
                        "Invalid {label}[{i}] round {round}, observed {a:?} and {b:?}. Check fallback, METAL_LAYERS and vector values."
                    );
                };
                if round == 0 {
                    continue;
                }
                let (tokens, x, y, worst) = &mut totals[i];
                *x += cpu_ms;
                *y += metal_ms;
                *worst = worst.min(cosine);
                if round == rounds {
                    let left_ms = *x / f64::from(rounds);
                    let right_ms = *y / f64::from(rounds);
                    assert!(left_ms > 0. && right_ms > 0., "timer resolution");
                    let ratio = left_ms / right_ms;
                    rows.push(format!("{label}[{i}]  {tokens} tokens  {rounds} runs  {a:?} {left_ms:.3} ms  {b:?} {right_ms:.3} ms  {ratio:.2}x  min cosine {worst:.6}"));
                    if texts.len() == batch_refs.len() {
                        group_ms += right_ms;
                    }
                }
            }
        }
    }
    let cpu_entries = cpu_model.cache_size();
    let metal_entries = metal.cache_size();
    assert_eq!((cpu_entries, metal_entries), (0, 0), "result cache used");
    println!(
        "\nUncached tokenize, gather, all layers, pool and normalize. One warmup per input excluded."
    );
    for row in rows {
        println!("{row}");
    }

    let per_text = group_ms / batch_refs.len() as f64;
    let throughput = 1000.0 / per_text;
    println!(
        "Sequential Metal group of {}  {group_ms:.1} ms total  {per_text:.1} ms/text  {throughput:.1} texts/s",
        batch_refs.len()
    );
    println!(
        "Migration estimate (13K atoms)  {:.1}s ({:.1}min)",
        13000.0 / throughput,
        13000.0 / throughput / 60.0
    );

    // Auxiliary batch and cache costs are outside the comparison.
    let mut total = 0.;
    for _ in 0..10 {
        cpu_model.cache_clear();
        let start = Instant::now();
        let batch = cpu_model.encode_batch(&batch_refs).unwrap();
        total += start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(batch.len(), batch_refs.len());
    }
    println!(
        "\nAuxiliary CPU encode_batch, empty cache, {} texts  {:.2}ms",
        batch_refs.len(),
        total / 10.
    );
    let mut total = 0.;
    for _ in 0..10 {
        metal.cache_clear();
        let start = Instant::now();
        let batch = metal.encode_batch(&batch_refs).unwrap();
        total += start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(batch.len(), batch_refs.len());
    }
    println!(
        "Auxiliary Metal encode_batch, empty cache, {} texts  {:.2}ms",
        batch_refs.len(),
        total / 10.
    );

    // Cache hit speed
    let _ = cpu_model.encode("cached text").unwrap();
    let t = Instant::now();
    for _ in 0..1000 {
        let _ = cpu_model.encode("cached text").unwrap();
    }
    let cached_us = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!("\nAuxiliary CPU cache hit  {cached_us:.1}us");

    println!("\nDone.");
}

#[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
fn checked_cosine(a: &[f32], b: &[f32], dim: usize, left: Backend, right: Backend) -> Option<f64> {
    if (left, right) != (Backend::Cpu, Backend::Metal) || a.len() != dim || b.len() != dim {
        return None;
    }
    let (mut dot, mut aa, mut bb) = (0., 0., 0.);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let cos = dot / (aa * bb).sqrt();
    cos.is_finite().then_some(cos)
}

#[test]
fn comparison_needs_actual_backends_and_complete_finite_vectors() {
    let (c, m) = (Backend::Cpu, Backend::Metal);
    let row = &[1., 0.];
    assert_eq!(checked_cosine(row, row, 2, c, m), Some(1.));
    for (left, right) in [(c, c), (m, m), (m, c)] {
        assert_eq!(checked_cosine(row, row, 2, left, right), None);
    }
    for bad in [&[0.][..], &[0., 0.], &[f32::NAN, 1.], &[f32::INFINITY, 0.]] {
        assert_eq!(checked_cosine(row, bad, 2, c, m), None);
        assert_eq!(checked_cosine(bad, row, 2, c, m), None);
    }
}
