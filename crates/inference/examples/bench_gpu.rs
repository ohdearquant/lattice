//! Benchmark: GPU forward pass for Qwen3-Embedding-0.6B vs CPU.
//!
//! Usage:
//!   cargo run --release -p lattice-inference --example bench_gpu --features "f16,wgpu-gpu"
//!
//! `-- --gpu-only` times the GPU forward alone, for hosts that cannot hold the CPU model
//! beside the GPU copy. It loads no CPU model, drops the checkpoint's f32 view once the
//! host copy is built and the host copy once the weights are uploaded, so it peaks at two
//! f32 copies of the weights and holds only the GPU buffers while timing. It prints no CPU
//! column and no cosine similarity.

use std::path::Path;
use std::time::Instant;

#[cfg(feature = "wgpu-gpu")]
use lattice_inference::forward::gpu::{
    GpuForwardError, GpuModelState, GpuRuntimeConfig, Qwen3Config as GpuQwen3Config,
    Qwen3LayerWeights as GpuLayerWeights, Qwen3Weights as GpuWeights,
};
#[cfg(feature = "wgpu-gpu")]
use lattice_model_qwen3_embedding::{PreparedCpuEmbedding, QwenModel};

fn main() {
    #[cfg(not(feature = "wgpu-gpu"))]
    {
        eprintln!("This binary requires the 'wgpu-gpu' feature.");
        std::process::exit(1);
    }

    #[cfg(feature = "wgpu-gpu")]
    if std::env::args().any(|a| a == "--gpu-only") {
        run_gpu_only();
    } else {
        run_bench();
    }
}

#[cfg(feature = "wgpu-gpu")]
fn measure_cpu_case<'model>(
    cpu_model: &'model QwenModel,
    text: &str,
    n_cpu: usize,
) -> Result<(PreparedCpuEmbedding<'model>, Vec<f32>, f64), lattice_inference::InferenceError> {
    let prepared = cpu_model.prepare_cpu_embedding(text)?;
    let mut cpu_hidden = prepared.forward_cpu();
    let t = Instant::now();
    for _ in 0..n_cpu {
        cpu_hidden = prepared.forward_cpu();
    }
    let mean_ms = t.elapsed().as_secs_f64() * 1_000.0 / n_cpu as f64;
    Ok((prepared, cpu_hidden, mean_ms))
}

#[cfg(feature = "wgpu-gpu")]
struct GpuCaseMeasurement {
    mean_ms: f64,
    legacy_mean_ms: f64,
    total_ms: f64,
    successful_forwards: usize,
    submits: u64,
}

#[cfg(feature = "wgpu-gpu")]
fn measure_gpu_case<T, E>(
    n_gpu: usize,
    mut forward: impl FnMut() -> Result<T, E>,
    mut consume: impl FnMut(T),
    submit_count: impl Fn() -> u64,
) -> Result<GpuCaseMeasurement, E> {
    forward()?;
    let before_submits = submit_count();
    let t = Instant::now();
    let mut successful_forwards = 0;
    for _ in 0..n_gpu {
        consume(forward()?);
        successful_forwards += 1;
    }
    let elapsed = t.elapsed();
    let total_ms = elapsed.as_secs_f64() * 1_000.0;
    Ok(GpuCaseMeasurement {
        mean_ms: total_ms / n_gpu as f64,
        legacy_mean_ms: elapsed.as_millis() as f64 / n_gpu as f64,
        total_ms,
        successful_forwards,
        submits: submit_count().wrapping_sub(before_submits),
    })
}

#[cfg(feature = "wgpu-gpu")]
fn print_gpu_case(label: &str, tokens: usize, measurement: &GpuCaseMeasurement) {
    println!(
        "  gpu_case={label} gpu_exercised=true tokens={tokens} successful_forwards={} explicit_submits={} host_total_ms={:.3} host_mean_ms={:.3}",
        measurement.successful_forwards,
        measurement.submits,
        measurement.total_ms,
        measurement.mean_ms
    );
}

#[cfg(feature = "wgpu-gpu")]
fn run_token_prefix_cases(gpu_model: &GpuModelState, token_ids: &[u32]) {
    if token_ids.len() < 137 {
        eprintln!(
            "Token-prefix benchmark requires at least 137 token IDs; got {}",
            token_ids.len()
        );
        std::process::exit(1);
    }
    for (tokens, repeats) in [(3, 20), (137, 5)] {
        let input_ids = &token_ids[..tokens];
        let measurement = measure_gpu_case(
            repeats,
            || gpu_model.forward(input_ids, input_ids.len()),
            drop,
            || gpu_model.submit_count(),
        )
        .unwrap_or_else(|err| panic!("GPU warmup or measured forward failed: {err}"));
        print_gpu_case(
            &format!("token_prefix_{tokens}"),
            input_ids.len(),
            &measurement,
        );
    }
}

#[cfg(feature = "wgpu-gpu")]
fn run_bench() {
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

    #[cfg(target_os = "macos")]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    println!("=== Qwen3-Embedding-0.6B GPU Benchmark ===\n");

    // Load CPU model for comparison
    println!("Loading CPU model...");
    let t0 = Instant::now();
    let cpu_model = lattice_inference::QwenModel::from_directory(dir).unwrap();
    let cpu_load_ms = t0.elapsed().as_millis();
    println!("  CPU model loaded in {cpu_load_ms}ms\n");

    // Extract config
    let cpu_cfg = cpu_model.config();
    let gpu_config = GpuQwen3Config {
        vocab_size: cpu_cfg.vocab_size,
        hidden_size: cpu_cfg.hidden_size,
        num_hidden_layers: cpu_cfg.num_hidden_layers,
        num_attention_heads: cpu_cfg.num_attention_heads,
        num_key_value_heads: cpu_cfg.num_key_value_heads,
        head_dim: cpu_cfg.head_dim,
        intermediate_size: cpu_cfg.intermediate_size,
        max_position_embeddings: cpu_cfg.max_position_embeddings,
        rms_norm_eps: cpu_cfg.rms_norm_eps,
        rope_theta: cpu_cfg.rope_theta,
    };

    // Load weights from safetensors for GPU
    println!("Loading weights from safetensors for GPU upload...");
    let t0 = Instant::now();
    let safetensors =
        lattice_inference::weights::SafetensorsFile::open(&dir.join("model.safetensors")).unwrap();
    let mmap_weights = lattice_inference::model::qwen::weight_loading::load_weights(
        &safetensors,
        cpu_cfg.num_hidden_layers,
        cpu_cfg.hidden_size,
        cpu_cfg.num_attention_heads,
        cpu_cfg.num_key_value_heads,
        cpu_cfg.head_dim,
        cpu_cfg.intermediate_size,
    )
    .unwrap();

    // Convert mmap-backed weights to owned Vec<f32> for GPU
    let gpu_weights = GpuWeights {
        embed_tokens: mmap_weights.embed_tokens.to_f32_vec(),
        norm_weight: mmap_weights.norm_weight.data.to_vec(),
        layers: mmap_weights
            .layers
            .iter()
            .map(|l| GpuLayerWeights {
                q_proj_weight: l.q_proj_weight.data.to_vec(),
                k_proj_weight: l.k_proj_weight.data.to_vec(),
                v_proj_weight: l.v_proj_weight.data.to_vec(),
                o_proj_weight: l.o_proj_weight.data.to_vec(),
                q_norm_weight: l.q_norm_weight.data.to_vec(),
                k_norm_weight: l.k_norm_weight.data.to_vec(),
                input_layernorm_weight: l.input_layernorm_weight.data.to_vec(),
                gate_proj_weight: l.gate_proj_weight.data.to_vec(),
                up_proj_weight: l.up_proj_weight.data.to_vec(),
                down_proj_weight: l.down_proj_weight.data.to_vec(),
                post_attention_layernorm_weight: l.post_attention_layernorm_weight.data.to_vec(),
            })
            .collect(),
    };
    let weight_load_ms = t0.elapsed().as_millis();
    println!("  Weights copied in {weight_load_ms}ms\n");

    // Create GPU model state with conservative max_seq_len for benchmark
    let runtime = GpuRuntimeConfig {
        max_seq_len: 512,
        upload_embeddings_to_gpu: false,
    };

    println!("Initializing GPU model state (uploading weights to GPU)...");
    let t0 = Instant::now();
    let gpu_model = match GpuModelState::new(gpu_config.clone(), &gpu_weights, runtime) {
        Ok(m) => m,
        Err(GpuForwardError::NoAdapter) => {
            eprintln!("No GPU adapter found. Cannot run GPU benchmark.");
            drop(cpu_model);
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("Failed to initialize GPU: {e}");
            drop(cpu_model);
            std::process::exit(1);
        }
    };
    let gpu_init_ms = t0.elapsed().as_millis();
    println!("  GPU initialized in {gpu_init_ms}ms");
    println!(
        "  Buffers created: {}",
        gpu_model.user_buffer_creation_count()
    );
    println!();

    // Test texts
    let short = "hello world";
    let medium = "The Qwen3 embedding model uses a decoder-only transformer architecture with grouped query attention, rotary position embeddings, SwiGLU FFN, and RMS normalization for efficient multilingual text representation across 100+ languages.";
    let long_text = "The Qwen3 embedding model uses a decoder-only transformer architecture with grouped query attention and rotary position embeddings for efficient multilingual text representation. ".repeat(5);

    println!("--- Comparison: CPU and GPU forwards ---\n");
    println!(
        "{:>10}  {:>12}  {:>12}  {:>10}",
        "Text", "CPU (ms)", "GPU (ms)", "CosSim"
    );
    println!("{:-<52}", "");

    for (label, text) in [
        ("short", short),
        ("medium", medium),
        ("long", long_text.as_str()),
    ] {
        let n_cpu = match label {
            "short" => 10,
            "medium" => 5,
            _ => 3,
        };
        let (prepared, cpu_hidden, cpu_ms) = measure_cpu_case(&cpu_model, text, n_cpu).unwrap();
        let input_ids = prepared.token_ids();
        let seq_len = input_ids.len();

        // GPU benchmark
        let n_gpu = match label {
            "short" => 20,
            "medium" => 10,
            _ => 5,
        };
        let mut gpu_hidden = Vec::new();
        let measurement = measure_gpu_case(
            n_gpu,
            || gpu_model.forward(input_ids, seq_len),
            |hidden| gpu_hidden = hidden,
            || gpu_model.submit_count(),
        )
        .unwrap_or_else(|err| panic!("GPU warmup or measured forward failed: {err}"));
        let gpu_ms = measurement.legacy_mean_ms;

        // Extract last-token hidden state from GPU output for comparison.
        // GPU returns full [seq_len, hidden_size], we need the last token.
        let hidden_size = gpu_config.hidden_size;
        let last_tok_start = (seq_len - 1) * hidden_size;
        let gpu_last_hidden = if gpu_hidden.len() >= last_tok_start + hidden_size {
            &gpu_hidden[last_tok_start..last_tok_start + hidden_size]
        } else {
            &gpu_hidden[..hidden_size.min(gpu_hidden.len())]
        };

        // L2 normalize for cosine similarity
        let gpu_norm = l2_norm(gpu_last_hidden);
        let cpu_norm = l2_norm(&cpu_hidden);

        let cos_sim = if gpu_norm > 0.0 && cpu_norm > 0.0 {
            let min_len = gpu_last_hidden.len().min(cpu_hidden.len());
            let mut dot = 0.0f64;
            for i in 0..min_len {
                dot += gpu_last_hidden[i] as f64 * cpu_hidden[i] as f64;
            }
            dot / (gpu_norm * cpu_norm)
        } else {
            0.0
        };

        println!("{label:>10}  {cpu_ms:>10.1}ms  {gpu_ms:>10.1}ms  {cos_sim:>9.4}");
        print_gpu_case(label, seq_len, &measurement);
    }

    let prefix_input = cpu_model.tokenizer().tokenize(&long_text.repeat(4));
    run_token_prefix_cases(
        &gpu_model,
        &prefix_input.input_ids[..prefix_input.real_length],
    );

    println!("\n  Total GPU submits: {}", gpu_model.submit_count());
    println!(
        "  Total GPU buffers created: {}",
        gpu_model.user_buffer_creation_count()
    );
    println!("\nDone.");
}

fn l2_norm(v: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for &x in v {
        sum += (x as f64) * (x as f64);
    }
    sum.sqrt()
}

#[cfg(feature = "wgpu-gpu")]
fn run_gpu_only() {
    let home = std::env::var("HOME").unwrap();
    let model_dir = format!("{home}/.lattice/models/qwen3-embedding-0.6b");
    let dir = Path::new(&model_dir);

    if !dir.join("model.safetensors").exists() {
        eprintln!("Model not found at {model_dir}");
        std::process::exit(1);
    }

    #[cfg(target_os = "macos")]
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();

    println!("=== Qwen3-Embedding-0.6B GPU Benchmark (GPU only) ===\n");

    let cfg = lattice_inference::model::qwen::QwenConfig::qwen3_embedding_0_6b();
    let tokenizer = lattice_inference::load_tokenizer(dir).unwrap();
    let gpu_config = GpuQwen3Config {
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        num_hidden_layers: cfg.num_hidden_layers,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        intermediate_size: cfg.intermediate_size,
        max_position_embeddings: cfg.max_position_embeddings,
        rms_norm_eps: cfg.rms_norm_eps,
        rope_theta: cfg.rope_theta,
    };

    println!("Loading weights from safetensors for GPU upload...");
    let t0 = Instant::now();
    let gpu_weights = {
        let safetensors =
            lattice_inference::weights::SafetensorsFile::open(&dir.join("model.safetensors"))
                .unwrap();
        let mmap_weights = lattice_inference::model::qwen::weight_loading::load_weights(
            &safetensors,
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.intermediate_size,
        )
        .unwrap();
        GpuWeights {
            embed_tokens: mmap_weights.embed_tokens.to_f32_vec(),
            norm_weight: mmap_weights.norm_weight.data.to_vec(),
            layers: mmap_weights
                .layers
                .iter()
                .map(|l| GpuLayerWeights {
                    q_proj_weight: l.q_proj_weight.data.to_vec(),
                    k_proj_weight: l.k_proj_weight.data.to_vec(),
                    v_proj_weight: l.v_proj_weight.data.to_vec(),
                    o_proj_weight: l.o_proj_weight.data.to_vec(),
                    q_norm_weight: l.q_norm_weight.data.to_vec(),
                    k_norm_weight: l.k_norm_weight.data.to_vec(),
                    input_layernorm_weight: l.input_layernorm_weight.data.to_vec(),
                    gate_proj_weight: l.gate_proj_weight.data.to_vec(),
                    up_proj_weight: l.up_proj_weight.data.to_vec(),
                    down_proj_weight: l.down_proj_weight.data.to_vec(),
                    post_attention_layernorm_weight: l
                        .post_attention_layernorm_weight
                        .data
                        .to_vec(),
                })
                .collect(),
        }
    };
    println!("  Weights copied in {}ms\n", t0.elapsed().as_millis());

    let runtime = GpuRuntimeConfig {
        max_seq_len: 512,
        upload_embeddings_to_gpu: false,
    };

    println!("Initializing GPU model state (uploading weights to GPU)...");
    let t0 = Instant::now();
    let gpu_model = match GpuModelState::new(gpu_config, &gpu_weights, runtime) {
        Ok(m) => m,
        Err(GpuForwardError::NoAdapter) => {
            eprintln!("No GPU adapter found. Cannot run GPU benchmark.");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("Failed to initialize GPU: {e}");
            std::process::exit(1);
        }
    };
    drop(gpu_weights);
    println!("  GPU initialized in {}ms\n", t0.elapsed().as_millis());

    let short = "hello world";
    let medium = "The Qwen3 embedding model uses a decoder-only transformer architecture with grouped query attention, rotary position embeddings, SwiGLU FFN, and RMS normalization for efficient multilingual text representation across 100+ languages.";
    let long_text = "The Qwen3 embedding model uses a decoder-only transformer architecture with grouped query attention and rotary position embeddings for efficient multilingual text representation. ".repeat(5);

    println!("{:>10}  {:>12}  {:>8}", "Text", "GPU (ms)", "Tokens");
    println!("{:-<34}", "");

    for (label, text) in [
        ("short", short),
        ("medium", medium),
        ("long", long_text.as_str()),
    ] {
        let input = tokenizer.tokenize(text);
        let seq_len = input.real_length;
        let input_ids: Vec<u32> = input.input_ids[..seq_len].to_vec();

        let n_gpu = match label {
            "short" => 20,
            "medium" => 10,
            _ => 5,
        };
        let measurement = measure_gpu_case(
            n_gpu,
            || gpu_model.forward(&input_ids, seq_len),
            drop,
            || gpu_model.submit_count(),
        )
        .unwrap_or_else(|err| panic!("GPU warmup or measured forward failed: {err}"));
        let gpu_ms = measurement.legacy_mean_ms;

        println!("{label:>10}  {gpu_ms:>10.1}ms  {seq_len:>8}");
        print_gpu_case(label, seq_len, &measurement);
    }

    let prefix_input = tokenizer.tokenize(&long_text.repeat(4));
    run_token_prefix_cases(
        &gpu_model,
        &prefix_input.input_ids[..prefix_input.real_length],
    );

    println!("\n  Total GPU submits: {}", gpu_model.submit_count());
    println!("\nDone.");
}

#[cfg(all(test, feature = "wgpu-gpu"))]
mod tests {
    use super::measure_gpu_case;
    use std::cell::Cell;

    #[cfg(feature = "test-utils")]
    #[test]
    fn cpu_case_forwards_once_for_warmup_and_each_repeat() {
        use super::{QwenModel, measure_cpu_case};
        use lattice_model_qwen3_embedding::observe_cpu_forwards;
        use lattice_weights::test_fixtures::bert_namespace::{Tensor, safetensors_bytes};

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("config.json"),
            r#"{"vocab_size":6,"hidden_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":2,"intermediate_size":2,"max_position_embeddings":8}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("vocab.txt"),
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\n",
        )
        .unwrap();
        std::fs::write(root.join("inference_config.json"), r#"{"eos_token_id":1}"#).unwrap();
        let mut tensors = vec![
            Tensor::new("embed_tokens.weight", &[6, 2], [1.0, 2.0].repeat(6)),
            Tensor::new("norm.weight", &[2], vec![1.0, 1.0]),
        ];
        for (name, shape) in [
            ("self_attn.q_proj.weight", &[2, 2][..]),
            ("self_attn.k_proj.weight", &[2, 2][..]),
            ("self_attn.v_proj.weight", &[2, 2][..]),
            ("self_attn.o_proj.weight", &[2, 2][..]),
            ("self_attn.q_norm.weight", &[2][..]),
            ("self_attn.k_norm.weight", &[2][..]),
            ("input_layernorm.weight", &[2][..]),
            ("mlp.gate_proj.weight", &[2, 2][..]),
            ("mlp.up_proj.weight", &[2, 2][..]),
            ("mlp.down_proj.weight", &[2, 2][..]),
            ("post_attention_layernorm.weight", &[2][..]),
        ] {
            tensors.push(Tensor::new(
                &format!("layers.0.{name}"),
                shape,
                vec![0.5; shape.iter().product()],
            ));
        }
        std::fs::write(root.join("model.safetensors"), safetensors_bytes(&tensors)).unwrap();
        let cpu_model = QwenModel::load_cpu_fixture(root).unwrap();
        assert!(!cpu_model.has_gpu());
        let text = "a";
        let cached = cpu_model.encode(text).unwrap();
        assert_eq!(cpu_model.cache_size(), 1);
        for _ in 0..3 {
            let (uncached, forwards) =
                observe_cpu_forwards(|| cpu_model.encode_identified_uncached(text));
            let (output, backend) = uncached.unwrap();
            assert_eq!(forwards, 1);
            assert_eq!(output, cached);
            assert_eq!(
                backend,
                lattice_model_qwen3_embedding::QwenEmbeddingBackend::Cpu
            );
        }

        for repeats in [1, 3] {
            let (result, forwards) =
                observe_cpu_forwards(|| measure_cpu_case(&cpu_model, text, repeats));
            let (prepared, raw_row, _) = result.unwrap();
            assert_eq!(
                forwards,
                1 + repeats,
                "one warmup plus {repeats} timed forwards"
            );
            assert_eq!(prepared.token_ids().last(), Some(&1));
            assert_ne!(raw_row, cached, "the timed loop returns the raw CPU row");
        }
        let (output, forwards) = observe_cpu_forwards(|| cpu_model.encode(text).unwrap());
        assert_eq!(forwards, 0, "ordinary encode still hits the primed cache");
        assert_eq!(output, cached);
    }

    #[test]
    fn case_counts_only_submits_after_successful_warmup() {
        let submits = Cell::new(7u64);
        let measurement = measure_gpu_case(
            3,
            || {
                submits.set(submits.get() + 1);
                Ok::<_, &'static str>(())
            },
            drop,
            || submits.get(),
        )
        .unwrap();
        assert_eq!(measurement.successful_forwards, 3);
        assert_eq!(measurement.submits, 3);
        assert_eq!(submits.get(), 11);
    }

    #[test]
    fn consecutive_cases_measure_independent_submit_deltas() {
        let submits = Cell::new(12u64);
        for expected in [2usize, 4] {
            let measurement = measure_gpu_case(
                expected,
                || {
                    submits.set(submits.get() + 1);
                    Ok::<_, &'static str>(())
                },
                drop,
                || submits.get(),
            )
            .unwrap();
            assert_eq!(measurement.successful_forwards, expected);
            assert_eq!(measurement.submits, expected as u64);
        }
        assert_eq!(submits.get(), 20);
    }

    #[test]
    fn case_stops_without_measurement_when_warmup_fails() {
        let calls = Cell::new(0usize);
        let result = measure_gpu_case(
            3,
            || {
                calls.set(calls.get() + 1);
                if calls.get() == 1 {
                    Err("warmup failed")
                } else {
                    Ok(())
                }
            },
            drop,
            || 0,
        );
        assert_eq!(result.err(), Some("warmup failed"));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn case_does_not_report_success_when_a_measured_forward_fails() {
        let calls = Cell::new(0usize);
        let result = measure_gpu_case(
            3,
            || {
                calls.set(calls.get() + 1);
                if calls.get() == 3 {
                    Err("measured forward failed")
                } else {
                    Ok(())
                }
            },
            drop,
            || 0,
        );
        assert_eq!(result.err(), Some("measured forward failed"));
        assert_eq!(calls.get(), 3);
    }
}
