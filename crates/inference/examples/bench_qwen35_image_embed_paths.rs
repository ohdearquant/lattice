//! Time the Qwen3.5 pooled image embedding on the host path and the Metal path over the same
//! image.
//!
//! Usage:
//!   cargo run -p lattice-inference --release --features metal-gpu \
//!     --example bench_qwen35_image_embed_paths -- --model-dir <dir> --image <png-or-jpeg> \
//!     [--iters 20] [--warmup 2] [--prompt <text>] [--pooling mean|last] [--stages <n>]
//!   cargo run -p lattice-inference --release --example bench_qwen35_image_embed_paths -- \
//!     --model-dir <dir> --decoder <n> [--warmup 2] [--prompt <text>] [--new-tokens 20]
//!
//! The two arms are `embed_image_from_bytes_f16` and `embed_image_from_bytes_f16_metal`, the
//! functions behind `lattice-embed`'s `VisionEmbeddingModel::embed_image` and
//! `embed_image_metal`. On the Metal arm only the vision transformer runs on the GPU; image
//! decoding and preprocessing, the merger, the decoder prefill and the pooling stay on the
//! host, as they do on the host arm. Every timed call starts from the encoded image bytes.
//! The model directory is loaded the way `VisionEmbeddingModel::from_directory` loads it: one
//! decoder safetensors file that also holds the vision tensors, `config.json` and
//! `tokenizer.json`.
//!
//! Reported, as `@@q35img` lines on stdout: the load time, the first call on each arm before
//! any warmup, the median, minimum and maximum call time per arm, the host-over-Metal ratio
//! of the medians, and the cosine and the largest per-value difference between the two arms'
//! embeddings, with the index it falls at and the largest magnitude in the host arm's vector
//! for scale. Both comparisons read each arm's first timed call. After warmup the two arms
//! alternate call by call, and the arm that goes first alternates between repetitions.
//!
//! With `--stages <n>` the run times the pipeline stage by stage instead, over `n` repetitions
//! after the warmup: image preprocessing, the vision transformer on the host and (on a Metal
//! build) on the GPU, alternating which goes first, the merger, assembling the decoder input,
//! and the decoder prefill with pooling. It prints the image grid, the number of image tokens
//! and the decoder sequence length, one `@@q35img stage=` line per stage, and the sum of the
//! stage medians for the host path and for the Metal path.
//!
//! With `--decoder <n>` no image is read: the run times the decoder on text alone, over `n`
//! repetitions after the warmup. Each repetition calls `embed_text_vlm_f16` (the text half of
//! `VisionEmbeddingModel`, pooled as `--pooling` says) and then `generate_f16` with greedy
//! sampling for up to `--new-tokens` tokens, both on the host. It prints the prompt length, one
//! `@@q35img stage=` line for each of the two calls, and the generated token count with a
//! checksum of the generated ids, so two builds can be checked to have produced the same
//! tokens. A repetition that generates different ids from the first one stops the run.
//!
//! With `--profile <n>` no image is read either: the run splits the decoder's per-token cost
//! into its weight matmuls and everything else, over `n` repetitions after the warmup. Each
//! repetition times the text-only decoder prefill with pooling over `--profile-seq` tokens
//! (default 198, the decoder length of a 448x448 image with an empty prompt), then one pass
//! over every f16 projection weight of every layer with one input row, as one decoded token
//! reads them, and one pass with `--profile-seq` rows, as a batched prefill would. The two
//! passes alternate which goes first. It prints a `@@q35img stage=` line for the prefill and
//! for each pass, total and per layer kind, then the prefill time per token beside the
//! one-row and the many-row matmul totals. Those three are measured, not derived: a prefill
//! that already batches its projections makes any per-token subtraction of the one-row pass
//! meaningless, so the line prints no such difference.
//!
//! On macOS with the `metal-gpu` feature the run holds the machine GPU lock throughout, both
//! arms included. Without it only the host arm runs. The run certifies nothing about the
//! machine being quiet; the caller supplies that.

use lattice_arch::generation::GenerateConfig;
use lattice_arch::qwen35_config::Qwen35Config;
use lattice_compute::forward::cpu::f16_matmul::matmul_bt_f16;
use lattice_compute::rope::RopeTable;
use lattice_model_qwen35::forward::cpu_f16::{
    PoolingStrategy, embed_image_f16, embed_text_vlm_f16, generate_f16,
};
use lattice_model_qwen35::vision::checkpoint::{
    Qwen35VisionWeights, load_qwen35_vision_weights_from_safetensors,
    open_qwen35_single_decoder_safetensors,
};
use lattice_model_qwen35::vision::multimodal::Qwen35VisionRequest;
use lattice_model_qwen35::vision::pooled_embed::embed_image_from_bytes_f16;
use lattice_model_qwen35::vision::qwen35_merger::qwen35_merger_forward;
use lattice_model_qwen35::vision::qwen35_vit::{
    GridThw, preprocess_qwen35_image, qwen35_vit_forward,
};
use lattice_model_qwen35::weights::f16_weights::{F16ModelWeights, load_f16_weights};
use lattice_tokenizer::bpe::BpeTokenizer;
use lattice_tokenizer::common::Tokenizer;
use lattice_weights::f16_weights::{F16AttentionWeights, F16FeedForwardWeights};
use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};

type BoxError = Box<dyn Error>;

struct Args {
    model_dir: PathBuf,
    image: Option<PathBuf>,
    iters: usize,
    warmup: usize,
    prompt: String,
    last_token: bool,
    stages: usize,
    decoder: usize,
    new_tokens: usize,
    profile: usize,
    profile_seq: usize,
}

const DECODER_PROMPT: &str = "A lighthouse keeper on a remote island kept a careful log of \
     every ship that passed, the weather each morning, and the birds that rested on the rocks. \
     Over thirty years the log grew into a record of the coast that scientists still read.";

struct Loaded {
    weights: F16ModelWeights,
    config: Qwen35Config,
    vision_weights: Qwen35VisionWeights,
    tokenizer: BpeTokenizer,
}

type Arm<'a> = dyn FnMut() -> Result<Vec<f32>, BoxError> + 'a;

fn parse_count(flag: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|e| format!("bad {flag} {value:?}: {e}"))
}

fn parse_args() -> Result<Args, String> {
    let mut model_dir = None;
    let mut image = None;
    let mut iters = 20;
    let mut warmup = 2;
    let mut prompt = String::new();
    let mut last_token = false;
    let mut stages = 0;
    let mut decoder = 0;
    let mut new_tokens = 20;
    let mut profile = 0;
    let mut profile_seq = 198;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(value)),
            "--image" => image = Some(PathBuf::from(value)),
            "--iters" => iters = parse_count(&flag, &value)?,
            "--warmup" => warmup = parse_count(&flag, &value)?,
            "--prompt" => prompt = value,
            "--stages" => stages = parse_count(&flag, &value)?,
            "--decoder" => decoder = parse_count(&flag, &value)?,
            "--new-tokens" => new_tokens = parse_count(&flag, &value)?,
            "--profile" => profile = parse_count(&flag, &value)?,
            "--profile-seq" => profile_seq = parse_count(&flag, &value)?,
            "--pooling" => {
                last_token = match value.as_str() {
                    "mean" => false,
                    "last" => true,
                    other => return Err(format!("--pooling takes mean or last, not {other:?}")),
                }
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if iters == 0 {
        return Err("--iters must be at least 1".to_string());
    }
    if decoder == 0 && profile == 0 && image.is_none() {
        return Err("--image is required unless --decoder or --profile is given".to_string());
    }
    if decoder > 0 && new_tokens == 0 {
        return Err("--new-tokens must be at least 1".to_string());
    }
    if profile > 0 && profile_seq == 0 {
        return Err("--profile-seq must be at least 1".to_string());
    }
    Ok(Args {
        model_dir: model_dir.ok_or("--model-dir is required")?,
        image,
        iters,
        warmup,
        prompt,
        last_token,
        stages,
        decoder,
        new_tokens,
        profile,
        profile_seq,
    })
}

fn pooling(args: &Args) -> PoolingStrategy {
    if args.last_token {
        PoolingStrategy::LastToken
    } else {
        PoolingStrategy::MeanVisualTokens
    }
}

fn load(args: &Args) -> Result<Loaded, BoxError> {
    let config = Qwen35Config::from_model_dir(&args.model_dir)?;
    let vision_cfg = config
        .vision_config
        .clone()
        .ok_or("the checkpoint has no vision_config")?;
    let tokenizer = BpeTokenizer::from_tokenizer_json(&args.model_dir.join("tokenizer.json"))?;
    let window = config.max_position_embeddings.min(8192);
    let tokenizer = if tokenizer.max_seq_len() < window {
        tokenizer.with_max_seq_len(window)
    } else {
        tokenizer
    };
    let (mut reader, path) = open_qwen35_single_decoder_safetensors(&args.model_dir)?;
    let vision_weights =
        load_qwen35_vision_weights_from_safetensors(&mut reader, &path, &vision_cfg)?;
    let weights = load_f16_weights(&reader, &config)?;
    Ok(Loaded {
        weights,
        config,
        vision_weights,
        tokenizer,
    })
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn timed(arm: &mut Arm<'_>) -> Result<(f64, Vec<f32>), BoxError> {
    let start = Instant::now();
    let out = arm()?;
    Ok((ms(start.elapsed()), out))
}

fn cosine(a: &[f32], b: &[f32]) -> Result<f64, BoxError> {
    if a.len() != b.len() {
        return Err(format!("arms returned widths {} and {}", a.len(), b.len()).into());
    }
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| f64::from(*p) * f64::from(*q))
        .sum();
    let na = a.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|q| f64::from(*q).powi(2)).sum::<f64>().sqrt();
    Ok(dot / (na * nb))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    a.iter()
        .zip(b)
        .map(|(p, q)| (p - q).abs())
        .enumerate()
        .fold((0.0f32, 0), |(best, at), (index, d)| {
            if best.is_nan() || !(d.is_nan() || d > best) {
                (best, at)
            } else {
                (d, index)
            }
        })
}

fn summarize(arm: &str, mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    let len = times.len();
    let median = if len % 2 == 1 {
        times[len / 2]
    } else {
        (times[len / 2 - 1] + times[len / 2]) / 2.0
    };
    println!(
        "@@q35img case=image arm={arm} calls={len} median_ms={median:.3} min_ms={:.3} \
         max_ms={:.3}",
        times[0],
        times[len - 1]
    );
    median
}

fn measure(arms: &mut [(&str, &mut Arm<'_>)], args: &Args) -> Result<(), BoxError> {
    for (name, arm) in arms.iter_mut() {
        let (t, _) = timed(&mut **arm)?;
        println!("@@q35img cold arm={name} case=image first_call_ms={t:.3}");
    }
    for (_, arm) in arms.iter_mut() {
        for _ in 0..args.warmup {
            (*arm)()?;
        }
    }
    let count = arms.len();
    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(args.iters); count];
    let mut first: Vec<Option<Vec<f32>>> = vec![None; count];
    for rep in 0..args.iters {
        for step in 0..count {
            let index = if rep % 2 == 0 { step } else { count - 1 - step };
            let (t, out) = timed(&mut *arms[index].1)?;
            times[index].push(t);
            if first[index].is_none() {
                first[index] = Some(out);
            }
        }
    }
    let mut medians = Vec::with_capacity(count);
    for (index, (name, _)) in arms.iter().enumerate() {
        medians.push(summarize(name, std::mem::take(&mut times[index])));
    }
    if let (Some(Some(a)), Some(Some(b))) = (first.first(), first.get(1)) {
        let cos = cosine(a, b)?;
        let (diff, at) = max_abs_diff(a, b);
        let scale = a.iter().fold(0.0f32, |m, v| {
            if v.is_nan() || v.abs() > m {
                v.abs()
            } else {
                m
            }
        });
        println!(
            "@@q35img compare case=image {}_over_{}={:.3} cosine={cos:.6} \
             max_abs_diff={diff:.6e} at_index={at} max_abs_value={scale:.6e}",
            arms[0].0,
            arms[1].0,
            medians[0] / medians[1],
        );
    }
    for (index, (name, _)) in arms.iter().enumerate() {
        if let Some(Some(values)) = first.get(index) {
            print_head(&format!("case=image arm={name}"), values);
        }
    }
    Ok(())
}

fn print_head(label: &str, values: &[f32]) {
    let head: Vec<String> = values
        .iter()
        .take(16)
        .map(|v| format!("{v:+.6e}"))
        .collect();
    println!(
        "@@q35img head {label} dim={} values={}",
        values.len(),
        head.join(",")
    );
}

fn main() -> Result<(), BoxError> {
    let args = parse_args()?;
    let bytes = match &args.image {
        Some(path) if args.decoder == 0 && args.profile == 0 => std::fs::read(path)?,
        _ => Vec::new(),
    };
    let start = Instant::now();
    let loaded = load(&args)?;
    println!("@@q35img load model_ms={:.1}", ms(start.elapsed()));
    if args.profile > 0 {
        return run_profile(&args, &loaded);
    }
    if args.decoder > 0 {
        return run_decoder(&args, &loaded);
    }
    if args.stages > 0 {
        return run_stages(&args, &loaded, &bytes);
    }
    run(&args, &loaded, &bytes)
}

fn host_call(args: &Args, loaded: &Loaded, bytes: &[u8]) -> Result<Vec<f32>, BoxError> {
    Ok(embed_image_from_bytes_f16(
        &loaded.weights,
        &loaded.config,
        &loaded.vision_weights,
        &loaded.tokenizer,
        bytes,
        &args.prompt,
        pooling(args),
    )?)
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run(args: &Args, loaded: &Loaded, bytes: &[u8]) -> Result<(), BoxError> {
    use lattice_model_qwen35::vision::pooled_embed::embed_image_from_bytes_f16_metal;
    let _gpu = lattice_inference::measurement::gpu_test_lock();
    let mut host = || host_call(args, loaded, bytes);
    let mut metal = || -> Result<Vec<f32>, BoxError> {
        Ok(embed_image_from_bytes_f16_metal(
            &loaded.weights,
            &loaded.config,
            &loaded.vision_weights,
            &loaded.tokenizer,
            bytes,
            &args.prompt,
            pooling(args),
        )?)
    };
    let host_arm: &mut Arm<'_> = &mut host;
    let metal_arm: &mut Arm<'_> = &mut metal;
    measure(&mut [("cpu", host_arm), ("metal", metal_arm)], args)
}

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn run(args: &Args, loaded: &Loaded, bytes: &[u8]) -> Result<(), BoxError> {
    println!("@@q35img note metal arm absent: this build is not macOS with the metal-gpu feature");
    let mut host = || host_call(args, loaded, bytes);
    let host_arm: &mut Arm<'_> = &mut host;
    measure(&mut [("cpu", host_arm)], args)
}

type VitArm<'a> = dyn FnMut(&[f32], GridThw) -> Result<Option<f64>, BoxError> + 'a;

const STAGES: [&str; 6] = [
    "preprocess",
    "vit_cpu",
    "vit_metal",
    "merger",
    "scaffold",
    "decoder_prefill_pool",
];

fn stage_summary(name: &str, mut times: Vec<f64>) -> Option<f64> {
    if times.is_empty() {
        return None;
    }
    times.sort_by(f64::total_cmp);
    let len = times.len();
    let median = if len % 2 == 1 {
        times[len / 2]
    } else {
        (times[len / 2 - 1] + times[len / 2]) / 2.0
    };
    println!(
        "@@q35img stage={name} calls={len} median_ms={median:.3} min_ms={:.3} max_ms={:.3}",
        times[0],
        times[len - 1]
    );
    Some(median)
}

fn measure_stages(
    args: &Args,
    loaded: &Loaded,
    bytes: &[u8],
    vit_metal: &mut VitArm<'_>,
) -> Result<(), BoxError> {
    let config = &loaded.config;
    let vision_cfg = config
        .vision_config
        .as_ref()
        .ok_or("the checkpoint has no vision_config")?;
    let image_token_id = config
        .image_token_id
        .ok_or("the checkpoint has no image_token_id")?;
    let vision_start = config
        .vision_start_token_id
        .ok_or("the checkpoint has no vision_start_token_id")?;
    let vision_end = config
        .vision_end_token_id
        .ok_or("the checkpoint has no vision_end_token_id")?;
    let merge_sq = vision_cfg.spatial_merge_size * vision_cfg.spatial_merge_size;
    if merge_sq == 0 {
        return Err("the checkpoint's spatial_merge_size is zero".into());
    }
    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(args.stages); STAGES.len()];
    let mut shape = None;
    for rep in 0..args.warmup + args.stages {
        let mut row: [Option<f64>; 6] = [None; 6];
        let start = Instant::now();
        let (pixel_values, grid) = preprocess_qwen35_image(bytes, vision_cfg)
            .map_err(|e| format!("image preprocessing failed: {e}"))?;
        row[0] = Some(ms(start.elapsed()));
        let vit_cpu = || -> Result<(f64, Vec<f32>), BoxError> {
            let start = Instant::now();
            let out = qwen35_vit_forward(&loaded.vision_weights, vision_cfg, &pixel_values, grid)
                .map_err(|e| format!("ViT forward failed: {e}"))?;
            Ok((ms(start.elapsed()), out))
        };
        let (cpu_ms, pre_merger, metal_ms) = if rep % 2 == 0 {
            let (t, out) = vit_cpu()?;
            (t, out, vit_metal(&pixel_values, grid)?)
        } else {
            let metal = vit_metal(&pixel_values, grid)?;
            let (t, out) = vit_cpu()?;
            (t, out, metal)
        };
        row[1] = Some(cpu_ms);
        row[2] = metal_ms;
        let start = Instant::now();
        let post_merger =
            qwen35_merger_forward(&loaded.vision_weights.merger, vision_cfg, &pre_merger)
                .map_err(|e| format!("merger forward failed: {e}"))?;
        row[3] = Some(ms(start.elapsed()));
        let start = Instant::now();
        let num_pads = grid.num_patches() / merge_sq;
        let text = loaded.tokenizer.tokenize(&args.prompt);
        let mut input_ids = Vec::with_capacity(2 + num_pads + text.real_length);
        input_ids.push(vision_start);
        input_ids.extend(std::iter::repeat_n(image_token_id, num_pads));
        input_ids.push(vision_end);
        input_ids.extend_from_slice(&text.input_ids[..text.real_length]);
        let seq_len = input_ids.len();
        let request = Qwen35VisionRequest {
            input_ids,
            image_grids: vec![grid],
            post_merger_rows: post_merger,
            image_token_id,
            spatial_merge_size: vision_cfg.spatial_merge_size,
            decoder_hidden_size: config.hidden_size,
        };
        row[4] = Some(ms(start.elapsed()));
        let start = Instant::now();
        embed_image_f16(&loaded.weights, config, &request, pooling(args))?;
        row[5] = Some(ms(start.elapsed()));
        shape = Some((grid, num_pads, seq_len));
        if rep >= args.warmup {
            for (slot, value) in times.iter_mut().zip(row) {
                if let Some(v) = value {
                    slot.push(v);
                }
            }
        }
    }
    if let Some((grid, num_pads, seq_len)) = shape {
        println!(
            "@@q35img shape grid={grid:?} patches={} image_tokens={num_pads} \
             decoder_seq_len={seq_len}",
            grid.num_patches()
        );
    }
    let medians: Vec<Option<f64>> = STAGES
        .iter()
        .zip(times)
        .map(|(name, t)| stage_summary(name, t))
        .collect();
    let host_total: f64 = [0, 1, 3, 4, 5].iter().filter_map(|&i| medians[i]).sum();
    println!("@@q35img stage_total path=cpu median_sum_ms={host_total:.3}");
    if medians[2].is_some() {
        let metal_total: f64 = [0, 2, 3, 4, 5].iter().filter_map(|&i| medians[i]).sum();
        println!("@@q35img stage_total path=metal median_sum_ms={metal_total:.3}");
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run_stages(args: &Args, loaded: &Loaded, bytes: &[u8]) -> Result<(), BoxError> {
    use lattice_model_qwen35::vision::qwen35_vit_metal::qwen35_vit_forward_metal;
    let _gpu = lattice_inference::measurement::gpu_test_lock();
    let vision_cfg = loaded
        .config
        .vision_config
        .as_ref()
        .ok_or("the checkpoint has no vision_config")?;
    let mut vit_metal = |pixel_values: &[f32], grid: GridThw| -> Result<Option<f64>, BoxError> {
        let start = Instant::now();
        qwen35_vit_forward_metal(&loaded.vision_weights, vision_cfg, pixel_values, grid)
            .map_err(|e| format!("Metal ViT forward failed: {e}"))?;
        Ok(Some(ms(start.elapsed())))
    };
    measure_stages(args, loaded, bytes, &mut vit_metal)
}

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn run_stages(args: &Args, loaded: &Loaded, bytes: &[u8]) -> Result<(), BoxError> {
    println!(
        "@@q35img note vit_metal stage absent: this build is not macOS with the metal-gpu feature"
    );
    let mut vit_metal = |_: &[f32], _: GridThw| -> Result<Option<f64>, BoxError> { Ok(None) };
    measure_stages(args, loaded, bytes, &mut vit_metal)
}

const LAYER_KINDS: [&str; 3] = ["full_attention", "linear_attention", "ffn"];

struct ProfiledMatrix<'a> {
    kind: usize,
    weight: &'a [u16],
    k: usize,
    n: usize,
}

fn profiled_matrix<'a>(
    kind: usize,
    weight: &'a [u16],
    hidden: usize,
    reads_hidden: bool,
) -> Result<ProfiledMatrix<'a>, BoxError> {
    if hidden == 0 || !weight.len().is_multiple_of(hidden) {
        return Err(format!(
            "a weight of {} values is not a multiple of the hidden size {hidden}",
            weight.len()
        )
        .into());
    }
    let other = weight.len() / hidden;
    let (k, n) = if reads_hidden {
        (hidden, other)
    } else {
        (other, hidden)
    };
    Ok(ProfiledMatrix { kind, weight, k, n })
}

fn profiled_matrices(loaded: &Loaded) -> Result<(Vec<ProfiledMatrix<'_>>, usize), BoxError> {
    let hidden = loaded.config.hidden_size;
    let mut out = Vec::new();
    let mut moe_layers = 0;
    for (attention, common) in &loaded.weights.layers {
        match attention {
            F16AttentionWeights::Full(w) => {
                out.push(profiled_matrix(0, &w.q_proj, hidden, true)?);
                out.push(profiled_matrix(0, &w.k_proj, hidden, true)?);
                out.push(profiled_matrix(0, &w.v_proj, hidden, true)?);
                out.push(profiled_matrix(0, &w.o_proj, hidden, false)?);
            }
            F16AttentionWeights::Linear(w) => {
                out.push(profiled_matrix(1, &w.in_proj_qkv, hidden, true)?);
                out.push(profiled_matrix(1, &w.in_proj_z, hidden, true)?);
                out.push(profiled_matrix(1, &w.in_proj_b, hidden, true)?);
                out.push(profiled_matrix(1, &w.in_proj_a, hidden, true)?);
                out.push(profiled_matrix(1, &w.out_proj, hidden, false)?);
            }
        }
        match &common.ffn {
            F16FeedForwardWeights::Dense {
                gate_proj,
                up_proj,
                down_proj,
                ..
            } => {
                out.push(profiled_matrix(2, gate_proj, hidden, true)?);
                out.push(profiled_matrix(2, up_proj, hidden, true)?);
                out.push(profiled_matrix(2, down_proj, hidden, false)?);
            }
            F16FeedForwardWeights::Moe(_) => moe_layers += 1,
        }
    }
    Ok((out, moe_layers))
}

fn matmul_pass(
    matrices: &[ProfiledMatrix<'_>],
    rows: usize,
    input: &[f32],
    output: &mut [f32],
) -> [f64; 3] {
    let mut per_kind = [0.0f64; 3];
    for m in matrices {
        let start = Instant::now();
        matmul_bt_f16(
            &input[..rows * m.k],
            m.weight,
            &mut output[..rows * m.n],
            rows,
            m.k,
            m.n,
        );
        per_kind[m.kind] += ms(start.elapsed());
    }
    per_kind
}

fn run_profile(args: &Args, loaded: &Loaded) -> Result<(), BoxError> {
    let config = &loaded.config;
    let seq = args.profile_seq;
    let (matrices, moe_layers) = profiled_matrices(loaded)?;
    if matrices.is_empty() {
        return Err("the checkpoint has no dense f16 projection weights to profile".into());
    }
    let text = loaded.tokenizer.tokenize(DECODER_PROMPT);
    let base_ids = &text.input_ids[..text.real_length];
    if base_ids.is_empty() {
        return Err("the profile prompt tokenized to nothing".into());
    }
    let request = Qwen35VisionRequest {
        input_ids: base_ids.iter().copied().cycle().take(seq).collect(),
        image_grids: vec![],
        post_merger_rows: vec![],
        image_token_id: config.image_token_id.unwrap_or(u32::MAX),
        spatial_merge_size: config
            .vision_config
            .as_ref()
            .map(|v| v.spatial_merge_size)
            .unwrap_or(2),
        decoder_hidden_size: config.hidden_size,
    };
    let max_k = matrices.iter().map(|m| m.k).max().unwrap_or(0);
    let max_n = matrices.iter().map(|m| m.n).max().unwrap_or(0);
    let input: Vec<f32> = (0..seq * max_k)
        .map(|i| ((i % 61) as f32 - 30.0) * 1e-2)
        .collect();
    let mut output = vec![0.0f32; seq * max_n];
    println!(
        "@@q35img profile seq_len={seq} matrices={} moe_layers_skipped={moe_layers}",
        matrices.len()
    );
    let mut prefill = Vec::with_capacity(args.profile);
    let mut one_row: Vec<[f64; 3]> = Vec::with_capacity(args.profile);
    let mut batched: Vec<[f64; 3]> = Vec::with_capacity(args.profile);
    for rep in 0..args.warmup + args.profile {
        let start = Instant::now();
        embed_image_f16(
            &loaded.weights,
            config,
            &request,
            PoolingStrategy::MeanVisualTokens,
        )?;
        let prefill_ms = ms(start.elapsed());
        let (single, batch) = if rep % 2 == 0 {
            let single = matmul_pass(&matrices, 1, &input, &mut output);
            (single, matmul_pass(&matrices, seq, &input, &mut output))
        } else {
            let batch = matmul_pass(&matrices, seq, &input, &mut output);
            (matmul_pass(&matrices, 1, &input, &mut output), batch)
        };
        if rep >= args.warmup {
            prefill.push(prefill_ms);
            one_row.push(single);
            batched.push(batch);
        }
    }
    let prefill_median = stage_summary("prefill_pool_text", prefill).unwrap_or(0.0);
    let mut medians = [0.0f64; 2];
    for (slot, (label, passes)) in [("matmul_1row", &one_row), ("matmul_seqrows", &batched)]
        .into_iter()
        .enumerate()
    {
        for (kind, name) in LAYER_KINDS.iter().enumerate() {
            stage_summary(
                &format!("{label}_{name}"),
                passes.iter().map(|p| p[kind]).collect(),
            );
        }
        medians[slot] = stage_summary(
            &format!("{label}_total"),
            passes.iter().map(|p| p.iter().sum::<f64>()).collect(),
        )
        .unwrap_or(0.0);
    }
    let per_token = prefill_median / seq as f64;
    println!(
        "@@q35img profile per_token_prefill_ms={per_token:.3} per_token_matmul_ms={:.3} \
         batched_matmul_ms={:.3}",
        medians[0], medians[1]
    );
    Ok(())
}

fn id_checksum(ids: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in ids.iter().flat_map(|id| id.to_le_bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[allow(clippy::field_reassign_with_default)]
fn run_decoder(args: &Args, loaded: &Loaded) -> Result<(), BoxError> {
    let text = if args.prompt.is_empty() {
        DECODER_PROMPT
    } else {
        args.prompt.as_str()
    };
    let config = &loaded.config;
    let rope = RopeTable::new(
        config.rope_dim(),
        config.max_position_embeddings.min(8192),
        config.rope_theta,
    );
    let mut gen_cfg = GenerateConfig::default();
    gen_cfg.max_new_tokens = args.new_tokens;
    gen_cfg.temperature = 0.0;
    gen_cfg.top_k = 1;
    gen_cfg.seed = Some(42);
    let prompt_tokens = loaded.tokenizer.tokenize(text).real_length;
    println!(
        "@@q35img decoder prompt_tokens={prompt_tokens} max_new_tokens={}",
        args.new_tokens
    );
    let mut embed_times = Vec::with_capacity(args.decoder);
    let mut generate_times = Vec::with_capacity(args.decoder);
    let mut first_ids: Option<Vec<u32>> = None;
    let mut embedding = Vec::new();
    for rep in 0..args.warmup + args.decoder {
        let start = Instant::now();
        embedding = embed_text_vlm_f16(
            &loaded.weights,
            config,
            &loaded.tokenizer,
            text,
            pooling(args),
        )?;
        let embed_ms = ms(start.elapsed());
        let start = Instant::now();
        let out = generate_f16(
            &loaded.weights,
            config,
            &loaded.tokenizer,
            &rope,
            text,
            &gen_cfg,
        )?;
        let generate_ms = ms(start.elapsed());
        match &first_ids {
            None => first_ids = Some(out.token_ids),
            Some(ids) if *ids != out.token_ids => {
                return Err(format!("repetition {rep} generated different token ids").into());
            }
            Some(_) => {}
        }
        if rep >= args.warmup {
            embed_times.push(embed_ms);
            generate_times.push(generate_ms);
        }
    }
    stage_summary("text_embed", embed_times);
    stage_summary("generate", generate_times);
    print_head("case=text_embed", &embedding);
    let ids = first_ids.unwrap_or_default();
    println!(
        "@@q35img generated tokens={} ids_checksum={:016x}",
        ids.len(),
        id_checksum(&ids)
    );
    Ok(())
}
