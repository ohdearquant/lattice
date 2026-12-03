//! Timing of the f16 prompt prefill on a mixture-of-experts model at the
//! layer geometry of Qwen3.6-35B-A3B (hidden 2048, 256 routed experts, top 8,
//! expert width 512, one shared expert of width 512), cut to four layers (three
//! GatedDeltaNet, one full attention) and filled with seeded random weights,
//! because the whole checkpoint is about 70 GB at f16.
//!
//! Run with:
//!
//! `cargo test --release --locked -p lattice-model-qwen35 --features f16 --lib bench_moe_prefill_grouping -- --ignored --nocapture --test-threads=1`
//!
//! The run prints the resident weight size before it allocates and refuses a
//! size above [`MAX_RESIDENT_BYTES`]. Each `@@moeprefill` line then belongs to
//! one arm. The even arm uses the router as drawn; the skewed arm scales the
//! router rows of every tenth expert so that a tenth of the experts take most
//! of the routed slots. For each arm it prints the prefill wall time over the
//! timed runs, the routing of each chunk in each layer (how many distinct
//! experts the chunk's tokens reach, the most tokens routed to one expert, and
//! the share of routed slots taken by the most used tenth of the experts), and
//! the largest difference between the chunked hidden states and a prefill one
//! position at a time.
//!
//! Parity rule, fixed before the 512-token run and not changed after it. Base
//! and head are separate builds, so the base run saves each arm's chunked
//! hidden states with `MOE_PREFILL_SAVE_DIR=<dir>` and every later run reads
//! them with `MOE_PREFILL_COMPARE_DIR=<dir>`; in ABBA order the first base run
//! saves, and head, head and the second base run compare. A run compares its
//! chunked hidden states against base's at the same chunk size. Each arm also
//! prints a noise floor: the build's prefill in chunks of 16 against the same
//! prefill in chunks of 32 on the same input, which is what rounding alone does
//! between two batchings of the same code. The comparison uses base's floor.
//!
//! - Within `1e-5 * scale` of base: PASS.
//! - Above that and within twice base's floor: UNDECIDED at this size,
//!   reported with its numbers, neither a pass nor a fail.
//! - Above both: FAIL.
//!
//! The drift against a prefill one position at a time is printed as
//! information and decides nothing: at the small geometry of the test below
//! (4 layers, 40 positions, chunks of 16) base on macOS already measured
//! 4.27e-5 against a bound of 3.86e-5 in the even arm and 2.57e-5 against
//! 3.90e-5 in the skewed arm.

use super::super::batch_prefill::{PREFILL_CHUNK_TOKENS, PrefillToken, prefill_hidden_f16};
use super::super::moe_route_probe;
use crate::attention::gdn::{GatedDeltaNetState, qwen35_gdn_geometry};
use crate::model::qwen35::KvCache;
use crate::weights::f16_weights::{
    F16, F16AttentionWeights, F16CommonLayerWeights, F16FeedForwardWeights,
    F16FullAttentionLayerWeights, F16GatedDeltaNetWeights, F16ModelWeights, F16MoeLayerWeights,
    F16MoeRouter, F16RoutedExperts, F16SharedExpert, f16_to_f32_slice, f32_to_f16_slice,
};
use lattice_arch::qwen35_config::{LayerType, Qwen35Config, compute_layer_types};
use lattice_compute::rope::RopeTable;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Largest resident weight set the bench allocates: half of the 16 GB of
/// unified memory on the machine it is measured on.
const MAX_RESIDENT_BYTES: usize = 8 << 30;

/// In the skewed arm the router row of every `SKEW_EVERY`-th expert is
/// multiplied by `SKEW_FACTOR`.
const SKEW_EVERY: usize = 10;
const SKEW_FACTOR: f32 = 4.0;

/// The two chunk sizes whose difference is the rounding noise floor.
const FLOOR_CHUNKS: (usize, usize) = (16, 32);

/// Where the base run's chunked hidden states are kept for the later runs.
enum Reference {
    None,
    Save(PathBuf),
    Compare(PathBuf),
}

fn reference_from_env() -> Reference {
    match (
        std::env::var_os("MOE_PREFILL_SAVE_DIR"),
        std::env::var_os("MOE_PREFILL_COMPARE_DIR"),
    ) {
        (Some(_), Some(_)) => {
            panic!("set MOE_PREFILL_SAVE_DIR or MOE_PREFILL_COMPARE_DIR, not both")
        }
        (Some(dir), None) => Reference::Save(dir.into()),
        (None, Some(dir)) => Reference::Compare(dir.into()),
        (None, None) => Reference::None,
    }
}

/// A non-finite difference, scale or floor is a FAIL: the comparisons below
/// are all false for NaN and would otherwise fall through to a later arm.
fn verdict(diff: f32, scale: f32, floor: f32) -> &'static str {
    if !(diff.is_finite() && scale.is_finite() && floor.is_finite()) {
        "FAIL"
    } else if diff <= 1e-5 * scale {
        "PASS"
    } else if diff <= 2.0 * floor {
        "UNDECIDED"
    } else {
        "FAIL"
    }
}

fn hidden_path(dir: &Path, arm: &str, chunk_tokens: usize) -> PathBuf {
    dir.join(format!("{arm}-chunk{chunk_tokens}.f32"))
}

fn floor_path(dir: &Path, arm: &str) -> PathBuf {
    dir.join(format!("{arm}-floor.txt"))
}

/// The largest of `values`, or NaN if any value is NaN. `f32::max` returns
/// the other operand when one is NaN, so a plain fold would drop it.
fn max_or_nan(values: impl Iterator<Item = f32>) -> f32 {
    values.fold(0.0f32, |m, v| if v.is_nan() || v > m { v } else { m })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared hidden states have one length");
    max_or_nan(a.iter().zip(b).map(|(x, y)| (x - y).abs()))
}

fn max_abs(values: &[f32]) -> f32 {
    max_or_nan(values.iter().map(|v| v.abs()))
}

struct Workload {
    cfg: Qwen35Config,
    prompt_len: usize,
    chunk_tokens: usize,
    warmup: usize,
    runs: usize,
}

struct ArmResult {
    max_abs_diff: f32,
    scale: f32,
    median_top_share: f64,
    floor: f32,
    against_base: Option<&'static str>,
}

fn moe_config(
    mut cfg: Qwen35Config,
    layers: usize,
    vocab: usize,
    max_positions: usize,
) -> Qwen35Config {
    cfg.num_hidden_layers = layers;
    cfg.layer_types = compute_layer_types(layers, cfg.full_attention_interval);
    cfg.layer_mask = vec![true; layers];
    cfg.vocab_size = vocab;
    cfg.max_position_embeddings = max_positions;
    cfg.mtp_num_hidden_layers = 0;
    cfg
}

fn production_workload() -> Workload {
    Workload {
        cfg: moe_config(Qwen35Config::qwen36_35b_a3b(), 4, 1024, 1024),
        prompt_len: 512,
        chunk_tokens: PREFILL_CHUNK_TOKENS,
        warmup: 2,
        runs: 7,
    }
}

fn toy_workload() -> Workload {
    let mut cfg = Qwen35Config::qwen36_35b_a3b();
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 32;
    cfg.linear_num_key_heads = 2;
    cfg.linear_num_value_heads = Some(4);
    cfg.linear_key_head_dim = 16;
    cfg.linear_value_head_dim = 16;
    cfg.num_experts = Some(40);
    cfg.num_experts_per_tok = Some(4);
    cfg.moe_intermediate_size = Some(32);
    cfg.shared_expert_intermediate_size = Some(16);
    Workload {
        cfg: moe_config(cfg, 4, 64, 128),
        prompt_len: 40,
        chunk_tokens: 16,
        warmup: 0,
        runs: 1,
    }
}

/// `(experts, top_k, expert width, shared expert width)`.
fn moe_dims(cfg: &Qwen35Config) -> (usize, usize, usize, usize) {
    (
        cfg.num_experts.expect("routed experts"),
        cfg.num_experts_per_tok.expect("experts per token"),
        cfg.moe_intermediate_size.expect("expert width"),
        cfg.shared_expert_intermediate_size
            .expect("shared expert width"),
    )
}

fn planned_bytes(cfg: &Qwen35Config) -> usize {
    let hidden = cfg.hidden_size;
    let (experts, _, inter, shared) = moe_dims(cfg);
    let value_heads = cfg.linear_num_value_heads();
    let qkv = cfg.linear_qkv_dim();
    let out = cfg.linear_output_dim();
    let q_dim = cfg.full_q_dim();
    let kv_dim = cfg.full_kv_dim();
    let moe = 2 * (experts * hidden + 3 * experts * inter * hidden + 3 * shared * hidden + hidden);
    let common = 4 * 2 * hidden + moe;
    let linear = 2 * (qkv * hidden + 2 * out * hidden + 2 * value_heads * hidden)
        + 4 * (2 * value_heads + qkv * cfg.linear_conv_kernel_dim + cfg.linear_value_head_dim);
    let full =
        2 * (2 * q_dim * hidden + 2 * kv_dim * hidden + hidden * q_dim) + 4 * 2 * cfg.head_dim;
    let layers: usize = cfg
        .layer_types
        .iter()
        .map(|layer_type| {
            common
                + if matches!(layer_type, LayerType::FullAttention) {
                    full
                } else {
                    linear
                }
        })
        .sum();
    layers + 2 * cfg.vocab_size * hidden + 4 * hidden
}

fn resident_bytes(weights: &F16ModelWeights) -> usize {
    let mut bytes = 2 * weights.embed_tokens.len() + 4 * weights.final_norm.len();
    for (attention, common) in &weights.layers {
        bytes += 4 * (common.input_layernorm.len() + common.post_attention_layernorm.len());
        if let F16FeedForwardWeights::Moe(moe) = &common.ffn {
            let shared = &moe.shared_expert;
            bytes += 2
                * (moe.router.gate.len()
                    + moe.experts.gate_up_proj.len()
                    + moe.experts.down_proj.len()
                    + shared.gate_proj.len()
                    + shared.up_proj.len()
                    + shared.down_proj.len()
                    + shared.shared_expert_gate.len());
        }
        bytes += match attention {
            F16AttentionWeights::Linear(gdn) => {
                2 * (gdn.in_proj_qkv.len()
                    + gdn.in_proj_z.len()
                    + gdn.in_proj_b.len()
                    + gdn.in_proj_a.len()
                    + gdn.out_proj.len())
                    + 4 * (gdn.a_log.len()
                        + gdn.dt_bias.len()
                        + gdn.conv1d_weight.len()
                        + gdn.norm_weight.len())
            }
            F16AttentionWeights::Full(full) => {
                2 * (full.q_proj.len() + full.k_proj.len() + full.v_proj.len() + full.o_proj.len())
                    + 4 * (full.q_norm.len() + full.k_norm.len())
            }
        };
    }
    bytes
}

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| (self.unit() - 0.5) * scale).collect()
    }

    /// Uniform f16 entries with variance `1 / fan_in`.
    fn f16s(&mut self, n: usize, fan_in: usize) -> Vec<u16> {
        let scale = (12.0 / fan_in as f32).sqrt();
        (0..n)
            .map(|_| F16::from_f32((self.unit() - 0.5) * scale).0)
            .collect()
    }
}

fn build_weights(cfg: &Qwen35Config, seed: u64) -> F16ModelWeights {
    let hidden = cfg.hidden_size;
    let (experts, top_k, inter, shared) = moe_dims(cfg);
    let value_heads = cfg.linear_num_value_heads();
    let qkv = cfg.linear_qkv_dim();
    let out = cfg.linear_output_dim();
    let q_dim = cfg.full_q_dim();
    let kv_dim = cfg.full_kv_dim();
    let kernel = cfg.linear_conv_kernel_dim;
    let mut draw = Draw(seed);
    let layers = cfg
        .layer_types
        .iter()
        .map(|layer_type| {
            let attention = if matches!(layer_type, LayerType::FullAttention) {
                F16AttentionWeights::Full(F16FullAttentionLayerWeights {
                    q_proj: draw.f16s(2 * q_dim * hidden, hidden),
                    k_proj: draw.f16s(kv_dim * hidden, hidden),
                    v_proj: draw.f16s(kv_dim * hidden, hidden),
                    o_proj: draw.f16s(hidden * q_dim, q_dim),
                    q_norm: draw.f32s(cfg.head_dim, 0.2),
                    k_norm: draw.f32s(cfg.head_dim, 0.2),
                })
            } else {
                F16AttentionWeights::Linear(F16GatedDeltaNetWeights {
                    in_proj_qkv: draw.f16s(qkv * hidden, hidden),
                    in_proj_qkv_rows: qkv,
                    in_proj_qkv_cols: hidden,
                    in_proj_z: draw.f16s(out * hidden, hidden),
                    in_proj_z_rows: out,
                    in_proj_z_cols: hidden,
                    in_proj_b: draw.f16s(value_heads * hidden, hidden),
                    in_proj_b_rows: value_heads,
                    in_proj_b_cols: hidden,
                    in_proj_a: draw.f16s(value_heads * hidden, hidden),
                    in_proj_a_rows: value_heads,
                    in_proj_a_cols: hidden,
                    a_log: draw.f32s(value_heads, 1.0),
                    dt_bias: draw.f32s(value_heads, 1.0),
                    conv1d_weight: draw.f32s(qkv * kernel, 0.5),
                    conv_dim: qkv,
                    kernel_size: kernel,
                    norm_weight: draw
                        .f32s(cfg.linear_value_head_dim, 0.2)
                        .into_iter()
                        .map(|g| g + 1.0)
                        .collect(),
                    out_proj: draw.f16s(hidden * out, out),
                    out_proj_rows: hidden,
                    out_proj_cols: out,
                })
            };
            let moe = F16MoeLayerWeights {
                router: F16MoeRouter::new(
                    draw.f16s(experts * hidden, hidden),
                    experts,
                    top_k,
                    hidden,
                )
                .expect("router"),
                experts: F16RoutedExperts::new(
                    draw.f16s(experts * 2 * inter * hidden, hidden),
                    draw.f16s(experts * hidden * inter, inter),
                    experts,
                    hidden,
                    inter,
                )
                .expect("routed experts"),
                shared_expert: F16SharedExpert::new(
                    draw.f16s(shared * hidden, hidden),
                    draw.f16s(shared * hidden, hidden),
                    draw.f16s(hidden * shared, shared),
                    draw.f16s(hidden, hidden),
                    hidden,
                    shared,
                )
                .expect("shared expert"),
            };
            let common = F16CommonLayerWeights {
                input_layernorm: draw.f32s(hidden, 0.2),
                post_attention_layernorm: draw.f32s(hidden, 0.2),
                ffn: F16FeedForwardWeights::Moe(moe),
            };
            (attention, common)
        })
        .collect();
    F16ModelWeights {
        embed_tokens: draw.f16s(cfg.vocab_size * hidden, 12),
        final_norm: draw.f32s(hidden, 0.2),
        layers,
    }
}

fn skew_routers(weights: &mut F16ModelWeights) {
    for (_, common) in &mut weights.layers {
        if let F16FeedForwardWeights::Moe(moe) = &mut common.ffn {
            let hidden = moe.router.hidden_size;
            let mut row = vec![0.0f32; hidden];
            for expert in (0..moe.router.num_experts).step_by(SKEW_EVERY) {
                let bits = &mut moe.router.gate[expert * hidden..(expert + 1) * hidden];
                f16_to_f32_slice(bits, &mut row);
                for value in &mut row {
                    *value *= SKEW_FACTOR;
                }
                f32_to_f16_slice(&row, bits);
            }
        }
    }
}

fn fresh_state(cfg: &Qwen35Config) -> (Vec<GatedDeltaNetState>, KvCache) {
    let geometry = qwen35_gdn_geometry(cfg).expect("bench geometry");
    let states = (0..cfg.num_linear_attention_layers())
        .map(|_| GatedDeltaNetState::from_geometry(&geometry))
        .collect();
    (states, KvCache::new(cfg.num_full_attention_layers()))
}

fn prefill(
    work: &Workload,
    weights: &F16ModelWeights,
    rope: &RopeTable,
    tokens: &[PrefillToken<'_>],
    chunk_tokens: usize,
) -> Vec<f32> {
    let (mut states, mut kv) = fresh_state(&work.cfg);
    prefill_hidden_f16(
        weights,
        &work.cfg,
        rope,
        tokens,
        &mut states,
        &mut kv,
        chunk_tokens,
    )
    .expect("prefill")
}

fn spread<T: Copy + PartialOrd + Display>(values: &[T]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    match (sorted.first(), sorted.get(sorted.len() / 2), sorted.last()) {
        (Some(min), Some(median), Some(max)) => format!("{min}/{median}/{max}"),
        _ => "none".to_string(),
    }
}

/// Routing of each chunk in each layer, from the probe's records, which come
/// in prefill order: chunk by chunk, layer by layer, position by position.
fn print_routing(
    arm: &str,
    routes: &[Vec<usize>],
    chunks: &[usize],
    layers: usize,
    experts: usize,
) -> f64 {
    let top = experts.div_ceil(10);
    let (mut distinct, mut largest, mut top_share) = (Vec::new(), Vec::new(), Vec::new());
    let mut at = 0;
    for &len in chunks {
        for _ in 0..layers {
            let mut counts = vec![0usize; experts];
            for step in &routes[at..at + len] {
                for &expert in step {
                    if expert < experts {
                        counts[expert] += 1;
                    }
                }
            }
            at += len;
            distinct.push(counts.iter().filter(|&&count| count > 0).count());
            largest.push(counts.iter().copied().max().unwrap_or(0));
            let slots: usize = counts.iter().sum();
            counts.sort_unstable_by(|a, b| b.cmp(a));
            let share = counts[..top].iter().sum::<usize>() as f64 / slots.max(1) as f64;
            top_share.push((share * 1000.0).round() / 1000.0);
        }
    }
    assert_eq!(at, routes.len(), "one route record per position per layer");
    println!(
        "@@moeprefill arm={arm} routing groups={} (min/median/max per chunk and layer) distinct_experts={} largest_group={} top_tenth_share={}",
        distinct.len(),
        spread(&distinct),
        spread(&largest),
        spread(&top_share),
    );
    let mut sorted = top_share;
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
}

fn run_arm(
    arm: &str,
    work: &Workload,
    weights: &F16ModelWeights,
    rope: &RopeTable,
    tokens: &[PrefillToken<'_>],
    reference: &Reference,
) -> ArmResult {
    let mut times = Vec::with_capacity(work.runs);
    for rep in 0..work.warmup + work.runs {
        let (mut states, mut kv) = fresh_state(&work.cfg);
        let start = Instant::now();
        let hidden = prefill_hidden_f16(
            weights,
            &work.cfg,
            rope,
            tokens,
            &mut states,
            &mut kv,
            work.chunk_tokens,
        )
        .expect("timed prefill");
        let ms = start.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&hidden);
        if rep >= work.warmup {
            times.push((ms * 10.0).round() / 10.0);
        }
    }
    let median = {
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
    };
    println!(
        "@@moeprefill arm={arm} prompt={} chunk={} warmup={} runs={} ms(min/median/max)={} per_token_ms={:.3} times_ms={times:?}",
        tokens.len(),
        work.chunk_tokens,
        work.warmup,
        work.runs,
        spread(&times),
        median / tokens.len() as f64,
    );

    moe_route_probe::start();
    let chunked = prefill(work, weights, rope, tokens, work.chunk_tokens);
    let routes = moe_route_probe::take();
    let chunks: Vec<usize> = tokens.chunks(work.chunk_tokens).map(<[_]>::len).collect();
    let (experts, ..) = moe_dims(&work.cfg);
    let median_top_share =
        print_routing(arm, &routes, &chunks, work.cfg.num_hidden_layers, experts);

    let one_at_a_time = prefill(work, weights, rope, tokens, 1);
    let scale = max_abs(&one_at_a_time);
    let drift = max_abs_diff(&chunked, &one_at_a_time);
    println!(
        "@@moeprefill arm={arm} one_at_a_time (information) max_abs_diff={drift:e} scale={scale} bound={:e} within_bound={}",
        1e-5 * scale,
        drift <= 1e-5 * scale,
    );

    let (low, high) = FLOOR_CHUNKS;
    let floor = max_abs_diff(
        &prefill(work, weights, rope, tokens, low),
        &prefill(work, weights, rope, tokens, high),
    );
    println!("@@moeprefill arm={arm} floor chunk{low}_vs_chunk{high} max_abs_diff={floor:e}");

    let against_base = match reference {
        Reference::None => {
            println!(
                "@@moeprefill arm={arm} against_base none (MOE_PREFILL_SAVE_DIR on the first base run, MOE_PREFILL_COMPARE_DIR on the others)"
            );
            None
        }
        Reference::Save(dir) => {
            std::fs::create_dir_all(dir).expect("reference directory");
            let bytes: Vec<u8> = chunked.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(hidden_path(dir, arm, work.chunk_tokens), bytes)
                .expect("write reference hidden states");
            std::fs::write(floor_path(dir, arm), floor.to_string()).expect("write floor");
            println!(
                "@@moeprefill arm={arm} against_base saved dir={}",
                dir.display()
            );
            None
        }
        Reference::Compare(dir) => {
            let bytes = std::fs::read(hidden_path(dir, arm, work.chunk_tokens))
                .expect("read reference hidden states");
            let base: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
                .collect();
            let base_floor: f32 = std::fs::read_to_string(floor_path(dir, arm))
                .expect("read floor")
                .trim()
                .parse()
                .expect("floor value");
            let base_scale = max_abs(&base);
            let diff = max_abs_diff(&chunked, &base);
            let verdict = verdict(diff, base_scale, base_floor);
            println!(
                "@@moeprefill arm={arm} against_base chunk={} max_abs_diff={diff:e} scale={base_scale} pass_bound={:e} base_floor={base_floor:e} undecided_bound={:e} verdict={verdict}",
                work.chunk_tokens,
                1e-5 * base_scale,
                2.0 * base_floor,
            );
            Some(verdict)
        }
    };

    ArmResult {
        max_abs_diff: drift,
        scale,
        median_top_share,
        floor,
        against_base,
    }
}

fn run(work: &Workload, reference: &Reference) -> (ArmResult, ArmResult) {
    let cfg = &work.cfg;
    let (experts, top_k, inter, shared) = moe_dims(cfg);
    let planned = planned_bytes(cfg);
    println!(
        "@@moeprefill allocating resident_bytes={planned} ({:.2} GiB) cap_bytes={MAX_RESIDENT_BYTES} layers={} hidden={} experts={experts} top_k={top_k} expert_width={inter} shared_width={shared} vocab={}",
        planned as f64 / (1u64 << 30) as f64,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.vocab_size,
    );
    assert!(
        planned <= MAX_RESIDENT_BYTES,
        "resident weights {planned} bytes exceed the {MAX_RESIDENT_BYTES}-byte cap"
    );
    let mut weights = build_weights(cfg, 0x5eed_35a3_b0f1_6b0e);
    assert_eq!(
        resident_bytes(&weights),
        planned,
        "the printed size is the allocated size"
    );
    let rope = RopeTable::new(cfg.rope_dim(), cfg.max_position_embeddings, cfg.rope_theta);
    let tokens: Vec<PrefillToken<'static>> = (0..work.prompt_len)
        .map(|i| PrefillToken {
            token_id: ((i * 7 + 3) % cfg.vocab_size) as u32,
            injected: None,
            cos_sin: None,
        })
        .collect();
    let even = run_arm("even", work, &weights, &rope, &tokens, reference);
    skew_routers(&mut weights);
    let skewed = run_arm("skewed", work, &weights, &rope, &tokens, reference);
    (even, skewed)
}

/// The measured run. It allocates about 6.7 GB of weights; read the machine's
/// memory pressure before starting it.
#[test]
#[ignore = "release-mode manual performance bench; allocates about 6.7 GB of weights"]
fn bench_moe_prefill_grouping() {
    run(&production_workload(), &reference_from_env());
}

/// The same harness at a small geometry, so the bench keeps building and its
/// accounting, routing record and skew stay correct between measured runs.
///
/// Off macOS a chunk runs each row through the same products as a single
/// position, so the two prefills agree bit for bit. On macOS the batched
/// products round differently, and over four layers and 40 positions the
/// difference already exceeds `1e-5 * scale`; the bench prints that verdict
/// for each arm, and this test bounds the drift at `1e-4 * scale`.
///
/// The second run reads the hidden states the first one saved; it runs the
/// same code, so it must PASS against them.
#[test]
fn moe_prefill_bench_runs_at_toy_size() {
    let dir = std::env::temp_dir().join(format!("moe-prefill-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (even, skewed) = run(&toy_workload(), &Reference::Save(dir.clone()));
    let (even_again, skewed_again) = run(&toy_workload(), &Reference::Compare(dir.clone()));
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(even.against_base, None);
    assert_eq!(skewed.against_base, None);
    assert_eq!(even_again.against_base, Some("PASS"));
    assert_eq!(skewed_again.against_base, Some("PASS"));
    assert_eq!(even_again.floor.to_bits(), even.floor.to_bits());
    for arm in [&even, &skewed] {
        assert!(arm.scale > 0.1, "hidden states are not trivially small");
        let bound = if cfg!(target_os = "macos") {
            1e-4 * arm.scale
        } else {
            0.0
        };
        assert!(
            arm.max_abs_diff <= bound,
            "chunked prefill drifted {} against scale {}",
            arm.max_abs_diff,
            arm.scale
        );
    }
    assert!(
        skewed.median_top_share > even.median_top_share,
        "the skewed router concentrates routing: {} against {}",
        skewed.median_top_share,
        even.median_top_share
    );
}

/// The three outcomes of the parity rule, at scale 1 and a floor of 1.5e-5.
#[test]
fn moe_prefill_parity_rule_has_three_outcomes() {
    assert_eq!(verdict(1e-5, 1.0, 1.5e-5), "PASS");
    assert_eq!(verdict(2e-5, 1.0, 1.5e-5), "UNDECIDED");
    assert_eq!(verdict(2.9e-5, 1.0, 1.5e-5), "UNDECIDED");
    assert_eq!(verdict(3.1e-5, 1.0, 1.5e-5), "FAIL");
    assert_eq!(verdict(2e-5, 1.0, 0.0), "FAIL");
}

/// A NaN or infinity anywhere in either output fails the parity rule.
#[test]
fn moe_prefill_parity_rule_fails_non_finite_output() {
    let good = [0.5f32, -0.25, 1.0];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in 0..good.len() {
            let mut broken = good;
            broken[at] = bad;
            let diff = max_abs_diff(&good, &broken);
            assert_eq!(
                verdict(diff, max_abs(&good), 1.5e-5),
                "FAIL",
                "{bad} at {at}"
            );
            assert_eq!(
                verdict(0.0, max_abs(&broken), 1.5e-5),
                "FAIL",
                "{bad} at {at}"
            );
        }
    }
    assert_eq!(verdict(0.0, 1.0, f32::NAN), "FAIL");
    assert_eq!(max_abs_diff(&good, &good), 0.0);
    assert_eq!(max_abs(&good), 1.0);
}
