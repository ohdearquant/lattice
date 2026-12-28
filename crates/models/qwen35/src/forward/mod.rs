//! Qwen3.5 forward implementations.
//!
//! ## CPU INT8 weights
//!
//! [`cpu_q8::generate_q8`] uses `Q8Matrix` projections with one scale per row
//! and a `[-128, 127]` clamp. `matmul_bt_q8_with_scratch` keeps activations
//! in f32 and accepts row widths that are not multiples of 32.
//!
//! [`neon_forward::generate_q8_neon`] uses Q8_0 projections with one f32 scale
//! per 32 weights and a `[-127, 127]` clamp. `matmul_q8_neon_into` quantizes
//! activations for integer dot products on NEON, AVX2 or the scalar fallback.
//! Changing formats requires requantization because the scale boundaries differ.

pub mod batch_prefill;
pub mod cpu_f16;
pub mod cpu_q8;
#[cfg(any(test, feature = "bench-internals"))]
pub mod gdn_chunk_ref;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
mod metal_command;
pub mod metal_gemm;
pub mod metal_qwen35;
pub mod moe_expert_cache;
pub mod neon;
pub mod neon_forward;
pub(crate) mod q8_matmul;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub(crate) mod signpost;
