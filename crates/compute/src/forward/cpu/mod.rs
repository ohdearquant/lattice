//! CPU forward kernels.
mod activation;
mod arch_kernels;
mod bert_policy;
pub mod bf16_matmul;
mod blas;
mod elementwise;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod exp;
pub mod f16_matmul;
mod gemm_validate;
mod matmul;
mod norm;
mod projection;
#[doc(hidden)]
pub mod q8_matmul;
pub mod q8_neon;
mod q8_projection;
mod simd;
mod softmax;
mod tiled;
mod tiled_avx2;
mod tiled_neon;
pub mod weight_matrix;

#[cfg(test)]
mod tests;

#[cfg(feature = "qwen2-audio-stem")]
pub use activation::gelu_exact;
pub use activation::{add_bias, add_bias_gelu, add_bias_gelu_erf, gelu};
#[cfg(target_arch = "aarch64")]
pub use arch_kernels::matmul_neon;
#[cfg(target_arch = "x86_64")]
pub use arch_kernels::{matmul_avx2, matmul_avx512};
#[doc(hidden)]
pub use bert_policy::{BertCpuKernelPolicy, BertCpuKernelProfile};
pub use blas::{sgemm_bt_strided, sgemm_nn_ab, sgemm_nn_strided};
pub use elementwise::{elementwise_mul, rms_norm, silu_inplace};
pub use gemm_validate::{validate_gemm_bt, validate_gemm_nn, validate_ternary_matvec_args};
#[cfg(feature = "test-utils")]
#[doc(hidden)]
pub use matmul::observe_matmul_calls;
#[cfg(feature = "test-utils")]
#[doc(hidden)]
pub use matmul::{MatmulBackendCounts, observe_matmul_backends, with_scalar_matmul_fallback};
#[cfg(any(test, feature = "test-utils"))]
#[doc(hidden)]
pub use matmul::{RowSplitCounts, matmul_bt_row_splits};
pub use matmul::{matmul, matmul_bt, matmul_into, matmul_scalar};
pub use norm::{layer_norm, residual_add_layer_norm};
pub use projection::ProjectionWeight;
pub use q8_projection::{Q8Projection, Q8ProjectionScratch};
pub use simd::{SimdConfig, simd_config};
pub use softmax::softmax_attention;

#[cfg(test)]
pub use activation::{add_bias_gelu_scalar, fast_tanh, gelu_scalar};
#[cfg(test)]
pub use elementwise::{elementwise_mul_scalar, rms_norm_scalar, silu_inplace_scalar};
#[cfg(test)]
pub use matmul::matmul_bt_scalar;
#[cfg(test)]
pub(crate) use norm::layer_norm_scalar;
#[cfg(test)]
pub use softmax::softmax_attention_scalar;
