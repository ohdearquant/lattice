//! Metal Shading Language sources that several models compile into their own libraries.
//!
//! A model assembles one translation unit from these fragments and its own sources with
//! [`concat_msl!`](crate::concat_msl). Fragment order is part of each model's contract: Metal
//! requires a function to appear before its first call in the same unit.

/// The shared RMS-norm threadgroup reduction helper.
pub const RMS_REDUCE: &str = include_str!("../shaders/rms_reduce.metal");

/// Tiled GEMM, elementwise and flash-attention kernels, with `__FA_*__` and
/// `__FUSED_C_HEAD_DIM__` placeholders that each caller substitutes.
pub const FLASH_ATTENTION: &str = include_str!("../shaders/flash_attention.metal");

/// The rotary-embedding kernel over compact cosine and sine tables.
pub const ERNIE45_ROPE: &str = include_str!("../shaders/ernie45_rope.metal");

/// The product of a 4-bit matrix and a vector, and the block helpers behind it.
pub const GEMV_Q4: &str = include_str!("../shaders/gemv_q4.metal");

/// The product of an 8-bit matrix and a vector. Compile after [`GEMV_Q4`].
pub const GEMV_U8: &str = include_str!("../shaders/gemv_u8.metal");

/// The mixture-of-experts step. It uses the helpers of [`GEMV_Q4`], which must come before it.
pub const EXPERTS: &str = include_str!("../shaders/experts.metal");

/// Group up to 1,024 tokens by expert. Compile after [`GEMV_Q4`], [`EXPERTS`] and [`GEMM`].
pub const GROUPED_EXPERTS: &str = include_str!("../shaders/grouped_experts.metal");

/// Head norms, index scores, the choice of positions and the attention over them.
pub const CHOSEN_ATTENTION: &str = include_str!("../shaders/chosen_attention.metal");

/// The attention over the latest positions of a ring, for pipelines built with function constants
/// 64 to 67. No other source of the same library may use these numbers.
pub const RUN_ATTENTION: &str = include_str!("../shaders/run_attention.metal");

/// The product of a matrix of f32 or BF16 values and a vector.
pub const GEMV_DENSE: &str = include_str!("../shaders/gemv_dense.metal");

/// Matrix-vector products on NVFP4 and MXFP8 blocks.
pub const GEMV_PACKED: &str = include_str!("../shaders/gemv_packed.metal");

/// The choice of experts by a sigmoid score plus a bias. Compile after [`EXPERTS`] with fast math
/// off.
pub const BIASED_ROUTE: &str = include_str!("../shaders/biased_route.metal");

/// The first product of experts without a gate, `max(up * x, 0)^2`. Compile after [`EXPERTS`] with
/// fast math off.
pub const SQUARED_EXPERTS: &str = include_str!("../shaders/squared_experts.metal");

/// Capped, interleaved expert products. Compile after [`BIASED_ROUTE`] and [`GEMV_PACKED`] with
/// fast math off.
pub const PACKED_EXPERTS: &str = include_str!("../shaders/packed_experts.metal");

/// Grouped Q4 and BF16 products with FP32 input and output. Requires Metal 3 and Apple7 or later.
pub const GEMM: &str = include_str!("../shaders/gemm.metal");

/// Grouped products of 8-bit matrices. Compile after [`GEMM`], with the same requirements.
pub const GEMM_U8: &str = include_str!("../shaders/gemm_u8.metal");

/// Grouped Q4 products on half-precision factors. Compile it in a library of its own. Requires
/// Metal 4, and gains from the matrix units of Apple10 and later.
pub const GEMM_HALF: &str = include_str!("../shaders/gemm_half.metal");

/// The products of [`GROUPED_EXPERTS`] on half-precision factors. Compile it after [`GEMM_HALF`],
/// in the same library.
pub const HALF_EXPERTS: &str = include_str!("../shaders/half_experts.metal");

/// A convolution over the latest tokens, each channel on its own.
pub const CAUSAL_CONV: &str = include_str!("../shaders/causal_conv.metal");

/// The sum of two vectors.
pub const VECTOR_ADD: &str = include_str!("../shaders/add.metal");

/// The RMS norm of consecutive groups.
pub const GROUP_NORM: &str = include_str!("../shaders/group_norm.metal");

/// Attention over RMS-normalized states for a single token.
pub const STATE_MIXTURE: &str = include_str!("../shaders/state_mixture.metal");

/// The f32 simdgroup-matrix GEMM `gemm_f32_sg` (`Y = X . W^T`). It compiles only under MSL 3.0
/// or later and needs `K % 4 == 0`; callers check for the function before using it.
pub const GEMM_F32_SG: &str = include_str!("../shaders/gemm_f32_sg.metal");

/// `gemm_f32_sg_live`: `gemm_f32_sg` with each simdgroup skipping the 8-row blocks that lie past
/// `M`, so its output is bit for bit `gemm_f32_sg`'s. Same MSL 3.0 guard and `K % 4 == 0`
/// requirement.
pub const GEMM_F32_SG_LIVE: &str = include_str!("../shaders/gemm_f32_sg_live.metal");

/// Total byte length of `parts`, for [`concat_msl!`](crate::concat_msl).
#[doc(hidden)]
pub const fn concat_len(parts: &[&str]) -> usize {
    let mut len = 0;
    let mut i = 0;
    while i < parts.len() {
        len += parts[i].len();
        i += 1;
    }
    len
}

/// The bytes of `parts` in order, for [`concat_msl!`](crate::concat_msl). `N` must equal
/// [`concat_len`] of the same parts; a mismatch fails constant evaluation.
#[doc(hidden)]
pub const fn concat_bytes<const N: usize>(parts: &[&str]) -> [u8; N] {
    let mut out = [0u8; N];
    let mut at = 0;
    let mut i = 0;
    while i < parts.len() {
        let bytes = parts[i].as_bytes();
        let mut j = 0;
        while j < bytes.len() {
            out[at] = bytes[j];
            at += 1;
            j += 1;
        }
        i += 1;
    }
    assert!(
        at == N,
        "concatenated length differs from the declared length"
    );
    out
}

/// Concatenate string constants into one `&'static str` at compile time.
///
/// Each argument is a constant `&str` expression: an `include_str!` of the caller's own file or a
/// source from [`msl`](crate::msl). The result is the same bytes `concat!` would produce from
/// literal fragments, so a model can mix shared and private sources in one constant.
#[macro_export]
macro_rules! concat_msl {
    ($($part:expr),+ $(,)?) => {{
        const PARTS: &[&str] = &[$($part),+];
        const LEN: usize = $crate::msl::concat_len(PARTS);
        const BYTES: [u8; LEN] = $crate::msl::concat_bytes::<LEN>(PARTS);
        match ::core::str::from_utf8(&BYTES) {
            Ok(source) => source,
            Err(_) => panic!("shader source is not UTF-8"),
        }
    }};
}

#[cfg(test)]
mod tests {
    const JOINED: &str = crate::concat_msl!("ab", "", "c\u{e9}", "d");
    const SHARED: &str = crate::concat_msl!(super::RMS_REDUCE, super::ERNIE45_ROPE);

    #[test]
    fn concatenates_in_order_with_empty_and_multibyte_parts() {
        assert_eq!(JOINED, "abc\u{e9}d");
        assert_eq!(JOINED.len(), 6);
    }

    #[test]
    fn shared_sources_concatenate_to_their_bytes() {
        assert_eq!(
            SHARED,
            [super::RMS_REDUCE, super::ERNIE45_ROPE].concat().as_str()
        );
        assert!(super::RMS_REDUCE.contains("rms_inv_from_local_sum("));
        assert!(super::ERNIE45_ROPE.contains("kernel void ernie45_rope("));
        assert!(super::FLASH_ATTENTION.contains("kernel void matmul_bt("));
        assert!(super::GEMM_F32_SG.contains("kernel void gemm_f32_sg("));
        assert!(super::GEMM_F32_SG_LIVE.contains("kernel void gemm_f32_sg_live("));
    }
}
