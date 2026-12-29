//! Matrices with 8-bit codes, multiplied on the GPU without expanding them.
//!
//! A [block](crate::blocks) takes 36 bytes: a half scale, a half offset and 32 unsigned bytes. The
//! kernels are in [`msl::GEMV_U8`](crate::msl::GEMV_U8) and [`msl::GEMM_U8`](crate::msl::GEMM_U8).

use crate::blocks::{BlockFormat, BlockMatrix, GemmBlocks, GemvBlocks};

/// Blocks with 8-bit codes.
#[derive(Debug, Clone, Copy)]
pub struct U8;

impl crate::blocks::sealed::Format for U8 {}

impl BlockFormat for U8 {
    const BITS: usize = 8;
    const GEMV: [&'static str; 2] = ["gemv_u8", "gemv_u8_narrow"];
    const GEMM: [&'static str; 2] = ["gemm_u8_8", "gemm_u8_32"];
}

/// An 8-bit matrix inside a buffer.
pub type U8Matrix = BlockMatrix<U8>;
/// Multiplies an 8-bit matrix with one vector.
pub type GemvU8 = GemvBlocks<U8>;
/// Multiplies an 8-bit matrix by 2 to 1,024 vectors in one dispatch.
pub type GemmU8 = GemmBlocks<U8>;
