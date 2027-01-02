//! EmbeddingGemma 2 text and image encoders with optional Metal execution.

// The code moved here from `lattice-inference` keeps that crate's lint policy: kernel and
// constructor signatures take many scalar dimensions, and index loops address several arrays.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

mod checkpoint;
pub mod config;
pub mod embedder;
pub mod encoder;
pub mod family;
pub mod image;
pub mod metal;
pub mod model;
mod space;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu"))]
mod storage;
#[cfg(any(test, feature = "test-utils"))]
#[doc(hidden)]
pub mod test_support;
mod vision;
mod words;

#[doc(inline)]
pub use embedder::EmbeddingGemma2Embedder;
#[doc(inline)]
pub use encoder::EmbeddingGemma2Encoder;
#[doc(inline)]
pub use model::EmbeddingGemma2Model;

/// Shader sources for facade measurement targets.
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu"))]
#[doc(hidden)]
pub mod shaders {
    /// The unchanged `embeddinggemma2.metal` source.
    pub const EMBEDDINGGEMMA2: &str = include_str!("../shaders/embeddinggemma2.metal");
    /// The unchanged `embeddinggemma2_attention.metal` source.
    pub const EMBEDDINGGEMMA2_ATTENTION: &str =
        include_str!("../shaders/embeddinggemma2_attention.metal");
    /// The unchanged `embeddinggemma2_vision.metal` source.
    pub const EMBEDDINGGEMMA2_VISION: &str =
        include_str!("../shaders/embeddinggemma2_vision.metal");
    /// The unchanged `gemm_f32_sg.metal` source, now shared from the Metal runtime.
    pub const GEMM_F32_SG: &str = lattice_metal_runtime::msl::GEMM_F32_SG;
    /// The unchanged `attention_sg_hd64.metal` source.
    pub const ATTENTION_SG_HD64: &str = include_str!("../shaders/attention_sg_hd64.metal");
    /// `eg2_numbers.metal`, then `eg2_text.metal`.
    pub const TEXT: &str = concat!(
        include_str!("../shaders/eg2_numbers.metal"),
        include_str!("../shaders/eg2_text.metal")
    );
    /// `eg2_numbers.metal`, then `eg2_text_split.metal`.
    pub const TEXT_SPLIT: &str = concat!(
        include_str!("../shaders/eg2_numbers.metal"),
        include_str!("../shaders/eg2_text_split.metal")
    );
    /// The unchanged `eg2_text_tensor.metal` source.
    pub const TEXT_TENSOR: &str = include_str!("../shaders/eg2_text_tensor.metal");
}
