//! EmbeddingGemma 2 on Metal.
//!
//! The `metal-gpu` feature builds this backend for macOS and iOS. The text layers return the
//! bits of the CPU path in [`crate::model`] and read the BF16 matrices of the loaded model, so both
//! processors use one copy. Activations are f32, because f16 activations overflow on this model.
//!
//! On a GPU with matrix units a text of 256 to 2,048 tokens takes a quicker way, which gives the units
//! each f32 operand as two f16 numbers and returns other last bits. In vectors of length one, no
//! number of a measured text was further from the one of the CPU than 1.21e-6 at 512 columns and
//! 9.5e-7 at 768, and the limit for text is 2e-6 at both. Vectors of fewer columns come the same way
//! without that limit, and so do token ids that are no text. A text that mostly repeats one token, and
//! one with a value that f16 cannot hold, get the bits of the CPU.
//!
//! Build a state with [`MetalEmbeddingGemma2State::new`] from a loaded
//! [`EmbeddingGemma2Model`](crate::model::EmbeddingGemma2Model) and run it with
//! `token_states_metal`, `encode_ids_at_widths_metal` or `encode_ids_batch_metal` on that model.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu"))]
mod state;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu"))]
mod text;
#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu")))]
mod unavailable;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu"))]
pub use state::MetalEmbeddingGemma2State;
#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal-gpu")))]
pub use unavailable::MetalEmbeddingGemma2State;

/// Per-segment wall time of one tower pass, in microseconds.
///
/// The two GPU fields are the sum of their command buffers' `GPUStartTime`/`GPUEndTime` spans,
/// the two CPU fields are host wall time measured around the host work beside them, and
/// `tower_us` is the whole pass, handoffs included. Not a stable API: `#[doc(hidden)]` is a convention for the
/// `dump_embeddinggemma2_vision` example, which reports the segments of a measured run.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VisionTimings {
    /// Sum of the attention-block command buffers' GPU spans.
    pub attention_gpu_us: u64,
    /// Sum of the MLP command buffers' GPU spans.
    pub mlp_gpu_us: u64,
    /// Host time before the attention block: writing the patch rows and their grid positions
    /// into the shared buffers, on the first layer only.
    pub cpu_pre_attention_us: u64,
    /// Host time after the attention block: reading layer 0's q/k stage captures back.
    pub cpu_post_attention_us: u64,
    /// Wall time of the whole tower pass, handoffs included.
    pub tower_us: u64,
}

impl VisionTimings {
    /// Folds one image part's pass into an accumulating total.
    pub(crate) fn add(&mut self, other: &VisionTimings) {
        self.attention_gpu_us += other.attention_gpu_us;
        self.mlp_gpu_us += other.mlp_gpu_us;
        self.cpu_pre_attention_us += other.cpu_pre_attention_us;
        self.cpu_post_attention_us += other.cpu_post_attention_us;
        self.tower_us += other.tower_us;
    }
}
