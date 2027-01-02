//! Matrix-vector products directly from NVFP4 and MXFP8 row blocks.
//!
//! Codes and scales are separate, unpadded byte ranges. Rows stay in storage
//! order, including alternating gate and up rows. The loader must reject
//! NVFP4 scales with bit 7 set or value 0x7f, MXFP8 scales of 255 and nonfinite
//! E4M3 codes (0x7f and 0xff). The encoder checks ranges without scanning them.
//!
//! The shader forms binary32 bits with integers. A multiply can still flush
//! subnormal MXFP8 weights. The largest such magnitude is `15 * 2^-130`.
//! For a finite input the contribution lost from those weights alone is at
//! most `columns * 15 * 2^-130 * max(abs(input))` per row.
//!
//! Each flushed subnormal FP32 product or fused partial sum loses less
//! than `2^-126` in absolute value. For `k` such flushes the direct loss
//! before scaling is bounded by `k * 2^-126`. NVFP4 applies its multiplier
//! once after reduction, scaling this bound by its magnitude. These bounds
//! exclude rounding, underflow of other operands and overflow.

use lattice_inference_core::InferenceError;
use metal::{ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::experts::ExpertOutput;
use crate::q4::{check_apart, check_lanes, check_range, invalid};
use crate::{At, SIMD_LANES, bind, elements, scalar, simd_pipeline};

/// The representation of one matrix.
#[derive(Debug, Clone, Copy)]
pub enum PackedFormat {
    /// Two E2M1 codes per byte, even column first in the low nibble.
    /// Each 16 columns share a nonnegative finite E4M3 scale.
    Nvfp4 {
        /// Finite nonnegative multiplier for the whole expert matrix.
        multiplier: f32,
    },
    /// One E4M3 byte per column and one E8M0 scale per 32 columns.
    Mxfp8,
}

/// A row-major view with separate byte offsets for the codes and scales.
/// Both ranges may start on any byte. Distinct Metal buffers must not
/// alias the same backing memory.
#[derive(Debug, Clone, Copy)]
pub struct PackedMatrix<'a> {
    /// First byte of the stored elements.
    pub codes: At<'a>,
    /// First byte of the row-block scales.
    pub scales: At<'a>,
    /// Number of rows and columns, in unpacked elements.
    pub shape: [usize; 2],
    /// How to decode each block.
    pub format: PackedFormat,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
struct PackedProduct {
    codes: u64,
    scales: u64,
    columns: u32,
    nvfp4: u32,
    multiplier: f32,
    add: u32,
}

impl PackedMatrix<'_> {
    fn check(
        self,
        input: At<'_>,
        output: At<'_>,
        mode: ExpertOutput,
    ) -> Result<PackedProduct, InferenceError> {
        let [rows, columns] = self.shape;
        let values = elements("packed matrix", rows, columns, invalid)?;
        let (block, per_byte, multiplier) = match self.format {
            PackedFormat::Nvfp4 { multiplier } => {
                if !multiplier.is_finite() || multiplier.is_sign_negative() {
                    return Err(invalid("invalid NVFP4 multiplier".into()));
                }
                (16, 2, multiplier)
            }
            PackedFormat::Mxfp8 => (32, 1, 1.0),
        };
        if values == 0 || !columns.is_multiple_of(block) {
            return Err(invalid(format!(
                "a packed matrix needs nonempty rows of complete {block}-element blocks"
            )));
        }
        check_lanes("packed row", columns)?;
        let codes = check_range(
            "packed codes",
            self.codes.buffer,
            self.codes.offset,
            (values / per_byte) as u64,
        )?;
        let scales = check_range(
            "packed scales",
            self.scales.buffer,
            self.scales.offset,
            (values / block) as u64,
        )?;
        let read = input.check("packed input", Some(columns), 4)?;
        let written = output.check("packed output", Some(rows), 4)?;
        check_apart("packed input and output", read, written)?;
        check_apart("packed codes and output", codes, written)?;
        check_apart("packed scales and output", scales, written)?;
        Ok(PackedProduct {
            codes: self.codes.offset,
            scales: self.scales.offset,
            columns: columns as u32,
            nvfp4: u32::from(per_byte == 2),
            multiplier,
            add: u32::from(mode == ExpertOutput::Add),
        })
    }
}

/// Multiply a packed matrix by one vector.
pub struct GemvPacked(ComputePipelineState);

impl GemvPacked {
    /// Build the pipeline from a library containing [`msl::GEMV_PACKED`](crate::msl::GEMV_PACKED).
    ///
    /// # Errors
    ///
    /// Returns an error for a missing kernel or unsupported thread configuration.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        simd_pipeline(device, library, "gemv_packed", SIMD_LANES, runtime).map(Self)
    }

    /// Replace the output with the product or add the product to it.
    /// The input and output are FP32 vectors at four-byte-aligned offsets.
    ///
    /// # Errors
    ///
    /// Rejects an invalid shape or multiplier, an unsupported count, a bad
    /// buffer range or any overlap between the output and a read range.
    /// No commands are encoded on error.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: PackedMatrix<'_>,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
        mode: ExpertOutput,
    ) -> Result<(), InferenceError> {
        let (input, output) = (input.into(), output.into());
        let params = matrix.check(input, output, mode)?;
        enc.set_compute_pipeline_state(&self.0);
        bind(enc, 0, matrix.codes.buffer);
        bind(enc, 1, matrix.scales.buffer);
        input.bind(enc, 2);
        output.bind(enc, 3);
        scalar(enc, 4, &params);
        enc.dispatch_thread_groups(
            MTLSize::new(matrix.shape[0] as u64, 1, 1),
            MTLSize::new(SIMD_LANES, 1, 1),
        );
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
