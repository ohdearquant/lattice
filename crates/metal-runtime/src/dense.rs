//! Matrices of plain floats, multiplied on the GPU where they lie.
//!
//! A model keeps some small matrices out of the 4-bit format. Their BF16 values are read from the
//! checkpoint as they are stored. The kernel is [`msl::GEMV_DENSE`](crate::msl::GEMV_DENSE).

use lattice_inference_core::InferenceError;
use metal::{Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, Library, MTLSize};

use crate::q4::{Span, check_apart, check_lanes, invalid};
use crate::{At, SIMD_LANES, elements, scalar, simd_pipeline};

const THREADS: u64 = 8 * SIMD_LANES;

/// How the values of a [`DenseMatrix`] are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseFormat {
    /// 32-bit floats.
    F32,
    /// The upper halves of 32-bit floats.
    Bf16,
}

impl DenseFormat {
    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }
}

/// A matrix of plain floats inside a buffer. Rows are packed without padding.
#[derive(Debug, Clone)]
pub struct DenseMatrix {
    buffer: Buffer,
    offset: u64,
    rows: usize,
    columns: usize,
    format: DenseFormat,
}

impl DenseMatrix {
    /// The matrix whose first value starts `offset` bytes into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns an error if a side is zero or too large, if `offset` is not a multiple of 4, or if
    /// the matrix does not lie in the buffer.
    pub fn new(
        buffer: &Buffer,
        offset: u64,
        [rows, columns]: [usize; 2],
        format: DenseFormat,
    ) -> Result<Self, InferenceError> {
        let values = elements("dense matrix", rows, columns, invalid)?;
        if values == 0 {
            return Err(invalid(format!(
                "a dense matrix of {rows} by {columns} is empty"
            )));
        }
        check_lanes("dense matrix", columns)?;
        At { buffer, offset }.check("dense matrix", Some(values), format.bytes())?;
        Ok(Self {
            buffer: buffer.clone(),
            offset,
            rows,
            columns,
            format,
        })
    }

    /// How many rows and columns the matrix has.
    pub(crate) fn sides(&self) -> [usize; 2] {
        [self.rows, self.columns]
    }

    pub(crate) fn format(&self) -> DenseFormat {
        self.format
    }

    fn start(&self) -> At<'_> {
        At {
            buffer: &self.buffer,
            offset: self.offset,
        }
    }

    /// The bytes of the matrix.
    pub(crate) fn span(&self) -> Result<Span<'_>, InferenceError> {
        let values = Some(self.rows * self.columns);
        self.start()
            .check("dense matrix", values, self.format.bytes())
    }
}

/// Multiplies a matrix of plain floats with one vector.
pub struct GemvDense {
    f32: ComputePipelineState,
    bf16: ComputePipelineState,
}

impl GemvDense {
    /// Build the kernels from a library that contains
    /// [`msl::GEMV_DENSE`](crate::msl::GEMV_DENSE).
    ///
    /// # Errors
    ///
    /// Returns an error if the library lacks a kernel or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let pipeline = |name| simd_pipeline(device, library, name, THREADS, runtime);
        Ok(Self {
            f32: pipeline("gemv_dense_f32")?,
            bf16: pipeline("gemv_dense_bf16")?,
        })
    }

    /// Encode `output = matrix * input`.
    ///
    /// # Errors
    ///
    /// Returns an error, encoding nothing, if a vector does not lie in its buffer or if the output
    /// overlaps the input or the matrix.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: &DenseMatrix,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
    ) -> Result<(), InferenceError> {
        let (input, output) = (input.into(), output.into());
        let stored = matrix.span()?;
        let read = input.check("dense product input", Some(matrix.columns), 4)?;
        let written = output.check("dense product output", Some(matrix.rows), 4)?;
        check_apart("dense product input and output", read, written)?;
        check_apart("dense matrix and product", stored, written)?;
        enc.set_compute_pipeline_state(match matrix.format {
            DenseFormat::F32 => &self.f32,
            DenseFormat::Bf16 => &self.bf16,
        });
        input.bind(enc, 0);
        matrix.start().bind(enc, 1);
        output.bind(enc, 2);
        scalar(enc, 3, &(matrix.columns as u32));
        enc.dispatch_thread_groups(
            MTLSize::new(matrix.rows as u64, 1, 1),
            MTLSize::new(THREADS, 1, 1),
        );
        Ok(())
    }
}

/// Multiplies a BF16 matrix by 2 to 1,024 vectors in one dispatch.
pub struct GemmBf16(crate::gemm::Products);

impl GemmBf16 {
    /// Build the two tile sizes from a library containing [`msl::GEMM`](crate::msl::GEMM).
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel is missing or the device cannot run it.
    pub fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        crate::gemm::Products::new(device, library, runtime, ["gemm_bf16_8", "gemm_bf16_32"])
            .map(Self)
    }

    /// Multiply the consecutive FP32 inputs of `group` by `matrix` and write the results
    /// consecutively in the same order. Each input has one float per matrix column, each
    /// output one per row. Both offsets are byte offsets divisible by four.
    ///
    /// # Errors
    ///
    /// Returns an error before encoding if the matrix is not BF16,
    /// the dispatch or element counts exceed 32 bits, a buffer range is invalid,
    /// or the output overlaps either input.
    pub fn encode<'a>(
        &self,
        enc: &ComputeCommandEncoderRef,
        matrix: &DenseMatrix,
        input: impl Into<At<'a>>,
        output: impl Into<At<'a>>,
        group: crate::GemmGroup,
    ) -> Result<(), InferenceError> {
        if matrix.format() != DenseFormat::Bf16 {
            return Err(invalid("the grouped product needs BF16 weights".into()));
        }
        let (rows, columns) = (matrix.rows, matrix.columns);
        // DenseMatrix::new bounds the element count by u32::MAX.
        let bytes = (rows * columns * matrix.format.bytes()) as u64;
        self.0.encode(
            enc,
            group.plan(rows, columns)?,
            matrix.start(),
            bytes,
            input.into(),
            output.into(),
        )
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
