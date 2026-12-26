//! Split-key experiments for the 0.8B prefill grid. No engine route depends on this module.

use super::super::MSL_ATTENTION_MATRIX_SOURCE;
use lattice_metal_runtime::{bind, scalar};
use metal::{
    Buffer, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLSize,
};

/// Capacity of gdn_chunk.raw_out at 512 rows and 16 value heads of width 128.
pub const RAW_BYTES: usize = 512 * 16 * 128 * 4;
const HEADS: usize = 8;
const DIM: usize = 256;

/// The registered sweep. Four query rows per block, two KV heads.
pub fn partitions(rows: usize) -> &'static [usize] {
    match rows {
        4 => &[4, 8, 16],
        12 => &[2, 4, 6],
        16 => &[2, 4],
        60 | 64 => &[2, 3],
        _ => &[],
    }
}

/// FP32 maximum, denominator and unnormalized numerator for each query and partition.
pub fn scratch_bytes(rows: usize, parts: usize) -> Option<usize> {
    if !(4..128).contains(&rows) || !(2..=16).contains(&parts) {
        return None;
    }
    Some(rows * HEADS * parts * (DIM + 2) * 4)
}

/// Both kernels share an encoder and borrow one existing buffer across all layers.
pub struct SplitPrefill<'a> {
    partial: ComputePipelineState,
    merge: ComputePipelineState,
    raw: &'a Buffer,
    half: bool,
}

impl<'a> SplitPrefill<'a> {
    /// Build separately so a compiler refusal cannot disable the existing routes.
    pub fn new(device: &Device, raw: &'a Buffer, half: bool) -> Result<Self, String> {
        let source = format!("#define LATTICE_SPLIT_PREFILL 1\n{MSL_ATTENTION_MATRIX_SOURCE}");
        let library = device.new_library_with_source(&source, &CompileOptions::new())?;
        let pipeline = |name: &str, threads| {
            let function = library.get_function(name, None)?;
            let p = device.new_compute_pipeline_state_with_function(&function)?;
            if p.thread_execution_width() != 32
                || p.max_total_threads_per_threadgroup() < threads
                || p.static_threadgroup_memory_length() > device.max_threadgroup_memory_length()
            {
                return Err(format!("unsupported split prefill geometry for {name}"));
            }
            Ok(p)
        };
        let name = if half {
            "prefill_attention_split_4_f16"
        } else {
            "prefill_attention_split_4"
        };
        Ok(Self {
            partial: pipeline(name, 128)?,
            merge: pipeline("prefill_attention_split_merge", 256)?,
            raw,
            half,
        })
    }

    /// Refuse the split before binding anything if the session scratch is too small.
    pub fn fits(&self, rows: usize, parts: usize) -> bool {
        scratch_bytes(rows, parts).is_some_and(|n| n as u64 <= self.raw.length())
    }

    /// Bind the 8:2, 256-dimensional geometry. The caller supplies distinct buffers
    /// from the same device, with matching cache precision and no live GDN work.
    pub fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        [q, k, v, out]: [&Buffer; 4],
        history: usize,
        rows: usize,
        parts: usize,
    ) -> Result<(), String> {
        if !self.fits(rows, parts) || history > 16_384 - rows {
            return Err("invalid split prefill shape or scratch capacity".into());
        }
        let q_bytes = (rows * HEADS * DIM * 4) as u64;
        let kv_bytes = ((history + rows) * 2 * DIM * if self.half { 2 } else { 4 }) as u64;
        if q.length() < q_bytes
            || out.length() < q_bytes
            || k.length() < kv_bytes
            || v.length() < kv_bytes
        {
            return Err("short split prefill buffer".into());
        }
        enc.set_compute_pipeline_state(&self.partial);
        for (i, b) in [q, k, v, self.raw].into_iter().enumerate() {
            bind(enc, i as u64, b);
        }
        for (i, x) in [history, rows, parts, DIM, HEADS, 2, HEADS * DIM, 2 * DIM]
            .into_iter()
            .enumerate()
        {
            scalar(enc, 4 + i as u64, &(x as u32));
        }
        scalar(enc, 12, &(1.0f32 / 16.0));
        enc.dispatch_thread_groups(
            MTLSize::new(2, rows.div_ceil(4) as u64, parts as u64),
            MTLSize::new(128, 1, 1),
        );
        enc.set_compute_pipeline_state(&self.merge);
        bind(enc, 0, self.raw);
        bind(enc, 1, out);
        scalar(enc, 2, &((rows * HEADS) as u32));
        scalar(enc, 3, &(parts as u32));
        enc.dispatch_thread_groups(
            MTLSize::new((rows * HEADS) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_scratch_is_bounded_before_encoding() {
        assert_eq!(scratch_bytes(4, 16), Some(528_384));
        assert_eq!(scratch_bytes(12, 6), Some(594_432));
        assert_eq!(scratch_bytes(16, 4), Some(528_384));
        assert_eq!(scratch_bytes(60, 2), Some(990_720));
        assert_eq!(scratch_bytes(64, 3), Some(1_585_152));
        assert!(scratch_bytes(64, 8).unwrap() > RAW_BYTES);
        assert!(scratch_bytes(128, 2).is_none());
        assert!(partitions(128).is_empty());
        assert!(scratch_bytes(usize::MAX, usize::MAX).is_none());
    }
}
