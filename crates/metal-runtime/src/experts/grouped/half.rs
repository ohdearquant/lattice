//! The grouped products on the matrix units, with both factors rounded to half precision.

use super::*;
use crate::half::{HalfInputs, MOST_VECTORS, SIDE, THREADS};

// Byte offsets of the parts of the shader's `ExpertWork`.
const INVALID: u64 = 12;
const OFFSETS: u64 = 112;
const JOBS: u64 = OFFSETS + 4 * 257;

/// The inputs of a task in each tier.
const ROWS: [u32; 3] = [32, 64, MOST_VECTORS];

impl Tiles {
    /// A tile of 32 inputs takes as long as a smaller one would: unpacking the weights dominates.
    pub(super) fn half(p: Shape) -> Self {
        let (first, down) = (p.width.div_ceil(SIDE), p.stripe.div_ceil(SIDE));
        Self {
            most: [ROWS[0], ROWS[1]],
            rows: ROWS,
            grid: [first, first, first, down, down, down],
        }
    }
}

/// The vectors to make room for with `ranks` inputs: the tile of the last one can start there.
pub(super) fn vectors(ranks: u32) -> u32 {
    ranks + MOST_VECTORS - 1
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Inputs {
    columns: u32,
    share: u32,
}

/// The shader's `HalfExpert`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Product {
    stride: u64,
    rows: u32,
    columns: u32,
    start: u32,
    span: u32,
    stage: u32,
    reserved: u32,
}

/// The kernels of the products.
#[derive(Clone)]
pub(crate) struct HalfExperts {
    inputs: ComputePipelineState,
    /// For the gate and for the projection.
    products: [ComputePipelineState; 3],
    /// For the values. They are multiplied by the gate, or squared where there is none.
    values: [ComputePipelineState; 3],
}

impl HalfExperts {
    pub(crate) fn new(
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let pipeline = |name| simd_pipeline(device, library, name, THREADS.into(), runtime);
        let products = [
            pipeline("expert_half_32")?,
            pipeline("expert_half_64")?,
            pipeline("expert_half_128")?,
        ];
        Ok(Self {
            inputs: pipeline("expert_half_inputs")?,
            values: products.clone(),
            products,
        })
    }

    /// The same kernels for experts without a gate, from the library of [`new`](Self::new).
    pub(super) fn squared(
        &self,
        device: &Device,
        library: &Library,
        runtime: fn(String) -> InferenceError,
    ) -> Result<Self, InferenceError> {
        let pipeline = |name| simd_pipeline(device, library, name, THREADS.into(), runtime);
        Ok(Self {
            values: [
                pipeline("expert_half_squared_32")?,
                pipeline("expert_half_squared_64")?,
                pipeline("expert_half_squared_128")?,
            ],
            ..self.clone()
        })
    }

    /// Everything after the tasks of `step` are known.
    pub(super) fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        step: &Step<'_>,
        room: &HalfInputs,
    ) {
        let (p, layer, v) = (step.p, step.layer, step.vectors);
        let (hidden, width) = (layer.hidden, layer.width);
        self.round(enc, step, room, v.input, [hidden, p.chosen]);
        let gate = layer.gate.map(|gate| (0, gate));
        for (stage, matrices) in gate.into_iter().chain([(1, layer.up)]) {
            let product = Product {
                stride: matrices.stride,
                rows: width,
                columns: hidden,
                start: 0,
                span: width,
                stage,
                reserved: 0,
            };
            self.multiply(enc, step, room, matrices, v.inner, product);
        }
        self.round(enc, step, room, v.inner, [width, 1]);
        for start in (0..hidden).step_by(p.stripe as usize) {
            let product = Product {
                stride: layer.down.stride,
                rows: hidden,
                columns: width,
                start,
                span: p.stripe,
                stage: 2,
                reserved: 0,
            };
            let to = &step.batch.contributions;
            self.multiply(enc, step, room, layer.down, to, product);
            step.reduce(enc, start);
        }
    }

    fn round(
        &self,
        enc: &ComputeCommandEncoderRef,
        step: &Step<'_>,
        room: &HalfInputs,
        from: &Buffer,
        [columns, share]: [u32; 2],
    ) {
        let t = &step.batch.tables;
        enc.set_compute_pipeline_state(&self.inputs);
        bind(enc, 0, from);
        bind(enc, 1, &room.values);
        bind(enc, 2, &room.scales);
        scalar(enc, 3, &Inputs { columns, share });
        bind(enc, 4, &t.index);
        enc.set_buffer(5, Some(&t.work), INVALID);
        let ranks = u64::from(step.p.vectors * step.p.chosen);
        enc.dispatch_thread_groups(
            MTLSize::new(ranks, 1, 1),
            MTLSize::new(THREADS.into(), 1, 1),
        );
    }

    /// One dispatch for each tier.
    fn multiply(
        &self,
        enc: &ComputeCommandEncoderRef,
        step: &Step<'_>,
        room: &HalfInputs,
        matrices: &SlotMatrices,
        to: &Buffer,
        product: Product,
    ) {
        let t = &step.batch.tables;
        let grid = if product.stage == 2 { 3 } else { 0 };
        let pipelines = if product.stage == 1 {
            &self.values
        } else {
            &self.products
        };
        for (tier, pipeline) in pipelines.iter().enumerate() {
            enc.set_compute_pipeline_state(pipeline);
            bind(enc, 0, &room.values);
            enc.set_buffer(1, Some(&matrices.buffer), matrices.offset);
            bind(enc, 2, to);
            scalar(enc, 3, &product);
            bind(enc, 4, &room.scales);
            bind(enc, 5, &t.index);
            bind(enc, 6, step.slots());
            enc.set_buffer(7, Some(&t.work), 4 * tier as u64);
            enc.set_buffer(8, Some(&t.work), OFFSETS);
            enc.set_buffer(9, Some(&t.work), JOBS + 4 * 512 * tier as u64);
            step.dispatch_tasks(enc, grid + tier, THREADS.into());
        }
    }
}
