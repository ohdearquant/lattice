//! The decoder on the GPU.
//!
//! [`Decoder`] runs the whole model. [`Workspace`] runs one Mamba-2 block, from normalized
//! input to the projection before the residual sum. It is shared by blocks of the same model.
//! Only a sequence's convolution ring and recurrent matrix persist between calls of a block.
//! Both use 32-bit floats.

mod decoder;
mod kernels;
#[cfg(test)]
pub(crate) mod tests;
mod weights;

use std::sync::Arc;

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::context::{self, Context, floats};
use lattice_metal_runtime::conv::{CausalConv, ConvActivation, ConvSizes};
use lattice_metal_runtime::elements;
use lattice_metal_runtime::norm::{GroupNorm, NormScale};
use metal::{Buffer, ComputeCommandEncoderRef, Device};

use self::kernels::{Kernels, Params};
use self::weights::{Projection, finite, upload};
use crate::{LayerKind, NemotronHConfig};

pub use self::decoder::{Decoder, Sequence};
pub use self::weights::{Matrix, MetalWeights};
pub use lattice_metal_runtime::attention::HistoryFormat;
pub use lattice_metal_runtime::experts::{ChosenExpert, SlotMatrices};

type Result<T> = std::result::Result<T, InferenceError>;

fn invalid(reason: &str) -> InferenceError {
    InferenceError::InvalidInput(format!("Nemotron-H Metal: {reason}"))
}

/// Read-only weights for one Mamba-2 layer.
pub struct Block {
    workspace: Arc<()>,
    identity: Arc<()>,
    gate: Projection,
    xbc: Projection,
    time: Projection,
    conv: CausalConv,
    a: Buffer,
    skip: Buffer,
    dt_bias: Buffer,
    norm: GroupNorm,
    output: Projection,
}

/// The history of one sequence at one block.
pub struct State {
    block: Arc<()>,
    memory: Buffer,
    ring: Buffer,
    tokens: usize,
    failed: bool,
}

impl State {
    /// Rows accepted since the last reset.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Discard the history, including the effects of a failed command.
    pub fn reset(&mut self) {
        // SAFETY: these private shared buffers are only used during a synchronous call
        // with exclusive access to the state. Even failed submissions have finished.
        unsafe {
            context::clear(&self.memory);
            context::clear(&self.ring);
        }
        self.tokens = 0;
        self.failed = false;
    }

    fn finish(&mut self, next: usize, submitted: bool, result: Result<()>) -> Result<()> {
        if let Err(e) = result {
            self.failed = submitted;
            return Err(e);
        }
        self.tokens = next;
        Ok(())
    }
}

/// Values of one row in the convolution of a block.
fn channels(config: &NemotronHConfig) -> usize {
    config.mamba_width() + 2 * config.raw.n_groups * config.raw.ssm_state_size
}

/// Room for the rows that run together through one block at a time.
struct Rows {
    capacity: usize,
    /// The input of a block, and then its output.
    io: Buffer,
    gate: Buffer,
    xbc: Buffer,
    time: Buffer,
}

impl Rows {
    fn new(device: &Device, config: &NemotronHConfig, capacity: usize) -> Result<Self> {
        let channels = channels(config);
        let rows = |name, size| floats(device, name, &[capacity, size]);
        Ok(Self {
            capacity,
            io: rows("Mamba activations", channels.max(config.hidden_size()))?,
            gate: rows("Mamba gate", config.mamba_width())?,
            xbc: rows("Mamba convolution input", channels)?,
            time: rows("Mamba time", config.raw.mamba_num_heads)?,
        })
    }
}

/// Scratch space and kernels reused across blocks and sequences on one device.
pub struct Workspace {
    identity: Arc<()>,
    context: Context,
    kernels: Kernels,
    config: NemotronHConfig,
    channels: usize,
    rows: Rows,
    #[cfg(test)]
    encodes: usize,
    #[cfg(test)]
    forbid: bool,
}

impl Workspace {
    /// Allocate room for chunks of up to `capacity` normalized rows.
    ///
    /// # Errors
    ///
    /// Requires 1 to 1,024 rows, up to 128 columns of state per channel, and
    /// a device that can run the kernels and hold the buffers.
    pub fn new(device: &Device, config: &NemotronHConfig, capacity: usize) -> Result<Self> {
        if !(1..=1024).contains(&capacity) {
            return Err(invalid("chunk capacity must be in 1..=1024"));
        }
        let c = &config.raw;
        if c.ssm_state_size > 128 {
            return Err(invalid("more than 128 columns of recurrent state"));
        }
        let channels = channels(config);
        elements(
            "convolution",
            channels,
            c.conv_kernel,
            InferenceError::InvalidInput,
        )?;
        Ok(Self {
            identity: Arc::new(()),
            context: Context::new(device)?,
            kernels: Kernels::new(device)?,
            config: config.clone(),
            channels,
            rows: Rows::new(device, config, capacity)?,
            #[cfg(test)]
            encodes: 0,
            #[cfg(test)]
            forbid: false,
        })
    }

    /// Load a Mamba-2 layer using the names and shapes of its checkpoint.
    ///
    /// # Errors
    ///
    /// Requires a Mamba layer, matrices of the requested dimensions, finite
    /// coefficients, and enough memory for the small weights.
    pub fn load(&self, layer: usize, source: &mut dyn MetalWeights) -> Result<Block> {
        if self.config.layers().get(layer) != Some(&LayerKind::Mamba) {
            return Err(invalid("expected a Mamba layer"));
        }
        let device = &self.context.device;
        let c = &self.config.raw;
        let width = self.config.mamba_width();
        let hidden = self.config.hidden_size();
        let heads = c.mamba_num_heads;
        let channels = self.channels;
        let name = |suffix: &str| format!("backbone.layers.{layer}.mixer.{suffix}");
        let input = source.matrix(&name("in_proj.weight"), [width + channels + heads, hidden])?;
        let output = source.matrix(&name("out_proj.weight"), [hidden, width])?;
        let mut tensor = |suffix: &str, shape: &[usize]| -> Result<Buffer> {
            let name = name(suffix);
            let mut data = finite(source, &name, shape)?;
            if suffix == "A_log" {
                for v in &mut data {
                    *v = -v.exp();
                    if !v.is_finite() {
                        return Err(invalid("decay coefficient overflows"));
                    }
                }
            }
            upload(device, &name, &data)
        };
        let device_id = device.registry_id();
        let filter = tensor("conv1d.weight", &[channels, 1, c.conv_kernel])?;
        let bias = tensor("conv1d.bias", &[channels])?;
        let sizes = ConvSizes {
            channels,
            taps: c.conv_kernel,
            dilation: 1,
        };
        Ok(Block {
            workspace: Arc::clone(&self.identity),
            identity: Arc::new(()),
            gate: input.view(device_id, 0, width, hidden)?,
            xbc: input.view(device_id, width, channels, hidden)?,
            time: input.view(device_id, width + channels, heads, hidden)?,
            conv: CausalConv::new(&filter, sizes, ConvActivation::Silu)?.with_bias(&bias)?,
            a: tensor("A_log", &[heads])?,
            skip: tensor("D", &[heads])?,
            dt_bias: tensor("dt_bias", &[heads])?,
            norm: GroupNorm::with_scale(
                NormScale::Direct,
                Some(&tensor("norm.weight", &[width])?),
                [c.n_groups, width / c.n_groups],
                c.layer_norm_epsilon,
            )?,
            output: output.view(device_id, 0, hidden, width)?,
        })
    }

    fn check_block(&self, block: &Block) -> Result<()> {
        if !Arc::ptr_eq(&self.identity, &block.workspace) {
            return Err(invalid("block belongs to another workspace"));
        }
        Ok(())
    }

    /// Start an independent history for `block`.
    ///
    /// # Errors
    ///
    /// Refuses another workspace's block and reports allocation failures.
    pub fn state(&self, block: &Block) -> Result<State> {
        self.check_block(block)?;
        let device = &self.context.device;
        let mut state = State {
            block: Arc::clone(&block.identity),
            memory: floats(
                device,
                "Mamba state",
                &[self.config.mamba_width(), self.config.raw.ssm_state_size],
            )?,
            ring: floats(device, "Mamba history", &[block.conv.kept_values()])?,
            tokens: 0,
            failed: false,
        };
        state.reset();
        Ok(state)
    }

    /// Run one normalized row. The returned row precedes the residual sum.
    ///
    /// # Errors
    ///
    /// As for [`Self::chunk`], also refusing anything other than one complete row.
    pub fn step(&mut self, block: &Block, state: &mut State, input: &[f32]) -> Result<&[f32]> {
        if input.len() != self.config.hidden_size() {
            return Err(invalid("step needs exactly one row"));
        }
        self.chunk(block, state, input)
    }

    /// Run consecutive normalized rows. The output has the same shape as the input.
    ///
    /// # Errors
    ///
    /// Rejects incompatible histories, empty or partial rows, and chunks outside
    /// the allocated capacity before encoding. A device error after submission
    /// requires [`State::reset`] before using the history again.
    pub fn chunk(&mut self, block: &Block, state: &mut State, input: &[f32]) -> Result<&[f32]> {
        self.check_block(block)?;
        if !Arc::ptr_eq(&block.identity, &state.block) {
            return Err(invalid("state belongs to another block"));
        }
        if state.failed {
            return Err(invalid("reset the failed state first"));
        }
        let hidden = self.config.hidden_size();
        if !input.len().is_multiple_of(hidden) {
            return Err(invalid("partial input row"));
        }
        let count = input.len() / hidden;
        if !(1..=self.rows.capacity).contains(&count) {
            return Err(invalid("empty or oversized chunk"));
        }
        let next = state
            .tokens
            .checked_add(count)
            .ok_or_else(|| invalid("token count overflow"))?;
        let (c, rows) = (&self.config.raw, &self.rows);
        let width = self.config.mamba_width();
        for (buffer, words) in [
            (&rows.io, count * hidden.max(self.channels)),
            (&rows.gate, count * width),
            (&rows.xbc, count * self.channels),
            (&rows.time, count * c.mamba_num_heads),
            (&state.memory, width * c.ssm_state_size),
            (&state.ring, block.conv.kept_values()),
        ] {
            if buffer.length() < (words * 4) as u64 {
                return Err(invalid("short buffer for Mamba state or work"));
            }
        }

        #[cfg(test)]
        assert!(!self.forbid, "a rejected call reached the input write");
        // SAFETY: private shared storage, checked above. The previous submission has
        // finished and exclusive access to the workspace rules out an input alias.
        unsafe { context::write_at(&rows.io, 0, input) };
        #[cfg(test)]
        {
            self.encodes += 1;
            self.kernels.products.set(0);
        }
        let mut submitted = false;
        let result = self
            .context
            .run_parts(std::iter::once(()), &mut submitted, |enc, ()| {
                self.encode(enc, block, state, &self.rows, count)
            });
        state.finish(next, submitted, result)?;
        let first = self.rows.io.contents().cast::<f32>();
        // SAFETY: io comes from floats, is aligned and covers the checked output.
        // All GPU writes have finished. Its next use requires a new exclusive borrow.
        Ok(unsafe { std::slice::from_raw_parts(first, input.len()) })
    }

    fn encode(
        &self,
        enc: &ComputeCommandEncoderRef,
        block: &Block,
        state: &State,
        rows: &Rows,
        count: usize,
    ) -> Result<()> {
        let kernels = &self.kernels;
        let Rows {
            io,
            gate,
            xbc,
            time,
            ..
        } = rows;
        let product = |matrix: &Projection, input: &Buffer, output: &Buffer| {
            matrix.encode(enc, kernels, input, output, count)
        };
        product(&block.gate, io, gate)?;
        product(&block.xbc, io, xbc)?;
        product(&block.time, io, time)?;
        // The projections have consumed the input. Reuse it for the filtered rows,
        // then the raw convolution input for the normalized readout.
        kernels
            .conv
            .encode_rows(enc, &block.conv, state.tokens, count, xbc, &state.ring, io)?;
        kernels.scan(
            enc,
            [
                io,
                time,
                &block.dt_bias,
                &block.a,
                &block.skip,
                &state.memory,
                gate,
            ],
            &self.params(count),
        );
        kernels
            .norm
            .encode_rows(enc, &block.norm, count, gate, xbc)?;
        product(&block.output, xbc, io)
    }

    fn params(&self, count: usize) -> Params {
        let c = &self.config.raw;
        Params {
            width: self.config.mamba_width() as u32,
            channels: self.channels as u32,
            heads: c.mamba_num_heads as u32,
            head_width: c.mamba_head_dim as u32,
            groups: c.n_groups as u32,
            columns: c.ssm_state_size as u32,
            count: count as u32,
        }
    }
}
