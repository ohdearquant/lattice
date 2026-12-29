//! Many tokens in one pass through the layers.

use lattice_metal_runtime::context::COMMANDS;

use super::*;

/// The fewest tokens that run together. The products of fewer rows are as fast one by one.
pub(super) const MIN_ROWS: usize = 8;
/// The most tokens that run together.
pub(super) const BLOCK: usize = 1024;
/// The fewest tokens whose expert products round their factors on GPUs with matrix units. Fewer
/// spread too thinly over the experts to fill the tiles of these products.
const ROUNDED_ROWS: usize = 256;

/// Room for the vectors of a part of a prompt, and the experts that it chose.
pub(super) struct Prompt {
    rows: Rows,
    pub(super) vectors: Vectors,
    /// One for each layer that all tokens run and that holds experts.
    batches: Vec<Option<ExpertBatch>>,
}

impl Prompt {
    fn new(decoder: &Decoder, capacity: usize) -> Result<Self> {
        let workspace = &decoder.workspace;
        let (device, config) = (&workspace.context.device, &workspace.config);
        let (c, hidden) = (&config.raw, config.hidden_size());
        let shared = c.moe_shared_expert_intermediate_size;
        let mut batches: Vec<Option<ExpertBatch>> = Vec::new();
        for layer in &decoder.layers[..decoder.kept_layers()] {
            let Mixer::Moe(moe) = &layer.mixer else {
                batches.push(None);
                continue;
            };
            let batch = match batches.iter().flatten().next() {
                Some(first) => first.next_layer(device, None)?,
                None => {
                    let mut batch = ExpertBatch::squared(device, &moe.routed, capacity)?;
                    if decoder.kernels.rounds && capacity >= ROUNDED_ROWS {
                        let columns = hidden.max(c.moe_intermediate_size);
                        batch.round_inputs(device, columns, ROUNDED_ROWS as u32)?;
                    }
                    batch
                }
            };
            batches.push(Some(batch));
        }
        // The shared expert keeps its products and its output there at the same time.
        let inner = match batches.iter().flatten().next() {
            Some(batch) => batch.inner_values().max(capacity * (shared + hidden)),
            None => 0,
        };
        Ok(Self {
            rows: Rows::new(device, config, capacity)?,
            vectors: Vectors::new(device, config, capacity, inner)?,
            batches,
        })
    }

    pub(super) fn batch(&self, layer: usize) -> Option<&ExpertBatch> {
        self.batches.get(layer)?.as_ref()
    }

    /// Refuse a choice that the GPU could not make.
    pub(super) fn check(&self, count: usize) -> Result<()> {
        let mut batches = self.batches.iter().flatten();
        batches.try_for_each(|batch| batch.check_rows(count))
    }
}

impl Decoder {
    /// The most rows that have run together so far fit into this many.
    #[cfg(test)]
    pub(crate) fn room(&self) -> usize {
        self.prompt
            .as_ref()
            .map_or(0, |prompt| prompt.rows.capacity)
    }

    /// Run checked tokens together, and compute the logits of the last one if asked to.
    pub(super) fn group(
        &mut self,
        sequence: &mut Sequence,
        tokens: &[u32],
        logits: bool,
    ) -> Result<()> {
        // Release smaller storage before the allocation of larger one, also if that fails.
        let old = self.prompt.take();
        let mut prompt = match old.filter(|prompt| prompt.rows.capacity >= tokens.len()) {
            Some(prompt) => prompt,
            None => Prompt::new(self, tokens.len())?,
        };
        let result = self.run(sequence, tokens, logits, Some(&mut prompt));
        self.prompt = Some(prompt);
        result
    }

    pub(super) fn encode_rows(
        &self,
        sequence: &Sequence,
        prompt: &mut Prompt,
        count: usize,
        logits: bool,
        submitted: &mut bool,
    ) -> Result<()> {
        let Prompt {
            rows,
            vectors,
            batches,
            ..
        } = prompt;
        let kept = self.kept_layers();
        let parts = kept.clamp(1, COMMANDS);
        let context = &self.workspace.context;
        context.run_parts(0..parts, submitted, |enc, part| {
            let pass = Pass {
                enc,
                rows,
                vectors,
                tokens: sequence.tokens,
                count,
            };
            for index in part * kept / parts..(part + 1) * kept / parts {
                self.encode_layer(pass, sequence, index, batches[index].as_mut())?;
            }
            if !logits || part + 1 < parts {
                return Ok(());
            }
            let width = self.workspace.config.hidden_size();
            let last = At {
                buffer: &vectors.hidden,
                offset: ((count - 1) * width * 4) as u64,
            };
            let copy = &self.kernels.copy;
            copy.encode(enc, last, width, (&self.vectors.hidden).into())?;
            let tail = Pass {
                rows: &self.workspace.rows,
                vectors: &self.vectors,
                tokens: sequence.tokens + count - 1,
                count: 1,
                ..pass
            };
            self.finish(tail, sequence)
        })
    }
}
