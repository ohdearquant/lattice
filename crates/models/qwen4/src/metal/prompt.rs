//! Encode a prompt one layer at a time. The sequence owns all persistent state.

use lattice_metal_runtime::At;
use lattice_metal_runtime::context::COMMANDS;

use super::moe::{ROUNDED_ROWS, Records, widest};
use super::*;

const MIN_ROWS: usize = 8;
const BLOCK: usize = 1024;

pub(super) struct Prompt {
    pub(super) capacity: usize,
    streams: Streams,
    rotations: Buffer,
    pub(super) records: Vec<Records>,
}

impl Prompt {
    fn new(decoder: &Decoder, capacity: usize) -> Result<Self, InferenceError> {
        let device = &decoder.context.device;
        let round = decoder.kernels.round();
        let rounded = (round && capacity >= ROUNDED_ROWS).then(|| widest(&decoder.config));
        let mut records = Vec::new();
        // Only the single row that produces logits runs the last layer's experts.
        for layer in &decoder.layers[..decoder.layers.len() - 1] {
            let next = (layer.moe).records(device, capacity, records.first(), rounded)?;
            records.push(next);
        }
        Ok(Self {
            capacity,
            streams: Streams::new(device, &decoder.config, capacity, round)?,
            rotations: floats(
                device,
                "prompt rotations",
                &[capacity, decoder.config.rope.rotary_dim],
            )?,
            records,
        })
    }
}

#[derive(Clone, Copy)]
struct Block<'a> {
    sequence: &'a Sequence,
    turns: Turns<'a>,
    count: usize,
    purpose: Purpose,
}

impl Decoder {
    pub(super) fn run_prompt(
        &mut self,
        sequence: &mut Sequence,
        inputs: &[StepInput],
    ) -> Result<DecoderStep, InferenceError> {
        let can_group = self.kernels.products.is_some()
            && self.config.moe.num_experts <= 256
            && self.config.moe.experts_per_token <= 8;
        let mut chunks = inputs.chunks(BLOCK);
        let mut result = None;
        while let Some(chunk) = chunks.next() {
            let final_chunk = chunks.len() == 0;
            if can_group && chunk.len() >= MIN_ROWS {
                // Release smaller storage before growing it, including on allocation failure.
                let mut stage = match self.prompt.take().filter(|p| p.capacity >= chunk.len()) {
                    Some(old) => old,
                    None => Prompt::new(self, chunk.len())?,
                };
                let purpose = if final_chunk {
                    Purpose::Logits
                } else {
                    Purpose::Context
                };
                let outcome = self.consume(sequence, chunk, purpose, Some(&mut stage));
                self.prompt = Some(stage);
                result = outcome?;
            } else {
                for (row, &input) in chunk.iter().enumerate() {
                    let purpose = if final_chunk && row + 1 == chunk.len() {
                        Purpose::Logits
                    } else {
                        Purpose::Context
                    };
                    result = self.run(sequence, input, purpose)?;
                }
            }
        }
        result.ok_or_else(|| invalid("missing prompt result".into()))
    }

    pub(super) fn run(
        &mut self,
        sequence: &mut Sequence,
        input: StepInput,
        purpose: Purpose,
    ) -> Result<Option<DecoderStep>, InferenceError> {
        self.consume(sequence, &[input], purpose, None)
    }

    fn consume(
        &mut self,
        sequence: &mut Sequence,
        inputs: &[StepInput],
        purpose: Purpose,
        stage: Option<&mut Prompt>,
    ) -> Result<Option<DecoderStep>, InferenceError> {
        let streams = stage.as_ref().map_or(&self.streams, |p| &p.streams);
        self.before.clone_from(&sequence.before);
        self.rotations.clear();
        self.rotations
            .reserve_exact(inputs.len() * (self.config.rope.rotary_dim / 2));
        let mut count = 0;
        let mut failed = None;
        for (i, input) in inputs.iter().enumerate() {
            if let (Some(rows), Some(embedding)) = (&mut self.rows, &streams.embedding) {
                match rows.look_up(input.token, &self.before) {
                    // SAFETY: the buffer comes from `floats`, in shared memory, and the values from
                    // the CPU. The commands of earlier inputs are over, and those of these inputs
                    // are not submitted yet.
                    Ok(values) => unsafe {
                        context::write_at(embedding, i * values.len(), values);
                    },
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
                rows.remember(input.token, &mut self.before);
            }
            let embedding = self.embedding.row(input.token);
            let copies = self.config.residual.streams;
            for stream in 0..copies {
                let offset = (i * copies + stream) * embedding.len();
                // SAFETY: as for the row above.
                unsafe { context::write_at(&streams.values, offset, &embedding) };
            }
            self.rotations
                .extend(self.config.rope.turns(input.position));
            count += 1;
        }
        if count != 0 {
            sequence.prepare_save();
            // When pre-reading stopped early, all successful rows are context. Only
            // publish after every command and every expert record has been checked.
            let turns = Turns {
                tokens: &self.rotations,
                table: None,
                saved: &sequence.group_turns,
                pairs: self.config.rope.rotary_dim / 2,
                first: sequence.tokens,
                size: self.config.sparse_attention.group_size,
            };
            let purpose = if failed.is_some() {
                Purpose::Context
            } else {
                purpose
            };
            let block = Block {
                sequence,
                turns,
                count,
                purpose,
            };
            let mut submitted = false;
            let outcome = match stage {
                Some(p) if count >= MIN_ROWS => self.group(block, p, &mut submitted),
                prepared => self.singles(block, prepared.map(|p| &p.streams), &mut submitted),
            };
            let output = match outcome {
                Ok(output) => output,
                Err(error) => {
                    sequence.failed = submitted;
                    return Err(error);
                }
            };
            let last = count - 1;
            if let Some(start) = last.checked_sub((sequence.tokens + last) % turns.size) {
                let pairs = turns.pairs;
                let first = &self.rotations[start * pairs..(start + 1) * pairs];
                sequence.group_turns.clear();
                sequence.group_turns.extend_from_slice(first);
            }
            sequence.tokens += count;
            std::mem::swap(&mut sequence.before, &mut self.before);
            if failed.is_none() {
                return Ok(output);
            }
        }
        Err(failed.unwrap_or_else(|| invalid("no prepared input".into())))
    }

    fn singles(
        &self,
        block: Block<'_>,
        prepared: Option<&Streams>,
        submitted: &mut bool,
    ) -> Result<Option<DecoderStep>, InferenceError> {
        let sequence = block.sequence;
        for row in 0..block.count {
            let logits = block.purpose == Purpose::Logits && row + 1 == block.count;
            self.context.run(|enc| {
                if row == 0 {
                    sequence.copy_saved(&self.kernels, enc)?;
                }
                let pass = Pass {
                    enc,
                    kernels: &self.kernels,
                    streams: &self.streams,
                    sparse: &self.sparse,
                    tokens: sequence.tokens + row,
                    count: 1,
                };
                // A short prefix left by a failed read has already been copied to
                // the staging buffer. Never read those table rows a second time.
                if let Some(source) = prepared {
                    self.copy_row(
                        enc,
                        &source.values,
                        &self.streams.values,
                        row,
                        self.config.residual_width(),
                    )?;
                    if let (Some(from), Some(to), Some(n)) = (
                        &source.embedding,
                        &self.streams.embedding,
                        &self.config.ngram,
                    ) {
                        self.copy_row(enc, from, to, row, n.embed_dim)?;
                    }
                }
                for (index, (layer, state)) in self.layers.iter().zip(&sequence.layers).enumerate()
                {
                    layer.input(&pass, state)?;
                    let only_history = !logits && index + 1 == self.layers.len();
                    layer.encode(
                        &pass,
                        state,
                        block.turns.one(row),
                        &sequence.scores,
                        only_history,
                        None,
                    )?;
                }
                if logits {
                    self.finish(&pass)?;
                }
                *submitted = true;
                Ok(())
            })?;
            let live = self.layers.len() - usize::from(!logits);
            for layer in &self.layers[..live] {
                layer.moe.check()?;
            }
        }
        self.outcome(block, None)
    }

    fn copy_row(
        &self,
        enc: &ComputeCommandEncoderRef,
        src: &Buffer,
        dst: &Buffer,
        row: usize,
        width: usize,
    ) -> Result<(), InferenceError> {
        self.kernels.copy(
            enc,
            At {
                buffer: src,
                offset: (row * width * 4) as u64,
            },
            dst.into(),
            width,
        )
    }

    fn group(
        &self,
        block: Block<'_>,
        stage: &mut Prompt,
        submitted: &mut bool,
    ) -> Result<Option<DecoderStep>, InferenceError> {
        let sequence = block.sequence;
        let len = self.layers.len();
        let parts = len.min(COMMANDS);
        // SAFETY: the stage exclusively owns this shared buffer. Earlier commands
        // have completed, the source is a separate host vector, and every part
        // of this block is submitted after the copy and only reads the table.
        unsafe { context::write_at(&stage.rotations, 0, block.turns.tokens.as_flattened()) };
        let turns = Turns {
            table: Some(&stage.rotations),
            ..block.turns
        };
        self.context.run_parts(0..parts, submitted, |enc, part| {
            if part == 0 {
                sequence.copy_saved(&self.kernels, enc)?;
            }
            let pass = Pass {
                enc,
                kernels: &self.kernels,
                streams: &stage.streams,
                sparse: &self.sparse,
                tokens: sequence.tokens,
                count: block.count,
            };
            for index in part * len / parts..(part + 1) * len / parts {
                let layer = &self.layers[index];
                let state = &sequence.layers[index];
                layer.input(&pass, state)?;
                if index + 1 < len {
                    layer.encode(
                        &pass,
                        state,
                        turns,
                        &sequence.scores,
                        false,
                        Some(&mut stage.records[index]),
                    )?;
                } else {
                    let logits = block.purpose == Purpose::Logits;
                    let count = block.count - usize::from(logits);
                    let prefix = Pass { count, ..pass };
                    layer.encode(&prefix, state, turns, &sequence.scores, true, None)?;
                    if logits {
                        self.copy_row(
                            enc,
                            &stage.streams.values,
                            &self.streams.values,
                            count,
                            self.config.residual_width(),
                        )?;
                        let tail = Pass {
                            streams: &self.streams,
                            tokens: sequence.tokens + count,
                            count: 1,
                            ..pass
                        };
                        layer.encode(
                            &tail,
                            state,
                            block.turns.one(count),
                            &sequence.scores,
                            false,
                            None,
                        )?;
                        self.finish(&tail)?;
                    }
                }
            }
            Ok(())
        })?;
        for record in &stage.records {
            record.check(block.count)?;
        }
        if block.purpose == Purpose::Logits {
            self.layers[len - 1].moe.check()?;
        }
        self.outcome(block, Some(&stage.records))
    }

    fn finish(&self, pass: &Pass<'_>) -> Result<(), InferenceError> {
        self.mixer.encode(pass)?;
        self.head.encode(pass, &pass.streams.mixed, &self.logits)
    }

    fn outcome(
        &self,
        block: Block<'_>,
        records: Option<&[Records]>,
    ) -> Result<Option<DecoderStep>, InferenceError> {
        if block.purpose == Purpose::Context {
            return Ok(None);
        }
        let end = block.sequence.tokens + block.count;
        let mut choices = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            let experts = match records {
                Some(r) if index + 1 < self.layers.len() => r[index].chosen(block.count - 1)?,
                _ => layer.moe.chosen(),
            };
            let groups = match &layer.mixer {
                Mixer::Linear(_) => None,
                Mixer::Sparse(attention) => Some(attention.groups(end)),
            };
            choices.push(LayerChoices { groups, experts });
        }
        // SAFETY: the buffer comes from `floats`, in shared memory, and the commands that write it
        // are over.
        let logits = unsafe { context::read(&self.logits, self.config.vocab_size) };
        Ok(Some(DecoderStep { logits, choices }))
    }
}

impl Layer {
    fn input(&self, pass: &Pass<'_>, state: &LayerState) -> Result<(), InferenceError> {
        match (&self.ngram, &state.ngram) {
            (Some(ngram), Some(kept)) => ngram.encode(pass, kept),
            (None, None) => Ok(()),
            _ => Err(invalid("the sequence was made for other layers".into())),
        }
    }

    fn encode(
        &self,
        pass: &Pass<'_>,
        state: &LayerState,
        turns: Turns<'_>,
        scores: &Buffer,
        history_only: bool,
        records: Option<&mut Records>,
    ) -> Result<(), InferenceError> {
        let mixer = || match (&self.mixer, &state.mixer) {
            (Mixer::Linear(attention), MixerState::Linear(state)) => {
                attention.encode(pass, state, history_only)
            }
            (Mixer::Sparse(attention), MixerState::Sparse(state)) => {
                attention.encode(pass, state, turns, scores, history_only)
            }
            _ => Err(invalid("the sequence was made for other layers".into())),
        };
        if history_only {
            self.attention.encode_input(pass)?;
            return mixer();
        }
        self.attention.encode(pass, mixer)?;
        self.feed_forward
            .encode(pass, || self.moe.encode(pass, records))
    }
}

#[cfg(test)]
mod tests;
