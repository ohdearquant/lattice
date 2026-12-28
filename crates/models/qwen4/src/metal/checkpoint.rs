//! A saved position. Its tails stay in the live sequence until the first write past it.

use super::*;

#[derive(Default)]
pub(super) struct Checkpoint {
    tokens: usize,
    logits: Vec<f32>,
    before: VecDeque<u32>,
    group_turns: Vec<[f32; 2]>,
}

impl Decoder {
    /// Like [`Self::prefill`], saving the final position for [`Sequence::restore`].
    /// For one step, pass one input. A successful call replaces the previous position.
    /// The returned scores are the original logits, before sampling.
    ///
    /// The first call allocates room for one saved position, which the sequence keeps.
    ///
    /// # Errors
    ///
    /// The same errors and partial progress as [`Self::prefill`]. An error does not
    /// replace the saved position. A lost sequence still requires a reset.
    pub fn prefill_and_save<'s>(
        &mut self,
        sequence: &'s mut Sequence,
        inputs: &[StepInput],
    ) -> Result<(&'s [f32], Vec<LayerChoices>), InferenceError> {
        self.check(sequence, inputs)?;
        // Nothing is saved yet if there is no room, so the prompt does not use it. The first use
        // of new memory takes time, here beside the prompt and not in the token after it.
        let mut touch = None;
        if sequence.spare.is_empty() {
            sequence.spare = room(&self.context.device, &sequence.layers)?;
            touch = Some(self.context.touch(&sequence.spare)?);
        }
        let step = self.run_prompt(sequence, inputs)?;
        if let Some(touch) = touch {
            touch.finish()?;
        }
        let saved = sequence.saved.get_or_insert_default();
        saved.tokens = sequence.tokens;
        saved.logits = step.logits;
        Ok((&saved.logits, step.choices))
    }
}

/// Buffers as long as the tails of `layers`.
fn room(device: &Device, layers: &[LayerState]) -> Result<Box<[Buffer]>, InferenceError> {
    let tails = layers.iter().flat_map(tails);
    let values = tails.map(|tail| tail.length() as usize / size_of::<f32>());
    values
        .map(|count| floats(device, "saved tail", &[count]))
        .collect()
}

// The suffix can overwrite these rings, memories and open groups. Keys, values
// and completed groups retain the prefix at the restored length.
fn tails(layer: &LayerState) -> impl Iterator<Item = &Buffer> {
    let (first, second) = match &layer.mixer {
        MixerState::Linear(s) => (&s.memory, Some(&s.filter)),
        MixerState::Sparse(s) => (&s.open, None),
    };
    layer.ngram.iter().chain([first]).chain(second)
}

fn tails_mut(layer: &mut LayerState) -> impl Iterator<Item = &mut Buffer> {
    let (first, second) = match &mut layer.mixer {
        MixerState::Linear(s) => (&mut s.memory, Some(&mut s.filter)),
        MixerState::Sparse(s) => (&mut s.open, None),
    };
    layer.ngram.iter_mut().chain([first]).chain(second)
}

impl Sequence {
    /// Return to the last position saved by [`Decoder::prefill_and_save`] and
    /// borrow its original logits. The position stays saved across further appends.
    ///
    /// # Errors
    ///
    /// Returns an error without changing the sequence if no position is saved,
    /// including after [`Self::reset`], or if the sequence was lost.
    pub fn restore(&mut self) -> Result<&[f32], InferenceError> {
        if self.failed {
            return Err(invalid("the sequence was lost when a step failed".into()));
        }
        let Some(saved) = &mut self.saved else {
            return Err(invalid("the sequence has no saved position".into()));
        };
        if self.tokens != saved.tokens {
            let live = self.layers.iter_mut().flat_map(tails_mut);
            for (current, spare) in live.zip(&mut self.spare) {
                std::mem::swap(current, spare);
            }
            std::mem::swap(&mut self.before, &mut saved.before);
            std::mem::swap(&mut self.group_turns, &mut saved.group_turns);
            self.tokens = saved.tokens;
        }
        Ok(&saved.logits)
    }

    /// Keep what the CPU holds of a position that is about to be left.
    pub(super) fn prepare_save(&mut self) {
        if let Some(saved) = self.saved.as_mut().filter(|p| p.tokens == self.tokens) {
            saved.before.clone_from(&self.before);
            saved.group_turns.clone_from(&self.group_turns);
        }
    }

    // Encode in the first command that consumes the new rows. If it is never
    // submitted, the mark is still live and the next attempt repeats the copy.
    pub(super) fn copy_saved(
        &self,
        kernels: &Kernels,
        enc: &ComputeCommandEncoderRef,
    ) -> Result<(), InferenceError> {
        if self.saved.as_ref().is_none_or(|p| p.tokens != self.tokens) {
            return Ok(());
        }
        let live = self.layers.iter().flat_map(tails);
        for (current, spare) in live.zip(&self.spare) {
            kernels.copy(
                enc,
                current.into(),
                spare.into(),
                current.length() as usize / size_of::<f32>(),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests;
