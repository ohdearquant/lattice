//! Paired CPU quality check for the local Qwen4 conversion.

mod tests;

use std::ops::Range;

use lattice_compute::forward::cpu::weight_matrix::CpuWeightStore;
use lattice_inference_core::InferenceError;

use super::{
    DecoderLayer, LayerChoices, Loader, Readout, StepInput, check_token, embed_into, invalid,
    load_embedding,
};
use crate::Qwen4TextConfig;
use crate::convert::checked::{Checkpoint, Pair};

type Result<T> = std::result::Result<T, InferenceError>;

struct Plan<'a> {
    ids: &'a [u32],
    windows: Vec<Range<usize>>,
    rows: usize,
}

impl<'a> Plan<'a> {
    fn new(
        config: &Qwen4TextConfig,
        ids: &'a [u32],
        other: &[u32],
        width: usize,
        stride: usize,
    ) -> Result<Self> {
        if ids != other {
            return Err(invalid("different token sequences".into()));
        }
        if ids.len() < 2
            || stride == 0
            || stride >= width
            || width - 1 > config.max_position_embeddings
        {
            return Err(invalid(format!(
                "invalid windows for {} ids, width {width}, stride {stride}",
                ids.len()
            )));
        }
        for &id in ids {
            check_token(id, config.vocab_size)?;
        }
        let mut windows = Vec::new();
        let mut rows = 0usize;
        for begin in (0..ids.len()).step_by(stride) {
            let end = begin.saturating_add(width).min(ids.len());
            // The last id of a window is a target only.
            let inputs = begin..end - 1;
            rows = rows
                .checked_add(inputs.len())
                .ok_or_else(|| invalid("too many inputs".into()))?;
            windows.push(inputs);
            if end == ids.len() {
                break;
            }
        }
        Ok(Self { ids, windows, rows })
    }

    fn positions(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.windows
            .iter()
            .flat_map(|range| range.clone().enumerate())
    }

    fn run(
        &self,
        config: &Qwen4TextConfig,
        mut source: &Checkpoint<'_>,
        mut observe: impl FnMut(Observation<'_>),
    ) -> Result<Vec<Loss>> {
        // Both arms use identical f32 kernels. Q4 never passes through BF16.
        let store = CpuWeightStore::F32;
        let width = config.residual_width();
        let size = self
            .rows
            .checked_mul(width)
            .ok_or_else(|| invalid("residual size overflow".into()))?;
        let mut bank = Vec::new();
        bank.try_reserve_exact(size)
            .map_err(|e| invalid(format!("residual allocation: {e}")))?;
        bank.resize(size, 0.0);
        {
            let embedding = load_embedding(&mut Loader::new(config, &mut source, store), config)?;
            for ((_, i), row) in self.positions().zip(bank.chunks_exact_mut(width)) {
                embed_into(&embedding, self.ids[i], config.hidden_size, row);
            }
        }
        for index in 0..config.layers.len() {
            let files = source.rows();
            let mut layer =
                DecoderLayer::load_for_scoring(config, index, &mut source, store, Some(files))?;
            for (r, ((position, i), row)) in self
                .positions()
                .zip(bank.chunks_exact_mut(width))
                .enumerate()
            {
                if position == 0 && r != 0 {
                    layer.reset();
                }
                let choices = layer.step(row, StepInput::text(self.ids[i], position))?;
                observe(Observation::Layer(index, r, &choices));
            }
        }
        let head = Readout::load(&mut Loader::new(config, &mut source, store), config)?;
        let mut logits = vec![0.0; config.vocab_size];
        let mut losses = Vec::with_capacity(self.ids.len() - 1);
        for ((_, i), row) in self.positions().zip(bank.chunks_exact(width)) {
            // Replaying the overlap reconstructs state but needs no vocabulary product.
            if i < losses.len() {
                continue;
            }
            let target = self.ids[i + 1];
            head.logits_into(row, &mut logits);
            observe(Observation::Logits(i + 1, &logits));
            losses.push(Loss {
                position: i + 1,
                target,
                nll: nll(&logits, target)?,
            });
        }
        Ok(losses)
    }
}

enum Observation<'a> {
    Layer(usize, usize, &'a LayerChoices),
    Logits(usize, &'a [f32]),
}

#[derive(Debug, PartialEq)]
struct Loss {
    position: usize,
    target: u32,
    nll: f64,
}

fn nll(logits: &[f32], target: u32) -> Result<f64> {
    check_token(target, logits.len())?;
    if !logits.iter().all(|x| x.is_finite()) {
        return Err(invalid("nonfinite logits".into()));
    }
    let peak = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - peak).exp()).sum();
    Ok((peak - f64::from(logits[target as usize])) + sum.ln())
}

#[derive(Debug, PartialEq)]
struct Summary {
    sum: f64,
    mean: f64,
    ppl: f64,
}

#[derive(Debug, PartialEq)]
struct Comparison {
    targets: usize,
    bf16: Summary,
    q4: Summary,
    delta: f64,
    mean_difference: f64,
    standard_error: Option<f64>,
}

impl Comparison {
    fn passes(&self) -> bool {
        self.delta <= 0.3
    }

    fn paired(ids: &[u32], a: &[Loss], b: &[Loss]) -> Result<Self> {
        if a.is_empty() || a.len() != b.len() || a.len() + 1 != ids.len() {
            return Err(invalid("incomplete prediction sequence".into()));
        }
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            for loss in [x, y] {
                if loss.position != i + 1
                    || loss.target != ids[i + 1]
                    || !loss.nll.is_finite()
                    || loss.nll < 0.0
                {
                    return Err(invalid(format!("invalid prediction for target {}", i + 1)));
                }
            }
        }
        let n = a.len() as f64;
        let summarize = |rows: &[Loss]| -> Result<Summary> {
            let sum = rows.iter().map(|x| x.nll).sum::<f64>();
            let mean = sum / n;
            let ppl = mean.exp();
            if !ppl.is_finite() {
                return Err(invalid("nonfinite perplexity".into()));
            }
            Ok(Summary { sum, mean, ppl })
        };
        let bf16 = summarize(a)?;
        let q4 = summarize(b)?;
        let differences = a.iter().zip(b).map(|(x, y)| y.nll - x.nll);
        let mean_difference = differences.clone().sum::<f64>() / n;
        let standard_error = (a.len() > 1).then(|| {
            let ss = differences
                .map(|d| (d - mean_difference).powi(2))
                .sum::<f64>();
            (ss / (n * (n - 1.0))).sqrt()
        });
        Ok(Self {
            targets: a.len(),
            delta: q4.ppl - bf16.ppl,
            bf16,
            q4,
            mean_difference,
            standard_error,
        })
    }
}

fn compare(
    pair: &Pair<'_>,
    bf16_ids: &[u32],
    q4_ids: &[u32],
    width: usize,
    stride: usize,
    mut observe: impl FnMut(usize, Observation<'_>),
) -> Result<Comparison> {
    let plan = Plan::new(&pair.config, bf16_ids, q4_ids, width, stride)?;
    let bf16 = plan.run(&pair.config, &pair.bf16, |event| observe(0, event))?;
    let q4 = plan.run(&pair.config, &pair.q4, |event| observe(1, event))?;
    pair.bf16.check_unchanged()?;
    pair.q4.check_unchanged()?;
    Comparison::paired(plan.ids, &bf16, &q4)
}
