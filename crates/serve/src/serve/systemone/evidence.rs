//! Optional local observation of the text-only System One worker.
//! The scorer renders its own prompt and does not read a Hugging Face chat template.

use super::score::{response_from_logits, row_labels};
use super::{
    DeciderConfig, SystemOneResponse, parse_decider_config, prepare_request, resolve_labels,
};
use crate::serve::lora::{AdapterIndex, LoraSelection};
use crate::serving_provider::providers::qwen::worker::decider_runtime;
use crate::serving_runtime::{QwenMetalRuntime, ScoreEnd, score_rows_within};
use crate::serving_worker::ScoreRow;
use lattice_inference::option_scoring::DecisionLabelTable;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use lattice_weights::bounded_config::read_config_json_bounded;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

type Hash = [u8; 32];
type Index = Arc<RwLock<AdapterIndex>>;

fn serialize_revision<S: serde::Serializer>(value: &str, writer: S) -> Result<S::Ok, S::Error> {
    writer.serialize_str(value)
}

fn digest(bytes: &[u8]) -> Hash {
    Sha256::digest(bytes).into()
}

fn floats(hash: &mut Sha256, values: &[f32]) {
    // One bounded block even for the tied embedding, with no native-endian cast.
    let mut bytes = [0; 4096];
    for block in values.chunks(1024) {
        for (slot, value) in bytes.chunks_exact_mut(4).zip(block) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        hash.update(&bytes[..block.len() * 4]);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct Applied {
    id: u32,
    scale_bits: u32,
}

fn selection(entries: &[LoraSelection]) -> Vec<Applied> {
    entries
        .iter()
        .map(|entry| Applied {
            id: entry.id,
            scale_bits: entry.scale.to_bits(),
        })
        .collect()
}

fn applied(index: &Index) -> Vec<Applied> {
    let snapshot = index
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    selection(&snapshot.applied)
}

/// The worker instance and its inputs. An empty applied list means base.
#[derive(Debug, Serialize)]
pub struct LoadRecord {
    /// Time spent hashing the staged weights, already included in worker loading.
    #[serde(skip)]
    pub weight_digest_elapsed: Duration,
    load_id: [u8; 16],
    weights_sha256: Hash,
    tensors: usize,
    config_sha256: Hash,
    tokenizer_sha256: Hash,
    decider_config_sha256: Hash,
    template_sha256: Hash,
    settings_sha256: Hash,
    backend: &'static str,
    label_format: &'static str,
    context: usize,
    applied: Vec<Applied>,
}

/// Measurement boundaries in the existing, unrecorded upload.
#[doc(hidden)]
pub enum LoadStage {
    /// The model owns these BF16-source tensors before Metal construction.
    Cpu {
        wide: usize,
        compact: usize,
        context: usize,
    },
    /// Metal is ready. Borrowed probes still hold the staged model here.
    Metal { context: usize },
}

/// CPU staging for an unrecorded upload measurement.
#[doc(hidden)]
#[derive(Clone, Copy, Default)]
pub enum Staging {
    /// Expand all source tensors.
    #[default]
    F32,
    /// Keep eligible matrices compact.
    Bf16,
    /// Expand the tied embedding and keep the projections compact.
    WideTable,
}

impl From<bool> for Staging {
    fn from(compact: bool) -> Self {
        if compact { Self::Bf16 } else { Self::F32 }
    }
}

#[derive(Default)]
pub(crate) struct Inputs<'a> {
    pub(crate) stop: Option<&'a mut dyn FnMut(LoadStage) -> bool>,
    pub(crate) staging: Staging,
    pub(crate) consume: bool,
    config: Option<Hash>,
    tokenizer: Option<Hash>,
    weights: Option<(Hash, usize, Duration)>,
}

impl Inputs<'_> {
    pub(crate) fn config(&mut self, bytes: &[u8]) {
        self.config = Some(digest(bytes));
    }

    pub(crate) fn tokenizer(&mut self, bytes: &[u8]) {
        if self.stop.is_none() {
            self.tokenizer = Some(digest(bytes));
        }
    }

    pub(crate) fn upload(
        &mut self,
        visit: impl FnOnce(&mut dyn FnMut(&[f32])) -> Option<usize>,
    ) -> Result<(), String> {
        self.weights = None;
        let started = Instant::now();
        let mut hash = Sha256::new();
        let mut count = 0;
        let expected = visit(&mut |values| {
            floats(&mut hash, values);
            count += 1;
        })
        .ok_or("recording requires dense F32 staging")?;
        if count == 0 || count != expected {
            return Err("incomplete upload observation".into());
        }
        self.weights = Some((hash.finalize().into(), count, started.elapsed()));
        Ok(())
    }

    fn finish(
        self,
        decider: &[u8],
        labels: &DecisionLabelTable,
        requested_context: usize,
        context: usize,
        index: &Index,
    ) -> Result<LoadRecord, String> {
        let (weights_sha256, tensors, weight_digest_elapsed) =
            self.weights.ok_or("no upload observation")?;
        let config_sha256 = self.config.ok_or("no model configuration observation")?;
        let tokenizer_sha256 = self.tokenizer.ok_or("no tokenizer observation")?;
        let decider_config_sha256 = digest(decider);
        let template_sha256 = digest(include_bytes!("prompt.rs"));
        let backend = "qwen35-metal/safetensors";
        let label_format = "systemone/letters-then-single-token-pairs";
        let settings = serde_json::to_vec(&(
            "systemone/v1",
            backend,
            label_format,
            requested_context,
            context,
            config_sha256,
            decider_config_sha256,
            &labels.labels,
            &labels.ids,
            &labels.open_ids,
            digest(include_bytes!("request.rs")),
            digest(include_bytes!("text.rs")),
            digest(include_bytes!("json.rs")),
        ))
        .map_err(|e| e.to_string())?;
        let mut load_id = [0; 16];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut load_id))
            .map_err(|e| e.to_string())?;
        Ok(LoadRecord {
            weight_digest_elapsed,
            load_id,
            weights_sha256,
            tensors,
            config_sha256,
            tokenizer_sha256,
            decider_config_sha256,
            template_sha256,
            settings_sha256: digest(&settings),
            backend,
            label_format,
            context,
            applied: applied(index),
        })
    }
}

/// Raw option logits hashed as little-endian F32 before calibration.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct RowRecord {
    load_id: [u8; 16],
    request_sha256: Hash,
    #[serde(serialize_with = "serialize_revision")]
    draft_revision: Arc<str>,
    request_row: usize,
    call_row: usize,
    logits_sha256: Hash,
    applied: Vec<Applied>,
}

pub(crate) struct Recording {
    index: Index,
    load_id: [u8; 16],
    request_sha256: Hash,
    draft_revision: Arc<str>,
    rows: Vec<RowRecord>,
}

impl Recording {
    pub(crate) fn row(&mut self, call_row: usize, logits: &[f32]) {
        let mut hash = Sha256::new();
        floats(&mut hash, logits);
        self.rows.push(RowRecord {
            load_id: self.load_id,
            request_sha256: self.request_sha256,
            draft_revision: Arc::clone(&self.draft_revision),
            request_row: self.rows.len(),
            call_row,
            logits_sha256: hash.finalize().into(),
            applied: applied(&self.index),
        });
    }
}

/// A response and its worker observations, before assigning an experiment arm.
pub struct Pass {
    /// Same calibrated result as the System One route.
    pub response: SystemOneResponse,
    rows: Vec<RowRecord>,
}

impl Pass {
    /// Refuse a missing observation or a claim that differs in id, order or scale.
    pub fn check(&self, claimed: &[LoraSelection]) -> Result<&[RowRecord], &'static str> {
        if self.rows.is_empty() {
            return Err("no recorded scores");
        }
        let expected = selection(claimed);
        if self.rows.iter().any(|row| row.applied != expected) {
            return Err("claimed adapters differ from scored adapters");
        }
        Ok(&self.rows)
    }
}

/// A text-only worker owned by the calling thread. No server or file writer.
pub struct Worker {
    runtime: QwenMetalRuntime,
    index: Index,
    tokenizer: BpeTokenizer,
    labels: DecisionLabelTable,
    config: DeciderConfig,
    context: usize,
    load: Option<LoadRecord>,
}

impl Worker {
    /// Build the serving worker on a dense Safetensors checkpoint.
    pub fn load(dir: &Path, context: usize, record: bool) -> Result<Self, String> {
        Self::open(dir, context, record.then(Inputs::default))?
            .ok_or_else(|| "unexpected stop during load".into())
    }

    /// Load with recording off. Returning true at a boundary drops the partial worker.
    #[doc(hidden)]
    pub fn measure_load(
        dir: &Path,
        context: usize,
        staging: impl Into<Staging>,
        stop: impl FnMut(LoadStage) -> bool,
    ) -> Result<Option<Self>, String> {
        Self::measure_upload(dir, context, staging.into(), false, stop)
    }

    /// Measure unrecorded uploads while varying only the lifetime of the CPU model.
    #[doc(hidden)]
    pub fn measure_upload(
        dir: &Path,
        context: usize,
        staging: Staging,
        consume: bool,
        mut stop: impl FnMut(LoadStage) -> bool,
    ) -> Result<Option<Self>, String> {
        Self::open(
            dir,
            context,
            Some(Inputs {
                stop: Some(&mut stop),
                staging,
                consume,
                ..Inputs::default()
            }),
        )
    }

    fn open(
        dir: &Path,
        context: usize,
        mut inputs: Option<Inputs<'_>>,
    ) -> Result<Option<Self>, String> {
        let text =
            read_config_json_bounded(&dir.join("decider_config.json"), "decider_config.json")
                .map_err(|e| e.to_string())?;
        let config = parse_decider_config(&text).map_err(|e| e.to_string())?;
        let index = Index::default();
        let Some((runtime, tokenizer, actual)) =
            decider_runtime(dir, context, Arc::clone(&index), inputs.as_mut())?
        else {
            return Ok(None);
        };
        let labels = resolve_labels(&tokenizer, config.max_options).map_err(|e| e.to_string())?;
        let load = inputs
            .filter(|i| i.stop.is_none())
            .map(|i| i.finish(text.as_bytes(), &labels, context, actual, &index))
            .transpose()?;
        Ok(Some(Self {
            runtime,
            index,
            tokenizer,
            labels,
            config,
            context: actual,
            load,
        }))
    }

    /// The sole load record for this instance, absent with recording off.
    pub fn load_record(&self) -> Option<&LoadRecord> {
        self.load.as_ref()
    }

    /// Score one exact UTF-8 request. The digest is over the unmodified request bytes.
    pub fn score(
        &mut self,
        body: &str,
        request_sha256: [u8; 32],
        draft_revision: &str,
    ) -> Result<Pass, String> {
        self.score_with(body, request_sha256, draft_revision, |_| {})
    }

    /// Inspect each uncalibrated row without activating the recorder.
    #[doc(hidden)]
    pub fn score_with(
        &mut self,
        body: &str,
        request_sha256: [u8; 32],
        draft_revision: &str,
        mut inspect: impl FnMut(&[f32]),
    ) -> Result<Pass, String> {
        if self.load.is_some()
            && (digest(body.as_bytes()) != request_sha256 || draft_revision.trim().is_empty())
        {
            return Err("missing draft revision or mismatched request digest".into());
        }
        let mut prepared = prepare_request(&self.tokenizer, &self.labels, &self.config, body)
            .map_err(|e| e.to_string())?;
        let mut rows = Vec::with_capacity(prepared.prompt.rows.len());
        for (i, row) in prepared.prompt.rows.iter_mut().enumerate() {
            if row.ids.len() > self.context {
                return Err(format!("row {i} exceeds the model context"));
            }
            let labels =
                row_labels(&prepared.label_ids, i, row.nopts).map_err(|e| e.to_string())?;
            rows.push(ScoreRow {
                ids: std::mem::take(&mut row.ids),
                labels: labels.to_vec(),
            });
        }
        self.runtime.recording = self.load.as_ref().map(|load| Recording {
            index: Arc::clone(&self.index),
            load_id: load.load_id,
            request_sha256,
            draft_revision: Arc::from(draft_revision),
            rows: Vec::with_capacity(rows.len()),
        });
        let result = score_rows_within(&mut self.runtime, &rows, None, &mut || false);
        let recording = self.runtime.recording.take();
        let logits = match result {
            ScoreEnd::Scored(scores) => scores?,
            _ => return Err("incomplete scoring run".into()),
        };
        if logits.len() != rows.len()
            || logits
                .iter()
                .zip(&rows)
                .any(|(values, row)| values.len() != row.labels.len())
            || recording
                .as_ref()
                .is_some_and(|r| r.rows.len() != rows.len())
        {
            return Err("incomplete row observations".into());
        }
        for row in &logits {
            inspect(row);
        }
        let response = response_from_logits::<String>(&prepared, logits.into_iter().map(Ok))
            .map_err(|e| e.to_string())?;
        Ok(Pass {
            response,
            rows: recording.map(|r| r.rows).unwrap_or_default(),
        })
    }
}

#[cfg(test)]
mod tests;
