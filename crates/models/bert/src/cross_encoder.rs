//! Cross-encoder reranking model for BERT/MiniLM-style checkpoints.
//!
//! Wraps `BertModel` with a scalar classifier head to score (query, document)
//! pairs. Requires `classifier.weight [1, hidden_size]` and `classifier.bias [1]`.
//! Complete `pooler.dense.weight` / `pooler.dense.bias` pairs apply BERT's learned
//! dense-plus-tanh pooler before classification. Poolerless checkpoints retain
//! direct CLS classification for compatibility; incomplete poolers are rejected.

use std::path::Path;

use crate::bert::{BertModel, check_encode_working_set};
use crate::lora::BertLoraGeometry;
use lattice_compute::attention::standard::AttentionBuffers;
use lattice_compute::forward::cpu::matmul_bt;
use lattice_compute::lora_hook::LoraHook;
use lattice_compute::pool::cls_pool;
use lattice_inference_core::InferenceError;
use lattice_weights::{CrossEncoderWeights, SafetensorsFile};

/// Cross-encoder reranking model.
///
/// Loads a BERT-style scalar classification checkpoint and scores
/// `(query, document)` pairs as sigmoid probabilities. Uses the learned BERT
/// pooler when present, or direct CLS classification when both pooler tensors
/// are absent.
pub struct CrossEncoderModel {
    bert: BertModel,
    classifier: CrossEncoderWeights,
}

impl CrossEncoderModel {
    /// Load a cross-encoder from a model directory containing `model.safetensors`.
    ///
    /// Returns `Err(InferenceError::UnsupportedModel)` if the tokenizer does not
    /// support pair tokenization, if `type_vocab_size < 2` or the checkpoint has
    /// fewer than two `token_type_embeddings` rows, or if only one of
    /// `pooler.dense.weight` and `pooler.dense.bias` is present, and
    /// `Err(InferenceError::InvalidInput)` if one pair at the tokenizer's length
    /// limit would need an encode working set over the 4 GiB cap.
    pub fn from_directory(dir: &Path) -> Result<Self, InferenceError> {
        let bert = BertModel::from_directory(dir)?;

        if !bert.tokenizer().supports_pair_tokenization() {
            return Err(InferenceError::UnsupportedModel(
                "cross-encoder requires a tokenizer with BERT pair tokenization".to_string(),
            ));
        }
        if bert.config().type_vocab_size < 2 {
            return Err(InferenceError::UnsupportedModel(
                "BERT cross-encoder pair tokenization requires type_vocab_size >= 2".to_string(),
            ));
        }
        if bert.token_type_rows() < 2 {
            return Err(InferenceError::UnsupportedModel(format!(
                "BERT cross-encoder pair tokenization requires at least 2 token_type_embeddings rows, found {}",
                bert.token_type_rows()
            )));
        }

        check_pair_working_set(&bert)?;

        let (pooler_weight, pooler_bias) = bert.pooler_parameters();
        if pooler_weight.is_empty() != pooler_bias.is_empty() {
            return Err(InferenceError::UnsupportedModel(
                "cross-encoder pooler requires both pooler.dense.weight and pooler.dense.bias"
                    .to_string(),
            ));
        }

        let safetensors = SafetensorsFile::open(&dir.join("model.safetensors"))?;
        let classifier = crate::bert::weight_loading::load_classifier_weights(
            &safetensors,
            bert.config().hidden_size,
        )?;

        Ok(Self { bert, classifier })
    }

    /// Compute the feed-forward products of the encoder in 8-bit integers; see
    /// [`BertModel::with_q8_feed_forward`]. Scores move a little, so a threshold chosen with the
    /// model as it was loaded has to be chosen again.
    ///
    /// # Errors
    ///
    /// Returns an error if this CPU has no kernel for the products or if a weight is not finite.
    #[doc(hidden)]
    pub fn with_q8_feed_forward(mut self) -> Result<Self, InferenceError> {
        self.bert = self.bert.with_q8_feed_forward()?;
        Ok(self)
    }

    /// Score a single (query, document) pair; returns sigmoid probability in [0, 1].
    /// The constructor bounds the attention working set at the tokenizer's pair limit.
    pub fn score(&self, query: &str, document: &str) -> f32 {
        let input = self.bert.tokenizer().tokenize_pair(query, document);
        let seq_len = self.bert.usable_len(&input);
        if seq_len == 0 {
            return 0.5;
        }
        let hidden_size = self.bert.config().hidden_size;
        let mut buffers = AttentionBuffers::new(
            seq_len,
            hidden_size,
            self.bert.config().num_attention_heads,
            self.bert.config().intermediate_size,
        );
        let hidden = self.bert.forward_tokenized(&input, &mut buffers);
        let mut pooled = cls_pool(&hidden, seq_len, hidden_size);
        let logit = self.classifier_logit(&hidden[..hidden_size], &mut pooled);
        sigmoid(logit)
    }

    /// Score a query against a batch of documents; returns one sigmoid per document.
    ///
    /// Deterministic: each returned score is bit-identical to what
    /// [`score`](Self::score) would return for that document scored on its own, and
    /// an empty `documents` slice returns an empty vec without touching the model.
    /// Tokenization for a validated `CrossEncoderModel` cannot fail per document
    /// (see [`from_directory`](Self::from_directory)), so one document's input
    /// never poisons the scores of the others in the batch.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use lattice_model_bert::CrossEncoderModel;
    /// # use std::path::Path;
    /// # fn demo() -> Result<(), Box<dyn std::error::Error>> {
    /// // A directory laid out like a Hugging Face `cross-encoder/ms-marco-MiniLM-L-6-v2`
    /// // checkout: `config.json`, `vocab.txt`, `model.safetensors`.
    /// let model = CrossEncoderModel::from_directory(Path::new("ms-marco-MiniLM-L-6-v2"))?;
    /// let scores = model.score_batch(
    ///     "how many calories in an egg",
    ///     &["A large egg has about 78 calories.", "Paris is the capital of France."],
    /// );
    /// assert_eq!(scores.len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    pub fn score_batch(&self, query: &str, documents: &[&str]) -> Vec<f32> {
        documents.iter().map(|doc| self.score(query, doc)).collect()
    }

    /// Score independent documents in the current Rayon pool, in input order.
    ///
    /// Each score has the same bits as [`score_batch`](Self::score_batch) in the same
    /// calling context. Use `pool.install(|| model.score_batch_parallel(query, docs))`
    /// to bound the number of workers. Peak scratch space grows with the number of
    /// workers scoring documents at once. The model weights are shared.
    ///
    /// On macOS, call this inside a Rayon pool to parallelize documents. Outside the
    /// pool it preserves the serial call's choice of matrix kernels. Apple's
    /// Accelerate library can already use several cores, so this may not be faster.
    pub fn score_batch_parallel(&self, query: &str, documents: &[&str]) -> Vec<f32> {
        use lattice_inference_core::pool::prelude::*;

        let Some(chunk) = document_chunk_size(documents.len()) else {
            return self.score_batch(query, documents);
        };
        let mut scores = vec![0.0; documents.len()];
        scores
            .par_chunks_mut(chunk)
            .zip(documents.par_chunks(chunk))
            .for_each(|(out, docs)| {
                for (slot, doc) in out.iter_mut().zip(docs) {
                    *slot = self.score(query, doc);
                }
            });
        scores
    }

    /// Score a single (query, document) pair with a LoRA hook applied during the forward pass.
    ///
    /// Geometry validation is *delegated* to the hook: this method calls
    /// [`LoraHook::validate_geometry`] with the model's BERT dimensions
    /// before the forward pass runs, and maps any `Err` to
    /// [`InferenceError::InvalidInput`]. The trait's default implementation
    /// of that method returns `Ok(())` — it trusts the caller — so an
    /// adapter is checked here only to the extent that its own
    /// implementation checks itself. Adapters obtained through this
    /// workspace's own types (e.g. `lattice_tune::lora::LoraAdapter`)
    /// override it and are validated, so a mismatched one is rejected with a
    /// recoverable error rather than reaching the forward pass.
    pub fn score_with_hook(
        &self,
        query: &str,
        document: &str,
        lora: &dyn LoraHook,
    ) -> Result<f32, InferenceError> {
        self.validate_hook(lora)?;
        self.score_with_validated_hook(query, document, lora)
    }

    fn score_with_validated_hook(
        &self,
        query: &str,
        document: &str,
        lora: &dyn LoraHook,
    ) -> Result<f32, InferenceError> {
        let input = self.bert.tokenizer().tokenize_pair(query, document);
        let seq_len = self.bert.usable_len(&input);
        if seq_len == 0 {
            return Ok(0.5);
        }
        check_encode_working_set(seq_len, self.bert.config())?;
        let hidden_size = self.bert.config().hidden_size;
        let mut buffers = AttentionBuffers::new(
            seq_len,
            hidden_size,
            self.bert.config().num_attention_heads,
            self.bert.config().intermediate_size,
        );
        let hidden = self
            .bert
            .forward_tokenized_with_hook(&input, &mut buffers, lora);
        let mut pooled = cls_pool(&hidden, seq_len, hidden_size);
        let logit = self.classifier_logit(&hidden[..hidden_size], &mut pooled);
        Ok(sigmoid(logit))
    }

    /// Score a query against a batch of documents with a LoRA hook applied during each forward pass.
    ///
    /// Validates the hook's geometry once at the batch boundary, including
    /// for an empty document slice. Documents are processed serially because a
    /// hook can depend on the order of calls to [`LoraHook::apply`].
    pub fn score_batch_with_hook(
        &self,
        query: &str,
        documents: &[&str],
        lora: &dyn LoraHook,
    ) -> Result<Vec<f32>, InferenceError> {
        self.validate_hook(lora)?;

        documents
            .iter()
            .map(|doc| self.score_with_validated_hook(query, doc, lora))
            .collect()
    }

    fn classifier_logit(&self, cls: &[f32], pooled: &mut [f32]) -> f32 {
        let (weight, bias) = self.bert.pooler_parameters();
        if weight.is_empty() {
            return self.classifier.logit(cls);
        }

        let hidden_size = self.bert.config().hidden_size;
        matmul_bt(cls, weight, pooled, 1, hidden_size, hidden_size);
        for (value, &bias) in pooled.iter_mut().zip(bias) {
            *value = (*value + bias).tanh();
        }
        self.classifier.logit(pooled)
    }

    /// Ask a hook to check its own declared geometry against this model's BERT
    /// dimensions, mapping a rejection to [`InferenceError::InvalidInput`].
    fn validate_hook(&self, lora: &dyn LoraHook) -> Result<(), InferenceError> {
        let config = self.bert.config();
        lora.validate_geometry(&BertLoraGeometry::new(
            config.num_hidden_layers,
            config.hidden_size,
            config.intermediate_size,
        ))
        .map_err(InferenceError::InvalidInput)
    }

    /// Access the underlying `BertModel` (for config and tokenizer inspection).
    pub fn bert(&self) -> &BertModel {
        &self.bert
    }
}

fn document_chunk_size(count: usize) -> Option<usize> {
    if count < 2
        || (cfg!(target_os = "macos")
            && lattice_inference_core::pool::current_thread_index().is_none())
    {
        return None;
    }
    let width = lattice_inference_core::pool::current_num_threads();
    (width > 1).then(|| count.div_ceil(width))
}

fn check_pair_working_set(bert: &BertModel) -> Result<(), InferenceError> {
    check_encode_working_set(bert.tokenizer().max_seq_len(), bert.config())
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        let z = (-value).exp();
        1.0 / (1.0 + z)
    } else {
        let z = value.exp();
        z / (1.0 + z)
    }
}

#[cfg(test)]
mod bert_namespace_tests;
#[cfg(test)]
mod tests;
