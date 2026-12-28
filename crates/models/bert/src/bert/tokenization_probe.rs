use super::BertModel;
use lattice_tokenizer::{TokenizedInput, Tokenizer};
use std::sync::{Arc, Mutex};

struct Counting {
    inner: Box<dyn Tokenizer>,
    calls: Arc<Mutex<Vec<usize>>>,
}

impl Counting {
    fn record(&self, rows: usize) {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(rows);
    }
}

impl Tokenizer for Counting {
    fn tokenize(&self, text: &str) -> TokenizedInput {
        self.record(1);
        self.inner.tokenize(text)
    }

    fn tokenize_batch(&self, texts: &[&str]) -> Vec<TokenizedInput> {
        self.record(texts.len());
        self.inner.tokenize_batch(texts)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
}

impl BertModel {
    /// Records the row count of each text tokenization on this fixture after limits are set.
    #[doc(hidden)]
    #[must_use]
    pub fn with_tokenization_trace(mut self, calls: Arc<Mutex<Vec<usize>>>) -> Self {
        self.tokenizer = Box::new(Counting {
            inner: self.tokenizer,
            calls,
        });
        self
    }
}
