//! The multilingual-e5-small sentence encoder on the CPU, with the standard library alone.
//!
//! An application opens one model file and gets one vector of length 1 for each text:
//!
//! ```no_run
//! use lattice_encoder::{Encoder, Role};
//!
//! # fn main() -> Result<(), lattice_encoder::Error> {
//! let encoder = Encoder::open(std::fs::File::open("multilingual-e5-small.lattice")?)?;
//! let question = encoder.encode(Role::Query, "where is the harbour at night?")?;
//! let document = encoder.encode(Role::Passage, "A lighthouse shows the way in.")?;
//! let score: f32 = question.iter().zip(&document).map(|(a, b)| a * b).sum();
//! # Ok(())
//! # }
//! ```
//!
//! The crate starts no thread, keeps no global state and writes no log. [`Encoder::encode`] takes
//! `&self`: several threads can share one encoder, and each text gets the same bits on every
//! thread and on every processor.
//!
//! [`Encoder::open`] leaves the word table on disk and reads individual rows on demand.
//! The caller verifies the file and keeps it unchanged while in use.
//!
//! [`StrictEncoder`] verifies the bytes during load and can retain an in-memory snapshot.
//! It rejects truncation and returns counts and a separate identity for ordered normalization.
//!
//! All 23 unsafe blocks are in lanes.rs, including four in a test.
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod file;
mod forward;
mod kernels;
mod lanes;
mod strict;
mod tokenizer;
pub use strict::{
    Batch, Embedding, Identity, Mean, MeanBatch, Pin, RequestError, Sha256, StrictEncoder,
    WordStorage,
};
#[cfg(any(test, feature = "write"))]
pub mod write;

#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "write"))]
pub use tokenizer::Tokenizer;

/// The most pieces of a text that [`Encoder::encode`] reads, those of its prefix among them.
pub const MAX_PIECES: usize = file::POSITIONS - 2;

/// What a text is for. The model was trained with a different prefix for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A question or a search.
    Query,
    /// A text to be found.
    Passage,
}

/// One model file, ready to encode.
pub struct Encoder {
    words: file::Words,
    shape: forward::Shape,
    weights: Vec<f32>,
    positions: Vec<f32>,
    space: String,
    sources: String,
    query_prefix: String,
    passage_prefix: String,
    units: Vec<u32>,
    pool: String,
    classes: Vec<[u32; 3]>,
    child_start: Vec<u32>,
    edge_byte: Vec<u8>,
    edge_child: Vec<u32>,
    terminal: Vec<u32>,
    scores: Vec<f32>,
    added: Vec<(String, u32)>,
    min_score: f32,
    bos: u32,
    eos: u32,
    unk: u32,
}

impl Encoder {
    /// The vector of `text`, of length 1.
    ///
    /// What comes after the first [`MAX_PIECES`] pieces of a longer text is left out, and the call
    /// does not say so. [`Encoder::pieces`] gives the number before that.
    ///
    /// # Errors
    /// When a word row cannot be read, or the content of the file gives no vector.
    pub fn encode(&self, role: Role, text: &str) -> Result<Vec<f32>, Error> {
        let hidden = self.embed(&self.tokenize(role, text)?)?;
        lanes::forward(
            self.shape,
            &self.weights,
            hidden,
            kernels::Output::Unit,
            &mut || false,
        )
        .filter(|vector| {
            // Where the squares are too small or too large for f32, the length comes out wrong.
            let square: f32 = vector.iter().map(|x| x * x).sum();
            (square - 1.0).abs() < 1e-3
        })
        .ok_or(Error::File("the weights give no vector of length 1"))
    }

    /// The number of pieces of `text` with the prefix of its role, however many there are.
    ///
    /// It runs no layer of the model and reads no word row.
    ///
    /// # Errors
    /// When the content of the file gives no pieces.
    pub fn pieces(&self, role: Role, text: &str) -> Result<usize, Error> {
        // The marks at the start and at the end are not counted.
        Ok(self.split(role, text, usize::MAX)?.count - 2)
    }

    /// The pieces that [`Encoder::encode`] reads for `text`, with the marks around them.
    #[doc(hidden)]
    pub fn tokenize(&self, role: Role, text: &str) -> Result<Vec<u32>, Error> {
        Ok(self.split(role, text, MAX_PIECES)?.ids)
    }

    fn split(&self, role: Role, text: &str, most: usize) -> Result<tokenizer::Pieces, Error> {
        let prefix = match role {
            Role::Query => &self.query_prefix,
            Role::Passage => &self.passage_prefix,
        };
        self.tokenizer()
            .tokenize(&[prefix, text].concat(), most)
            .map_err(Error::File)
    }

    fn tokenizer(&self) -> tokenizer::Tokenizer<'_> {
        tokenizer::Tokenizer {
            units: &self.units,
            pool: &self.pool,
            classes: &self.classes,
            child_start: &self.child_start,
            edge_byte: &self.edge_byte,
            edge_child: &self.edge_child,
            terminal: &self.terminal,
            scores: &self.scores,
            added: &self.added,
            min_score: self.min_score,
            bos: self.bos,
            eos: self.eos,
            unk: self.unk,
        }
    }

    /// The name of the vector space. Vectors can be compared when their names are equal.
    pub fn space(&self) -> &str {
        &self.space
    }

    /// The files that this model was made from, as its writer named them.
    pub fn sources(&self) -> &str {
        &self.sources
    }
}

/// Why a model file could not be used.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Reading the file failed.
    Io(std::io::Error),
    /// The content of the file is wrong; the text says what.
    File(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "reading the model file: {error}"),
            Self::File(what) => write!(f, "model file: {what}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::File(_) => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
