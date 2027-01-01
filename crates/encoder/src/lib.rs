//! What the sentence encoders without outside packages share.
//!
//! An application takes the crate of its model and not this one. That crate passes on the types that
//! it needs from here. The modules, [`Model`] and [`Parallel`] are for those crates alone and can
//! change in any version.
//!
//! All unsafe code of the encoders is in `lanes.rs`.
#![deny(unsafe_code)]
#![warn(missing_docs)]

#[doc(hidden)]
pub mod file;
#[doc(hidden)]
pub mod kernels;
#[doc(hidden)]
pub mod lanes;
mod strict;
#[doc(hidden)]
pub use strict::{About, Model, Parallel, Pieces};
pub use strict::{
    Batch, Embedding, Identity, Mean, MeanBatch, Pin, RequestError, Sha256, StrictEncoder,
    WordStorage,
};

#[cfg(test)]
mod tests;

/// What a text is for. A model is trained with a different prefix for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A question or a search.
    Query,
    /// A text to be found.
    Passage,
    /// As [`Role::Passage`], but of a text with too many tokens only the beginning is read, as much
    /// as the model takes with the prefix and both marks. Each row says how many tokens the whole
    /// text has.
    PassageStart,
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
