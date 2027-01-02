//! EmbeddingGemma 2 text embeddings, with no outside packages.
//!
//! Obtain the length and SHA-256 of the converted file from a trusted installation.
//! Open it with [`StrictEncoder::open`] and [`pin`]. Give [`StrictEncoder::embed`] the raw text
//! and its [`Role`]. The application chooses the hash implementation and owns the threads.
//! Raw UTF-8 is bounded by [`MAX_INPUT_BYTES`]. Prefixes and marks count toward [`MAX_PIECES`].
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod file;
mod layers;
mod rows;
mod tensors;
#[cfg(test)]
mod tests;
mod tokenizer;
#[cfg(any(test, feature = "write"))]
pub mod write;

use lattice_encoder::{About, Model, Pieces, file::Words};
pub use lattice_encoder::{
    Batch, Embedding, Error, Identity, Mean, MeanBatch, Pin, RequestError, Role, Sha256,
    WordStorage,
};
pub use layers::team::{Extra, Workers, extra_workspace};
use layers::{Tower, W, Workspace};
pub use rows::TextLayers;
use tokenizer::Tables;

/// A verified file and its vector space. A call runs on its caller's thread.
pub type StrictEncoder = lattice_encoder::StrictEncoder<Text>;

/// Maximum wrapped length, including both marks and the role prefix.
pub const MAX_PIECES: usize = layers::MAX_TOKENS;

// The pinned vocabulary's longest spelling is 31 literal U+2581 (93 UTF-8 bytes).
// Replacing spaces and spelling fallback bytes cannot shorten raw UTF-8.
// Each merge concatenates two spellings. The converter checks this bound.
const PIECE_BYTES: usize = 93;

/// Maximum raw UTF-8 bytes per text, before adding a role prefix.
/// Above this length even [`StrictEncoder::count`] refuses without tokenizing.
pub const MAX_INPUT_BYTES: usize = (MAX_PIECES - 2) * PIECE_BYTES;

/// The vector space of the pinned text model.
pub const LABEL: &str =
    "google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e text mean 512 bf16 f32 v1";

const QUERY: &str = "task: search result | query: ";
const PASSAGE: &str = "title: none | text: ";
const WORDS: usize = 1 << 18;
const WEIGHTS: [u8; 32] = [
    0x19, 0x7a, 0x32, 0x96, 0x5d, 0x4b, 0x11, 0x05, 0xfa, 0xf0, 0x60, 0x41, 0x7b, 0xaa, 0x89, 0x9e,
    0x19, 0x3f, 0xb7, 0x3c, 0xd4, 0x01, 0xf4, 0x2e, 0xc9, 0x29, 0x52, 0x34, 0xd5, 0x55, 0x3d, 0x79,
];
const TOKENIZER: [u8; 32] = [
    0x4d, 0x77, 0x7e, 0xf5, 0xbd, 0xc1, 0xaa, 0x36, 0x22, 0x7a, 0xbd, 0xfb, 0x77, 0xc3, 0xe4, 0x9e,
    0x7b, 0x9c, 0x89, 0x2d, 0x16, 0xe1, 0xb6, 0xbd, 0xa4, 0x1c, 0x39, 0x35, 0x04, 0x82, 0x8b, 0xe4,
];

/// Bind independently trusted file length and SHA-256 to the published source pair.
/// The two arguments describe the converted file, including every word row.
pub fn pin(bytes: u64, sha256: [u8; 32]) -> Pin<'static> {
    Pin {
        bytes,
        sha256,
        weights: WEIGHTS,
        tokenizer: TOKENIZER,
        label: LABEL,
        dimension: W as u32,
        query_prefix: QUERY,
        passage_prefix: PASSAGE,
    }
}

#[doc(hidden)]
pub struct Text {
    words: Words,
    tower: Tower,
    tokenizer: Tables,
    sources: String,
}

impl Model for Text {
    const LIMIT: usize = MAX_PIECES;
    const MAX_INPUT_BYTES: usize = crate::MAX_INPUT_BYTES;

    fn read(
        file: std::fs::File,
        storage: WordStorage,
        observe: impl FnMut(&[u8]),
    ) -> Result<Self, Error> {
        file::open(file, storage, observe)
    }

    fn about(&self) -> About<'_> {
        About {
            space: LABEL,
            sources: &self.sources,
            query_prefix: QUERY,
            passage_prefix: PASSAGE,
            dimension: W,
        }
    }

    fn split(&self, role: Role, text: &str) -> Result<Pieces, Error> {
        let prefix = match role {
            Role::Query => QUERY,
            Role::Passage | Role::PassageStart => PASSAGE,
        };
        Ok(self.tokenizer.pieces(&format!("{prefix}{text}")))
    }

    fn closing_mark(&self) -> u32 {
        tokenizer::CLOSE
    }

    fn sums(&self, ids: &[u32], stop: &mut dyn FnMut() -> bool) -> Result<Option<Vec<f32>>, Error> {
        let scaled = scaled_rows(&self.words, ids)?;
        model_result(self.tower.sum(&scaled, W, &mut Workspace::default(), stop))
    }
}

impl lattice_encoder::Parallel for Text {
    type Workers<'a> = dyn Workers + 'a;

    fn running(workers: &Self::Workers<'_>) -> bool {
        workers.running()
    }

    fn sums_parallel(
        &self,
        ids: &[u32],
        workers: &Self::Workers<'_>,
    ) -> Result<Option<Vec<f32>>, Error> {
        let scaled = scaled_rows(&self.words, ids)?;
        let sums = self.tower.sum_parallel(&scaled, W, workers, &mut || false);
        model_result(sums)
    }
}

pub(crate) fn model_result(
    value: Result<Vec<f32>, layers::Error>,
) -> Result<Option<Vec<f32>>, Error> {
    match value {
        Ok(sum) => Ok(Some(sum)),
        Err(layers::Error::Stopped) => Ok(None),
        Err(_) => Err(Error::File("invalid text layer input or result")),
    }
}

fn scaled_rows(words: &Words, ids: &[u32]) -> Result<Vec<f32>, Error> {
    if !(2..=MAX_PIECES).contains(&ids.len()) || ids.iter().any(|&id| id as usize >= WORDS) {
        return Err(Error::File("invalid word rows"));
    }
    let mut input = Vec::with_capacity(ids.len() * W);
    let mut room = [0; W * 2];
    let scale = (W as f32).sqrt();
    for &id in ids {
        let row = words.row(id, &mut room)?;
        input.extend(
            row.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| layers::widen(u16::from_le_bytes(b)) * scale),
        );
    }
    Ok(input)
}
