//! A blocking encoder for callers that compare vectors across requests.

use crate::{Error, Role};
use std::{fmt, fs::File};

/// The pieces of one text, with the marks around them.
#[doc(hidden)]
pub struct Pieces {
    /// At most [`Model::LIMIT`] of them.
    pub ids: Vec<u32>,
    /// How many there are.
    pub count: usize,
}

/// What a model file says about itself.
#[doc(hidden)]
pub struct About<'a> {
    pub space: &'a str,
    pub sources: &'a str,
    pub query_prefix: &'a str,
    pub passage_prefix: &'a str,
    pub dimension: usize,
}

/// What [`StrictEncoder`] needs from a model.
#[doc(hidden)]
pub trait Model: Sized {
    /// The most pieces of one text, with the marks around them.
    const LIMIT: usize;
    /// Raw UTF-8 bytes per text, before any scan or role prefix.
    const MAX_INPUT_BYTES: usize = usize::MAX;
    /// Shows every byte of the file to `observe` once and in order.
    fn read(file: File, storage: WordStorage, observe: impl FnMut(&[u8])) -> Result<Self, Error>;
    fn about(&self) -> About<'_>;
    /// The prefix of `role` stands before `text` once.
    fn split(&self, role: Role, text: &str) -> Result<Pieces, Error>;
    /// The mark after the last piece.
    fn closing_mark(&self) -> u32;
    /// The sum of the last row of each piece, or nothing when `stop` said so between two layers.
    fn sums(&self, ids: &[u32], stop: &mut dyn FnMut() -> bool) -> Result<Option<Vec<f32>>, Error>;
}

/// A model that can share a single text across threads lent by its caller.
#[doc(hidden)]
pub trait Parallel: Model {
    /// The model crate defines what the host can lend for this call.
    type Workers<'a>: ?Sized;
    fn running(workers: &Self::Workers<'_>) -> bool;
    fn sums_parallel(
        &self,
        ids: &[u32],
        workers: &Self::Workers<'_>,
    ) -> Result<Option<Vec<f32>>, Error>;
}

/// The caller supplies a fresh SHA-256 state from its existing implementation.
pub trait Sha256 {
    /// Absorb this slice in order.
    fn update(&mut self, bytes: &[u8]);
    /// Return the SHA-256 of the concatenated slices.
    fn finish(self) -> [u8; 32];
}

/// Trusted installation data, obtained independently of the file being opened.
#[derive(Clone, Copy, Debug)]
pub struct Pin<'a> {
    /// Exact length of the converted file.
    pub bytes: u64,
    /// SHA-256 of the entire converted file.
    pub sha256: [u8; 32],
    /// SHA-256 of the source model.safetensors, verified at conversion.
    pub weights: [u8; 32],
    /// SHA-256 of the source tokenizer.json, verified at conversion.
    pub tokenizer: [u8; 32],
    /// Original label written by the converter, including the model revision.
    pub label: &'a str,
    /// Number of output components.
    pub dimension: u32,
    /// Literal prefix for a query, including whitespace.
    pub query_prefix: &'a str,
    /// Literal prefix for a passage, including whitespace.
    pub passage_prefix: &'a str,
}

/// How to retain word rows after hashing the entire file.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum WordStorage {
    /// Keep the handle and read rows on demand. The host must prevent writes and
    /// truncation from before loading until the last call returns. A read-only
    /// handle alone does not guarantee this.
    PrivateFile,
    /// Retain the exact word bytes hashed during load. Release the handle.
    Snapshot,
}

/// The verified vector space shared by both roles. Compare all fields.
/// The application binds its own document projection and scoring policy separately.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Identity {
    /// Source label, execution policy and converted-file digest, distinct from the name in the file.
    pub model: String,
    /// Digest of the consumed artifact, including the converted tables and position rows.
    pub sha256: [u8; 32],
    /// Digest of the original weights as recorded by the trusted converter.
    pub weights: [u8; 32],
    /// Digest of the original tokenizer as recorded by the trusted converter.
    pub tokenizer: [u8; 32],
    /// Prefix actually applied to a query.
    pub query_prefix: String,
    /// Prefix actually applied to a passage.
    pub passage_prefix: String,
    /// Number of components in each vector.
    pub dimension: u32,
}

/// A model with a verified identity. Each call runs on its caller's thread.
pub struct StrictEncoder<M> {
    model: M,
    identity: Identity,
}

/// All rows in input order. A failed request yields no partial batch.
#[derive(Debug)]
#[non_exhaustive]
pub struct Batch<'a> {
    /// Verified identity of the encoder that produced every row.
    pub identity: &'a Identity,
    /// The selected prefix.
    pub role: Role,
    /// One entry per input.
    pub rows: Vec<Embedding>,
}

/// One unit vector and its actual input cost.
#[derive(Debug)]
#[non_exhaustive]
pub struct Embedding {
    /// Number of tokens read, including prefix and both boundary marks.
    pub tokens: usize,
    /// Number of tokens of the whole text, counted in the same way. It is more than `tokens` only
    /// where [`Role::PassageStart`] left out the end.
    pub total: usize,
    /// Mean pooled in f32 and normalized once with ordered binary64 arithmetic.
    pub vector: Vec<f32>,
}

/// Checked means for a caller that owns the final normalization.
#[derive(Debug)]
#[non_exhaustive]
pub struct MeanBatch<'a> {
    /// Target space after the caller applies ordered L2 once.
    pub identity: &'a Identity,
    /// The selected prefix.
    pub role: Role,
    /// One mean per input, in request order.
    pub rows: Vec<Mean>,
}

/// A pooled row before L2 normalization.
#[derive(Debug)]
#[non_exhaustive]
pub struct Mean {
    /// Token count including the prefix and both boundary marks.
    pub tokens: usize,
    /// Number of tokens of the whole text, counted in the same way. It is more than `tokens` only
    /// where [`Role::PassageStart`] left out the end.
    pub total: usize,
    /// Finite, nonzero vector of component means in f32.
    pub values: Vec<f32>,
}

/// Why an entire request was refused.
#[derive(Debug)]
#[non_exhaustive]
pub enum RequestError {
    /// The batch has no items.
    EmptyBatch,
    /// A blank input.
    Empty {
        /// Zero-based position in the batch.
        index: usize,
    },
    /// A raw text exceeded its model's byte budget before tokenization.
    TooManyBytes {
        /// Zero-based position in the batch.
        index: usize,
        /// Original UTF-8 length in bytes, excluding any prefix.
        actual: usize,
        /// Maximum permitted length in bytes.
        limit: usize,
    },
    /// The first input with too many tokens, in a role that reads a text whole.
    TooLong {
        /// Zero-based position in the batch.
        index: usize,
        /// Full count including the role prefix and both marks.
        actual: usize,
        /// Maximum supported count, including the same marks.
        limit: usize,
    },
    /// The caller stopped the work or its deadline expired.
    Stopped,
    /// Reading or evaluating the model failed.
    Model(Error),
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBatch => f.write_str("empty batch"),
            Self::Empty { index } => write!(f, "blank text at index {index}"),
            Self::TooManyBytes {
                index,
                actual,
                limit,
            } => write!(
                f,
                "input at index {index} has {actual} UTF-8 bytes, limit {limit}"
            ),
            Self::TooLong {
                index,
                actual,
                limit,
            } => write!(
                f,
                "input at index {index} has {actual} tokens, limit {limit}"
            ),
            Self::Stopped => f.write_str("embedding request stopped"),
            Self::Model(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RequestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Model(error) = self {
            Some(error)
        } else {
            None
        }
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(64);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

impl<M: Model> StrictEncoder<M> {
    /// Load from byte zero using positional reads. The host chooses the word storage
    /// and supplies a fresh SHA-256 state. No path is opened and the cursor is unchanged.
    ///
    /// # Errors
    /// Refuses malformed model data, read errors or any disagreement with the pin.
    pub fn open(
        file: File,
        pin: Pin<'_>,
        storage: WordStorage,
        mut hash: impl Sha256,
    ) -> Result<Self, Error> {
        if file.metadata()?.len() != pin.bytes {
            return Err(Error::File("unexpected file length"));
        }
        let mut bytes = 0;
        let model = M::read(file, storage, |block| {
            bytes += block.len() as u64;
            hash.update(block);
        })?;
        let sha256 = hash.finish();
        if bytes != pin.bytes || sha256 != pin.sha256 {
            return Err(Error::File("file digest or byte count mismatch"));
        }
        let sources = format!(
            "model.safetensors sha256={}\ntokenizer.json sha256={}",
            hex(&pin.weights),
            hex(&pin.tokenizer)
        );
        let about = model.about();
        if about.sources != sources
            || about.space.trim().is_empty()
            || about.space != pin.label
            || about.dimension != pin.dimension as usize
            || about.query_prefix == about.passage_prefix
            || about.query_prefix != pin.query_prefix
            || about.passage_prefix != pin.passage_prefix
        {
            return Err(Error::File("encoder manifest mismatch"));
        }
        let identity = Identity {
            model: format!(
                "{} lattice-encoder/cpu-v1 mean-f32 l2-ordered-f64-v1 sha256={}",
                about.space,
                hex(&sha256)
            ),
            sha256,
            weights: pin.weights,
            tokenizer: pin.tokenizer,
            query_prefix: about.query_prefix.into(),
            passage_prefix: about.passage_prefix.into(),
            dimension: about.dimension as u32,
        };
        Ok(Self { model, identity })
    }

    /// The space to use for count, embedding and comparison.
    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    fn pieces(&self, role: Role, text: &str, index: usize) -> Result<Pieces, RequestError> {
        if text.len() > M::MAX_INPUT_BYTES {
            return Err(RequestError::TooManyBytes {
                index,
                actual: text.len(),
                limit: M::MAX_INPUT_BYTES,
            });
        }
        if text.trim().is_empty() {
            return Err(RequestError::Empty { index });
        }
        self.model.split(role, text).map_err(RequestError::Model)
    }

    /// Within the raw byte limit, count all pieces including the role prefix and both marks,
    /// even above the piece limit.
    /// Reads no word rows.
    ///
    /// # Errors
    /// Rejects raw text above the model's byte limit, then blank or unencodable input.
    /// The index for one text is zero.
    pub fn count(&self, role: Role, text: &str) -> Result<usize, RequestError> {
        Ok(self.pieces(role, text, 0)?.count)
    }

    /// Exact token IDs including the role prefix and both marks, as a call of that role reads them.
    ///
    /// # Errors
    /// Rejects inputs over the byte or piece limit, blank or unencodable inputs.
    /// [`Role::PassageStart`] has no piece limit.
    /// The index for one text is zero.
    /// Overlong errors carry the full count and the limit.
    pub fn tokenize(&self, role: Role, text: &str) -> Result<Vec<u32>, RequestError> {
        Ok(self.checked_ids(role, text, 0)?.ids)
    }

    fn checked_ids(&self, role: Role, text: &str, index: usize) -> Result<Pieces, RequestError> {
        let mut pieces = self.pieces(role, text, index)?;
        let limit = M::LIMIT;
        if pieces.count > limit && role == Role::PassageStart {
            pieces.ids.truncate(limit - 1);
            pieces.ids.push(self.model.closing_mark());
        } else if pieces.count > limit {
            return Err(RequestError::TooLong {
                index,
                actual: pieces.count,
                limit,
            });
        }
        Ok(pieces)
    }

    /// Apply the prefix once to each raw text. The host bounds batch bytes and
    /// concurrency. Supply a stop or deadline check, or `|| false` for no deadline.
    /// It runs before each tokenization, before each forward pass, between
    /// successive layers and before return. A layer in progress runs to completion.
    ///
    /// # Errors
    /// Refuses empty batches and checks every text before reading any word rows.
    /// Discards the entire result on cancellation, read failure or an invalid vector.
    pub fn embed(
        &self,
        role: Role,
        texts: &[&str],
        stop: impl FnMut() -> bool,
    ) -> Result<Batch<'_>, RequestError> {
        self.embed_by(role, texts, stop, M::sums)
    }

    fn embed_by(
        &self,
        role: Role,
        texts: &[&str],
        stop: impl FnMut() -> bool,
        forward: impl Fn(&M, &[u32], &mut dyn FnMut() -> bool) -> Result<Option<Vec<f32>>, Error>,
    ) -> Result<Batch<'_>, RequestError> {
        let rows = self.collect_rows(role, texts, stop, forward, |tokens, total, mut vector| {
            ordered_mean(&mut vector, tokens, self.identity.dimension as usize)?;
            Ok(Embedding {
                tokens,
                total,
                vector,
            })
        })?;
        Ok(Batch {
            identity: &self.identity,
            role,
            rows,
        })
    }

    /// Return the same pooled means as [`Self::embed`] before L2 normalization.
    ///
    /// The caller must apply the final step once to enter the reported space.
    /// Sum the squares in component order in f64, take the square root, divide
    /// each component by that length in f64 and round each quotient to f32.
    ///
    /// # Errors
    /// The same input checks, cancellation points and whole-batch rejection as [`Self::embed`].
    pub fn means(
        &self,
        role: Role,
        texts: &[&str],
        stop: impl FnMut() -> bool,
    ) -> Result<MeanBatch<'_>, RequestError> {
        self.means_by(role, texts, stop, M::sums)
    }

    fn means_by(
        &self,
        role: Role,
        texts: &[&str],
        stop: impl FnMut() -> bool,
        forward: impl Fn(&M, &[u32], &mut dyn FnMut() -> bool) -> Result<Option<Vec<f32>>, Error>,
    ) -> Result<MeanBatch<'_>, RequestError> {
        let rows = self.collect_rows(role, texts, stop, forward, |tokens, total, mut values| {
            checked_mean(&mut values, tokens, self.identity.dimension as usize)?;
            Ok(Mean {
                tokens,
                total,
                values,
            })
        })?;
        Ok(MeanBatch {
            identity: &self.identity,
            role,
            rows,
        })
    }

    fn collect_rows<T>(
        &self,
        role: Role,
        texts: &[&str],
        mut stop: impl FnMut() -> bool,
        forward: impl Fn(&M, &[u32], &mut dyn FnMut() -> bool) -> Result<Option<Vec<f32>>, Error>,
        finish: impl Fn(usize, usize, Vec<f32>) -> Result<T, Error>,
    ) -> Result<Vec<T>, RequestError> {
        let check = |stopped: bool| {
            if stopped {
                Err(RequestError::Stopped)
            } else {
                Ok(())
            }
        };
        if texts.is_empty() {
            return Err(RequestError::EmptyBatch);
        }
        let inputs = texts
            .iter()
            .enumerate()
            .map(|(index, text)| {
                check(stop())?;
                self.checked_ids(role, text, index)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut rows = Vec::with_capacity(inputs.len());
        for Pieces { ids, count } in inputs {
            check(stop())?;
            let sums = forward(&self.model, &ids, &mut stop);
            let vector = sums
                .map_err(RequestError::Model)?
                .ok_or(RequestError::Stopped)?;
            rows.push(finish(ids.len(), count, vector).map_err(RequestError::Model)?);
        }
        check(stop())?;
        Ok(rows)
    }
}

impl<M: Parallel> StrictEncoder<M> {
    /// As [`Self::embed`], with the caller's workers sharing each text.
    ///
    /// # Errors
    /// The same checks and whole-batch rejection as [`Self::embed`]. The workers
    /// supply the stop check and must finish before the call returns.
    pub fn embed_parallel(
        &self,
        role: Role,
        texts: &[&str],
        workers: &M::Workers<'_>,
    ) -> Result<Batch<'_>, RequestError> {
        self.embed_by(
            role,
            texts,
            || !M::running(workers),
            |model, ids, _| model.sums_parallel(ids, workers),
        )
    }

    /// As [`Self::means`], with the caller's workers sharing each text.
    ///
    /// # Errors
    /// The same checks and whole-batch rejection as [`Self::embed_parallel`].
    pub fn means_parallel(
        &self,
        role: Role,
        texts: &[&str],
        workers: &M::Workers<'_>,
    ) -> Result<MeanBatch<'_>, RequestError> {
        self.means_by(
            role,
            texts,
            || !M::running(workers),
            |model, ids, _| model.sums_parallel(ids, workers),
        )
    }
}

fn checked_mean(vector: &mut [f32], count: usize, width: usize) -> Result<f64, Error> {
    if vector.len() != width || count == 0 {
        return Err(Error::File("invalid pooled shape"));
    }
    let mut sum = 0.0_f64;
    for x in vector.iter_mut() {
        *x /= count as f32;
        let y = f64::from(*x);
        sum += y * y;
    }
    if !sum.is_finite() || sum == 0.0 {
        return Err(Error::File("non-finite or zero mean"));
    }
    Ok(sum)
}

// l2-ordered-f64-v1 over the f32 mean, before any other normalization.
fn ordered_mean(vector: &mut [f32], count: usize, width: usize) -> Result<(), Error> {
    let norm = checked_mean(vector, count, width)?.sqrt();
    for x in vector {
        *x = (f64::from(*x) / norm) as f32;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn rejects_invalid_means() {
    for x in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(ordered_mean(&mut [x, -x], 1, 2).is_err());
    }
    assert!(ordered_mean(&mut [1.0], 1, 2).is_err());
    assert!(ordered_mean(&mut [1.0], 0, 1).is_err());
    for x in [f32::MIN_POSITIVE, f32::MAX] {
        let mut vector = [x, -x];
        ordered_mean(&mut vector, 1, 2).unwrap();
        assert_eq!(
            vector,
            [
                std::f32::consts::FRAC_1_SQRT_2,
                -std::f32::consts::FRAC_1_SQRT_2
            ]
        );
    }
}

#[cfg(test)]
mod parallel_tests {
    use super::*;
    use std::cell::Cell;

    struct Small;
    impl Model for Small {
        const LIMIT: usize = 3;
        fn read(_: File, _: WordStorage, _: impl FnMut(&[u8])) -> Result<Self, Error> {
            unreachable!()
        }
        fn about(&self) -> About<'_> {
            unreachable!()
        }
        fn split(&self, role: Role, text: &str) -> Result<Pieces, Error> {
            let mut ids = vec![if role == Role::Query { 2 } else { 3 }];
            ids.extend(text.bytes().map(u32::from));
            let count = ids.len();
            ids.truncate(Self::LIMIT);
            Ok(Pieces { ids, count })
        }
        fn closing_mark(&self) -> u32 {
            1
        }
        fn sums(
            &self,
            ids: &[u32],
            _: &mut dyn FnMut() -> bool,
        ) -> Result<Option<Vec<f32>>, Error> {
            Ok(Some(vec![
                ids[0] as f32,
                -(ids[1] as f32 + ids[ids.len() - 1] as f32),
            ]))
        }
    }
    impl Parallel for Small {
        type Workers<'a> = Cell<usize>;
        fn running(_: &Self::Workers<'_>) -> bool {
            true
        }
        fn sums_parallel(
            &self,
            ids: &[u32],
            count: &Self::Workers<'_>,
        ) -> Result<Option<Vec<f32>>, Error> {
            count.set(count.get() + 1);
            self.sums(ids, &mut || false)
        }
    }
    fn small() -> StrictEncoder<Small> {
        StrictEncoder {
            model: Small,
            identity: Identity {
                model: "small".into(),
                sha256: [1; 32],
                weights: [2; 32],
                tokenizer: [3; 32],
                query_prefix: "q".into(),
                passage_prefix: "d".into(),
                dimension: 2,
            },
        }
    }

    #[test]
    fn only_the_start_of_a_long_passage_is_read_where_the_caller_asks() {
        let encoder = small();
        let (start, calls) = (Role::PassageStart, Cell::new(0));
        // One prefix piece and two letters fit. A fourth piece puts the mark in the last place.
        for (text, ids) in [
            ("ab", [3, 97, 98]),
            ("abc", [3, 97, 1]),
            ("abcd", [3, 97, 1]),
        ] {
            let total = text.len() + 1;
            assert_eq!(encoder.tokenize(start, text).unwrap(), ids);
            assert_eq!(encoder.count(start, text).unwrap(), total);
            let sums = encoder.model.sums(&ids, &mut || false).unwrap().unwrap();
            let means: Vec<f32> = sums.iter().map(|x| x / 3.0).collect();
            let plain = encoder.means(start, &[text], || false).unwrap();
            let shared = encoder.means_parallel(start, &[text], &calls).unwrap();
            for row in [&plain.rows[0], &shared.rows[0]] {
                assert_eq!((row.tokens, row.total), (3, total));
                assert_eq!(row.values, means);
            }
            let unit = encoder.embed(start, &[text], || false).unwrap();
            assert_eq!((unit.rows[0].tokens, unit.rows[0].total), (3, total));
        }
        for role in [Role::Query, Role::Passage] {
            assert!(matches!(
                encoder.embed(role, &["ab", "abc"], || false),
                Err(RequestError::TooLong {
                    index: 1,
                    actual: 4,
                    limit: 3
                })
            ));
        }
        assert!(matches!(
            encoder.embed(start, &["abc", " "], || false),
            Err(RequestError::Empty { index: 1 })
        ));
    }

    #[test]
    fn both_calls_share_validation_and_rounding() {
        let encoder = small();
        let calls = Cell::new(0);
        let q = Role::Query;
        assert!(matches!(
            encoder.embed_parallel(q, &["a", "abc"], &calls),
            Err(RequestError::TooLong {
                index: 1,
                actual: 4,
                limit: 3
            })
        ));
        assert!(matches!(
            encoder.means_parallel(q, &["a", " "], &calls),
            Err(RequestError::Empty { index: 1 })
        ));
        assert_eq!(calls.get(), 0);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let texts = ["a", "bc"];
        for role in [Role::Query, Role::Passage] {
            let plain = encoder.embed(role, &texts, || false).unwrap();
            let shared = encoder.embed_parallel(role, &texts, &calls).unwrap();
            let before = encoder.means(role, &texts, || false).unwrap();
            let after = encoder.means_parallel(role, &texts, &calls).unwrap();
            assert_eq!(shared.identity, plain.identity);
            assert_eq!(after.identity, before.identity);
            assert_eq!((shared.role, after.role), (role, role));
            for i in 0..texts.len() {
                assert_eq!(shared.rows[i].tokens, plain.rows[i].tokens);
                assert_eq!(after.rows[i].tokens, before.rows[i].tokens);
                assert_eq!(bits(&plain.rows[i].vector), bits(&shared.rows[i].vector));
                assert_eq!(bits(&before.rows[i].values), bits(&after.rows[i].values));
            }
        }
        assert_eq!(calls.get(), 8);
    }
}
