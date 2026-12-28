//! Versioned token shards and a checked memory-mapped reader.
//!
//! A shard holds the token ids of whole documents, each ended by the end-of-text id.
//! Integers are unsigned little-endian, digests raw, byte ranges half-open:
//!
//! | Bytes    | Field                                                         |
//! | -------- | ------------------------------------------------------------- |
//! | 0..8     | ASCII `LATTOK01`                                              |
//! | 8..12    | u16 version = 1, u16 header length = 128                      |
//! | 12..16   | u32 flags = 0                                                 |
//! | 16..32   | u64 document count D, u64 token count N including separators  |
//! | 32..40   | u32 vocabulary size V, u32 end-of-text id E                   |
//! | 40..72   | SHA-256 of the exact tokenizer file                           |
//! | 72..104  | SHA-256 of this shard's ordered ledger bytes                  |
//! | 104..128 | 24 zero bytes reserved                                        |
//! | 128..B   | D + 1 u64 token offsets, B = 128 + 8(D + 1)                   |
//! | B..C     | N u32 ids, C = B + 4N                                         |
//! | C..C+32  | SHA-256 of bytes `[0, C)`; the file ends exactly here         |
//!
//! [`ShardWriter`] spools ids to disk, then streams the whole file into a fresh path
//! and opens it again through [`ShardReader`], which refuses any shard it cannot
//! check completely before the first id is served. The trailer digest detects
//! corruption; it does not authenticate the shard. The expected digest comes from a
//! manifest the caller trusts.
//!
//! The writer creates its spool readable and writable by its owner alone, and the
//! shard read-only for its owner and unreadable by anyone else, since the ids can be
//! decoded back to the source text. The reader maps the
//! file under the trust checks of `lattice_weights::mmap_trust`, which refuse a file
//! or directory another user can write. As with every memory-mapped weights file,
//! the checks cannot stop the owner from writing to the mapped pages through another
//! handle after the shard was checked; the owner-read-only mode makes such a write
//! need an explicit change of mode first. [`ShardReader::verify`] hashes the mapped
//! bytes again, so a caller that records something built on the served ids, such as
//! a checkpoint, can confirm first that they are still the ids that were checked. On
//! a target without Unix permissions the writer refuses to create a shard.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use lattice_weights::mmap_trust::{map_and_verify_trusted, open_trusted_mmap_file};
use memmap2::Mmap;
use sha2::{Digest, Sha256};

/// The eight bytes every shard starts with.
pub const MAGIC: [u8; 8] = *b"LATTOK01";
/// The only format version this module reads and writes.
pub const VERSION: u16 = 1;
/// The header length in bytes.
pub const HEADER_LEN: u16 = 128;

const HEADER: usize = HEADER_LEN as usize;
const DIGEST: usize = 32;
const COPY_CHUNK: usize = 1 << 20;

/// The tokenizer a shard is written for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSpec {
    /// Vocabulary size V; every id is below it.
    pub vocab_size: u32,
    /// The end-of-text id E, appended once after every document.
    pub eos_id: u32,
    /// Ids that never appear inside a document. Must hold E.
    pub controls: Vec<u32>,
    /// SHA-256 of the exact tokenizer file.
    pub tokenizer_sha256: [u8; 32],
}

impl ShardSpec {
    fn check(&self) -> Result<(), ShardErrorKind> {
        if self.eos_id >= self.vocab_size {
            return Err(ShardErrorKind::BadSpec(
                "the end-of-text id is not below the vocabulary size",
            ));
        }
        if !self.controls.contains(&self.eos_id) {
            return Err(ShardErrorKind::BadSpec(
                "the controls do not hold the end-of-text id",
            ));
        }
        if self.controls.iter().any(|&id| id >= self.vocab_size) {
            return Err(ShardErrorKind::BadSpec(
                "a control id is not below the vocabulary size",
            ));
        }
        Ok(())
    }

    fn is_ordinary(&self, id: u32) -> bool {
        id < self.vocab_size && !self.controls.contains(&id)
    }
}

/// What a caller's trusted manifest says about one shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardExpectation {
    /// The tokenizer the shard must have been written for.
    pub spec: ShardSpec,
    /// SHA-256 of the shard's ordered ledger bytes.
    pub ledger_sha256: [u8; 32],
    /// The shard's trailer digest, SHA-256 of every byte before the trailer.
    pub shard_sha256: [u8; 32],
}

/// Why a shard was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ShardErrorKind {
    /// A filesystem call failed.
    #[error("I/O error: {0}")]
    Io(String),
    /// The file failed the memory-map trust checks.
    #[error("refused for mapping: {0}")]
    Untrusted(String),
    /// The tokenizer description is inconsistent.
    #[error("bad shard spec: {0}")]
    BadSpec(&'static str),
    /// A document had no ids.
    #[error("a document has no ids")]
    EmptyDocument,
    /// A document id is a control or not below the vocabulary size.
    #[error("id {id} is not an ordinary id")]
    IdNotOrdinary {
        /// The offending id.
        id: u32,
    },
    /// A count or length does not fit its integer type.
    #[error("{0} overflows")]
    Overflow(&'static str),
    /// The file is shorter than a header.
    #[error("the file is {found} bytes, shorter than the {HEADER_LEN}-byte header")]
    Truncated {
        /// The file length.
        found: u64,
    },
    /// The file does not start with `LATTOK01`.
    #[error("bad magic")]
    BadMagic,
    /// The version is not 1.
    #[error("unsupported version {0}")]
    UnsupportedVersion(u16),
    /// The header length is not 128.
    #[error("header length {0}, not {HEADER_LEN}")]
    BadHeaderLength(u16),
    /// Flags are set.
    #[error("flags {0:#x} are set")]
    NonZeroFlags(u32),
    /// A reserved byte is not zero.
    #[error("a reserved byte is not zero")]
    NonZeroReserved,
    /// The shard holds no document.
    #[error("no documents")]
    NoDocuments,
    /// Fewer than two ids per document.
    #[error("{tokens} ids cannot hold {documents} documents of at least two ids")]
    TooFewTokens {
        /// D.
        documents: u64,
        /// N.
        tokens: u64,
    },
    /// The header's vocabulary size is not the expected one.
    #[error("vocabulary size {found}, expected {expected}")]
    VocabMismatch {
        /// Expected V.
        expected: u32,
        /// Header V.
        found: u32,
    },
    /// The header's end-of-text id is not the expected one.
    #[error("end-of-text id {found}, expected {expected}")]
    EosMismatch {
        /// Expected E.
        expected: u32,
        /// Header E.
        found: u32,
    },
    /// The shard was written for another tokenizer.
    #[error("tokenizer digest differs from the expected one")]
    TokenizerMismatch,
    /// The shard's ledger digest is not the expected one.
    #[error("ledger digest differs from the expected one")]
    LedgerMismatch,
    /// The file length is not the one the header implies.
    #[error("file is {found} bytes, the header implies {expected}")]
    LengthMismatch {
        /// Length the header implies.
        expected: u64,
        /// Actual length.
        found: u64,
    },
    /// The file is larger than this platform can address.
    #[error("the file is too large to address")]
    Unaddressable,
    /// The mapped header differs from the header read before mapping.
    #[error("the header changed between reading and mapping")]
    HeaderChanged,
    /// The stored trailer is not the digest of the bytes before it.
    #[error("trailer digest does not match the content")]
    TrailerMismatch,
    /// The shard is intact but is not the one the manifest names.
    #[error("shard digest differs from the expected one")]
    ShardDigestMismatch,
    /// An index entry is out of order, too close to the previous one, or past N.
    #[error("offset {index} is {value}")]
    BadOffset {
        /// Position in the index.
        index: u64,
        /// The stored offset.
        value: u64,
    },
    /// A document does not end with the end-of-text id.
    #[error("document {document} ends with {id}, not the end-of-text id")]
    MissingSeparator {
        /// Document number.
        document: u64,
        /// Its last id.
        id: u32,
    },
    /// A control or out-of-range id inside a document.
    #[error("id {id} at token {position} is not an ordinary id")]
    IdOutOfPlace {
        /// Token position.
        position: u64,
        /// The id.
        id: u32,
    },
    /// A requested token range is outside the shard.
    #[error("tokens {start}..{end} are outside the shard")]
    OutOfRange {
        /// First token asked for.
        start: u64,
        /// One past the last.
        end: u64,
    },
}

/// A refused shard: its path, the byte offset where known, and the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardError {
    /// The shard file.
    pub path: PathBuf,
    /// Byte offset of the failing field, where known.
    pub offset: Option<u64>,
    /// The reason.
    pub kind: ShardErrorKind,
}

impl fmt::Display for ShardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shard {}", self.path.display())?;
        if let Some(offset) = self.offset {
            write!(f, " at byte {offset}")?;
        }
        write!(f, ": {}", self.kind)
    }
}

impl std::error::Error for ShardError {}

fn fail(path: &Path, offset: Option<u64>, kind: ShardErrorKind) -> ShardError {
    ShardError {
        path: path.to_owned(),
        offset,
        kind,
    }
}

fn io(path: &Path, error: std::io::Error) -> ShardError {
    fail(path, None, ShardErrorKind::Io(error.to_string()))
}

struct Header {
    documents: u64,
    tokens: u64,
    vocab_size: u32,
    eos_id: u32,
    tokenizer_sha256: [u8; 32],
    ledger_sha256: [u8; 32],
}

impl Header {
    fn encode(&self) -> [u8; HEADER] {
        let mut out = [0u8; HEADER];
        out[0..8].copy_from_slice(&MAGIC);
        out[8..10].copy_from_slice(&VERSION.to_le_bytes());
        out[10..12].copy_from_slice(&HEADER_LEN.to_le_bytes());
        out[16..24].copy_from_slice(&self.documents.to_le_bytes());
        out[24..32].copy_from_slice(&self.tokens.to_le_bytes());
        out[32..36].copy_from_slice(&self.vocab_size.to_le_bytes());
        out[36..40].copy_from_slice(&self.eos_id.to_le_bytes());
        out[40..72].copy_from_slice(&self.tokenizer_sha256);
        out[72..104].copy_from_slice(&self.ledger_sha256);
        out
    }

    /// Decode and check the fields that need no expectation, with the byte offset of
    /// the first field that fails.
    fn decode(raw: &[u8; HEADER]) -> Result<Self, (u64, ShardErrorKind)> {
        if raw[0..8] != MAGIC {
            return Err((0, ShardErrorKind::BadMagic));
        }
        let version = le_u16(raw, 8);
        if version != VERSION {
            return Err((8, ShardErrorKind::UnsupportedVersion(version)));
        }
        let header_len = le_u16(raw, 10);
        if header_len != HEADER_LEN {
            return Err((10, ShardErrorKind::BadHeaderLength(header_len)));
        }
        let flags = le_u32(raw, 12);
        if flags != 0 {
            return Err((12, ShardErrorKind::NonZeroFlags(flags)));
        }
        if let Some(at) = raw[104..].iter().position(|&byte| byte != 0) {
            return Err(((104 + at) as u64, ShardErrorKind::NonZeroReserved));
        }
        let mut tokenizer_sha256 = [0u8; 32];
        tokenizer_sha256.copy_from_slice(&raw[40..72]);
        let mut ledger_sha256 = [0u8; 32];
        ledger_sha256.copy_from_slice(&raw[72..104]);
        Ok(Self {
            documents: le_u64(raw, 16),
            tokens: le_u64(raw, 24),
            vocab_size: le_u32(raw, 32),
            eos_id: le_u32(raw, 36),
            tokenizer_sha256,
            ledger_sha256,
        })
    }
}

fn le_u16(bytes: &[u8], at: usize) -> u16 {
    let mut word = [0u8; 2];
    word.copy_from_slice(&bytes[at..at + 2]);
    u16::from_le_bytes(word)
}

fn le_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

fn le_u64(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

/// `(B, C, total)` for D documents and N ids, with checked arithmetic.
fn layout(documents: u64, tokens: u64) -> Option<(u64, u64, u64)> {
    let index = documents.checked_add(1)?.checked_mul(8)?;
    let payload_start = (HEADER as u64).checked_add(index)?;
    let trailer_start = payload_start.checked_add(tokens.checked_mul(4)?)?;
    let total = trailer_start.checked_add(DIGEST as u64)?;
    Some((payload_start, trailer_start, total))
}

/// A shard opened, mapped and checked in full.
#[derive(Debug)]
pub struct ShardReader {
    spec: ShardSpec,
    map: Mmap,
    path: PathBuf,
    documents: u64,
    tokens: u64,
    payload_start: usize,
    shard_sha256: [u8; 32],
    ledger_sha256: [u8; 32],
}

impl ShardReader {
    /// Open `path` and check it against `expected` before returning.
    ///
    /// The file must pass the memory-map trust checks of `lattice-weights`. Every
    /// header field, the exact length, the trailer, the manifest digest, every offset
    /// and every id are checked; the first failure is returned with its byte offset
    /// where one is known. No id is served from a shard that failed any check.
    pub fn open(path: &Path, expected: &ShardExpectation) -> Result<Self, ShardError> {
        expected
            .spec
            .check()
            .map_err(|kind| fail(path, None, kind))?;
        let mut handle = open_trusted_mmap_file(path)
            .map_err(|e| fail(path, None, ShardErrorKind::Untrusted(e)))?;
        let len = handle.len().map_err(|e| io(path, e))?;
        if len < HEADER as u64 {
            return Err(fail(path, None, ShardErrorKind::Truncated { found: len }));
        }
        let mut raw = [0u8; HEADER];
        handle.read_exact(&mut raw).map_err(|e| io(path, e))?;
        let header =
            Header::decode(&raw).map_err(|(offset, kind)| fail(path, Some(offset), kind))?;

        let spec = &expected.spec;
        if header.vocab_size != spec.vocab_size {
            return Err(fail(
                path,
                Some(32),
                ShardErrorKind::VocabMismatch {
                    expected: spec.vocab_size,
                    found: header.vocab_size,
                },
            ));
        }
        if header.eos_id != spec.eos_id {
            return Err(fail(
                path,
                Some(36),
                ShardErrorKind::EosMismatch {
                    expected: spec.eos_id,
                    found: header.eos_id,
                },
            ));
        }
        if header.tokenizer_sha256 != spec.tokenizer_sha256 {
            return Err(fail(path, Some(40), ShardErrorKind::TokenizerMismatch));
        }
        if header.ledger_sha256 != expected.ledger_sha256 {
            return Err(fail(path, Some(72), ShardErrorKind::LedgerMismatch));
        }
        if header.documents == 0 {
            return Err(fail(path, Some(16), ShardErrorKind::NoDocuments));
        }
        if header
            .documents
            .checked_mul(2)
            .is_none_or(|least| header.tokens < least)
        {
            return Err(fail(
                path,
                Some(24),
                ShardErrorKind::TooFewTokens {
                    documents: header.documents,
                    tokens: header.tokens,
                },
            ));
        }
        let (payload_start, trailer_start, total) = layout(header.documents, header.tokens)
            .ok_or_else(|| fail(path, Some(16), ShardErrorKind::Overflow("shard length")))?;
        if len != total {
            return Err(fail(
                path,
                None,
                ShardErrorKind::LengthMismatch {
                    expected: total,
                    found: len,
                },
            ));
        }
        let (Ok(payload_start), Ok(trailer_start), Ok(total)) = (
            usize::try_from(payload_start),
            usize::try_from(trailer_start),
            usize::try_from(total),
        ) else {
            return Err(fail(path, None, ShardErrorKind::Unaddressable));
        };

        let map = map_and_verify_trusted(&handle)
            .map_err(|e| fail(path, None, ShardErrorKind::Untrusted(e)))?;
        if map.len() != total {
            return Err(fail(
                path,
                None,
                ShardErrorKind::LengthMismatch {
                    expected: total as u64,
                    found: map.len() as u64,
                },
            ));
        }
        if map[..HEADER] != raw {
            return Err(fail(path, Some(0), ShardErrorKind::HeaderChanged));
        }
        let digest: [u8; 32] = Sha256::digest(&map[..trailer_start]).into();
        if map[trailer_start..] != digest {
            return Err(fail(
                path,
                Some(trailer_start as u64),
                ShardErrorKind::TrailerMismatch,
            ));
        }
        if digest != expected.shard_sha256 {
            return Err(fail(
                path,
                Some(trailer_start as u64),
                ShardErrorKind::ShardDigestMismatch,
            ));
        }

        let reader = Self {
            spec: spec.clone(),
            map,
            path: path.to_owned(),
            documents: header.documents,
            tokens: header.tokens,
            payload_start,
            shard_sha256: digest,
            ledger_sha256: header.ledger_sha256,
        };
        reader.check_documents()?;
        Ok(reader)
    }

    fn offset(&self, index: u64) -> u64 {
        le_u64(&self.map, HEADER + 8 * index as usize)
    }

    fn id(&self, position: u64) -> u32 {
        le_u32(&self.map, self.payload_start + 4 * position as usize)
    }

    pub(super) fn spec(&self) -> &ShardSpec {
        &self.spec
    }

    fn check_documents(&self) -> Result<(), ShardError> {
        let spec = &self.spec;
        let index_at = |index: u64| Some(HEADER as u64 + 8 * index);
        let id_at = |position: u64| Some(self.payload_start as u64 + 4 * position);
        let first = self.offset(0);
        if first != 0 {
            return Err(fail(
                &self.path,
                index_at(0),
                ShardErrorKind::BadOffset {
                    index: 0,
                    value: first,
                },
            ));
        }
        let mut start = 0u64;
        for document in 0..self.documents {
            let end = self.offset(document + 1);
            let last = document + 1 == self.documents;
            if end < start + 2 || end > self.tokens || (last && end != self.tokens) {
                return Err(fail(
                    &self.path,
                    index_at(document + 1),
                    ShardErrorKind::BadOffset {
                        index: document + 1,
                        value: end,
                    },
                ));
            }
            for position in start..end - 1 {
                let id = self.id(position);
                if !spec.is_ordinary(id) {
                    return Err(fail(
                        &self.path,
                        id_at(position),
                        ShardErrorKind::IdOutOfPlace { position, id },
                    ));
                }
            }
            let id = self.id(end - 1);
            if id != spec.eos_id {
                return Err(fail(
                    &self.path,
                    id_at(end - 1),
                    ShardErrorKind::MissingSeparator { document, id },
                ));
            }
            start = end;
        }
        Ok(())
    }

    /// The number of documents D.
    pub fn documents(&self) -> u64 {
        self.documents
    }

    /// The number of ids N, separators included.
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// The trailer digest the shard was checked against.
    pub fn shard_sha256(&self) -> [u8; 32] {
        self.shard_sha256
    }

    /// The ledger digest the header binds.
    pub fn ledger_sha256(&self) -> [u8; 32] {
        self.ledger_sha256
    }

    /// The token range of document `document`, its separator included.
    pub fn document(&self, document: u64) -> Option<std::ops::Range<u64>> {
        (document < self.documents).then(|| self.offset(document)..self.offset(document + 1))
    }

    /// The file the shard was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The SHA-256 of the mapped bytes before the trailer, computed now.
    pub fn mapped_sha256(&self) -> [u8; 32] {
        let trailer_start = self.map.len().saturating_sub(DIGEST);
        Sha256::digest(&self.map[..trailer_start]).into()
    }

    /// Hash the mapped bytes again and compare them with the digest checked at open.
    pub fn verify(&self) -> Result<(), ShardError> {
        let trailer_start = self.map.len().saturating_sub(DIGEST);
        let digest = self.mapped_sha256();
        if digest != self.shard_sha256 || self.map[trailer_start..] != digest {
            return Err(fail(
                &self.path,
                Some(trailer_start as u64),
                ShardErrorKind::ShardDigestMismatch,
            ));
        }
        Ok(())
    }

    /// Copy `out.len()` ids starting at token `start` into `out`.
    pub fn copy_tokens(&self, start: u64, out: &mut [u32]) -> Result<(), ShardError> {
        let end = start.checked_add(out.len() as u64);
        let Some(end) = end.filter(|&end| end <= self.tokens) else {
            return Err(fail(
                &self.path,
                None,
                ShardErrorKind::OutOfRange {
                    start,
                    end: end.unwrap_or(u64::MAX),
                },
            ));
        };
        for (slot, position) in out.iter_mut().zip(start..end) {
            *slot = self.id(position);
        }
        Ok(())
    }
}

/// Writes one shard: documents are spooled to disk, then the shard is streamed into a
/// fresh file and checked.
#[derive(Debug)]
pub struct ShardWriter {
    spool: BufWriter<File>,
    spool_path: PathBuf,
    spec: ShardSpec,
    offsets: Vec<u64>,
    tokens: u64,
}

impl ShardWriter {
    /// Start a shard whose ids are spooled to `spool_path`, which must not exist. The
    /// spool is created with mode 0o600; on a target without Unix permissions nothing
    /// is created and the shard is refused.
    pub fn create(spool_path: &Path, spec: ShardSpec) -> Result<Self, ShardError> {
        spec.check().map_err(|kind| fail(spool_path, None, kind))?;
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        owner_only(&mut options, spool_path, 0o600)?;
        let file = options.open(spool_path).map_err(|e| io(spool_path, e))?;
        Ok(Self {
            spool: BufWriter::new(file),
            spool_path: spool_path.to_owned(),
            spec,
            offsets: vec![0],
            tokens: 0,
        })
    }

    /// Append one document of ordinary ids, followed by the end-of-text id. An empty
    /// document or a control or out-of-range id is refused and nothing is written.
    pub fn push_doc(&mut self, ids: &[u32]) -> Result<(), ShardError> {
        let path = &self.spool_path;
        if ids.is_empty() {
            return Err(fail(path, None, ShardErrorKind::EmptyDocument));
        }
        if let Some(&id) = ids.iter().find(|&&id| !self.spec.is_ordinary(id)) {
            return Err(fail(path, None, ShardErrorKind::IdNotOrdinary { id }));
        }
        let tokens = (ids.len() as u64)
            .checked_add(1)
            .and_then(|len| self.tokens.checked_add(len))
            .ok_or_else(|| fail(path, None, ShardErrorKind::Overflow("token count")))?;
        for &id in ids.iter().chain(std::iter::once(&self.spec.eos_id)) {
            self.spool
                .write_all(&id.to_le_bytes())
                .map_err(|e| io(path, e))?;
        }
        self.tokens = tokens;
        self.offsets.push(tokens);
        Ok(())
    }

    /// The number of documents pushed so far.
    pub fn documents(&self) -> u64 {
        self.offsets.len() as u64 - 1
    }

    /// Write the shard to `path`, which must not exist, sync it and its directory,
    /// remove the spool, and open the result with [`ShardReader::open`]. If writing
    /// fails after `path` was created, the partly written file is removed; an existing
    /// file at `path` is never touched. The shard is created with mode 0o400; on a
    /// target without Unix permissions nothing is created and the shard is refused.
    pub fn finish(self, ledger_sha256: [u8; 32], path: &Path) -> Result<ShardReader, ShardError> {
        let spec = self.spec.clone();
        let mut created = false;
        let digest = match self.write(ledger_sha256, path, &mut created) {
            Ok(digest) => digest,
            Err(error) => {
                if created {
                    let _ = std::fs::remove_file(path);
                }
                return Err(error);
            }
        };
        ShardReader::open(
            path,
            &ShardExpectation {
                spec,
                ledger_sha256,
                shard_sha256: digest,
            },
        )
    }

    fn write(
        self,
        ledger_sha256: [u8; 32],
        path: &Path,
        created: &mut bool,
    ) -> Result<[u8; 32], ShardError> {
        let documents = self.documents();
        if documents == 0 {
            return Err(fail(path, None, ShardErrorKind::NoDocuments));
        }
        layout(documents, self.tokens)
            .ok_or_else(|| fail(path, None, ShardErrorKind::Overflow("shard length")))?;
        let spool = self
            .spool
            .into_inner()
            .map_err(|e| io(&self.spool_path, e.into_error()))?;
        spool.sync_all().map_err(|e| io(&self.spool_path, e))?;
        drop(spool);

        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        owner_only(&mut options, path, 0o400)?;
        let out = options.open(path).map_err(|e| io(path, e))?;
        *created = true;
        let mut out = BufWriter::new(out);
        let mut hasher = Sha256::new();
        let mut emit = |bytes: &[u8]| -> Result<(), ShardError> {
            hasher.update(bytes);
            out.write_all(bytes).map_err(|e| io(path, e))
        };
        let header = Header {
            documents,
            tokens: self.tokens,
            vocab_size: self.spec.vocab_size,
            eos_id: self.spec.eos_id,
            tokenizer_sha256: self.spec.tokenizer_sha256,
            ledger_sha256,
        };
        emit(&header.encode())?;
        for offset in &self.offsets {
            emit(&offset.to_le_bytes())?;
        }
        let mut spool = File::open(&self.spool_path).map_err(|e| io(&self.spool_path, e))?;
        let mut chunk = vec![0u8; COPY_CHUNK];
        let mut copied = 0u64;
        loop {
            let read = spool
                .read(&mut chunk)
                .map_err(|e| io(&self.spool_path, e))?;
            if read == 0 {
                break;
            }
            copied += read as u64;
            emit(&chunk[..read])?;
        }
        if Some(copied) != self.tokens.checked_mul(4) {
            return Err(fail(
                &self.spool_path,
                None,
                ShardErrorKind::LengthMismatch {
                    expected: self.tokens.saturating_mul(4),
                    found: copied,
                },
            ));
        }
        let digest: [u8; 32] = hasher.finalize().into();
        out.write_all(&digest).map_err(|e| io(path, e))?;
        let out = out.into_inner().map_err(|e| io(path, e.into_error()))?;
        out.sync_all().map_err(|e| io(path, e))?;
        drop(out);
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| io(parent, e))?;
        std::fs::remove_file(&self.spool_path).map_err(|e| io(&self.spool_path, e))?;
        Ok(digest)
    }
}

#[cfg(unix)]
fn owner_only(options: &mut OpenOptions, _path: &Path, mode: u32) -> Result<(), ShardError> {
    use std::os::unix::fs::OpenOptionsExt;
    options.mode(mode);
    Ok(())
}

#[cfg(not(unix))]
fn owner_only(_options: &mut OpenOptions, path: &Path, _mode: u32) -> Result<(), ShardError> {
    Err(fail(
        path,
        None,
        ShardErrorKind::Untrusted(String::from(
            "an owner-only shard can only be created with Unix permissions",
        )),
    ))
}

#[cfg(all(test, unix))]
mod tests;
