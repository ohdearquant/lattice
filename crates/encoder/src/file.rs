//! The model file.
//!
//! All numbers are little-endian. The file starts with [`MAGIC`] and the numbers of [`Header`].
//! These follow without gaps: the texts, the pool, the edge bytes, the units, the classes, the child
//! starts, the edge children, the terminals, the scores, the ids of the added tokens, the positions,
//! the weights and the word rows. So a wrong size never fits the length of the file.
//!
//! The texts are the space, the sources, the two prefixes and the added tokens, with a zero byte
//! between them. The weights and the word rows are in half precision, which holds every value of
//! the published model. [`widen`] gives them back unchanged.

use crate::forward::Shape;
use crate::kernels::PANEL;
use crate::tokenizer::{BITS, CHILD_LOW, MASK, TRIE};
use crate::{Encoder, Error, WordStorage};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// The last byte is the version of the format.
pub(crate) const MAGIC: [u8; 8] = *b"LATTENC\x01";
/// Bytes of the magic and the header.
pub(crate) const HEADER: u64 = 80;
/// Rows of the position table, and the most pieces of one text.
pub(crate) const POSITIONS: usize = 512;
/// The most bytes before the word rows, twenty times those of the published model. An open encoder
/// keeps at most twice as many bytes in memory, and a few for each added token.
const MOST: u64 = 1 << 30;
const MOST_ADDED: u64 = 1024;
const BLOCK: usize = 1 << 14;

/// Width, layers, heads, feed-forward width, word rows; bytes of the texts and of the pool; edges,
/// units, classes, nodes, pieces, added tokens; ids of the start, the end and the unknown piece;
/// the bits of the normalization's epsilon and of the lowest score.
pub(crate) type Header = [u32; 18];

/// The shape that a header states, if this crate can run it.
pub(crate) fn shape(&[width, layers, heads, feed_forward, .., eps, _]: &Header) -> Option<Shape> {
    let shape = Shape {
        width: width as usize,
        layers: layers as usize,
        heads: heads as usize,
        feed_forward: feed_forward as usize,
        eps: f32::from_bits(eps),
    };
    let panels = |size: usize, most| (PANEL..=most).contains(&size) && size.is_multiple_of(PANEL);
    let runs = panels(shape.width, 1024)
        && panels(shape.feed_forward, 4096)
        && (1..=24).contains(&layers)
        && shape.width.is_multiple_of(shape.heads)
        && panels(shape.width / shape.heads, shape.width)
        && (f32::MIN_POSITIVE..=1.0).contains(&shape.eps);
    runs.then_some(shape)
}

/// The eight vocabulary sizes follow the five model dimensions.
fn vocabulary_sizes(header: &Header) -> [u32; 8] {
    std::array::from_fn(|i| header[5 + i])
}

/// Bytes between the header and the word rows, if an encoder may keep so many.
pub(crate) fn resident(header: &Header, shape: Shape) -> Option<u64> {
    let [texts, pool, edges, units, classes, nodes, pieces, added] =
        vocabulary_sizes(header).map(u64::from);
    let numbers = units + 3 * classes + (nodes + 1) + edges + nodes + pieces + added;
    let positions = (POSITIONS * shape.width) as u64;
    let bytes = texts + pool + edges + 4 * (numbers + positions) + 2 * shape.weights() as u64;
    (bytes <= MOST && added <= MOST_ADDED).then_some(bytes)
}

/// Whether every id that the tokenizer can give has a word row.
pub(crate) fn ids_fit(header: &Header, added: &[u32], terminal: &[u32]) -> bool {
    let &[_, _, _, _, rows, .., pieces, _, bos, eos, unk, _, _] = header;
    pieces <= rows
        && [bos, eos, unk].iter().chain(added).all(|id| *id < rows)
        && terminal.iter().all(|&id| id == u32::MAX || id < pieces)
}

/// The value of a number in half precision. Exponent 31 is no infinity here and never written.
#[inline]
pub(crate) fn widen(half: [u8; 2]) -> f32 {
    let half = u32::from(u16::from_le_bytes(half));
    // The exponent of f32 is larger by 112. The product is exact for the smallest numbers too.
    let size = f32::from_bits((half & 0x7fff) << 13) * f32::from_bits((112 + 127) << 23);
    f32::from_bits(size.to_bits() | (half & 0x8000) << 16)
}

pub(super) enum Words {
    File { file: File, at: u64 },
    Snapshot(Vec<u8>),
}

struct Reader<'a, F> {
    observe: F,
    file: &'a File,
    at: u64,
}

impl<F: FnMut(&[u8])> Reader<'_, F> {
    fn read(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        self.file.read_exact_at(bytes, self.at)?;
        (self.observe)(bytes);
        self.at += bytes.len() as u64;
        Ok(())
    }

    fn bytes(&mut self, count: usize) -> Result<Vec<u8>, Error> {
        let mut bytes = vec![0; count];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn text(&mut self, count: usize) -> Result<String, Error> {
        String::from_utf8(self.bytes(count)?).map_err(|_| Error::File("a text is not UTF-8"))
    }

    fn values<T, const N: usize>(
        &mut self,
        count: usize,
        value: impl Fn([u8; N]) -> T,
    ) -> Result<Vec<T>, Error> {
        let mut values = Vec::with_capacity(count);
        while values.len() < count {
            let block = self.bytes(N * (count - values.len()).min(BLOCK))?;
            values.extend(block.as_chunks().0.iter().map(|bytes| value(*bytes)));
        }
        Ok(values)
    }

    fn numbers(&mut self, count: usize) -> Result<Vec<u32>, Error> {
        self.values(count, u32::from_le_bytes)
    }

    fn visit_numbers(
        &mut self,
        count: usize,
        mut put: impl FnMut(usize, u32) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for base in (0..count).step_by(BLOCK) {
            let block = self.bytes(4 * (count - base).min(BLOCK))?;
            for (i, bytes) in block.as_chunks().0.iter().enumerate() {
                put(base + i, u32::from_le_bytes(*bytes))?;
            }
        }
        Ok(())
    }

    fn floats(&mut self, count: usize) -> Result<Vec<f32>, Error> {
        self.values(count, f32::from_le_bytes)
    }
}

impl Encoder {
    /// Reads a model file, all but its word rows.
    ///
    /// # Errors
    /// When reading fails, or the file is not one that this crate can run. The sizes in the header
    /// are compared with the length of the file before any memory is reserved for them.
    pub fn open(file: File) -> Result<Self, Error> {
        Self::read_file(file, None, |_| {})
    }

    pub(super) fn read_file(
        file: File,
        storage: Option<WordStorage>,
        observe: impl FnMut(&[u8]),
    ) -> Result<Self, Error> {
        let length = file.metadata()?.len();
        if length < HEADER {
            return Err(Error::File("it is shorter than its header"));
        }
        let mut head = [0; HEADER as usize];
        let mut from = Reader {
            file: &file,
            at: 0,
            observe,
        };
        from.read(&mut head)?;
        let (magic, numbers) = head.split_at(MAGIC.len());
        if magic != MAGIC {
            return Err(Error::File("it is not an encoder file of version 1"));
        }
        let numbers = numbers.as_chunks().0;
        let header: Header = std::array::from_fn(|i| u32::from_le_bytes(numbers[i]));
        let shape = shape(&header).ok_or(Error::File("its shape is not supported"))?;
        let resident = resident(&header, shape)
            .ok_or(Error::File("an encoder of its sizes needs too much memory"))?;
        let words_at = HEADER + resident;
        let end = words_at + u64::from(header[4]) * 2 * shape.width as u64;
        if end != length {
            return Err(Error::File("the sizes in its header do not fit its length"));
        }

        let [.., bos, eos, unk, _, min_score] = header;
        let [texts, pool, edges, units, classes, nodes, pieces, added] =
            vocabulary_sizes(&header).map(|count| count as usize);
        let texts = from.text(texts)?;
        let pool = from.text(pool)?;
        let edge_byte = from.bytes(edges)?;
        let units = from.numbers(units)?;
        let classes = from.numbers(3 * classes)?.as_chunks().0.to_vec();
        let mut child_start = from.numbers(nodes + 1)?;
        let packed = edges != 0 && edges <= nodes && nodes.max(pieces) <= MASK as usize;
        let (edge_child, terminal) = if packed {
            // Check each original value before using its high bits for the child at the same index.
            if child_start.iter().any(|&x| x as usize > edges) {
                return Err(Error::File(TRIE));
            }
            let mut terminal = vec![0; nodes];
            from.visit_numbers(edges, |i, child| {
                if child as usize >= nodes {
                    return Err(Error::File(TRIE));
                }
                child_start[i] |= child << BITS;
                terminal[i] = (child >> CHILD_LOW) << BITS;
                Ok(())
            })?;
            from.visit_numbers(nodes, |i, id| {
                if id != u32::MAX && id as usize >= pieces {
                    return Err(Error::File("a piece has no word row"));
                }
                terminal[i] |= id & MASK;
                Ok(())
            })?;
            (Vec::new(), terminal)
        } else {
            (from.numbers(edges)?, from.numbers(nodes)?)
        };
        let scores = from.floats(pieces)?;
        let added = from.numbers(added)?;
        let positions = from.floats(POSITIONS * shape.width)?;
        let weights = from.values(shape.weights(), widen)?;

        // Packed terminal IDs were checked before merging.
        if !ids_fit(&header, &added, if packed { &[] } else { &terminal }) {
            return Err(Error::File("a piece has no word row"));
        }
        let mut texts = texts.split('\0').map(String::from);
        let mut text = || texts.next().ok_or(Error::File("a text is missing"));
        // Hash the very bytes we decode. Reading the file again could see a different version.
        debug_assert_eq!(from.at, words_at);
        let words = match storage {
            Some(WordStorage::Snapshot) => {
                let count = usize::try_from(length - words_at)
                    .map_err(|_| Error::File("word rows do not fit in memory"))?;
                Words::Snapshot(from.bytes(count)?)
            }
            mode => {
                if mode.is_some() {
                    let mut block = vec![0; 64 * 1024];
                    while from.at < length {
                        let n = (length - from.at).min(block.len() as u64) as usize;
                        from.read(&mut block[..n])?;
                    }
                }
                Words::File { file, at: words_at }
            }
        };
        let encoder = Self {
            space: text()?,
            sources: text()?,
            query_prefix: text()?,
            passage_prefix: text()?,
            added: added
                .into_iter()
                .map(|id| Ok((text()?, id)))
                .collect::<Result<_, Error>>()?,
            words,
            shape,
            weights,
            positions,
            units,
            pool,
            classes,
            child_start,
            edge_byte,
            edge_child,
            terminal,
            scores,
            min_score: f32::from_bits(min_score),
            bos,
            eos,
            unk,
        };
        if texts.next().is_some() {
            return Err(Error::File("it has a text too many"));
        }
        encoder.tokenizer().check().map_err(Error::File)?;
        Ok(encoder)
    }

    /// The sum of the word row and the position row for each piece.
    pub(crate) fn embed(&self, pieces: &[u32]) -> Result<Vec<f32>, Error> {
        let width = self.shape.width;
        let mut hidden = vec![0.0; pieces.len() * width];
        let mut word = match &self.words {
            Words::File { .. } => vec![0; 2 * width],
            Words::Snapshot(_) => Vec::new(),
        };
        let rows = hidden.chunks_exact_mut(width);
        let positions = self.positions.chunks_exact(width);
        for ((piece, row), position) in pieces.iter().zip(rows).zip(positions) {
            let bytes = match &self.words {
                Words::File { file, at } => {
                    let offset = *at + u64::from(*piece) * word.len() as u64;
                    file.read_exact_at(&mut word, offset)?;
                    word.as_slice()
                }
                Words::Snapshot(data) => {
                    let start = *piece as usize * 2 * width;
                    &data[start..start + 2 * width]
                }
            };
            for ((x, word), position) in row.iter_mut().zip(bytes.as_chunks().0).zip(position) {
                *x = widen(*word) + position;
            }
        }
        Ok(hidden)
    }
}
