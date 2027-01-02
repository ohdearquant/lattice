//! Reading a model file.

use crate::{Error, WordStorage};
use std::fs::File;
use std::io;

const BLOCK: usize = 1 << 14;

/// Fills `bytes` with what the file holds from byte `at` on.
#[cfg(unix)]
fn read_at(file: &File, bytes: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, bytes, at)
}

/// As above, through the `Read` and `Seek` of `&File`. All threads share the one position of the
/// file here, so they take turns, and each puts it back.
#[cfg(not(unix))]
fn read_at(mut file: &File, bytes: &mut [u8], at: u64) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::{Mutex, PoisonError};

    static TURN: Mutex<()> = Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let before = file.stream_position()?;
    file.seek(SeekFrom::Start(at))?;
    let read = file.read_exact(bytes);
    file.seek(SeekFrom::Start(before))?;
    read
}

/// Where the word rows are.
pub enum Words {
    /// In the file, from byte `at` on.
    File {
        file: File,
        at: u64,
    },
    Snapshot(Vec<u8>),
}

impl Words {
    /// The bytes of one row, which has as many as `room`.
    #[inline]
    pub fn row<'a>(&'a self, index: u32, room: &'a mut [u8]) -> Result<&'a [u8], Error> {
        match self {
            Self::File { file, at } => {
                let offset = at + u64::from(index) * room.len() as u64;
                read_at(file, room, offset)?;
                Ok(room)
            }
            Self::Snapshot(data) => Ok(&data[index as usize * room.len()..][..room.len()]),
        }
    }
}

/// Reads a file from its start, and shows every byte to `observe` in the order of the file.
pub struct Reader<F> {
    observe: F,
    file: File,
    at: u64,
}

impl<F: FnMut(&[u8])> Reader<F> {
    pub fn new(file: File, observe: F) -> Self {
        Self {
            observe,
            file,
            at: 0,
        }
    }

    /// Bytes read so far.
    pub fn at(&self) -> u64 {
        self.at
    }

    pub fn read(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        read_at(&self.file, bytes, self.at)?;
        (self.observe)(bytes);
        self.at += bytes.len() as u64;
        Ok(())
    }

    pub fn bytes(&mut self, count: usize) -> Result<Vec<u8>, Error> {
        let mut bytes = vec![0; count];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    pub fn text(&mut self, count: usize) -> Result<String, Error> {
        String::from_utf8(self.bytes(count)?).map_err(|_| Error::File("a text is not UTF-8"))
    }

    pub fn values<T, const N: usize>(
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

    pub fn numbers(&mut self, count: usize) -> Result<Vec<u32>, Error> {
        self.values(count, u32::from_le_bytes)
    }

    /// The word rows, which are the rest of the file up to `end`. Kept here or left in the file, as
    /// `storage` says. Without one they are not read, and so not observed either.
    pub fn words(mut self, end: u64, storage: Option<WordStorage>) -> Result<Words, Error> {
        let at = self.at;
        match storage {
            Some(WordStorage::Snapshot) => {
                let count = usize::try_from(end - at)
                    .map_err(|_| Error::File("word rows do not fit in memory"))?;
                return Ok(Words::Snapshot(self.bytes(count)?));
            }
            Some(WordStorage::PrivateFile) => {
                let mut block = vec![0; 64 * 1024];
                while self.at < end {
                    let n = (end - self.at).min(block.len() as u64) as usize;
                    self.read(&mut block[..n])?;
                }
            }
            None => {}
        }
        Ok(Words::File {
            file: self.file,
            at,
        })
    }
}
