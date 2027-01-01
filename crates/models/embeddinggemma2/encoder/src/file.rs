//! Little-endian, no gaps. Only the number of single-character entries can vary.
use crate::layers::{GAINS, MATRICES, Tower, W};
use crate::tokenizer::{MERGES, Tables};
use crate::{Error, LABEL, PASSAGE, QUERY, TOKENIZER, Text, WEIGHTS, WORDS, WordStorage};
use lattice_encoder::file::Reader;
use std::fs::File;

pub(crate) const MAGIC: [u8; 8] = *b"LATTENC\x02";

pub(crate) fn sources() -> String {
    fn hex(digest: [u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for byte in digest {
            for part in [byte >> 4, byte & 15] {
                s.push(char::from(b"0123456789abcdef"[part as usize]));
            }
        }
        s
    }
    format!(
        "model.safetensors sha256={}\ntokenizer.json sha256={}",
        hex(WEIGHTS),
        hex(TOKENIZER)
    )
}

pub(crate) fn manifest(sources: &str) -> String {
    format!("{LABEL}\0{sources}\0{QUERY}\0{PASSAGE}")
}

fn length(chars: usize, text: usize) -> Result<u64, Error> {
    if !(1..=WORDS).contains(&chars) {
        return Err(Error::File("invalid alphabet size"));
    }
    let tables = 8 * (chars + MERGES) + 4 * (256 + WORDS + 1);
    let numbers = 2 * (GAINS + MATRICES + WORDS * W);
    Ok((MAGIC.len() + 4 + text + tables + numbers) as u64)
}

pub(crate) fn open(
    file: File,
    storage: WordStorage,
    observe: impl FnMut(&[u8]),
) -> Result<Text, Error> {
    let end = file.metadata()?.len();
    let mut src = Reader::new(file, observe);
    let mut magic = [0; 8];
    src.read(&mut magic)?;
    if magic != MAGIC {
        return Err(Error::File("expected EmbeddingGemma 2 version 2"));
    }
    let mut count = [0; 4];
    src.read(&mut count)?;
    let chars = u32::from_le_bytes(count) as usize;
    let names = sources();
    let text = manifest(&names);
    if end != length(chars, text.len())? || src.text(text.len())? != text {
        return Err(Error::File("wrong length or model manifest"));
    }
    let tokenizer = Tables {
        alphabet: src.values(chars, u64::from_le_bytes)?,
        bytes: src.numbers(256)?,
        starts: src.numbers(WORDS + 1)?,
        pairs: src.values(MERGES, u64::from_le_bytes)?,
    };
    tokenizer.check()?;
    let gains = src.values(GAINS, u16::from_le_bytes)?;
    let matrices = src.values(MATRICES, u16::from_le_bytes)?;
    let tower =
        Tower::new(matrices, &gains).map_err(|_| Error::File("invalid BF16 text weights"))?;
    // With the load, so that the first text takes no longer than the others.
    tower.positions();
    if src.at() + 2 * (WORDS * W) as u64 != end {
        return Err(Error::File("word table length"));
    }
    let words = src.words(end, Some(storage))?;
    Ok(Text {
        words,
        tower,
        tokenizer,
        sources: names,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_extents_and_other_encoders() {
        assert_ne!(MAGIC, *b"LATTENC\x01");
        let text = manifest(&sources()).len();
        assert!(length(0, text).is_err());
        assert!(length(WORDS + 1, text).is_err());
        let max = length(WORDS, text).unwrap();
        assert!(max < 560_000_000);
        assert_eq!(max - length(1, text).unwrap(), (WORDS - 1) as u64 * 8);
    }
}
