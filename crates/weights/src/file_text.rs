//! **Unstable**: the text of a large file in memory of its own.

use lattice_inference_core::InferenceError;
use memmap2::MmapMut;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// **Unstable**: a copy of a file's text that goes back to the operating system when it is dropped.
///
/// The allocator of macOS keeps freed blocks of several megabytes for later use, and they count as
/// memory of the process until it ends. A `String` with the `tokenizer.json` of a large vocabulary
/// leaves such a block behind.
pub struct FileText(MmapMut);

impl FileText {
    /// **Unstable**: read the whole file.
    ///
    /// # Errors
    /// Returns an error when the file cannot be read or changes its length meanwhile.
    pub fn read(path: &Path) -> Result<Self, InferenceError> {
        let mut file = File::open(path)?;
        let size = usize::try_from(file.metadata()?.len())
            .map_err(|_| std::io::Error::other("the file does not fit in memory"))?;
        let mut memory = MmapMut::map_anon(size)?;
        file.read_exact(&mut memory)?;
        if file.read(&mut [0])? != 0 {
            return Err(std::io::Error::other("the file grew while it was read").into());
        }
        Ok(Self(memory))
    }

    /// **Unstable**: the text, checked on every call.
    ///
    /// # Errors
    /// Returns an error when the file is not UTF-8.
    pub fn text(&self) -> Result<&str, InferenceError> {
        Ok(std::str::from_utf8(&self.0).map_err(std::io::Error::other)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_of_a_file_or_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("text");
        for text in ["", "one", "\u{4e00} and \u{1f600}"] {
            std::fs::write(&path, text).unwrap();
            assert_eq!(FileText::read(&path).unwrap().text().unwrap(), text);
        }
        std::fs::write(&path, [b'a', 0xff]).unwrap();
        assert!(FileText::read(&path).unwrap().text().is_err());
        assert!(FileText::read(&dir.path().join("absent")).is_err());
    }
}
