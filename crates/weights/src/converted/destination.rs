//! Only the final index marks a complete model. A receipt precedes each payload rename,
//! so a crash leaves either a verifiable file or one unfinished tensor to recompute.

use std::fs::{self, File, Metadata};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use lattice_inference_core::InferenceError::{self, InvalidInput};

use super::{Entry, Input, Layout, json};
use crate::bounded_read::read_bytes_bounded;
use crate::q4_weights::Q4Digest;

pub(super) const INDEX: &str = "quantize_index.json";
pub(super) const MAX_INDEX: usize = 16 << 20;
const LOCK: &str = "khq4-v2.lock";

fn exists(path: &Path, directory: bool) -> Result<bool, InferenceError> {
    match path.symlink_metadata() {
        Ok(meta) if (directory && meta.is_dir()) || (!directory && meta.is_file()) => Ok(true),
        Ok(_) => Err(InvalidInput(format!(
            "unexpected file type at {}",
            path.display()
        ))),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn verify(path: &Path, expected: &[u8]) -> Result<(), InferenceError> {
    if read_bytes_bounded(path, expected.len() as u64).is_ok_and(|actual| actual == expected) {
        Ok(())
    } else {
        Err(InvalidInput(format!(
            "conversion record mismatch at {}",
            path.display()
        )))
    }
}

fn scratch(path: &Path) -> Result<File, InferenceError> {
    if exists(path, false)? {
        fs::remove_file(path)?;
    }
    Ok(File::create_new(path)?)
}

pub(super) struct Destination {
    root: PathBuf,
    work: PathBuf,
    published: bool,
    pub(super) lock: File,
}

impl Drop for Destination {
    // A child process that another thread is starting holds a copy of the open file until it runs
    // its program, and closing our copy alone would leave the directory locked until then.
    fn drop(&mut self) {
        let _ = self.lock.unlock();
    }
}

impl Destination {
    // A check must never resume a conversion or create any files.
    pub(super) fn published(root: &Path, layout: &Layout<'_>) -> Result<Self, InferenceError> {
        let work = root.join(layout.records);
        let lock = work.join(LOCK);
        if !exists(root, true)?
            || !exists(&work, true)?
            || !exists(&lock, false)?
            || !exists(&root.join(INDEX), false)?
        {
            return Err(InvalidInput(format!(
                "incomplete conversion at {}",
                root.display()
            )));
        }
        let handle = File::open(lock)?;
        handle
            .try_lock_shared()
            .map_err(|e| InvalidInput(format!("cannot lock {}: {e}", root.display())))?;
        verify(&root.join("config.json"), layout.config.as_bytes())?;
        Ok(Self {
            root: root.to_owned(),
            work,
            published: true,
            lock: handle,
        })
    }

    pub(super) fn open(root: &Path, layout: &Layout<'_>) -> Result<Self, InferenceError> {
        if !exists(root, true)? {
            fs::create_dir_all(root)?;
        }
        let work = root.join(layout.records);
        if !exists(&work, true)? {
            if fs::read_dir(root)?.next().is_some() {
                return Err(InvalidInput(format!(
                    "expected an empty output directory: {}",
                    root.display()
                )));
            }
            fs::create_dir(&work)?;
        }
        let lock = work.join(LOCK);
        let handle = if exists(&lock, false)? {
            File::open(&lock)?
        } else {
            if fs::read_dir(&work)?.next().is_some() {
                return Err(InvalidInput(format!(
                    "not a conversion directory: {}",
                    work.display()
                )));
            }
            File::create_new(&lock)?
        };
        handle
            .try_lock()
            .map_err(|e| InvalidInput(format!("cannot lock {}: {e}", root.display())))?;
        let published = exists(&root.join(INDEX), false)?;
        let dest = Self {
            root: root.to_owned(),
            work,
            published,
            lock: handle,
        };
        dest.record(&root.join("config.json"), layout.config.as_bytes())?;
        Ok(dest)
    }

    fn record(&self, path: &Path, bytes: &[u8]) -> Result<(), InferenceError> {
        if exists(path, false)? || self.published {
            return verify(path, bytes);
        }
        let temp = self.work.join("record.part");
        let mut file = scratch(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(temp, path)?;
        Ok(())
    }

    /// Write a tensor, or verify the file that is already there. The metadata of that file was
    /// taken from the handle it was read on, before the first byte.
    pub(super) fn tensor(
        &self,
        entry: &mut Entry,
        input: &Input<'_>,
        buffer: &mut [u8],
    ) -> Result<Option<Metadata>, InferenceError> {
        // Only a validated config determines a path. No input index or receipt supplies one.
        let path = self.root.join(&entry.file);
        let receipt = self.work.join(format!("{}.json", entry.file));
        if exists(&path, false)? {
            entry.stream(input, None, buffer)?;
            let mut file = File::open(&path)?;
            let meta = file.metadata()?;
            let mut digest = Q4Digest::default();
            loop {
                let n = file.read(buffer)?;
                if n == 0 {
                    break;
                }
                digest.update(&buffer[..n]);
            }
            entry.sha256 = digest.finish();
            if !exists(&receipt, false)? {
                return Err(InvalidInput(format!(
                    "missing receipt for {}",
                    path.display()
                )));
            }
            verify(&receipt, &json(entry)?)?;
            return Ok(Some(meta));
        }
        if self.published {
            return Err(InvalidInput(format!(
                "missing published tensor {}",
                path.display()
            )));
        }
        let temp = self.work.join("tensor.part");
        let mut file = scratch(&temp)?;
        entry.stream(input, Some(&mut file), buffer)?;
        file.sync_all()?;
        drop(file);
        self.record(&receipt, &json(entry)?)?;
        fs::rename(temp, path)?;
        Ok(None)
    }

    pub(super) fn finish(&self, entries: &[Entry]) -> Result<(), InferenceError> {
        let index = json(&entries)?;
        if index.len() > MAX_INDEX {
            return Err(InvalidInput("quantize_index.json exceeds 16 MiB".into()));
        }
        self.record(&self.root.join(INDEX), &index)
    }
}
