//! ADR-122 staging, exercised only on disposable files until volume admission exists.
use crate::mmap_trust::reject_if_open_mmap_file_untrusted;
use sha2_11::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File, Metadata, OpenOptions, Permissions, TryLockError};
use std::io::{self, Read, Seek, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

mod tests;

struct Pin<'a> {
    name: &'a str,
    len: u64,
    digest: [u8; 32],
}

struct Space {
    unit: u64,
    free: u64,
    overhead: u64,
}

fn key(revision: &str, pins: &[Pin<'_>]) -> io::Result<String> {
    if revision.is_empty() || pins.is_empty() {
        return Err(io::Error::other("missing revision or files"));
    }
    let mut hash = Sha256::new();
    hash.update(Sha256::digest(revision.as_bytes()));
    for (i, pin) in pins.iter().enumerate() {
        let name = pin.name;
        if name == "lease"
            || pin.len == 0
            || Path::new(name).file_name() != Some(std::ffi::OsStr::new(name))
            || pins[..i].iter().any(|p| p.name == name)
        {
            return Err(io::Error::other("invalid snapshot pin"));
        }
        hash.update(Sha256::digest(name.as_bytes()));
        hash.update(pin.len.to_le_bytes());
        hash.update(pin.digest);
    }
    let mut key = String::with_capacity(64);
    for byte in <[u8; 32]>::from(hash.finalize()) {
        write!(key, "{byte:02x}").map_err(io::Error::other)?;
    }
    Ok(key)
}

fn reserve(used: u64, files: &[u64], unit: u64) -> Option<u64> {
    if unit == 0 {
        return None;
    }
    let total = files.iter().try_fold(used, |n, size| {
        n.checked_add(size.div_ceil(unit).checked_mul(unit)?)
    })?;
    (total <= 4 * 1024 * 1024 * 1024).then_some(total)
}

type Id = (u64, u64);

fn id(meta: &Metadata) -> Id {
    (meta.dev(), meta.ino())
}

fn create(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

fn checked(path: &Path, mode: Option<u32>, owner: u32) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(mode == Some(0o600))
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let m = file.metadata()?;
    if !m.is_file()
        || m.nlink() != 1
        || mode.is_some_and(|required| m.mode() & 0o7777 != required)
        || m.uid() != owner
        || id(&m) != id(&path.symlink_metadata()?)
    {
        return Err(io::Error::other("untrusted file"));
    }
    reject_if_open_mmap_file_untrusted(&file, path).map_err(io::Error::other)?;
    Ok(file)
}

fn directory(path: &Path, owner: u32) -> io::Result<Id> {
    let m = path.symlink_metadata()?;
    if !m.is_dir() || m.uid() != owner || m.mode() & 0o7777 != 0o700 {
        return Err(io::Error::other("untrusted directory"));
    }
    Ok(id(&m))
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    path: PathBuf,
    dir: Id,
    lease: Id,
    files: Vec<(String, Id, u64)>,
}

struct Root {
    path: PathBuf,
    owner: u32,
    dir: Id,
    lock: Id,
    cleanup_error: OnceLock<io::Error>,
}

fn lock_id(dir: Id, lock: &File) -> io::Result<Id> {
    let lock = id(&lock.metadata()?);
    if lock.0 != dir.0 {
        return Err(io::Error::other("snapshot lock on another device"));
    }
    Ok(lock)
}

impl Root {
    fn open(path: PathBuf) -> io::Result<Self> {
        if path.canonicalize()? != path {
            return Err(io::Error::other("snapshot root must be canonical"));
        }
        let owner = path.symlink_metadata()?.uid();
        let dir = directory(&path, owner)?;
        let lock = lock_id(dir, &checked(&path.join("root.lock"), Some(0o600), owner)?)?;
        Ok(Self {
            path,
            owner,
            dir,
            lock,
            cleanup_error: OnceLock::new(),
        })
    }

    fn acquire(&self) -> io::Result<File> {
        let file = checked(&self.path.join("root.lock"), Some(0o600), self.owner)?;
        if directory(&self.path, self.owner)? != self.dir || id(&file.metadata()?) != self.lock {
            return Err(io::Error::other("snapshot root or lock replaced"));
        }
        file.try_lock()?;
        Ok(file)
    }

    fn open_revision(&self, path: &Path) -> io::Result<(Id, File, Id)> {
        let dir = directory(path, self.owner)?;
        if path.parent() != Some(self.path.as_path()) || dir.0 != self.dir.0 {
            return Err(io::Error::other("unexpected snapshot location"));
        }
        let lease = checked(&path.join("lease"), Some(0o600), self.owner)?;
        let lease_meta = lease.metadata()?;
        if lease_meta.len() != 0 || lease_meta.dev() != dir.0 {
            return Err(io::Error::other("unexpected lease"));
        }
        Ok((dir, lease, id(&lease_meta)))
    }

    fn open_data(&self, path: &Path) -> io::Result<(File, Metadata)> {
        let file = checked(path, Some(0o400), self.owner)?;
        let m = file.metadata()?;
        if m.len() == 0 || m.dev() != self.dir.0 {
            return Err(io::Error::other("unexpected data file"));
        }
        Ok((file, m))
    }

    fn inspect<'a>(
        &self,
        path: &Path,
        names: impl Iterator<Item = &'a str>,
    ) -> io::Result<(Entry, File, Vec<File>)> {
        let (dir, lease, lease_id) = self.open_revision(path)?;
        let mut files = Vec::new();
        let mut readers = Vec::new();
        for name in names {
            let (file, m) = self.open_data(&path.join(name))?;
            files.push((name.to_owned(), id(&m), m.len()));
            readers.push(file);
        }
        let count = fs::read_dir(path)?.try_fold(0usize, |n, item| item.map(|_| n + 1))?;
        if count != files.len() + 1 {
            return Err(io::Error::other("unknown entry"));
        }
        Ok((
            Entry {
                path: path.to_owned(),
                dir,
                lease: lease_id,
                files,
            },
            lease,
            readers,
        ))
    }

    fn verify(&self, entry: &Entry) -> io::Result<File> {
        let (actual, lease, _) =
            self.inspect(&entry.path, entry.files.iter().map(|f| f.0.as_str()))?;
        if actual != *entry {
            return Err(io::Error::other("entry replaced"));
        }
        Ok(lease)
    }

    fn claim(&self, entry: &Entry) -> io::Result<Option<File>> {
        let lease = self.verify(entry)?;
        match lease.try_lock() {
            Ok(()) => Ok(Some(lease)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }

    fn remove(&self, entry: &Entry, lease: &File) -> io::Result<()> {
        drop(self.verify(entry)?);
        if id(&lease.metadata()?) != entry.lease {
            return Err(io::Error::other("wrong lease"));
        }
        for (name, _, _) in &entry.files {
            fs::remove_file(entry.path.join(name))?;
        }
        fs::remove_file(entry.path.join("lease"))?;
        fs::remove_dir(&entry.path)
    }

    fn reserve_dir(&self, key: &str, pins: &[Pin<'_>], space: Space) -> io::Result<PathBuf> {
        let limit = || io::Error::other("snapshot storage unavailable");
        let mut used = 0;
        let mut next = 0;
        for item in fs::read_dir(&self.path)? {
            let item = item?;
            let name = item.file_name();
            if name == "root.lock" {
                continue;
            }
            let (prefix, index) = name
                .to_str()
                .and_then(|n| n.split_once('-'))
                .ok_or_else(limit)?;
            if prefix.len() != 64 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(limit());
            }
            let slot = index.parse::<u64>().map_err(|_| limit())?;
            if index != slot.to_string() {
                return Err(limit());
            }
            next = next.max(slot.checked_add(1).ok_or_else(limit)?);
            // Charge each revision's own files. Only the original pins allow cleanup.
            let path = item.path();
            let _lease = self.open_revision(&path)?;
            let before = used;
            let mut saw_lease = false;
            for child in fs::read_dir(&path)? {
                let child = child?;
                let name = child.file_name();
                if name == "lease" {
                    saw_lease = true;
                } else {
                    name.to_str().ok_or_else(limit)?;
                    let (_, m) = self.open_data(&child.path())?;
                    used = reserve(used, &[m.len()], space.unit).ok_or_else(limit)?;
                }
            }
            if !saw_lease || used == before {
                return Err(limit());
            }
        }
        let sizes: Vec<_> = pins.iter().map(|p| p.len).collect();
        let total = reserve(used, &sizes, space.unit).ok_or_else(limit)?;
        if space.overhead == 0
            || (total - used)
                .checked_add(space.overhead)
                .ok_or_else(limit)?
                > space.free
        {
            return Err(limit());
        }
        let path = self.path.join(format!("{key}-{next}"));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(path)
    }

    fn stage(
        &self,
        source: &Path,
        revision: &str,
        pins: &[Pin<'_>],
        probe: impl FnOnce(&File) -> io::Result<Space>,
    ) -> io::Result<Snapshot<'_>> {
        let key = key(revision, pins)?;
        if source.canonicalize()? != source {
            return Err(io::Error::other("source must be canonical"));
        }
        // Serialize staging so a second loader never sees a partial reservation.
        let _guard = self.acquire()?;
        let destination = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(&self.path)?;
        if id(&destination.metadata()?) != self.dir {
            return Err(io::Error::other("snapshot directory replaced"));
        }
        let path = self.reserve_dir(&key, pins, probe(&destination)?)?;
        let dir = directory(&path, self.owner)?;
        let mut created = Vec::with_capacity(pins.len() + 1);
        let result = (|| {
            let mut tracked = |name: &str| -> io::Result<File> {
                let target = path.join(name);
                let file = create(&target)?;
                created.push((target, id(&file.metadata()?)));
                Ok(file)
            };
            let lease = tracked("lease")?;
            lease.try_lock()?;
            let mut buffer = vec![0; 64 * 1024];
            for pin in pins {
                let mut input = checked(&source.join(pin.name), None, self.owner)?;
                let before = input.metadata()?;
                if before.len() != pin.len {
                    return Err(io::Error::other("wrong source length"));
                }
                let mut writer = tracked(pin.name)?;
                if id(&writer.metadata()?) == id(&before) {
                    return Err(io::Error::other("snapshot aliases input"));
                }
                transfer(&mut input, pin.len, &mut buffer, |bytes| {
                    writer.write_all(bytes)
                })?;
                writer.set_permissions(Permissions::from_mode(0o400))?;
                writer.sync_all()?;
            }

            // All data writers have closed. Keep the same handles used for verification.
            let (entry, _, mut files) = self.inspect(&path, pins.iter().map(|p| p.name))?;
            if entry.dir != dir || entry.lease != id(&lease.metadata()?) {
                return Err(io::Error::other("snapshot was replaced"));
            }
            for (i, (file, pin)) in files.iter_mut().zip(pins).enumerate() {
                let (_, inode, len) = &entry.files[i];
                if *inode != created[i + 1].1 || *len != pin.len {
                    return Err(io::Error::other("staged file replaced"));
                }
                let mut digest = Sha256::new();
                transfer(file, pin.len, &mut buffer, |bytes| {
                    digest.update(bytes);
                    Ok(())
                })?;
                if <[u8; 32]>::from(digest.finalize()) != pin.digest {
                    return Err(io::Error::other("staged digest mismatch"));
                }
                file.rewind()?;
            }
            Ok(Snapshot {
                files,
                lease,
                root: self,
                entry,
            })
        })();
        if result.is_err() {
            self.record(rollback(&path, dir, self.owner, created));
        }
        result
    }

    fn record(&self, cleanup: io::Result<()>) {
        if let Err(error) = cleanup {
            let _ = self.cleanup_error.set(error);
        }
    }
}

fn transfer(
    file: &mut File,
    mut left: u64,
    buffer: &mut [u8],
    mut consume: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<()> {
    if buffer.is_empty() {
        return Err(io::Error::other("empty copy buffer"));
    }
    while left > 0 {
        let n = left.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..n])?;
        consume(&buffer[..n])?;
        left -= n as u64;
    }
    if file.read(&mut [0])? != 0 {
        return Err(io::Error::other("file grew while staging"));
    }
    Ok(())
}

// A partially copied file can still be writable. Unlink only identities we created.
fn rollback(path: &Path, dir: Id, owner: u32, created: Vec<(PathBuf, Id)>) -> io::Result<()> {
    if directory(path, owner)? != dir {
        return Err(io::Error::other("staging directory replaced"));
    }
    for (name, expected) in created.into_iter().rev() {
        let m = name.symlink_metadata()?;
        if !m.is_file() || m.nlink() != 1 || m.uid() != owner || id(&m) != expected {
            return Err(io::Error::other("ambiguous staged file"));
        }
        fs::remove_file(name)?;
    }
    fs::remove_dir(path)
}

struct Snapshot<'a> {
    files: Vec<File>,
    lease: File,
    root: &'a Root,
    entry: Entry,
}

impl Drop for Snapshot<'_> {
    fn drop(&mut self) {
        self.files.clear();
        self.root.record(
            self.root
                .acquire()
                .and_then(|_guard| self.root.remove(&self.entry, &self.lease)),
        );
    }
}
