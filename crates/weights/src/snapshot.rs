//! Private, verified copies of checkpoint files, held for as long as a mapping reads them.
//!
//! A mapped file must not change while it is read, and the checkpoint a caller names can. A
//! [`Snapshot`] is a full copy that belongs to one load: staged under a lock, made read-only,
//! checked against the digests the caller pinned, and removed when its last reader is gone.
//!
//! The locks are advisory. They order cooperating loaders and their cleanup, and nothing here
//! stops a process that runs as the same user, or as root, from changing the copy anyway.
use crate::mmap_trust::{current_uid, reject_if_open_mmap_file_untrusted};
use sha2_11::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File, Metadata, OpenOptions, Permissions, TryLockError};
use std::io::{self, Read, Seek, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;
mod volume;

#[cfg(test)]
pub(crate) use tests::mapped_copy;

use volume::{Space, volume};

/// Snapshots of every revision in one root, live and abandoned, stay within this many bytes.
const CAP_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// A copy is staged with the root locked, so this covers one whole copy by another loader.
const STAGE_WAIT: Duration = Duration::from_secs(60);
/// Past this, a finished snapshot is left for the next load of the same files to collect.
const CLEANUP_WAIT: Duration = Duration::from_secs(5);

/// One file a snapshot must hold, with the length and SHA-256 it must have.
#[derive(Clone, Copy, Debug)]
pub struct Pin<'a> {
    /// File name inside the source directory, without any directory part.
    pub name: &'a str,
    /// Exact length in bytes.
    pub len: u64,
    /// SHA-256 of the whole file.
    pub digest: [u8; 32],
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
    (total <= CAP_BYTES).then_some(total)
}

type Id = (u64, u64);

fn id(meta: &Metadata) -> Id {
    (meta.dev(), meta.ino())
}

fn refuse(path: &Path, why: &str) -> io::Error {
    io::Error::other(format!("{}: {why}", path.display()))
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
        return Err(refuse(
            path,
            "not a regular file with one link, the expected mode and this user as its owner",
        ));
    }
    reject_if_open_mmap_file_untrusted(&file, path).map_err(io::Error::other)?;
    Ok(file)
}

fn directory(path: &Path, owner: u32) -> io::Result<Id> {
    let m = path.symlink_metadata()?;
    if !m.is_dir() || m.uid() != owner || m.mode() & 0o7777 != 0o700 {
        return Err(refuse(
            path,
            "not a directory only this user can open (mode 0700)",
        ));
    }
    Ok(id(&m))
}

/// Take `result`'s success, or treat the thing already being there as one.
fn or_exists<T>(result: io::Result<T>) -> io::Result<()> {
    match result {
        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => Err(e),
        _ => Ok(()),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    path: PathBuf,
    dir: Id,
    lease: Id,
    files: Vec<(String, Id, u64)>,
}

#[derive(Debug)]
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
        let owner = current_uid();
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
        // An inode number is given out again only after nobody has the file open. A replaced
        // lock that still matches is therefore one nobody was holding.
        if directory(&self.path, self.owner)? != self.dir || id(&file.metadata()?) != self.lock {
            return Err(io::Error::other("snapshot root or lock replaced"));
        }
        file.try_lock()?;
        Ok(file)
    }

    fn acquire_within(&self, limit: Duration) -> io::Result<File> {
        let start = Instant::now();
        loop {
            match self.acquire() {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if start.elapsed() >= limit {
                        let path = self.path.display();
                        let why = format!("{path}: another load kept it locked for {limit:?}");
                        return Err(io::Error::new(e.kind(), why));
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                outcome => return outcome,
            }
        }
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
        if count(path)? != files.len() + 1 {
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

    /// Lock the lease of `entry` anew, or `None` while a process still holds it.
    fn claim(&self, entry: &Entry) -> io::Result<Option<File>> {
        lock_free(self.verify(entry)?)
    }

    fn remove(&self, entry: &Entry, lease: &File) -> io::Result<()> {
        drop(self.verify(entry)?);
        if id(&lease.metadata()?) != entry.lease {
            return Err(io::Error::other("wrong lease"));
        }
        let files = entry.files.iter().map(|f| (entry.path.join(&f.0), f.1));
        let lease = (entry.path.join("lease"), entry.lease);
        let created = std::iter::once(lease).chain(files).collect();
        unlink(&entry.path, entry.dir, self.owner, created)
    }

    /// Remove an entry that holds only files of these names and lengths and that no process holds.
    ///
    /// The caller holds the root lock, so nobody is staging. The entry may be of another revision,
    /// or a finished copy of only the first of these files: a free lease says nobody reads it.
    /// Only the layout staging itself leaves is recognized: the lease and the first pinned files in
    /// order, where a copy that was cut short may have left the last one writable and short.
    /// Returns whether the entry is gone.
    fn collect(&self, path: &Path, pins: &[Pin<'_>]) -> io::Result<bool> {
        let (dir, lease, lease_id) = self.open_revision(path)?;
        let Some(_held) = lock_free(lease)? else {
            return Ok(false);
        };
        let mut created = vec![(path.join("lease"), lease_id)];
        for pin in pins {
            let target = path.join(pin.name);
            let m = match target.symlink_metadata() {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound => break,
                Err(e) => return Err(e),
            };
            let mode = m.mode() & 0o7777;
            let finished = mode == 0o400 && m.len() == pin.len;
            let cut_short = mode == 0o600 && m.len() <= pin.len;
            if !finished && !cut_short {
                return Ok(false);
            }
            drop(checked(&target, Some(mode), self.owner)?);
            created.push((target, id(&m)));
            if cut_short {
                break;
            }
        }
        if count(path)? != created.len() {
            return Ok(false);
        }
        unlink(path, dir, self.owner, created)?;
        Ok(true)
    }

    fn reserve_dir(
        &self,
        key: &str,
        pins: &[Pin<'_>],
        probe: impl FnOnce() -> io::Result<Space>,
    ) -> io::Result<PathBuf> {
        let over = || {
            let cap = CAP_BYTES >> 30;
            refuse(
                &self.path,
                &format!(
                    "the snapshots here would pass {cap} GiB with this one; \
                     remove any that no process uses"
                ),
            )
        };
        let unknown = |path: &Path, why: &str| {
            refuse(
                path,
                &format!(
                    "cannot account for this entry ({why}); remove it once no process uses it"
                ),
            )
        };
        let odd_name = |path: &Path| unknown(path, "unexpected name");
        let mut held = Vec::new();
        let mut next = 0;
        for item in fs::read_dir(&self.path)? {
            let item = item?;
            let name = item.file_name();
            if name == "root.lock" {
                continue;
            }
            let path = item.path();
            let (prefix, index) = name
                .to_str()
                .and_then(|n| n.split_once('-'))
                .ok_or_else(|| odd_name(&path))?;
            if prefix.len() != 64 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(odd_name(&path));
            }
            let slot = index.parse::<u64>().map_err(|_| odd_name(&path))?;
            if index != slot.to_string() {
                return Err(odd_name(&path));
            }
            next = next.max(slot.checked_add(1).ok_or_else(|| odd_name(&path))?);
            directory(&path, self.owner)?;
            // A process that stopped before it made the lease, or after it removed it, left this.
            if count(&path)? == 0 {
                fs::remove_dir(&path)?;
                continue;
            }
            // What is not collected is charged for the files it holds.
            let odd_entry = |e: io::Error| unknown(&path, &e.to_string());
            if !self.collect(&path, pins).map_err(odd_entry)? {
                held.extend(self.sizes(&path).map_err(odd_entry)?);
            }
        }
        // Read after the removals above, which can free the room this copy needs.
        let space = probe()?;
        let used = reserve(0, &held, space.unit).ok_or_else(over)?;
        let sizes: Vec<_> = pins.iter().map(|p| p.len).collect();
        let total = reserve(used, &sizes, space.unit).ok_or_else(over)?;
        let needed = (total - used).checked_add(space.overhead);
        if space.overhead == 0 || needed.is_none_or(|bytes| bytes > space.free) {
            return Err(refuse(
                &self.path,
                "not enough free space for a private copy of the checkpoint",
            ));
        }
        let path = self.path.join(format!("{key}-{next}"));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(path)
    }

    /// The length of every file at `path`, which must all be finished ones.
    fn sizes(&self, path: &Path) -> io::Result<Vec<u64>> {
        let _lease = self.open_revision(path)?;
        let mut sizes = Vec::new();
        for child in fs::read_dir(path)? {
            let child = child?;
            if child.file_name() != "lease" {
                sizes.push(self.open_data(&child.path())?.1.len());
            }
        }
        Ok(sizes)
    }

    fn stage(
        self: &Arc<Self>,
        source: &Path,
        revision: &str,
        pins: &[Pin<'_>],
        probe: impl FnOnce(&File) -> io::Result<Space>,
    ) -> io::Result<Snapshot> {
        // One order whatever the caller's, so that `collect` recognizes a copy cut short.
        let mut pins = pins.to_vec();
        pins.sort_by_key(|pin| pin.name);
        let pins = pins.as_slice();
        let key = key(revision, pins)?;
        if source.canonicalize()? != source {
            return Err(io::Error::other("source must be canonical"));
        }
        // Serialize staging so a second loader never sees a partial reservation.
        let _guard = self.acquire_within(STAGE_WAIT)?;
        let destination = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(&self.path)?;
        if id(&destination.metadata()?) != self.dir {
            return Err(io::Error::other("snapshot directory replaced"));
        }
        let path = self.reserve_dir(&key, pins, || probe(&destination))?;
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
                    return Err(refuse(&source.join(pin.name), "wrong source length"));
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
                    return Err(refuse(&source.join(pin.name), "staged digest mismatch"));
                }
                file.rewind()?;
            }
            Ok(Snapshot {
                files,
                lease: Some(lease),
                root: Arc::clone(self),
                entry,
            })
        })();
        if result.is_err() {
            self.record(unlink(&path, dir, self.owner, created));
        }
        result
    }

    fn record(&self, cleanup: io::Result<()>) {
        if let Err(error) = cleanup {
            let _ = self.cleanup_error.set(error);
        }
    }
}

/// Lock `lease`, or `None` when another holder has it.
fn lock_free(lease: File) -> io::Result<Option<File>> {
    match lease.try_lock() {
        Ok(()) => Ok(Some(lease)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

fn count(path: &Path) -> io::Result<usize> {
    fs::read_dir(path)?.try_fold(0, |n, item| item.map(|_| n + 1))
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

// A partially copied file can still be writable. Unlink only the identities given, the last one
// first: a removal that is cut short then leaves a layout `collect` recognizes. One that could not
// finish, because of a file it was not given, is not started.
fn unlink(path: &Path, dir: Id, owner: u32, created: Vec<(PathBuf, Id)>) -> io::Result<()> {
    if directory(path, owner)? != dir || count(path)? != created.len() {
        return Err(io::Error::other("staging directory replaced or changed"));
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

/// The directory this user's private snapshots live in.
#[derive(Clone, Debug)]
pub struct SnapshotRoot(Arc<Root>);

impl SnapshotRoot {
    /// Open `weight-snapshots` under `cache_root`, making it when it is not there.
    ///
    /// # Errors
    ///
    /// When `cache_root` is not a canonical path, or when the directory, its lock file or any
    /// directory above them can be changed by another user.
    pub fn open(cache_root: &Path) -> io::Result<Self> {
        if cache_root.canonicalize()? != cache_root {
            return Err(refuse(cache_root, "not a canonical path"));
        }
        let path = cache_root.join("weight-snapshots");
        or_exists(fs::DirBuilder::new().mode(0o700).create(&path))?;
        or_exists(create(&path.join("root.lock")))?;
        Ok(Self(Arc::new(Root::open(path)?)))
    }

    /// Copy the pinned files of `source` into a snapshot of their own and verify the copies.
    ///
    /// Waits up to a minute for another load to finish its copy.
    ///
    /// # Errors
    ///
    /// When a source file is a link, has another length or digest, or can be changed by another
    /// user; when the volume is not a supported local one or is short of space; when the
    /// snapshots together would pass 4 GiB; or when an entry already there cannot be accounted
    /// for. The refused copy is removed; [`Self::cleanup_error`] says when that failed too.
    pub fn stage(&self, source: &Path, revision: &str, pins: &[Pin<'_>]) -> io::Result<Snapshot> {
        self.0.stage(source, revision, pins, volume).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("private snapshot of {}: {e}", source.display()),
            )
        })
    }

    /// The first snapshot this root could not remove, if any.
    ///
    /// Its files stay charged against the 4 GiB until the next load of the same files collects
    /// them.
    pub fn cleanup_error(&self) -> Option<&io::Error> {
        self.0.cleanup_error.get()
    }
}

/// Verified read-only copies of one checkpoint's files. Dropping it removes them.
#[derive(Debug)]
pub struct Snapshot {
    files: Vec<File>,
    /// Held until the drop closes it.
    lease: Option<File>,
    root: Arc<Root>,
    entry: Entry,
}

impl Snapshot {
    /// The verified descriptor of the pinned file `name`, and the path it was opened at.
    pub(crate) fn file(&self, name: &str) -> io::Result<(&File, PathBuf)> {
        let at = self.index(name)?;
        Ok((&self.files[at], self.entry.path.join(name)))
    }

    /// Read the whole pinned file `name`, refusing one longer than `limit` bytes.
    ///
    /// # Errors
    ///
    /// When `name` was not pinned, is longer than `limit`, or cannot be read.
    pub fn read(&self, name: &str, limit: usize) -> io::Result<Vec<u8>> {
        let at = self.index(name)?;
        let len = usize::try_from(self.entry.files[at].2)
            .ok()
            .filter(|len| *len <= limit)
            .ok_or_else(|| io::Error::other(format!("{name} is longer than {limit} bytes")))?;
        let mut bytes = vec![0; len];
        self.files[at].read_exact_at(&mut bytes, 0)?;
        Ok(bytes)
    }

    fn index(&self, name: &str) -> io::Result<usize> {
        self.entry
            .files
            .iter()
            .position(|file| file.0 == name)
            .ok_or_else(|| io::Error::other(format!("{name} is not in this snapshot")))
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        self.files.clear();
        self.root
            .record(self.root.acquire_within(CLEANUP_WAIT).and_then(|_guard| {
                // A process forked from this one shares the lease and may still read the copy, so
                // the lock must come free once this end is closed.
                self.lease = None;
                let lease = self.root.claim(&self.entry)?;
                let lease = lease
                    .ok_or_else(|| refuse(&self.entry.path, "another process still holds it"))?;
                self.root.remove(&self.entry, &lease)
            }));
    }
}
