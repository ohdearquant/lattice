//! Which volumes a private snapshot may be written to, and how much room they have.

use std::fs::File;
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;

#[cfg(target_os = "macos")]
use libc::{fstatfs, fstatvfs, statfs as StatFs, statvfs as StatVfs};
// Match the large-file ABI even on 32-bit Linux.
#[cfg(target_os = "linux")]
use libc::{
    fstatfs64 as fstatfs, fstatvfs64 as fstatvfs, statfs64 as StatFs, statvfs64 as StatVfs,
};

/// Room left free beyond the copy itself, for directories, extents and other writers.
const HEADROOM_BYTES: u64 = 64 * 1024 * 1024;

const WRONG_KIND: &str = if cfg!(target_os = "macos") {
    "it is not a local APFS volume"
} else {
    "it is not ext4, XFS or Btrfs; tmpfs and a container's overlay are not supported"
};

pub(super) struct Space {
    pub(super) unit: u64,
    pub(super) free: u64,
    pub(super) overhead: u64,
}

/// What decides whether files on a volume keep the identity, owner and mode they were given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Traits {
    /// A filesystem on a disk of this machine, of a kind the snapshot protocol was written for.
    pub(super) supported: bool,
    pub(super) read_only: bool,
    /// The volume reports every file as the caller's own, so owner checks would prove nothing.
    pub(super) ignores_owner: bool,
}

pub(super) fn admit(traits: Traits) -> io::Result<()> {
    let why = match traits {
        Traits {
            supported: false, ..
        } => WRONG_KIND,
        Traits {
            read_only: true, ..
        } => "it is read-only",
        Traits {
            ignores_owner: true,
            ..
        } => "it ignores file ownership",
        _ => return Ok(()),
    };
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!("the snapshot volume cannot be used: {why}"),
    ))
}

pub(super) fn available_bytes(unit: u64, blocks: u64, free: u64, available: u64) -> Option<u64> {
    if unit == 0 || blocks == 0 || blocks == u64::MAX || available > free || free > blocks {
        return None;
    }
    blocks.checked_mul(unit)?;
    available.checked_mul(unit)
}

/// Refuse a volume the snapshot rules do not hold on, or report its space.
pub(super) fn volume(dir: &File) -> io::Result<Space> {
    let (traits, [unit, blocks, free, available]) = observe(dir)?;
    admit(traits)?;
    let free = available_bytes(unit, blocks, free, available)
        .ok_or_else(|| io::Error::other("the snapshot volume does not report its free space"))?;
    Ok(Space {
        unit,
        free,
        overhead: HEADROOM_BYTES,
    })
}

fn statistics(dir: &File) -> io::Result<(StatFs, StatVfs)> {
    let fd = dir.as_raw_fd();
    let mut fs = MaybeUninit::<StatFs>::zeroed();
    // SAFETY: dir keeps fd live. The matching statfs buffer is aligned and writable.
    // Reserved fields start at zero. Only a successful call supplies a result.
    let fs = unsafe {
        if fstatfs(fd, fs.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        fs.assume_init()
    };
    let mut vfs = MaybeUninit::<StatVfs>::zeroed();
    // SAFETY: the same borrowed fd is live. The statvfs buffer matches this ABI,
    // including reserved fields initialized to zero. Read it only on success.
    let vfs = unsafe {
        if fstatvfs(fd, vfs.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        vfs.assume_init()
    };
    Ok((fs, vfs))
}

pub(super) fn observe(dir: &File) -> io::Result<(Traits, [u64; 4])> {
    let (fs, vfs) = statistics(dir)?;
    Ok(fields(&fs, &vfs))
}

#[cfg(target_os = "macos")]
fn fields(fs: &StatFs, vfs: &StatVfs) -> (Traits, [u64; 4]) {
    let kind = fs.f_fstypename.map(|c| c as u8);
    let has = |flag: libc::c_int| fs.f_flags & flag as u32 != 0;
    let traits = Traits {
        supported: kind.starts_with(b"apfs\0") && has(libc::MNT_LOCAL),
        read_only: vfs.f_flag & libc::ST_RDONLY != 0,
        ignores_owner: has(libc::MNT_IGNORE_OWNERSHIP),
    };
    // The 32-bit block counts of `statvfs` wrap on a large volume; `statfs` has 64-bit ones.
    let space = [u64::from(fs.f_bsize), fs.f_blocks, fs.f_bfree, fs.f_bavail];
    (traits, space)
}

#[cfg(target_os = "linux")]
fn fields(fs: &StatFs, vfs: &StatVfs) -> (Traits, [u64; 4]) {
    const EXT: u64 = 0xef53;
    const XFS: u64 = 0x5846_5342;
    const BTRFS: u64 = 0x9123_683e;
    // The type field is signed on some targets and unsigned on others.
    #[allow(clippy::unnecessary_cast)]
    let kind = fs.f_type as u64;
    // On musl ARM32 and x86 libc uses unsigned words, but the previous syscall path
    // widened a signed long. Keep its refusal of values with the high bit set.
    #[cfg(all(target_env = "musl", any(target_arch = "arm", target_arch = "x86")))]
    let kind = kind as i32 as u64;
    let traits = Traits {
        supported: [EXT, XFS, BTRFS].contains(&kind),
        read_only: vfs.f_flag & libc::ST_RDONLY != 0,
        ignores_owner: false,
    };
    let unit = if vfs.f_frsize == 0 {
        vfs.f_bsize
    } else {
        vfs.f_frsize
    };
    #[allow(clippy::unnecessary_cast)]
    let space = [unit as u64, vfs.f_blocks, vfs.f_bfree, vfs.f_bavail];
    (traits, space)
}

#[cfg(test)]
mod tests;
