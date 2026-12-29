//! Which volumes a private snapshot may be written to, and how much room they have.

use std::fs::File;
use std::io;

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

#[cfg(target_os = "macos")]
pub(super) fn observe(dir: &File) -> io::Result<(Traits, [u64; 4])> {
    let fs = rustix::fs::fstatfs(dir)?;
    let kind = fs.f_fstypename.map(|c| c as u8);
    let has = |flag: libc::c_int| fs.f_flags & flag as u32 != 0;
    let traits = Traits {
        supported: kind.starts_with(b"apfs\0") && has(libc::MNT_LOCAL),
        read_only: rustix::fs::fstatvfs(dir)?
            .f_flag
            .contains(rustix::fs::StatVfsMountFlags::RDONLY),
        ignores_owner: has(libc::MNT_IGNORE_OWNERSHIP),
    };
    // The 32-bit block counts of `statvfs` wrap on a large volume; `statfs` has 64-bit ones.
    let space = [u64::from(fs.f_bsize), fs.f_blocks, fs.f_bfree, fs.f_bavail];
    Ok((traits, space))
}

#[cfg(target_os = "linux")]
pub(super) fn observe(dir: &File) -> io::Result<(Traits, [u64; 4])> {
    const EXT: u64 = 0xef53;
    const XFS: u64 = 0x5846_5342;
    const BTRFS: u64 = 0x9123_683e;
    // The type field is signed on some targets and unsigned on others.
    #[allow(clippy::unnecessary_cast)]
    let kind = rustix::fs::fstatfs(dir)?.f_type as u64;
    let v = rustix::fs::fstatvfs(dir)?;
    let traits = Traits {
        supported: [EXT, XFS, BTRFS].contains(&kind),
        read_only: v.f_flag.contains(rustix::fs::StatVfsMountFlags::RDONLY),
        ignores_owner: false,
    };
    Ok((traits, [v.f_frsize, v.f_blocks, v.f_bfree, v.f_bavail]))
}
