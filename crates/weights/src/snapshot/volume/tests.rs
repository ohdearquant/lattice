use super::*;

#[cfg(target_os = "macos")]
fn reference(dir: &File) -> io::Result<(Traits, [u64; 4])> {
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
fn reference(dir: &File) -> io::Result<(Traits, [u64; 4])> {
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

#[test]
fn both_probes_observe_the_same_directory() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = File::open(temp.path())?;
    let (old, a) = reference(&dir)?;
    let (new, b) = observe(&dir)?;
    assert_eq!(new, old);
    assert_eq!(a[..2], b[..2]);
    // Other writers can change free and available blocks between calls.
    for [unit, blocks, free, available] in [a, b] {
        assert!(available_bytes(unit, blocks, free, available).is_some());
    }
    Ok(())
}

#[test]
fn distinct_counts_and_mount_flags() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let (mut fs, mut vfs) = statistics(&File::open(temp.path())?)?;
    let wide = 1_u64 << 32;
    vfs.f_flag = libc::ST_RDONLY;
    #[cfg(target_os = "macos")]
    {
        fs.f_fstypename = [0; 16];
        for (slot, byte) in fs.f_fstypename.iter_mut().zip(*b"apfs") {
            *slot = byte as libc::c_char;
        }
        fs.f_flags = (libc::MNT_LOCAL | libc::MNT_IGNORE_OWNERSHIP) as u32;
        fs.f_bsize = 4096;
        fs.f_blocks = wide + 32;
        fs.f_bfree = wide + 8;
        fs.f_bavail = wide + 3;
    }
    #[cfg(target_os = "linux")]
    {
        fs.f_type = 0xef53;
        vfs.f_bsize = 8192;
        vfs.f_frsize = 4096;
        vfs.f_blocks = wide + 32;
        vfs.f_bfree = wide + 8;
        vfs.f_bavail = wide + 3;
    }
    let (traits, counts) = fields(&fs, &vfs);
    assert!(traits.supported && traits.read_only);
    assert_eq!(traits.ignores_owner, cfg!(target_os = "macos"));
    assert_eq!(counts, [4096, wide + 32, wide + 8, wide + 3]);
    vfs.f_flag = 0;
    #[cfg(target_os = "macos")]
    {
        fs.f_flags = 0;
        assert!(!fields(&fs, &vfs).0.supported);
        fs.f_flags = libc::MNT_LOCAL as u32;
        fs.f_fstypename[4] = b'x' as libc::c_char;
    }
    #[cfg(target_os = "linux")]
    {
        #[cfg(target_pointer_width = "64")]
        for magic in [0x5846_5342_u32, 0x9123_683e] {
            fs.f_type = magic as _;
            assert!(fields(&fs, &vfs).0.supported);
        }
        fs.f_type = 0x0102_1994;
        vfs.f_frsize = 0;
        assert_eq!(fields(&fs, &vfs).1[0], 8192);
    }
    let (traits, _) = fields(&fs, &vfs);
    assert!(!traits.supported && !traits.read_only && !traits.ignores_owner);
    Ok(())
}
