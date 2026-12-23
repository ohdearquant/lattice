use super::*;
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const PAYLOAD: &[u8] = b"snapshot";
const IDS: &str = "LATTICE_SNAPSHOT_TEST_IDS";
const CHILD: &str = "LATTICE_SNAPSHOT_LEASE_TEST_CHILD";

type Fixture = (tempfile::TempDir, MutexGuard<'static, ()>);

fn fixture() -> io::Result<(Fixture, Root)> {
    // A concurrent spawn can keep another fixture's lock open until exec.
    static PARENTS: Mutex<()> = Mutex::new(());
    let guard = PARENTS.lock().unwrap_or_else(PoisonError::into_inner);
    let temp = tempfile::Builder::new()
        .permissions(Permissions::from_mode(0o700))
        .tempdir()?;
    let parent = temp.path().canonicalize()?;
    let path = parent.join("snapshots");
    let source = parent.join("source");
    for dir in [&path, &source] {
        fs::DirBuilder::new().mode(0o700).create(dir)?;
    }
    drop(create(&path.join("root.lock"))?);
    create(&source.join("weights"))?.write_all(PAYLOAD)?;
    Ok(((temp, guard), Root::open(path)?))
}

fn pin<'a>(name: &'a str, bytes: &[u8]) -> Pin<'a> {
    Pin {
        name,
        len: bytes.len() as u64,
        digest: Sha256::digest(bytes).into(),
    }
}

fn space(_: &File) -> io::Result<Space> {
    Ok(Space {
        unit: 4096,
        free: 1 << 32,
        overhead: 8192,
    })
}

fn stage(root: &Root) -> io::Result<Snapshot<'_>> {
    root.stage(
        &root.path.with_file_name("source"),
        "rev",
        &[pin("weights", PAYLOAD)],
        space,
    )
}

fn check_bytes(mut data: &File) -> io::Result<()> {
    let mut bytes = [0; PAYLOAD.len()];
    assert_eq!(data.metadata()?.len(), PAYLOAD.len() as u64);
    data.read_exact(&mut bytes)?;
    assert_eq!(bytes.as_slice(), PAYLOAD);
    Ok(())
}

fn only_entry(root: &Root) -> io::Result<Entry> {
    let load = root
        .path
        .join(format!("{}-0", key("rev", &[pin("weights", PAYLOAD)])?));
    Ok(root.inspect(&load, std::iter::once("weights"))?.0)
}

fn child(role: &str) -> io::Result<()> {
    let root = Root::open(std::env::current_dir()?)?;
    assert_eq!(format!("{:?}", root.lock), std::env::var(IDS).unwrap());
    match role {
        "root" => assert_eq!(
            root.acquire().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        ),
        "peer" => {
            let guard = root.acquire()?;
            let entry = only_entry(&root)?;
            assert_eq!(
                format!("{entry:?}"),
                std::env::var("LATTICE_LIVE_ENTRY").unwrap()
            );
            assert!(
                root.claim(&entry)?.is_none(),
                "collector acquired a live lease"
            );
            drop(guard);
            let path = entry.path.join("weights");
            let data = checked(&path, Some(0o400), root.owner)?;
            assert_eq!(id(&data.metadata()?), entry.files[0].1);
            check_bytes(&data)?;
            // Bypass the lease. Never change permissions, create, truncate or write.
            let open = |p: &Path| {
                OpenOptions::new()
                    .write(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                    .open(p)
            };
            drop(open(&root.path.join("root.lock"))?);
            let denied = open(&path).expect_err(
                "write-only open succeeded. Running as root or with a capability overriding permissions?",
            );
            assert_eq!(denied.raw_os_error(), Some(libc::EACCES));
        }
        "abandon" | "stale" => {
            // Leave both the lease and data open until the kernel closes them.
            std::mem::forget(stage(&root)?);
        }
        _ => panic!("unexpected test role"),
    }
    println!("LEASE_OK {role}");
    Ok(())
}

fn run_child(root: &Root, live: Option<&Entry>, role: &str) -> io::Result<()> {
    let out = Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "snapshot::tests::last_view_and_process_exit",
            "--nocapture",
        ])
        .current_dir(&root.path)
        .env(CHILD, role)
        .env(IDS, format!("{:?}", root.lock))
        .env(
            "LATTICE_LIVE_ENTRY",
            live.map(|entry| format!("{entry:?}")).unwrap_or_default(),
        )
        .output()?;
    let log = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success(),
        "{log}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        log.lines().any(|line| line == "running 1 test"),
        "snapshot child must run exactly one test; check the --exact path:\n{log}"
    );
    let marker = format!("LEASE_OK {role}");
    assert!(log.contains(&marker), "{log}");
    if role != "stale" {
        println!("{marker}");
    }
    Ok(())
}

fn available_bytes(unit: u64, blocks: u64, free: u64, available: u64) -> Option<u64> {
    if unit == 0 || blocks == 0 || blocks == u64::MAX || available > free || free > blocks {
        return None;
    }
    blocks.checked_mul(unit)?;
    available.checked_mul(unit)
}

// Only observe the volume. Staging still uses the synthetic space callback.
fn report_volume(dir: &File) -> io::Result<()> {
    let fs = rustix::fs::fstatfs(dir)?;
    #[cfg(target_os = "linux")]
    let (unit, blocks, free, available) = {
        let v = rustix::fs::fstatvfs(dir)?;
        println!(
            "VOLUME_LINUX type={:x} flags={:x}",
            fs.f_type,
            v.f_flag.bits()
        );
        (v.f_frsize, v.f_blocks, v.f_bfree, v.f_bavail)
    };
    #[cfg(target_os = "macos")]
    let (unit, blocks, free, available) = {
        let bytes = fs.f_fstypename.map(|c| c as u8);
        let kind = std::ffi::CStr::from_bytes_until_nul(&bytes).map_err(io::Error::other)?;
        println!("VOLUME_MACOS type={kind:?} flags={:x}", fs.f_flags);
        (u64::from(fs.f_bsize), fs.f_blocks, fs.f_bfree, fs.f_bavail)
    };
    let bytes = available_bytes(unit, blocks, free, available);
    println!(
        "VOLUME_SPACE unit={unit} blocks={blocks} free={free} available={available} bytes={bytes:?}"
    );
    Ok(())
}

#[test]
fn capacity_uses_unprivileged_units() {
    assert_eq!(available_bytes(4096, 9, 7, 2), Some(8192));
    assert_eq!(available_bytes(1, 10, 6, 0), Some(0));
    for (unit, blocks, free, available) in [
        (0, 9, 7, 2),
        (1, 0, 0, 0),
        (1, u64::MAX, 1, 1),
        (1, 9, 7, 8),
        (1, 9, 10, 8),
        (2, 1 << 63, 1, 1),
    ] {
        assert_eq!(available_bytes(unit, blocks, free, available), None);
    }
}

#[test]
fn check_cross_device_file_bind() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let lock = File::open(root.path.join("root.lock"))?;
    let other = (root.dir.0 ^ 1, root.dir.1);
    assert!(lock_id(other, &lock).is_err(), "foreign lock accepted");
    #[cfg(target_os = "linux")]
    if let Some(path) = std::env::var_os("LATTICE_SNAPSHOT_BIND_FIXTURE") {
        let Err(error) = Root::open(path.into()) else {
            panic!("foreign bind-mounted lock accepted");
        };
        assert_eq!(error.to_string(), "snapshot lock on another device");
        println!("VOLUME_BIND_FIXTURE checked");
    }
    Ok(())
}

#[test]
fn last_view_and_process_exit() -> io::Result<()> {
    if let Ok(role) = std::env::var(CHILD) {
        return child(&role);
    }
    let (_temp, root) = fixture()?;
    let owner = Arc::new(root.stage(
        &root.path.with_file_name("source"),
        "rev",
        &[pin("weights", PAYLOAD)],
        |dir| {
            let meta = dir.metadata()?;
            assert!(meta.is_dir(), "probe must receive the snapshot directory");
            assert_eq!(id(&meta), root.dir);
            run_child(&root, None, "root")?;
            report_volume(dir)?;
            space(dir)
        },
    )?);
    let view = Arc::clone(&owner);
    drop(owner);
    run_child(&root, Some(&view.entry), "peer")?;
    check_bytes(&view.files[0])?;
    let path = view.entry.path.clone();
    drop(view);
    assert!(!path.try_exists()?);
    assert!(root.cleanup_error.get().is_none());

    run_child(&root, None, "abandon")?;
    let _guard = root.acquire()?;
    let entry = only_entry(&root)?;
    let lease = root
        .claim(&entry)?
        .expect("kernel released the lease on exit");
    root.remove(&entry, &lease)?;
    assert!(!entry.path.try_exists()?);
    Ok(())
}

#[test]
fn ambiguous_entries_stay_put() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    run_child(&root, None, "stale")?;
    let _guard = root.acquire()?;
    let entry = only_entry(&root)?;
    let dir = &entry.path;
    let extra = dir.join("unknown");
    drop(create(&extra)?);
    assert!(root.claim(&entry).is_err());
    fs::remove_file(extra)?;
    let weights = dir.join("weights");
    fs::set_permissions(&weights, Permissions::from_mode(0o600))?;
    assert!(root.claim(&entry).is_err());
    fs::set_permissions(&weights, Permissions::from_mode(0o400))?;
    let alias = root.path.join("other");
    fs::hard_link(&weights, &alias)?;
    assert!(root.claim(&entry).is_err());
    fs::remove_file(&alias)?;
    fs::rename(&weights, &alias)?;
    std::os::unix::fs::symlink(&alias, &weights)?;
    assert!(root.claim(&entry).is_err());
    fs::remove_file(&weights)?;
    let mut replacement = create(&weights)?;
    replacement.write_all(PAYLOAD)?;
    replacement.set_permissions(Permissions::from_mode(0o400))?;
    drop(replacement);
    assert_ne!(id(&weights.metadata()?), entry.files[0].1);
    assert!(root.claim(&entry).is_err());
    check_bytes(&File::open(alias)?)?;
    assert!(weights.try_exists()?);
    Ok(())
}

#[test]
fn reserve_full_files_even_for_clones() {
    let sizes = [1790, 341, 1_504_827_608, 19_989_325];
    assert_eq!(reserve(0, &[1, 1], 4096), Some(8192));
    let active = reserve(0, &sizes, 4096).unwrap();
    assert_eq!(active, 1_524_830_208);
    let staged = reserve(active, &sizes, 4096).unwrap();
    assert_eq!(staged, 2 * active);
    assert_eq!(reserve(staged, &sizes, 4096), None);
    let cap = 1_u64 << 32;
    assert_eq!(reserve(cap - active, &sizes, 4096), Some(cap));
    assert_eq!(reserve(cap - active + 1, &sizes, 4096), None);
    assert_eq!(reserve(0, &sizes, 0), None);
    assert_eq!(reserve(0, &[u64::MAX], 4096), None);
    assert_eq!(reserve(u64::MAX, &[1], 1), None);
}

#[test]
fn copied_files_remain_pinned_when_the_source_is_replaced() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    let data = (0..131_077).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let pins = [
        pin("weights", PAYLOAD),
        pin("config", b"x"),
        pin("labels", b"yz"),
        pin("tokens", &data),
    ];
    for (name, bytes) in [
        ("config", b"x".as_slice()),
        ("labels", b"yz".as_slice()),
        ("tokens", data.as_slice()),
    ] {
        create(&source.join(name))?.write_all(bytes)?;
    }
    let first = root.stage(&source, "rev", &pins, space)?;
    let second = root.stage(&source, "rev", &pins, space)?;
    assert_ne!(first.entry.dir, second.entry.dir);
    assert_ne!(first.entry.lease, second.entry.lease);
    for (i, p) in pins.iter().enumerate() {
        let original = source.join(p.name);
        let staged = id(&first.files[i].metadata()?);
        assert_ne!(id(&original.metadata()?), staged);
        assert_ne!(id(&second.files[i].metadata()?), staged);
        create(&source.join("new"))?.write_all(b"changed")?;
        fs::rename(source.join("new"), original)?;
    }
    drop(second);
    check_bytes(&first.files[0])?;
    let mut bytes = Vec::new();
    (&first.files[3]).read_to_end(&mut bytes)?;
    assert_eq!(bytes, data);
    assert!(root.stage(&source, "rev", &pins, space).is_err());
    assert!(first.entry.path.try_exists()?);
    drop(first);
    assert!(root.cleanup_error.get().is_none());
    assert_eq!(fs::read_dir(&root.path)?.count(), 1);
    Ok(())
}

#[test]
fn refusal_unwinds_only_the_attempted_copy() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    create(&source.join("config"))?.write_all(b"a")?;
    let good = pin("weights", PAYLOAD);
    let files = [good, pin("config", b"b")];
    let other = [pin("weights", PAYLOAD), pin("config", b"a")];
    assert_ne!(key("rev", &files)?, key("rev", &other)?);
    assert_ne!(key("rev", &other)?, key("rev2", &other)?);
    let held = root.stage(&source, "rev", &other, space)?;
    assert!(
        matches!(root.stage(&source, "rev", &files, space), Err(e) if e.to_string() == "staged digest mismatch"),
        "second file must match its digest"
    );
    for invalid in ["weights", "../config", "config/", "", ".", "lease"] {
        assert!(key("rev", &[pin("weights", PAYLOAD), pin(invalid, b"a")]).is_err());
    }
    fs::remove_file(source.join("config"))?;
    std::os::unix::fs::symlink("weights", source.join("config"))?;
    let aliases = [pin("weights", PAYLOAD), pin("config", PAYLOAD)];
    assert!(root.stage(&source, "rev", &aliases, space).is_err());
    fs::remove_file(source.join("config"))?;
    fs::hard_link(source.join("weights"), source.join("config"))?;
    assert!(root.stage(&source, "rev", &aliases, space).is_err());
    assert_eq!(fs::read_dir(&root.path)?.count(), 2);
    check_bytes(&held.files[0])?;
    drop(held);
    assert!(root.cleanup_error.get().is_none());
    assert_eq!(fs::read_dir(&root.path)?.count(), 1);
    Ok(())
}

#[test]
fn capacity_includes_live_and_unreclaimed_revisions() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    let pins = [pin("weights", PAYLOAD)];
    let load = |rev: &str, free| {
        root.stage(&source, rev, &pins, |_| {
            Ok(Space {
                unit: 1 << 31,
                free,
                overhead: 1,
            })
        })
    };
    assert!(
        root.stage(&source, "rev", &pins, |_| Err(
            io::ErrorKind::Unsupported.into()
        ))
        .is_err()
    );
    let exact = (1_u64 << 31) + 1;
    assert!(load("rev", exact - 1).is_err());
    assert_eq!(fs::read_dir(&root.path)?.count(), 1);
    run_child(&root, None, "stale")?;
    let first = load("rev2", exact)?;
    assert!(load("rev3", exact).is_err(), "third reservation must fail");
    {
        let _guard = root.acquire()?;
        let abandoned = only_entry(&root)?;
        let claim = root.claim(&abandoned)?.unwrap();
        root.remove(&abandoned, &claim)?;
    }
    let second = load("rev3", exact)?;
    assert_ne!(first.entry.dir, second.entry.dir);
    drop(second);
    drop(first);
    assert!(root.cleanup_error.get().is_none());
    Ok(())
}

#[test]
fn prior_revisions_charge_their_own_files() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    for name in ["left", "right"] {
        create(&source.join(name))?.write_all(PAYLOAD)?;
    }
    let first = stage(&root)?;
    let pins = [pin("right", PAYLOAD), pin("left", PAYLOAD)];
    let unit = |_: &File| {
        Ok(Space {
            unit: 1 << 30,
            free: 1 << 32,
            overhead: 1,
        })
    };
    let second = root
        .stage(&source, "split", &pins, unit)
        .expect("a prior revision may use different files");
    let third = root.stage(&source, "rev", &[pin("weights", PAYLOAD)], unit)?;
    drop(third);
    assert!(
        root.stage(&source, "split", &pins, unit).is_err(),
        "both files in the earlier revision must be charged"
    );
    check_bytes(&first.files[0])?;
    drop(first);
    let fourth = root.stage(&source, "split", &pins, unit)?;
    drop(fourth);
    for file in &second.files {
        check_bytes(file)?;
    }
    drop(second);
    assert!(root.cleanup_error.get().is_none());
    assert_eq!(fs::read_dir(&root.path)?.count(), 1);
    Ok(())
}

#[test]
fn cleanup_records_and_preserves_an_unknown_entry() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let snapshot = stage(&root)?;
    let extra = snapshot.entry.path.join("unrecognized");
    create(&extra)?.write_all(PAYLOAD)?;
    drop(snapshot);
    assert!(root.cleanup_error.get().is_some());
    assert!(stage(&root).is_err(), "prior data must be read-only");
    fs::set_permissions(&extra, Permissions::from_mode(0o400))?;
    drop(stage(&root)?);
    let _guard = root.acquire()?;
    assert!(
        only_entry(&root).is_err(),
        "discovery cannot authorize removal"
    );
    assert!(extra.try_exists()?);
    fs::remove_file(extra)?;
    let abandoned = only_entry(&root)?;
    let lease = root.claim(&abandoned)?.unwrap();
    root.remove(&abandoned, &lease)
}
