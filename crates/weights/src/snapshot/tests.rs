use super::volume::{Traits, admit, available_bytes, observe};
use super::*;
use crate::f32_weights::SafetensorsFile;
use std::process::Command;
use std::sync::{Mutex, MutexGuard, PoisonError};

const PAYLOAD: &[u8] = b"snapshot";
const IDS: &str = "LATTICE_SNAPSHOT_TEST_IDS";
const CHILD: &str = "LATTICE_SNAPSHOT_LEASE_TEST_CHILD";

type Fixture = (tempfile::TempDir, MutexGuard<'static, ()>);

fn fixture() -> io::Result<(Fixture, Arc<Root>)> {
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
    Ok(((temp, guard), Arc::new(Root::open(path)?)))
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

/// The checkpoint at `path`, mapped from a private copy made beside it.
pub(crate) fn mapped_copy(path: &Path) -> SafetensorsFile {
    let source = path.parent().unwrap().canonicalize().unwrap();
    let name = path.file_name().unwrap().to_str().unwrap();
    let pins = [pin(name, &fs::read(path).unwrap())];
    let root = SnapshotRoot::open(&source).unwrap();
    let copy = root.0.stage(&source, "test", &pins, space).unwrap();
    SafetensorsFile::from_snapshot(copy, name).unwrap()
}

fn stage(root: &Arc<Root>) -> io::Result<Snapshot> {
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
    let root = Arc::new(Root::open(std::env::current_dir()?)?);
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
            drop(write_only(&root.path.join("root.lock"))?);
            assert_write_denied(&path);
        }
        "mapped" => {
            let bytes = checkpoint();
            let pins = [pin("model", &bytes), pin("weights", PAYLOAD)];
            let held = root.path.join(format!("{}-0", key("rev", &pins)?));
            // Loading the same files is what looks for copies to collect.
            let other = root.stage(&root.path.with_file_name("source"), "rev", &pins, space)?;
            assert_ne!(other.entry.path, held);
            let model = held.join("model");
            drop(checked(&model, Some(0o400), root.owner)?);
            assert_eq!(fs::read(&model)?, bytes);
            assert_write_denied(&model);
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

const MATRIX: [u16; 6] = [0x3f80, 0x4000, 0x4040, 0xbf80, 0x0000, 0x3f00];

/// A checkpoint whose one tensor, `w`, is `MATRIX` as two rows of three.
fn checkpoint() -> Vec<u8> {
    let mut header = br#"{"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#.to_vec();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(MATRIX.iter().flat_map(|bits| bits.to_le_bytes()));
    bytes
}

fn write_only(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

// Bypasses the lease. Never change permissions, create, truncate or write.
fn assert_write_denied(path: &Path) {
    let denied = write_only(path).expect_err(
        "write-only open succeeded. Running as root or with a capability overriding permissions?",
    );
    assert_eq!(denied.raw_os_error(), Some(libc::EACCES));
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
            println!("VOLUME {:?}", observe(dir)?);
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
        pin("config", b"x"),
        pin("labels", b"yz"),
        pin("tokens", &data),
        pin("weights", PAYLOAD),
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
    check_bytes(&first.files[3])?;
    let mut bytes = Vec::new();
    (&first.files[2]).read_to_end(&mut bytes)?;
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
    let at = source.join("config");
    for (config, why) in [
        (files[1], "staged digest mismatch"),
        (pin("config", b"ab"), "wrong source length"),
    ] {
        let refused = root.stage(&source, "rev", &[good, config], space).err();
        assert_eq!(
            refused.map(|e| e.to_string()),
            Some(format!("{}: {why}", at.display()))
        );
    }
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
    fs::remove_file(source.join("config"))?;
    drop(stage(&root)?);
    fs::set_permissions(source.join("weights"), Permissions::from_mode(0o666))?;
    assert!(stage(&root).is_err(), "anybody can change this source");
    assert_eq!(fs::read_dir(&root.path)?.count(), 2);
    check_bytes(&held.files[1])?;
    drop(held);
    assert!(root.cleanup_error.get().is_none());
    assert_eq!(fs::read_dir(&root.path)?.count(), 1);
    Ok(())
}

#[test]
fn capacity_includes_live_and_unreclaimed_revisions() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    create(&source.join("config"))?.write_all(PAYLOAD)?;
    let load = |rev: &str, name: &str, free| {
        root.stage(&source, rev, &[pin(name, PAYLOAD)], |_| {
            Ok(Space {
                unit: 1 << 31,
                free,
                overhead: 1,
            })
        })
    };
    assert!(
        root.stage(&source, "rev", &[pin("weights", PAYLOAD)], |_| Err(
            io::ErrorKind::Unsupported.into()
        ))
        .is_err()
    );
    let exact = (1_u64 << 31) + 1;
    assert!(load("rev", "weights", exact - 1).is_err());
    assert_eq!(fs::read_dir(&root.path)?.count(), 1);
    run_child(&root, None, "stale")?;
    let abandoned = only_entry(&root)?.path;
    let first = load("rev2", "config", exact)?;
    let error = load("rev3", "config", exact).unwrap_err().to_string();
    assert!(error.contains("would pass 4 GiB"), "{error}");
    assert!(abandoned.try_exists()?, "other files do not authorize this");

    // A later revision of the abandoned files takes their room.
    let second = load("rev3", "weights", exact)?;
    assert!(!abandoned.try_exists()?);
    assert!(load("rev4", "weights", exact).is_err(), "both are in use");
    check_bytes(&first.files[0])?;
    check_bytes(&second.files[0])?;
    assert_eq!(count(&root.path)?, 3);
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

#[test]
fn each_bad_volume_is_refused() -> io::Result<()> {
    let good = Traits {
        supported: true,
        read_only: false,
        ignores_owner: false,
    };
    admit(good)?;
    let refused = [
        (
            Traits {
                supported: false,
                ..good
            },
            if cfg!(target_os = "macos") {
                "not a local APFS volume"
            } else {
                "not ext4, XFS or Btrfs"
            },
        ),
        (
            Traits {
                read_only: true,
                ..good
            },
            "read-only",
        ),
        (
            Traits {
                ignores_owner: true,
                ..good
            },
            "ignores file ownership",
        ),
    ];
    for (traits, why) in refused {
        let error = admit(traits).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert!(error.to_string().contains(why), "{error}");
    }

    let Err(error) = volume(&File::open("/dev")?) else {
        panic!("device files are not on a disk");
    };
    assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    let (_temp, root) = fixture()?;
    let dir = File::open(&root.path)?;
    let traits = observe(&dir)?.0;
    #[cfg(target_os = "macos")]
    assert_eq!(traits, good);
    match volume(&dir) {
        Ok(space) => {
            assert_eq!(traits, good);
            assert!(space.unit > 0 && space.overhead == 64 << 20);
        }
        Err(error) => assert_ne!(traits, good, "{error}"),
    }
    Ok(())
}

#[test]
fn the_directory_is_made_once_and_stays_private() -> io::Result<()> {
    let (_temp, near) = fixture()?;
    let cache = near.path.with_file_name("cache");
    fs::DirBuilder::new().mode(0o700).create(&cache)?;
    let alias = near.path.with_file_name("alias");
    std::os::unix::fs::symlink(&cache, &alias)?;
    assert!(SnapshotRoot::open(&alias).is_err());
    assert_eq!(count(&cache)?, 0, "a refused root must stay empty");

    let made = SnapshotRoot::open(&cache)?;
    let again = SnapshotRoot::open(&cache)?;
    assert_eq!((made.0.dir, made.0.lock), (again.0.dir, again.0.lock));
    let dir = cache.join("weight-snapshots");
    let lock = dir.join("root.lock");
    // The last one lets anybody rename the directory away and put another in its place.
    for (path, private, loose) in [
        (&dir, 0o700, 0o750),
        (&lock, 0o600, 0o640),
        (&cache, 0o700, 0o777),
    ] {
        assert_eq!(path.metadata()?.mode() & 0o7777, private);
        fs::set_permissions(path, Permissions::from_mode(loose))?;
        assert!(SnapshotRoot::open(&cache).is_err(), "{path:?} {loose:o}");
        assert!(made.0.acquire().is_err(), "{path:?} {loose:o}");
        fs::set_permissions(path, Permissions::from_mode(private))?;
    }
    drop(made.0.acquire()?);

    let source = near.path.with_file_name("source");
    let supported = volume(&File::open(&dir)?).is_ok();
    match made.stage(&source, "rev", &[pin("weights", PAYLOAD)]) {
        Ok(copy) => {
            assert!(supported);
            assert_eq!(copy.read("weights", PAYLOAD.len())?, PAYLOAD);
            drop(copy);
            assert!(made.cleanup_error().is_none());
        }
        Err(error) => assert!(!supported, "{error}"),
    }
    let error = made
        .stage(&source, "rev", &[pin("weights", b"SNAPSHOT")])
        .unwrap_err();
    assert!(
        error.to_string().contains(&source.display().to_string()),
        "{error}"
    );
    assert_eq!(count(&dir)?, 1);

    // While it is held, the new file cannot be given the first one's inode number.
    let first = made.0.acquire()?;
    fs::remove_file(&lock)?;
    drop(create(&lock)?);
    assert!(
        made.0.acquire().is_err(),
        "a replaced lock orders nobody who holds the first one"
    );
    drop(first);
    Ok(())
}

#[test]
fn a_mapped_view_keeps_the_copy_until_the_last_reader() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    let bytes = checkpoint();
    create(&source.join("model"))?.write_all(&bytes)?;
    let pins = [pin("model", &bytes), pin("weights", PAYLOAD)];
    let copy = root.stage(&source, "rev", &pins, space)?;
    assert_eq!(copy.read("weights", PAYLOAD.len())?, PAYLOAD);
    assert!(copy.read("weights", PAYLOAD.len() - 1).is_err());
    assert!(copy.read("absent", PAYLOAD.len()).is_err());
    let path = copy.entry.path.clone();
    let file = SafetensorsFile::from_snapshot(copy, "model").map_err(io::Error::other)?;
    let first = file.mapped_bf16("w", [2, 3]).map_err(io::Error::other)?;
    drop(file);
    let last = first.clone();
    drop(first);

    run_child(&root, None, "mapped")?;
    assert_eq!(count(&root.path)?, 2, "only the copy in use is left");
    let mut other = bytes.clone();
    *other.last_mut().unwrap() ^= 1;
    create(&source.join("new"))?.write_all(&other)?;
    fs::rename(source.join("new"), source.join("model"))?;
    assert_eq!(last.bits(), MATRIX);
    assert!(
        root.stage(&source, "rev", &pins, space).is_err(),
        "the replaced source is not the pinned file"
    );
    assert!(path.join("model").try_exists()?);
    drop(last);
    assert!(!path.try_exists()?);
    assert!(root.cleanup_error.get().is_none());

    // A copy that turns out not to be a checkpoint is removed with the refusal.
    let copy = stage(&root)?;
    assert!(SafetensorsFile::from_snapshot(copy, "weights").is_err());
    let copy = stage(&root)?;
    assert!(SafetensorsFile::from_snapshot(copy, "absent").is_err());
    assert_eq!(count(&root.path)?, 1);
    Ok(())
}

/// Name, content and mode of each file an earlier process left in an entry.
type Leftover<'a> = &'a [(&'a str, &'a [u8], u32)];

#[test]
fn only_recognized_leftovers_are_collected() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    create(&source.join("words"))?.write_all(b"xyz")?;
    // Listed the other way round than a copy is staged.
    let pins = [pin("words", b"xyz"), pin("weights", PAYLOAD)];
    let mine = key("rev", &pins)?;
    let theirs = key("other", &pins)?;
    let lease = ("lease", b"".as_slice(), 0o600);
    let whole = ("weights", PAYLOAD, 0o400);
    let leave = |key: &str, files: Leftover<'_>| -> io::Result<PathBuf> {
        let dir = root.path.join(format!("{key}-0"));
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        for (name, bytes, mode) in files {
            let mut file = create(&dir.join(name))?;
            file.write_all(bytes)?;
            file.set_permissions(Permissions::from_mode(*mode))?;
        }
        Ok(dir)
    };

    let collected: [Leftover<'_>; 6] = [
        &[],
        &[lease],
        &[lease, ("weights", b"", 0o600)],
        &[lease, whole],
        &[lease, whole, ("words", b"xy", 0o600)],
        &[lease, whole, ("words", b"xyz", 0o400)],
    ];
    for files in collected {
        for key in [&mine, &theirs] {
            let dir = leave(key, files)?;
            let copy = root.stage(&source, "rev", &pins, |volume| {
                assert!(!dir.try_exists()?, "{files:?} still takes up space");
                space(volume)
            })?;
            drop(copy);
            assert_eq!(count(&root.path)?, 1, "{files:?}");
        }
    }

    // Kept, with whether a load can still account for the bytes and go on.
    let kept: [(&str, Leftover<'_>, bool); 7] = [
        (&theirs, &[lease, ("model", PAYLOAD, 0o400)], true),
        (&theirs, &[lease, ("model", b"sn", 0o600)], false),
        (&mine, &[whole], false),
        (&mine, &[lease, ("words", b"xyz", 0o400)], true),
        (&mine, &[lease, ("weights", b"snap", 0o400)], true),
        (&mine, &[lease, ("weights", b"snapshots", 0o600)], false),
        (
            &mine,
            &[lease, ("weights", b"sn", 0o600), ("words", b"xyz", 0o400)],
            false,
        ),
    ];
    for (key, files, accounted) in kept {
        let dir = leave(key, files)?;
        match root.stage(&source, "rev", &pins, space) {
            Ok(copy) => {
                assert!(accounted, "{files:?}");
                assert_ne!(copy.entry.path, dir);
            }
            Err(error) => {
                assert!(!accounted, "{files:?}: {error}");
                assert!(
                    error.to_string().contains(&dir.display().to_string()),
                    "{error}"
                );
            }
        }
        for (name, bytes, _) in files {
            assert_eq!(fs::read(dir.join(name))?, *bytes, "{files:?}");
        }
        assert_eq!(count(&dir)?, files.len(), "{files:?}");
        fs::remove_dir_all(&dir)?;
        assert_eq!(count(&root.path)?, 1, "{files:?}");
    }
    assert!(root.cleanup_error.get().is_none());
    Ok(())
}

#[test]
fn waiting_for_the_lock_is_bounded() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let held = root.acquire()?;
    let limit = Duration::from_millis(60);
    let start = Instant::now();
    let error = root.acquire_within(limit).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert!(start.elapsed() >= limit);
    assert!(error.to_string().contains("another load"), "{error}");
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| stage(&root).map(drop));
        std::thread::sleep(limit);
        assert!(!waiting.is_finished());
        drop(held);
        waiting.join().unwrap()
    })
}

#[test]
fn a_copy_that_could_not_be_removed_is_collected_by_the_next_load() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let copy = stage(&root)?;
    let path = copy.entry.path.clone();
    let lock = root.path.join("root.lock");
    let aside = root.path.with_file_name("aside");
    fs::rename(&lock, &aside)?;
    drop(copy);
    assert!(root.cleanup_error.get().is_some());
    assert!(path.join("weights").try_exists()?);
    fs::rename(&aside, &lock)?;
    drop(stage(&root)?);
    assert!(!path.try_exists()?);
    assert_eq!(count(&root.path)?, 1);
    Ok(())
}

#[test]
fn a_copy_a_forked_process_still_holds_is_left_to_it() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let copy = stage(&root)?;
    let path = copy.entry.path.clone();
    // What a fork leaves the other process: a second descriptor of the same lock.
    let forked = copy.lease.as_ref().unwrap().try_clone()?;
    drop(copy);
    let error = root.cleanup_error.get().unwrap().to_string();
    assert!(error.contains("another process still holds it"), "{error}");
    drop(stage(&root)?);
    assert_eq!(count(&path)?, 2, "a load cannot collect it either");
    drop(forked);
    drop(stage(&root)?);
    assert_eq!(count(&root.path)?, 1);
    Ok(())
}

#[test]
fn a_removal_cut_short_leaves_what_the_next_load_collects() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let source = root.path.with_file_name("source");
    create(&source.join("words"))?.write_all(b"xyz")?;
    let pins = [pin("weights", PAYLOAD), pin("words", b"xyz")];
    let copy = root.stage(&source, "rev", &pins, space)?;
    let path = copy.entry.path.clone();
    // A file the removal was not given stops it before the lease is gone.
    let known = vec![(path.join("lease"), copy.entry.lease)];
    assert!(unlink(&path, copy.entry.dir, root.owner, known).is_err());
    assert_eq!(count(&path)?, 3);
    // The identity of another file stops the removal at the weights.
    let created = vec![
        (path.join("lease"), copy.entry.lease),
        (path.join("weights"), copy.entry.lease),
        (path.join("words"), copy.entry.files[1].1),
    ];
    assert!(unlink(&path, copy.entry.dir, root.owner, created).is_err());
    assert!(!path.join("words").try_exists()?);
    drop(copy);
    assert!(root.cleanup_error.get().is_some());
    assert!(path.join("weights").try_exists()?);
    drop(root.stage(&source, "rev", &pins, space)?);
    assert!(!path.try_exists()?);
    assert_eq!(count(&root.path)?, 1);
    Ok(())
}
