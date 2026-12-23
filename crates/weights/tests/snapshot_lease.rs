//! ADR-122 protocol checks on disposable files. No model or memory mapping.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use lattice_weights::mmap_trust::reject_if_open_mmap_file_untrusted;
use std::fs::{self, File, Metadata, OpenOptions, Permissions, TryLockError};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

const PAYLOAD: &[u8] = b"snapshot";
const IDS: &str = "LATTICE_SNAPSHOT_TEST_IDS";
const CHILD: &str = "LATTICE_SNAPSHOT_LEASE_TEST_CHILD";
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

fn checked(path: &Path, mode: u32, owner: u32) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(mode == 0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let m = file.metadata()?;
    if !m.is_file()
        || m.nlink() != 1
        || m.mode() & 0o7777 != mode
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

struct Root {
    path: PathBuf,
    owner: u32,
    lock: Id,
}

impl Root {
    fn open(path: PathBuf) -> io::Result<Self> {
        let owner = path.symlink_metadata()?.uid();
        directory(&path, owner)?;
        let lock = id(&checked(&path.join("root.lock"), 0o600, owner)?.metadata()?);
        Ok(Self { path, owner, lock })
    }

    fn acquire(&self) -> io::Result<File> {
        directory(&self.path, self.owner)?;
        let file = checked(&self.path.join("root.lock"), 0o600, self.owner)?;
        if id(&file.metadata()?) != self.lock {
            return Err(io::Error::other("root lock replaced"));
        }
        file.try_lock()?;
        Ok(file)
    }

    fn load(&self) -> PathBuf {
        self.path.join("load")
    }

    fn stage(&self) -> io::Result<View> {
        let _root = self.acquire()?;
        let dir = self.load();
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let lease = create(&dir.join("lease"))?;
        lease.try_lock()?;
        let path = dir.join("weights");
        let mut writer = create(&path)?;
        writer.write_all(PAYLOAD)?;
        writer.set_permissions(Permissions::from_mode(0o400))?;
        let inode = id(&writer.metadata()?);
        drop(writer);
        let data = checked(&path, 0o400, self.owner)?;
        assert_eq!(id(&data.metadata()?), inode);
        let (ids, _) = self.inventory()?;
        assert_eq!(ids[1], id(&lease.metadata()?));
        assert_eq!(ids[2], inode);
        Ok(View { data, lease, ids })
    }

    fn inventory(&self) -> io::Result<([Id; 3], File)> {
        let dir = self.load();
        let folder = directory(&dir, self.owner)?;
        for entry in fs::read_dir(&dir)? {
            if !matches!(entry?.file_name().to_str(), Some("weights" | "lease")) {
                return Err(io::Error::other("unknown entry"));
            }
        }
        let lease = checked(&dir.join("lease"), 0o600, self.owner)?;
        let data = checked(&dir.join("weights"), 0o400, self.owner)?;
        let ids = [folder, id(&lease.metadata()?), id(&data.metadata()?)];
        Ok((ids, lease))
    }

    fn claim(&self, expected: [Id; 3]) -> io::Result<Option<File>> {
        let (ids, lease) = self.inventory()?;
        if ids != expected {
            return Err(io::Error::other("entry replaced"));
        }
        match lease.try_lock() {
            Ok(()) => Ok(Some(lease)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }

    fn remove(&self, ids: [Id; 3], lease: File) -> io::Result<()> {
        assert_eq!(self.inventory()?.0, ids);
        assert_eq!(id(&lease.metadata()?), ids[1]);
        fs::remove_file(self.load().join("weights"))?;
        fs::remove_file(self.load().join("lease"))?;
        fs::remove_dir(self.load())?;
        drop(lease);
        Ok(())
    }
}

struct View {
    data: File,
    lease: File,
    ids: [Id; 3],
}

fn fixture() -> io::Result<(tempfile::TempDir, Root)> {
    let temp = tempfile::Builder::new()
        .permissions(Permissions::from_mode(0o700))
        .tempdir()?;
    let path = temp.path().canonicalize()?;
    drop(create(&path.join("root.lock"))?);
    Ok((temp, Root::open(path)?))
}

fn check_bytes(mut data: &File) -> io::Result<()> {
    let mut bytes = [0; PAYLOAD.len()];
    assert_eq!(data.metadata()?.len(), PAYLOAD.len() as u64);
    data.read_exact(&mut bytes)?;
    assert_eq!(bytes.as_slice(), PAYLOAD);
    Ok(())
}

fn child(role: &str) -> io::Result<()> {
    let root = Root::open(std::env::current_dir()?)?;
    if role == "root" {
        assert_eq!(
            root.acquire().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        println!("LEASE_OK root");
        return Ok(());
    }
    let guard = root.acquire()?;
    let (ids, _) = root.inventory()?;
    assert_eq!(format!("{ids:?}"), std::env::var(IDS).unwrap());
    match role {
        "peer" => {
            assert!(
                root.claim(ids)?.is_none(),
                "collector acquired a live lease"
            );
            drop(guard);
            let path = root.load().join("weights");
            let data = checked(&path, 0o400, root.owner)?;
            assert_eq!(id(&data.metadata()?), ids[2]);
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
        "abandon" => {
            let lease = root.claim(ids)?.expect("abandoned entry available");
            // Leave the descriptor open until process exit, without running File::drop.
            std::mem::forget(lease);
        }
        _ => panic!("unexpected test role"),
    }
    println!("LEASE_OK {role}");
    Ok(())
}

fn run_child(root: &Root, ids: [Id; 3], role: &str) -> io::Result<()> {
    let out = Command::new(std::env::current_exe()?)
        .args(["--exact", "last_view_and_process_exit", "--nocapture"])
        .current_dir(&root.path)
        .env(CHILD, role)
        .env(IDS, format!("{ids:?}"))
        .output()?;
    let log = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success(),
        "{log}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let marker = format!("LEASE_OK {role}");
    assert!(log.contains(&marker), "{log}");
    println!("{marker}");
    Ok(())
}

#[test]
fn last_view_and_process_exit() -> io::Result<()> {
    if let Ok(role) = std::env::var(CHILD) {
        return child(&role);
    }
    let (_temp, root) = fixture()?;
    let owner = Arc::new(root.stage()?);
    {
        let _guard = root.acquire()?;
        run_child(&root, owner.ids, "root")?;
    }
    let view = Arc::clone(&owner);
    drop(owner);
    run_child(&root, view.ids, "peer")?;
    check_bytes(&view.data)?;
    let View { data, lease, ids } = Arc::into_inner(view).unwrap();
    drop(data);
    {
        let _guard = root.acquire()?;
        root.remove(ids, lease)?;
    }
    let ids = root.stage()?.ids;
    run_child(&root, ids, "abandon")?;
    let _guard = root.acquire()?;
    let claim = root.claim(ids)?.expect("kernel released the lease on exit");
    root.remove(ids, claim)?;
    assert!(!root.load().try_exists()?);
    Ok(())
}

#[test]
fn ambiguous_entries_stay_put() -> io::Result<()> {
    let (_temp, root) = fixture()?;
    let ids = root.stage()?.ids;
    let _guard = root.acquire()?;
    let dir = root.load();
    let extra = dir.join("unknown");
    drop(create(&extra)?);
    assert!(root.claim(ids).is_err());
    fs::remove_file(extra)?;
    let weights = dir.join("weights");
    fs::set_permissions(&weights, Permissions::from_mode(0o600))?;
    assert!(root.claim(ids).is_err());
    fs::set_permissions(&weights, Permissions::from_mode(0o400))?;
    let alias = root.path.join("other");
    fs::hard_link(&weights, &alias)?;
    assert!(root.claim(ids).is_err());
    fs::remove_file(&alias)?;
    fs::rename(&weights, &alias)?;
    std::os::unix::fs::symlink(&alias, &weights)?;
    assert!(root.claim(ids).is_err());
    fs::remove_file(&weights)?;
    let replacement = create(&weights)?;
    replacement.set_permissions(Permissions::from_mode(0o400))?;
    drop(replacement);
    assert_ne!(id(&weights.metadata()?), ids[2]);
    assert!(root.claim(ids).is_err());
    check_bytes(&File::open(alias)?)?;
    assert!(weights.try_exists()?);
    Ok(())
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
