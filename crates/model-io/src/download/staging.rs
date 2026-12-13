use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

const TEMP_ATTEMPTS: usize = 64;
const STAGE_SUFFIX: &str = ".part";

pub(super) struct StagingFile {
    pub(super) path: PathBuf,
    _lock: TargetLock,
}

pub(super) struct TargetLock {
    target: PathBuf,
    _file: std::fs::File,
}

impl StagingFile {
    #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
    pub(super) fn replace(self, target: &Path) -> std::io::Result<()> {
        std::fs::rename(&self.path, target)
    }

    pub(super) fn publish_noclobber(self, target: &Path) -> std::io::Result<()> {
        std::fs::hard_link(&self.path, target)
    }
}

impl Drop for StagingFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl TargetLock {
    pub(super) fn create_stage(self) -> std::io::Result<(StagingFile, std::fs::File)> {
        self.create_stage_with(create_file)
    }

    fn create_stage_with(
        self,
        open: impl FnMut(&Path) -> std::io::Result<std::fs::File>,
    ) -> std::io::Result<(StagingFile, std::fs::File)> {
        sweep_stages(&self.target, target_filename(&self.target)?)?;
        let (path, file) = self.reserve(open)?;
        Ok((StagingFile { path, _lock: self }, file))
    }

    #[cfg(all(feature = "download", not(target_arch = "wasm32")))]
    pub(super) fn stage_directory(&self) -> std::io::Result<PathBuf> {
        // File-only legacy sweeping would match unrelated names sharing a dotted slug.
        self.reserve(|path| super::model_dir_builder().create(path))
            .map(|(path, ())| path)
    }

    fn reserve<T>(
        &self,
        mut open: impl FnMut(&Path) -> std::io::Result<T>,
    ) -> std::io::Result<(PathBuf, T)> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_STAGE: AtomicU64 = AtomicU64::new(0);

        let path = &self.target;
        let filename = target_filename(path)?;
        for _ in 0..TEMP_ATTEMPTS {
            let sequence = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
            let suffix = format!("{STAGE_SUFFIX}-{}-{sequence}", std::process::id());
            let stage = path.with_file_name(sidecar_name(filename, &suffix));
            match open(&stage) {
                Ok(file) => return Ok((stage, file)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "could not allocate a unique staging file in {} after {TEMP_ATTEMPTS} attempts",
                staging_directory(path).display()
            ),
        ))
    }
}

pub(super) fn create_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o644);
    }
    options.open(path)
}

fn target_filename(path: &Path) -> std::io::Result<&OsStr> {
    path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "staging target has no filename",
        )
    })
}

fn sidecar_name(filename: &OsStr, suffix: &str) -> OsString {
    let mut name = OsString::from(".");
    name.push(filename);
    name.push(suffix);
    name
}

pub(super) fn lock_path(path: &Path) -> std::io::Result<PathBuf> {
    Ok(path.with_file_name(sidecar_name(target_filename(path)?, ".lock")))
}

pub(super) fn lock_target(path: &Path) -> std::io::Result<TargetLock> {
    let lock_path = lock_path(path)?;
    let nonregular = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "staging lock is not a regular file: {}",
                lock_path.display()
            ),
        )
    };
    match std::fs::symlink_metadata(&lock_path) {
        Ok(metadata) if !metadata.is_file() => return Err(nonregular()),
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o644);
    }
    let lock = options.open(&lock_path)?;
    if !lock.metadata()?.is_file() {
        return Err(nonregular());
    }
    #[cfg(all(test, not(target_arch = "wasm32")))]
    test_support::observe_lock_attempt(&lock)?;
    lock.lock()?;
    // Keep the inode: unlinking it would let new waiters lock a different file.
    Ok(TargetLock {
        target: path.to_owned(),
        _file: lock,
    })
}

/// Whether a filename is a download stage or a legacy `.part` file.
///
/// Unique stages have the form `.<target>.part-<pid>-<sequence>`, with a
/// nonempty target and decimal ASCII digits in both numeric fields.
pub fn is_partial_download_file(filename: &OsStr) -> bool {
    let name = filename.as_encoded_bytes();
    name.ends_with(STAGE_SUFFIX.as_bytes()) || unique_stage_target(name).is_some()
}

fn unique_stage_target(stage_name: &[u8]) -> Option<&[u8]> {
    let mut parts = stage_name.rsplitn(3, |byte| *byte == b'-');
    let sequence = parts.next()?;
    let pid = parts.next()?;
    let numeric = |part: &[u8]| !part.is_empty() && part.iter().all(u8::is_ascii_digit);
    if !numeric(sequence) || !numeric(pid) {
        return None;
    }
    let target = parts
        .next()?
        .strip_prefix(b".")?
        .strip_suffix(STAGE_SUFFIX.as_bytes())?;
    (!target.is_empty()).then_some(target)
}

fn staging_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn sweep_stages(path: &Path, filename: &OsStr) -> std::io::Result<()> {
    let legacy = path.with_extension(STAGE_SUFFIX.trim_start_matches('.'));
    for entry in std::fs::read_dir(staging_directory(path))? {
        let entry = entry?;
        let name = entry.file_name();
        let unique_stage =
            unique_stage_target(name.as_encoded_bytes()) == Some(filename.as_encoded_bytes());
        let is_legacy =
            name.as_os_str() == legacy.file_name().unwrap_or_default() && legacy != path;
        if unique_stage || is_legacy {
            // remove_file unlinks a symlink itself and never traverses its target.
            match std::fs::remove_file(entry.path()) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) mod test_support {
    use super::*;

    type LockObserver = Box<dyn FnOnce(bool)>;

    thread_local! {
        static NEXT_LOCK_OBSERVER: std::cell::RefCell<Option<LockObserver>> =
            const { std::cell::RefCell::new(None) };
    }

    #[cfg(feature = "download")]
    pub(in crate::download) fn create_target(
        path: &Path,
    ) -> std::io::Result<(StagingFile, std::fs::File)> {
        lock_target(path)?.create_stage()
    }

    pub(in crate::download) fn observe_next_lock(observer: impl FnOnce(bool) + 'static) {
        NEXT_LOCK_OBSERVER.with(|slot| *slot.borrow_mut() = Some(Box::new(observer)));
    }

    pub(super) fn observe_lock_attempt(file: &std::fs::File) -> std::io::Result<()> {
        let observer = NEXT_LOCK_OBSERVER.with(|slot| slot.borrow_mut().take());
        if let Some(observer) = observer {
            let contended = match file.try_lock() {
                Ok(()) => {
                    file.unlock()?;
                    false
                }
                Err(std::fs::TryLockError::WouldBlock) => true,
                Err(std::fs::TryLockError::Error(error)) => return Err(error),
            };
            observer(contended);
        }
        Ok(())
    }

    #[test]
    fn unique_stages_require_a_dot_target_and_two_ascii_numbers() {
        for filename in ["model.part", ".some-model.bin.part-01-02"] {
            assert!(is_partial_download_file(OsStr::new(filename)), "{filename}");
        }
        for filename in [
            "model.part-1-2",
            "..part-1-2",
            ".model.part--2",
            ".model.part-1-",
            ".model.part-1-2-3",
            ".model.part-١-2",
        ] {
            assert!(
                !is_partial_download_file(OsStr::new(filename)),
                "{filename}"
            );
        }
        assert_eq!(
            unique_stage_target(b".some-model.bin.part-01-02"),
            Some(&b"some-model.bin"[..])
        );
    }

    #[cfg(unix)]
    #[test]
    fn unique_stages_keep_non_utf8_target_bytes() {
        use std::os::unix::ffi::OsStrExt;
        let name = OsStr::from_bytes(b".model-\xff.part-12-3");
        assert!(is_partial_download_file(name));
        assert_eq!(
            unique_stage_target(name.as_encoded_bytes()),
            Some(&b"model-\xff"[..])
        );
    }

    #[test]
    fn stage_name_exhaustion_names_the_directory() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("model.safetensors");
        let mut attempts = 0;
        let result = lock_target(&target)
            .unwrap()
            .create_stage_with(|candidate| {
                assert_eq!(candidate.parent(), Some(directory.path()));
                assert_eq!(
                    unique_stage_target(candidate.file_name().unwrap().as_encoded_bytes()),
                    Some(&b"model.safetensors"[..])
                );
                attempts += 1;
                Err(std::io::ErrorKind::AlreadyExists.into())
            });
        let error = result.err().expect("every candidate collided");
        assert_eq!(attempts, TEMP_ATTEMPTS);
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        let message = error.to_string();
        assert!(
            message.contains(directory.path().to_string_lossy().as_ref()),
            "{message}"
        );
        assert!(message.contains("after 64 attempts"), "{message}");
    }
}
