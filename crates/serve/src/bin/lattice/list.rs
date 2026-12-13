use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use lattice_model_io::default_cache_dir;
use lattice_model_io::download::{has_cached_model_files, is_partial_download_file};
use lattice_weights::SafetensorsFile;
use lattice_weights::bounded_config::read_config_json_bounded;

use super::diagnostic;

#[derive(Debug, PartialEq, Eq)]
enum Status {
    Complete,
    Incomplete,
    Link(PathBuf),
    Dangling(PathBuf),
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    name: OsString,
    status: Status,
    bytes: Option<u64>,
    links: u64,
    parts: u64,
}

fn path_error(path: &Path, error: io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("{}: {error}", path.display()))
}

fn directory_size(root: &Path) -> io::Result<(u64, u64, u64)> {
    let mut directories = vec![root.to_path_buf()];
    let mut bytes = 0u64;
    let mut links = 0u64;
    let mut parts = 0u64;
    while let Some(directory) = directories.pop() {
        let entries = fs::read_dir(&directory).map_err(|error| path_error(&directory, error))?;
        for entry in entries {
            let entry = entry.map_err(|error| path_error(&directory, error))?;
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path).map_err(|error| path_error(&path, error))?;
            if metadata.file_type().is_symlink() {
                links = links
                    .checked_add(1)
                    .ok_or_else(|| path_error(&path, io::Error::other("symlink count overflow")))?;
            } else if metadata.is_dir() {
                directories.push(path);
            } else if metadata.is_file() {
                bytes = bytes.checked_add(metadata.len()).ok_or_else(|| {
                    path_error(&path, io::Error::other("file size total overflow"))
                })?;
                if is_partial_download_file(&entry.file_name()) {
                    parts = parts.checked_add(1).ok_or_else(|| {
                        path_error(&path, io::Error::other("partial file count overflow"))
                    })?;
                }
            }
        }
    }
    Ok((bytes, links, parts))
}

fn scan(root: &Path) -> io::Result<Vec<Entry>> {
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(path_error(root, error)),
    };
    let mut models = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| path_error(root, error))?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|error| path_error(&path, error))?;
        let name = entry.file_name();
        if metadata.file_type().is_symlink() {
            let target = fs::read_link(&path).map_err(|error| path_error(&path, error))?;
            let status = match fs::metadata(&path) {
                Ok(_) => Status::Link(target),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Status::Dangling(target),
                Err(error) => return Err(path_error(&path, error)),
            };
            models.push(Entry {
                name,
                status,
                bytes: None,
                links: 0,
                parts: 0,
            });
        } else if metadata.is_dir() {
            let (bytes, links, parts) = directory_size(&path)?;
            let status = if has_cached_model_files(&path) {
                Status::Complete
            } else {
                Status::Incomplete
            };
            models.push(Entry {
                name,
                status,
                bytes: Some(bytes),
                links,
                parts,
            });
        }
    }
    models.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(models)
}

fn write_listing(root: &Path, output: &mut impl Write) -> io::Result<()> {
    let entries = scan(root)?;
    writeln!(output, "Cache: {}", root.display())?;
    if entries.is_empty() {
        return Ok(());
    }
    writeln!(output, "NAME\tSTATUS\tBYTES\tLINKS\tPARTS\tTARGET")?;
    for entry in entries {
        let bytes = entry
            .bytes
            .map_or_else(|| "-".to_owned(), |v| v.to_string());
        match entry.status {
            Status::Complete => writeln!(
                output,
                "{:?}\tcomplete\t{bytes}\t{}\t{}\t-",
                entry.name, entry.links, entry.parts
            )?,
            Status::Incomplete => writeln!(
                output,
                "{:?}\tincomplete\t{bytes}\t{}\t{}\t-",
                entry.name, entry.links, entry.parts
            )?,
            Status::Link(target) => {
                writeln!(output, "{:?}\tlink\t-\t-\t-\t{:?}", entry.name, target)?
            }
            Status::Dangling(target) => {
                writeln!(output, "{:?}\tdangling\t-\t-\t-\t{:?}", entry.name, target)?
            }
        }
    }
    Ok(())
}

pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    let root = default_cache_dir()?;
    write_listing(&root, &mut io::stdout().lock())?;
    Ok(())
}

fn add_elements(total: usize, shape: &[usize]) -> Option<usize> {
    total.checked_add(shape.iter().copied().try_fold(1, usize::checked_mul)?)
}

#[derive(Default)]
struct TensorTotals {
    elements: usize,
    count: usize,
    dtypes: BTreeSet<&'static str>,
}

impl TensorTotals {
    fn record(&mut self, file: &SafetensorsFile) -> Result<(), &'static str> {
        for name in file.tensor_names_iter() {
            let shape = file.tensor_shape(name).ok_or("missing tensor shape")?;
            let dtype = file.tensor_dtype(name).ok_or("missing tensor dtype")?;
            self.elements = add_elements(self.elements, shape).ok_or("tensor size overflow")?;
            self.count = self.count.checked_add(1).ok_or("tensor count overflow")?;
            self.dtypes.insert(dtype);
        }
        Ok(())
    }
}

pub(super) fn info(name: &str, dir: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let config = read_config_json_bounded(&dir.join("config.json"), "config.json")?;
    let config: serde_json::Value = serde_json::from_str(&config)?;
    let architecture = config["architectures"][0]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("config.json requires a non-empty string at architectures[0]")?;

    // cached_pinned_snapshot rejects extra entries, so these are exactly the catalog's weights.
    let mut shards = Vec::new();
    for entry in dir.read_dir()? {
        let name = entry?.file_name();
        if name.as_encoded_bytes().ends_with(b".safetensors") {
            shards.push(dir.join(name));
        }
    }
    shards.sort_unstable();
    let mut totals = TensorTotals::default();
    for path in shards {
        totals.record(&SafetensorsFile::open(&path)?)?;
    }
    if totals.count == 0 {
        return Err("snapshot contains no stored tensors".into());
    }

    let dtypes = totals.dtypes.into_iter().collect::<Vec<_>>().join(", ");
    Ok(format!(
        "{}{}Stored tensor elements: {}\nTensor count: {}\nDtypes: {dtypes}\n",
        diagnostic("Name: ", name),
        diagnostic("Declared architecture: ", architecture),
        totals.elements,
        totals.count
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const CONFIG: &str = r#"{"architectures":["FixtureEncoder","Second"],"model_type":"unrelated","text_config":{"architectures":["Wrong"]}}"#;
    const A: &str = r#"{"aux":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"body":{"dtype":"BF16","shape":[2,3],"data_offsets":[4,16]}}"#;
    const B: &str = r#"{"tail":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#;

    fn shard(path: &Path, header: &str, bytes: usize) {
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.resize(file.len() + bytes, 1);
        fs::write(path, file).unwrap();
    }

    #[test]
    fn info_counts_each_stored_tensor_without_converting_payloads() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        fs::write(dir.join("config.json"), CONFIG).unwrap();
        let a = dir.join("A.safetensors");
        shard(&a, A, 16);
        assert_eq!(
            info("embeddinggemma-2", dir).unwrap(),
            "Name: embeddinggemma-2\nDeclared architecture: FixtureEncoder\nStored tensor elements: 7\nTensor count: 2\nDtypes: BF16, F32\n"
        );
        let file = SafetensorsFile::open(&a).unwrap();
        TensorTotals::default().record(&file).unwrap();
        assert_eq!(
            lattice_weights::__internal::safetensors_cached_f32_tensor_count(&file),
            0
        );

        let other = tempfile::tempdir().unwrap();
        let dir = other.path();
        fs::write(dir.join("config.json"), CONFIG).unwrap();
        shard(&dir.join("B.safetensors"), B, 8);
        shard(&dir.join("A.safetensors"), A, 16);
        assert_eq!(
            info("qwen3-embedding-4b", dir).unwrap(),
            "Name: qwen3-embedding-4b\nDeclared architecture: FixtureEncoder\nStored tensor elements: 11\nTensor count: 3\nDtypes: BF16, F32\n"
        );
    }

    #[test]
    fn info_requires_the_first_architecture_and_escapes_it() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let config = dir.join("config.json");
        let read = || info("embeddinggemma-2", dir);
        shard(&dir.join("model.safetensors"), B, 8);
        assert!(read().is_err());
        for value in [
            "null",
            r#"{"0":"wrong"}"#,
            r#""wrong""#,
            "[]",
            r#"[42,"Later"]"#,
            r#"["","Later"]"#,
        ] {
            fs::write(&config, format!(r#"{{"architectures":{value}}}"#)).unwrap();
            assert!(read().is_err(), "{value}");
        }
        fs::write(&config, r#"{"text_config":{"architectures":["Wrong"]}}"#).unwrap();
        assert!(read().is_err());
        fs::write(config, r#"{"architectures":["a\nb\u202ec"]}"#).unwrap();
        let report = read().unwrap();
        assert_eq!(report.lines().count(), 5);
        assert!(report.contains(r"Declared architecture: a\nb\u{202e}c"));
    }

    #[test]
    fn info_rejects_empty_or_corrupt_shards_and_overflow() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let read = || info("qwen3-embedding-4b", dir);
        fs::write(dir.join("config.json"), CONFIG).unwrap();
        assert!(read().is_err());
        let a = dir.join("A.safetensors");
        shard(&a, "{}", 0);
        assert!(read().is_err());
        fs::write(&a, 123u64.to_le_bytes()).unwrap();
        assert!(read().is_err());
        shard(&a, A, 16);
        shard(&dir.join("B.safetensors"), B, 7);
        assert!(read().is_err());
        assert_eq!(add_elements(0, &[]), Some(1));
        assert_eq!(add_elements(7, &[2, 0, 3]), Some(7));
        assert_eq!(add_elements(0, &[usize::MAX, 2]), None);
        assert_eq!(add_elements(usize::MAX, &[]), None);
    }

    #[test]
    fn missing_cache_prints_only_its_location() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing");
        let mut output = Vec::new();
        write_listing(&missing, &mut output).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            format!("Cache: {}\n", missing.display())
        );
        assert!(!missing.exists());
    }

    #[test]
    fn lists_sorted_cache_directories_with_recursive_logical_sizes() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let complete = root.join("bge-small-en-v1.5");
        let incomplete = root.join("all-minilm-l6-v2");
        fs::create_dir(&complete).unwrap();
        fs::create_dir(&incomplete).unwrap();
        fs::create_dir(complete.join("nested")).unwrap();
        fs::write(complete.join("model.safetensors"), b"123").unwrap();
        fs::write(complete.join("vocab.txt"), b"12").unwrap();
        fs::write(complete.join("nested/data"), b"1234").unwrap();
        fs::write(complete.join("interrupted.part"), b"12345").unwrap();
        fs::write(complete.join("nested/another.part"), b"").unwrap();
        fs::write(incomplete.join("config.json"), b"123456").unwrap();
        fs::write(incomplete.join("incomplete.part"), b"x").unwrap();
        fs::write(root.join("not-a-directory"), b"ignored").unwrap();

        let entries = scan(root).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "all-minilm-l6-v2");
        assert_eq!(entries[0].status, Status::Incomplete);
        assert_eq!(entries[0].bytes, Some(7));
        assert_eq!(entries[0].parts, 1);
        assert_eq!(entries[1].name, "bge-small-en-v1.5");
        assert_eq!(entries[1].status, Status::Complete);
        assert_eq!(entries[1].bytes, Some(14));
        assert_eq!(entries[1].links, 0);
        assert_eq!(entries[1].parts, 2);

        let mut output = Vec::new();
        write_listing(root, &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("\"all-minilm-l6-v2\"\tincomplete\t7\t0\t1\t-"));
        assert!(text.contains("\"bge-small-en-v1.5\"\tcomplete\t14\t0\t2\t-"));
    }

    #[test]
    fn counts_legacy_and_unique_partial_files_but_not_decoys() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("partial-model");
        fs::create_dir(&model).unwrap();
        let names = [
            "model.part",
            ".model.safetensors.part-123-0",
            ".config.json.part-7-42",
            "model.partial",
            "payload.part-1-2",
            "x.part-abc",
            "x.part-1-",
            "x.part--2",
            "x.part-1-2-3",
            "x.part-1-2x",
            "x.other-1-2",
            ".model.safetensors.lock",
        ];
        for name in names {
            fs::write(model.join(name), b"x").unwrap();
        }
        let entries = scan(temp.path()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].parts, 3);
        assert_eq!(entries[0].bytes, Some(names.len() as u64));
        let mut output = Vec::new();
        write_listing(temp.path(), &mut output).unwrap();
        assert!(String::from_utf8(output).unwrap().contains(&format!(
            "\"partial-model\"\tincomplete\t{}\t0\t3\t-",
            names.len()
        )));
    }

    #[test]
    fn invalid_cache_root_error_names_the_path() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("not-a-directory");
        fs::write(&root, b"file").unwrap();
        let error = scan(&root).unwrap_err();
        assert!(error.to_string().contains(&root.display().to_string()));
    }

    #[test]
    fn sentencepiece_tokenizer_is_a_cache_hit_but_a_tokenizer_alone_is_not() {
        let temp = tempfile::tempdir().unwrap();
        let ready = temp.path().join("multilingual-e5-small");
        let partial = temp.path().join("multilingual-e5-base");
        fs::create_dir(&ready).unwrap();
        fs::create_dir(&partial).unwrap();
        fs::write(ready.join("model.safetensors"), b"model").unwrap();
        fs::write(ready.join("tokenizer.json"), b"{}").unwrap();
        fs::write(partial.join("tokenizer.json"), b"{}").unwrap();
        let entries = scan(temp.path()).unwrap();
        assert_eq!(entries[0].status, Status::Incomplete);
        assert_eq!(entries[1].status, Status::Complete);
    }

    #[test]
    fn wrong_tokenizer_is_incomplete_for_each_tokenizer_family() {
        let temp = tempfile::tempdir().unwrap();
        let cases = [
            ("bge-small-en-v1.5", "vocab.txt", "tokenizer.json"),
            ("multilingual-e5-small", "tokenizer.json", "vocab.txt"),
        ];
        for (name, _, wrong) in cases {
            let directory = temp.path().join(name);
            fs::create_dir(&directory).unwrap();
            fs::write(directory.join("model.safetensors"), b"model").unwrap();
            fs::write(directory.join(wrong), b"tokenizer").unwrap();
        }
        let entries = scan(temp.path()).unwrap();
        assert_eq!(entries.len(), cases.len());
        for (entry, (name, _, _)) in entries.iter().zip(cases) {
            assert_eq!(entry.name, name);
            assert_eq!(entry.status, Status::Incomplete, "{name}: wrong tokenizer");
        }
        let mut output = Vec::new();
        write_listing(temp.path(), &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        for (name, required, _) in cases {
            assert!(text.contains(&format!("{name:?}\tincomplete\t")), "{name}");
            fs::write(temp.path().join(name).join(required), b"tokenizer").unwrap();
        }
        for entry in scan(temp.path()).unwrap() {
            assert_eq!(
                entry.status,
                Status::Complete,
                "{:?}: correct tokenizer",
                entry.name
            );
        }
    }

    #[test]
    fn unknown_cache_directory_with_both_tokenizers_is_incomplete() {
        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().join("custom-multilingual-model");
        fs::create_dir(&directory).unwrap();
        for file in ["model.safetensors", "vocab.txt", "tokenizer.json"] {
            fs::write(directory.join(file), b"present").unwrap();
        }
        let entries = scan(temp.path()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].status, Status::Incomplete);
        let mut output = Vec::new();
        write_listing(temp.path(), &mut output).unwrap();
        assert!(
            String::from_utf8(output)
                .unwrap()
                .contains("\"custom-multilingual-model\"\tincomplete\t")
        );
    }

    // The macOS CI filesystem rejects these names before cache scanning runs.
    #[cfg(target_os = "linux")]
    #[test]
    fn non_utf8_cache_directory_is_incomplete() {
        use std::os::unix::ffi::OsStringExt;
        let temp = tempfile::tempdir().unwrap();
        let name = OsString::from_vec(b"bge-small-en-v1.5\xff".to_vec());
        let directory = temp.path().join(&name);
        fs::create_dir(&directory).unwrap();
        for file in ["model.safetensors", "vocab.txt", "tokenizer.json"] {
            fs::write(directory.join(file), b"present").unwrap();
        }
        let entries = scan(temp.path()).unwrap();
        assert_eq!(entries[0].name, name);
        assert_eq!(entries[0].status, Status::Incomplete);
    }

    #[cfg(unix)]
    #[test]
    fn reports_links_without_traversing_their_contents() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("cache");
        let outside = temp.path().join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("large"), vec![1; 8192]).unwrap();
        let model = root.join("model");
        fs::create_dir(&model).unwrap();
        fs::write(model.join("data"), b"123").unwrap();
        symlink(&outside, model.join("nested-directory-link")).unwrap();
        symlink(outside.join("large"), model.join("nested-file-link.part")).unwrap();
        symlink(&outside, root.join("shortcut")).unwrap();
        let missing = temp.path().join("missing");
        symlink(&missing, root.join("dangling")).unwrap();

        let entries = scan(&root).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].name, "dangling");
        assert_eq!(entries[0].status, Status::Dangling(missing));
        assert_eq!(entries[0].bytes, None);
        assert_eq!(entries[1].name, "model");
        assert_eq!(entries[1].bytes, Some(3));
        assert_eq!(entries[1].links, 2);
        assert_eq!(entries[1].parts, 0);
        assert_eq!(entries[2].name, "shortcut");
        assert_eq!(entries[2].status, Status::Link(outside));
        assert_eq!(entries[2].bytes, None);
    }

    #[cfg(unix)]
    #[test]
    fn marker_symlinks_follow_the_shared_presence_predicate() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("cache");
        let model = root.join("bge-small-en-v1.5");
        fs::create_dir_all(&model).unwrap();
        let target = temp.path().join("outside");
        fs::write(&target, b"external bytes").unwrap();
        symlink(&target, model.join("model.safetensors")).unwrap();
        fs::write(model.join("vocab.txt"), b"a").unwrap();
        let entries = scan(&root).unwrap();
        assert_eq!(entries[0].status, Status::Complete);
        assert_eq!(entries[0].bytes, Some(1));
        assert_eq!(entries[0].links, 1);
    }

    #[cfg(unix)]
    #[test]
    fn link_target_errors_name_the_link_path() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("loop");
        symlink("loop", &path).unwrap();
        let error = scan(temp.path()).unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));
    }
}
