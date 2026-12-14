use std::path::Path;
use std::process::{Command, Stdio};

fn model_command_error(command: &str, model: &Path) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_lattice"))
        .args([command, "--model"])
        .arg(model)
        .env("RUST_LOG", "off")
        .stdin(Stdio::null())
        .output()
        .expect("run the real lattice command");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

fn snapshot_error(cache: &Path, command: &str, name: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_lattice"))
        .args(command.split_ascii_whitespace())
        .arg(name)
        .env("LATTICE_MODEL_CACHE", cache)
        .env("LATTICE_OFFLINE", "1")
        .env("RUST_LOG", "off")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn quantize_checks_seed_then_warns_before_opening_the_cache() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("absent");
    let name = "qwen3.5-0.8b";
    assert_eq!(
        snapshot_error(&cache, "quantize --to q4 --seed 1", name),
        "Error: --seed is only valid with --to q4-quarot\n"
    );
    let help = Command::new(env!("CARGO_BIN_EXE_lattice"))
        .args(["quantize", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let help = String::from_utf8(help.stdout).unwrap();
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    for flag in ["", "--dry-run"] {
        let args = format!("quantize --to q4-quarot --seed 0 {flag}");
        let error = snapshot_error(&cache, &args, name);
        let (warning, reason) = error.split_once('\n').unwrap();
        assert!(
            warning.contains("13 GiB for qwen3.5-0.8b")
                && warning.contains("29 GiB for qwen3.5-2b")
        );
        assert!(warning.contains("dry runs") && help.contains(warning));
        assert_eq!(
            reason,
            format!("Error: {name} is not installed\nRun lattice pull {name}\n")
        );
    }
    assert!(!cache.exists());
}

#[test]
fn info_needs_a_name_and_prints_usage() {
    let output = Command::new(env!("CARGO_BIN_EXE_lattice"))
        .arg("info")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("Usage: lattice info <NAME>")
    );
}

#[test]
fn offline_pull_and_named_chat_leave_an_absent_cache_absent() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("empty");
    let slug = "qwen3.5-2b";
    let error = snapshot_error(&cache, "pull", slug);
    assert!(
        error.starts_with("Error: ") && error.contains("LATTICE_OFFLINE"),
        "{error}"
    );
    for command in [
        "chat",
        "info",
        "quantize --to q4",
        "quantize --to q4 --dry-run",
    ] {
        assert_eq!(
            snapshot_error(&cache, command, slug),
            format!("Error: {slug} is not installed\nRun lattice pull {slug}\n")
        );
    }
    assert!(!cache.exists());
}

#[test]
fn a_corrupt_snapshot_requires_repair_before_named_chat() {
    let dir = tempfile::tempdir().unwrap();
    let slug = "qwen3.5-0.8b";
    let path = dir.path().join(slug);
    std::fs::create_dir(&path).unwrap();
    let first_pin = path.join("preprocessor_config.json");
    std::fs::write(&first_pin, [0; 390]).unwrap();
    let error = snapshot_error(dir.path(), "pull", slug);
    assert!(error.starts_with("Error: Checksum mismatch"), "{error}");
    assert_eq!(error.lines().count(), 1);
    for command in [
        "chat",
        "info",
        "quantize --to q4",
        "quantize --to q4 --dry-run",
    ] {
        assert_eq!(
            snapshot_error(dir.path(), command, slug),
            format!("{error}Repair the cache before running lattice pull {slug}\n")
        );
    }
    assert_eq!(std::fs::read(first_pin).unwrap(), [0; 390]);
    assert_eq!(path.read_dir().unwrap().count(), 1);

    let extra = path.join("extra.safetensors");
    std::fs::write(&extra, b"invalid header").unwrap();
    let error = snapshot_error(dir.path(), "info", slug);
    assert!(
        error.contains("unexpected snapshot entry") && error.contains("extra.safetensors"),
        "{error}"
    );
    assert_eq!(snapshot_error(dir.path(), "quantize --to q4", slug), error);
    assert_eq!(std::fs::read(&extra).unwrap(), b"invalid header");
    #[cfg(unix)]
    {
        let control = path.join("bad\n\u{1b}file");
        std::fs::rename(&extra, &control).unwrap();
        let error = snapshot_error(dir.path(), "quantize --to q4-quarot --seed 42", slug);
        assert!(error.contains(r"bad\n\u{1b}file") && !error.contains('\u{1b}'));
        assert_eq!(std::fs::read(control).unwrap(), b"invalid header");
    }
    assert!(!dir.path().join("qwen3.5-0.8b-q4").exists());
    assert!(!dir.path().join("qwen3.5-0.8b-quarot-q4").exists());
}

#[test]
fn doctor_cli_escapes_failed_report_diagnostics() {
    let root = tempfile::tempdir().unwrap();
    let model = root
        .path()
        .join("missing\nname\u{1b}\u{202e}\u{2028}\u{2029}é中");
    assert!(!model.exists());
    let stderr = model_command_error("doctor", &model);
    assert!(stderr.contains(r"missing\nname\u{1b}\u{202e}\u{2028}\u{2029}é中"));
    assert_eq!(stderr.lines().count(), 1, "{stderr:?}");
    for character in ['\u{1b}', '\u{202e}', '\u{2028}', '\u{2029}'] {
        assert!(!stderr.contains(character), "{stderr:?}");
    }
}

#[test]
fn doctor_cli_preserves_plain_error_text() {
    let root = tempfile::tempdir().unwrap();
    let stderr = model_command_error("doctor", &root.path().join("ordinary-é中"));
    assert!(stderr.starts_with("Error: '"), "{stderr:?}");
    assert!(
        stderr.contains("ordinary-é中' is not a recognized model directory"),
        "{stderr:?}"
    );
    assert_eq!(stderr.lines().count(), 1);
    assert!(stderr.ends_with('\n'));
}

#[test]
fn doctor_cli_distinguishes_literal_escapes_from_control_characters() {
    let root = tempfile::tempdir().unwrap();
    let literal = model_command_error("doctor", &root.path().join(r"missing\u{1b}end"));
    let control = model_command_error("doctor", &root.path().join("missing\u{1b}end"));
    assert_ne!(literal, control);
    assert!(literal.contains(r"missing\\u{1b}end"), "{literal:?}");
    assert!(control.contains(r"missing\u{1b}end"), "{control:?}");
    assert!(!control.contains('\u{1b}'));
}

#[test]
fn list_checks_presence_while_pull_and_chat_verify_contents() {
    let root = tempfile::tempdir().unwrap();
    let slug = "qwen3.5-0.8b";
    let dir = root.path().join(slug);
    std::fs::create_dir(&dir).unwrap();
    for name in [
        "config.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "model.safetensors-00001-of-00001.safetensors",
    ] {
        std::fs::write(dir.join(name), []).unwrap();
    }
    let list = |status: &str, bytes: u64| {
        let output = Command::new(env!("CARGO_BIN_EXE_lattice"))
            .arg("list")
            .env("LATTICE_MODEL_CACHE", root.path())
            .env("LATTICE_OFFLINE", "1")
            .env("RUST_LOG", "off")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        let row = format!("{slug:?}\t{status}\t{bytes}\t0\t0\t-\n");
        assert!(text.ends_with(&row), "{text}");
    };
    list("incomplete", 0);
    std::fs::write(dir.join("preprocessor_config.json"), [0; 390]).unwrap();
    list("complete", 390);
    for command in ["pull", "chat"] {
        let error = snapshot_error(root.path(), command, slug);
        assert!(error.starts_with("Error: Checksum mismatch"), "{error}");
    }
    list("complete", 390);
}

#[test]
fn chat_and_serve_escape_model_path_errors() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("missing\nname\u{1b}\u{202e}é中");
    for command in ["chat", "serve"] {
        let stderr = model_command_error(command, &model);
        let expected = r"missing\nname\u{1b}\u{202e}é中";
        let lines: Vec<_> = stderr.lines().collect();
        assert_eq!(lines.len(), 2, "{command}: {stderr:?}");
        assert!(lines[1].starts_with("Error: "), "{command}: {stderr:?}");
        assert!(
            lines.iter().all(|line| line.contains(expected)),
            "{command}: {stderr:?}"
        );
        assert!(
            !stderr.contains(['\u{1b}', '\u{202e}']),
            "{command}: {stderr:?}"
        );
    }
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn main_prune_score_error(calibration: &Path) -> String {
    let root = calibration.parent().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_lattice"))
        .args(["prune-score", "--q4-dir"])
        .arg(root.join("unused-q4"))
        .arg("--tokenizer-dir")
        .arg(root.join("unused-tokenizer"))
        .arg("--calibration-corpus")
        .arg(calibration)
        .arg("--validation-corpus")
        .arg(root.join("unused-validation.txt"))
        .args(["--prune-layers", "1"])
        .env("RUST_LOG", "off")
        .stdin(Stdio::null())
        .output()
        .expect("run the real lattice prune-score command");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.starts_with("Error: failed to resolve calibration corpus "),
        "wrong main refusal: {stderr:?}"
    );
    stderr
}

#[test]
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn main_error_cli_escapes_prune_score_path() {
    let root = tempfile::tempdir().unwrap();
    let calibration = root
        .path()
        .join("calibration\nname\u{1b}\u{202e}\u{2028}\u{2029}é中\\literal");
    assert!(!calibration.exists());
    let stderr = main_prune_score_error(&calibration);
    assert!(
        stderr.contains(r"calibration\nname\u{1b}\u{202e}\u{2028}\u{2029}é中\\literal"),
        "main prune-score error did not escape the calibration path: {stderr:?}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr:?}");
    assert!(stderr.ends_with('\n'), "{stderr:?}");
    for character in ['\r', '\u{1b}', '\u{202e}', '\u{2028}', '\u{2029}'] {
        assert!(!stderr.contains(character), "{stderr:?}");
    }
}

#[test]
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn main_error_cli_preserves_plain_prune_score_error() {
    let root = tempfile::tempdir().unwrap();
    let calibration = root.path().join("ordinary-é中.txt");
    assert!(!calibration.exists());
    let error = std::fs::canonicalize(&calibration).unwrap_err();
    let expected = format!(
        "Error: failed to resolve calibration corpus {}: {error}\n",
        calibration.display()
    );
    let stderr = main_prune_score_error(&calibration);
    assert_eq!(stderr, expected);
    assert_eq!(stderr.lines().count(), 1);
    assert!(stderr.ends_with('\n'));
}
