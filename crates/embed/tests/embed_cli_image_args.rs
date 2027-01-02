//! Offline tests for `embed` output and download modes.
//!
//! The compiled binary runs against local fixtures. The full vision parity test is opt-in.

use std::process::Command;

use lattice_embed::DEFAULT_MAX_BATCH_SIZE;
use limits::{INPUT_JSON_BYTES, INPUT_JSON_MIB};

#[path = "../src/bin/embed/limits.rs"]
mod limits;

fn embed_cmd() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_embed"));
    // The GPU lock belongs to the test, and the program it starts cannot hold it as well.
    command.env_remove("LATTICE_METAL_TEST_ENFORCE");
    command
}

fn json_stdin(bytes: &[u8]) -> std::fs::File {
    use std::io::{Seek, Write};

    let mut file = tempfile::tempfile().unwrap();
    file.write_all(bytes).unwrap();
    file.rewind().unwrap();
    file
}

#[test]
fn input_json_refuses_conflicts_and_invalid_documents_before_model_access() {
    use std::io::Seek;

    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("absent");
    let refuses = |args: &[&str], doc: &[u8], reason: &str| {
        let mut stdin = json_stdin(doc);
        let out = embed_cmd()
            .arg("--input-json")
            .args(args)
            .stdin(stdin.try_clone().unwrap())
            .env("LATTICE_OFFLINE", "1")
            .env("LATTICE_MODEL_CACHE", &cache)
            .arg("--json")
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            error.starts_with(&format!("ERROR: --input-json {reason}")),
            "{error}"
        );
        assert!(!error.contains("private-row") && !cache.exists());
        stdin.stream_position().unwrap()
    };
    for flags in [&["--text", ""][..], &["--prompt", ""], &["--download-only"]] {
        assert_eq!(
            refuses(flags, br#"["private-row"]"#, "cannot be combined"),
            0
        );
    }
    for doc in [
        b"".as_slice(),
        b"null",
        b"\"x\"",
        b"[\"private-row\",0]",
        b"[\"\xff\"]",
        b"[\"a\"] []",
    ] {
        refuses(&[], doc, "expects a JSON array");
    }
    refuses(&[], b"[]", "requires a nonempty array");
    let image = ["--image", "a.png", "--vision-model-dir", "missing"];
    refuses(&image, b"[\"a\"]", "expects one JSON string");
    let mut over = br#"["a"]"#.to_vec();
    over.resize(INPUT_JSON_BYTES + 1, b' ');
    refuses(&[], &over, &format!("exceeds {INPUT_JSON_MIB} MiB"));
}

#[test]
fn text_count_precedes_model_selection_for_both_inputs() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("absent");
    let check = |cmd: &mut Command, expected: &str| {
        let out = cmd
            .env("LATTICE_OFFLINE", "1")
            .env("LATTICE_MODEL_CACHE", &cache)
            .args(["--model", "not-an-encoder", "--json"])
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
        let error = String::from_utf8_lossy(&out.stderr);
        assert_eq!(error.lines().next(), Some(expected));
        assert!(!error.contains("LX934") && !cache.exists());
    };
    let count_error = format!("ERROR: too many texts (maximum {DEFAULT_MAX_BATCH_SIZE})");
    let byte_error = format!("ERROR: --input-json exceeds {INPUT_JSON_MIB} MiB");
    for (n, expected) in [
        (
            DEFAULT_MAX_BATCH_SIZE,
            "ERROR: --model 'not-an-encoder' is not a recognised embedding model",
        ),
        (DEFAULT_MAX_BATCH_SIZE + 1, count_error.as_str()),
    ] {
        let rows = vec!["LX934"; n];
        let mut flags = embed_cmd();
        for &row in &rows {
            flags.args(["--text", row]);
        }
        check(&mut flags, expected);
        let mut doc = serde_json::to_vec(&rows).unwrap();
        for (size, reason) in [
            (doc.len(), expected),
            (INPUT_JSON_BYTES, expected),
            (INPUT_JSON_BYTES + 1, byte_error.as_str()),
        ] {
            doc.resize(size, b' ');
            check(
                embed_cmd().arg("--input-json").stdin(json_stdin(&doc)),
                reason,
            );
        }
    }
}

#[path = "../src/service/native/identity/qwen_fixture.rs"]
mod qwen_fixture;

#[test]
fn identity_requires_embedding_json_before_model_access() {
    let identity = "ERROR: --identity requires --json and cannot be used with --download-only";
    let counts = "ERROR: --token-counts requires --json and text";
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("absent");
    for (args, reason) in [
        ("--identity --text hello", identity),
        ("--identity --image x --vision-model-dir missing", identity),
        ("--json --download-only --identity", identity),
        ("--token-counts --text hello", counts),
        (
            "--json --token-counts --image x --vision-model-dir missing",
            counts,
        ),
        ("--json --download-only --token-counts", counts),
        ("--text x --identity --json --token-counts", counts),
    ] {
        let output = embed_cmd()
            .env("LATTICE_OFFLINE", "1")
            .env("LATTICE_MODEL_CACHE", &cache)
            .args(args.split_ascii_whitespace())
            .output()
            .unwrap();
        assert!(!output.status.success() && output.stdout.is_empty());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.starts_with(reason), "{args:?}: {error}");
        assert!(!cache.exists());
    }
}

#[test]
fn token_counts_follow_text_order_and_report_only_real_cuts() {
    use serde_json::{Value, json};

    let dir = tempfile::tempdir().unwrap();
    qwen_fixture::checkpoint(dir.path(), false);
    let command = || {
        let mut cmd = embed_cmd();
        cmd.env("LATTICE_OFFLINE", "1")
            .env("LATTICE_NO_GPU", "1")
            .env("LATTICE_QWEN_MODEL_DIR", dir.path())
            .env("HOME", dir.path())
            .args(["--model", "qwen3-embedding-0.6b", "--json"]);
        cmd
    };
    let texts = ["a", "a a a a a a a", "a a a a a a"];
    let mut cmd = command();
    for text in texts {
        cmd.args(["--text", text]);
    }
    let run = |cmd: &mut Command| {
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let event: Value =
            serde_json::from_str(stdout.strip_prefix("@@lattice ").unwrap()).unwrap();
        assert_eq!(event["ev"], "embed_done");
        assert_eq!(event["count"], 3);
        let ms = event["ms"].as_u64().unwrap();
        (
            stdout.replacen(&format!("\"ms\":{ms}"), "\"ms\":0", 1),
            event,
        )
    };
    let (plain, original) = run(&mut cmd);
    assert!(original.get("token_counts").is_none());
    let (reported, event) = run(cmd.arg("--token-counts"));
    let counts = json!([
        {"before_truncation": 3, "embedded": 3},
        {"before_truncation": 9, "embedded": 8},
        {"before_truncation": 8, "embedded": 8}
    ]);
    assert_eq!(event["token_counts"], counts);
    assert!(event.get("backend").is_none());
    let extra = format!(",\"token_counts\":{counts}");
    assert_eq!(reported.replacen(&extra, "", 1), plain);
    let mut document = serde_json::to_vec(&texts).unwrap();
    document.resize(INPUT_JSON_BYTES, b' ');
    let (from_input, _) = run(command()
        .args(["--token-counts", "--input-json"])
        .stdin(json_stdin(&document)));
    assert_eq!(from_input, reported);

    let literals = ["--input-json", "--prompt", "--text"];
    let mut flags = command();
    for value in literals {
        flags.args(["--text", value]);
    }
    let (from_flags, _) = run(&mut flags);
    let (from_doc, _) = run(command()
        .arg("--input-json")
        .stdin(json_stdin(&serde_json::to_vec(&literals).unwrap())));
    assert_eq!(from_doc, from_flags);
}

#[test]
fn vectors_file_holds_every_row_in_input_order() {
    use serde_json::Value;

    let dir = tempfile::tempdir().unwrap();
    qwen_fixture::checkpoint(dir.path(), false);
    let texts = ["a", "a a a", "a a a a a a"];
    let command = || {
        let mut cmd = embed_cmd();
        cmd.env("LATTICE_OFFLINE", "1")
            .env("LATTICE_NO_GPU", "1")
            .env("LATTICE_QWEN_MODEL_DIR", dir.path())
            .env("HOME", dir.path())
            .args(["--model", "qwen3-embedding-0.6b", "--json"]);
        cmd
    };
    let with_texts = || {
        let mut cmd = command();
        for text in texts {
            cmd.args(["--text", text]);
        }
        cmd
    };
    let run = |cmd: &mut Command| {
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{stderr}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        let mut event: Value =
            serde_json::from_str(stdout.strip_prefix("@@lattice ").unwrap()).unwrap();
        event["ms"] = 0.into();
        (event, stderr)
    };

    let rows_path = dir.path().join("rows.jsonl");
    let (plain, plain_log) = run(&mut with_texts());
    assert!(plain_log.contains("Pairwise cosine similarity") && !rows_path.exists());

    let (event, log) = run(with_texts().arg("--vectors").arg(&rows_path));
    assert_eq!(event, plain);
    assert!(log.contains("Vectors: 3 rows written") && !log.contains("Pairwise"));
    let written = std::fs::read_to_string(&rows_path).unwrap();
    let rows: Vec<Vec<f32>> = written
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), texts.len());
    let preview: Vec<Vec<f32>> = serde_json::from_value(event["preview"].clone()).unwrap();
    assert_eq!(preview.len(), rows.len());
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (row, head) in rows.iter().zip(&preview) {
        assert_eq!(Some(row.len() as u64), event["dims"].as_u64());
        assert_eq!(bits(&row[..row.len().min(8)]), bits(head));
    }

    let from_input = dir.path().join("from_input.jsonl");
    run(command()
        .args(["--input-json", "--vectors"])
        .arg(&from_input)
        .stdin(json_stdin(&serde_json::to_vec(&texts).unwrap())));
    assert_eq!(std::fs::read_to_string(&from_input).unwrap(), written);

    let refused = dir.path().join("refused.jsonl");
    let out = command()
        .args(["--download-only", "--vectors"])
        .arg(&refused)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(
        error.starts_with("ERROR: --vectors cannot be used with --download-only"),
        "{error}"
    );
    assert!(!refused.exists());
}

#[test]
fn image_and_text_are_mutually_exclusive() {
    let output = embed_cmd()
        .args(["--image", "x.png", "--text", "hello"])
        .output()
        .expect("embed binary must run");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("mutually exclusive"), "stderr: {stderr}");
}

#[test]
fn vision_model_dir_without_image_is_a_usage_error() {
    let output = embed_cmd()
        .args(["--vision-model-dir", "/some/dir", "--text", "hello"])
        .output()
        .expect("embed binary must run");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--vision-model-dir requires --image"),
        "stderr: {stderr}"
    );
}

#[test]
fn image_requires_vision_model_dir() {
    let output = embed_cmd()
        .args(["--image", "x.png"])
        .output()
        .expect("embed binary must run");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--vision-model-dir is required"),
        "stderr: {stderr}"
    );
}

#[test]
fn image_rejects_unknown_pooling_strategy() {
    let output = embed_cmd()
        .args([
            "--image",
            "x.png",
            "--vision-model-dir",
            "/nonexistent",
            "--pooling",
            "max",
        ])
        .output()
        .expect("embed binary must run");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--pooling must be 'mean_visual' or 'last_token'"),
        "stderr: {stderr}"
    );
}

#[test]
fn image_with_missing_checkpoint_directory_fails_closed() {
    let output = embed_cmd()
        .args([
            "--image",
            "x.png",
            "--vision-model-dir",
            "/nonexistent-dir-xyz",
        ])
        .output()
        .expect("embed binary must run");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("failed to load vision-language checkpoint"),
        "stderr: {stderr}"
    );
}

#[test]
fn image_with_unreadable_file_fails_closed() {
    let dir =
        std::env::temp_dir().join(format!("embed-cli-image-args-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir must create");
    // Not a real checkpoint, but present -- config.json load fails before
    // this test's actual target (the missing image file) is ever reached,
    // so this exercises the same "checkpoint failed to load" fail-closed
    // path as the directory-missing case above from a different starting
    // point (a dir that exists but is not a checkpoint).
    let output = embed_cmd()
        .args([
            "--image",
            "does-not-exist.png",
            "--vision-model-dir",
            dir.to_str().unwrap(),
        ])
        .output()
        .expect("embed binary must run");
    assert!(!output.status.success());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn capabilities_are_one_offline_document_without_model_access() {
    let output = embed_cmd()
        .env("LATTICE_OFFLINE", "1")
        .args(["--help", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let text = std::str::from_utf8(&output.stdout).unwrap();
    assert_eq!(text.lines().count(), 1);
    let doc: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(doc["schema"], "lattice.embed/1");
    assert_eq!(doc["version"], env!("CARGO_PKG_VERSION"));
    let features = doc["features"].as_array().unwrap();
    for name in ["input-json", "token-counts", "identity"] {
        assert!(features.iter().any(|feature| feature == name), "{name}");
    }
    assert_eq!(
        features.iter().any(|f| f == "embeddinggemma-2-images"),
        cfg!(all(feature = "embeddinggemma2", feature = "image"))
    );
    let families = doc["families"].as_array().unwrap();
    for (name, present) in [
        (
            "bert",
            cfg!(any(feature = "bert", feature = "serving-support")),
        ),
        ("embeddinggemma2", cfg!(feature = "embeddinggemma2")),
        ("qwen3-embedding", cfg!(feature = "qwen3-embedding")),
        (
            "qwen35-vision",
            cfg!(all(feature = "qwen35-vision", feature = "image")),
        ),
    ] {
        assert_eq!(
            families.iter().filter(|f| *f == name).count(),
            usize::from(present),
            "{name}"
        );
    }
}

#[test]
fn help_still_works_with_no_arguments_related_to_image_mode() {
    let output = embed_cmd()
        .args(["--help"])
        .output()
        .expect("embed binary must run");
    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    for option in [
        "--image",
        "--vision-model-dir",
        "--metal",
        "--identity",
        "--token-counts",
        "--model embeddinggemma-2 --vision-model-dir",
        "@@lattice {\"ev\":\"embed_done\",...}",
        "@@lattice {\"ev\":\"download_done\",\"ok\":bool}",
        &format!(
            "--input-json     Read one UTF-8 JSON document from stdin to EOF (up to {INPUT_JSON_MIB} MiB)."
        ),
        &format!("Up to {DEFAULT_MAX_BATCH_SIZE} texts per call with --text or --input-json."),
    ] {
        assert!(stderr.contains(option), "missing {option} in {stderr}");
    }
}

#[test]
fn snapshot_download_offline_reports_the_canonical_slug_and_ignores_overrides() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("cache");
    let custom = root.path().join("custom");
    for (name, slug) in [
        ("qwen3.5-0.8b", "qwen3.5-0.8b"),
        ("qwen3.5-2b", "qwen3.5-2b"),
        ("decider-0.8b", "decider-0.8b"),
        ("qwen3-embedding-0.6b", "qwen3-embedding-0.6b"),
        ("qwen3-embedding-4b", "qwen3-embedding-4b"),
        ("embeddinggemma-2", "embeddinggemma-2"),
        ("google/embeddinggemma-2", "embeddinggemma-2"),
        ("Qwen/Qwen3-Embedding-4B", "qwen3-embedding-4b"),
    ] {
        let output = embed_cmd()
            .env_remove("HOME")
            .env("LATTICE_MODEL_CACHE", &cache)
            .env("LATTICE_QWEN_MODEL_DIR", &custom)
            .env("LATTICE_EMBEDDINGGEMMA2_MODEL_DIR", &custom)
            .env("LATTICE_OFFLINE", "yes")
            .args(["--model", name, "--download-only", "--json"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stdout = String::from_utf8(output.stdout).unwrap();
        let value: serde_json::Value =
            serde_json::from_str(stdout.trim().strip_prefix("@@lattice ").unwrap()).unwrap();
        assert_eq!(value["ev"], "download_done");
        assert!(value.get("space").is_none());
        assert_eq!(value["model"], slug);
        assert_eq!(value["ok"], false);
        let error = value["error"].as_str().unwrap();
        assert!(
            error.contains("LATTICE_OFFLINE")
                && error.contains(cache.join(slug).to_string_lossy().as_ref()),
            "{error}"
        );
        assert!(!custom.exists() && !cache.exists());
    }
}

#[test]
fn chat_download_names_do_not_become_encoders() {
    for name in ["qwen3.5-0.8b", "qwen3.5-2b", "decider-0.8b"] {
        let output = embed_cmd()
            .env("LATTICE_OFFLINE", "1")
            .args(["--model", name, "--text", "hello", "--json"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("not a recognised embedding model")
        );
        assert!(output.stdout.is_empty());
    }
    let output = embed_cmd()
        .args(["--download-only", "--image", "x", "--vision-model-dir", "."])
        .env("LATTICE_OFFLINE", "1")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--image cannot be combined"));
}

#[test]
fn value_flags_require_an_argument() {
    for name in [
        "--image",
        "--model",
        "--vision-model-dir",
        "--prompt",
        "--pooling",
        "--text",
    ] {
        let r = embed_cmd().arg(name).output().unwrap();
        assert!(!r.status.success() && r.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&r.stderr)
                .starts_with(&format!("ERROR: {name} requires an argument\n"))
        );
    }
}

#[test]
fn gemma_images_reject_qwen_options_before_loading() {
    for flags in [
        &["--pooling", "mean_visual"][..],
        &["--pooling", "last_token"],
        &["--metal"],
    ] {
        let output = embed_cmd()
            .args([
                "--model",
                "embeddinggemma-2",
                "--image",
                "a.png",
                "--vision-model-dir",
                "missing",
                "--json",
            ])
            .args(flags)
            .output()
            .unwrap();
        assert!(!output.status.success() && output.stdout.is_empty());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.starts_with("ERROR: EmbeddingGemma 2 images do not accept --pooling or --metal"),
            "{error}"
        );
    }
}

#[cfg(feature = "image")]
mod images {
    use super::{embed_cmd, json_stdin};
    use lattice_embed::service::{EmbeddingSpaceIdentity, IdentityMode};
    use lattice_embed::vision::{PoolingStrategy, VisionEmbeddingModel};
    use lattice_embed::{EmbeddingModel, EmbeddingRole, NativeEmbeddingService};
    use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
    use lattice_model_embeddinggemma2::image::EmbeddingGemma2Rgb8Image;
    use lattice_model_embeddinggemma2::model::EmbeddingGemma2Part::{Image, Text};
    use lattice_model_embeddinggemma2::test_support as gemma_fixture;
    use serde_json::{Value, json};
    use std::{
        fs,
        path::{Path, PathBuf},
        process::Command,
    };

    fn png(folder: &Path, name: &str, color: [u8; 3]) -> PathBuf {
        let path = folder.join(name);
        image::RgbImage::from_pixel(4, 4, image::Rgb(color))
            .save(&path)
            .unwrap();
        path
    }

    fn batch(dir: &Path, paths: &[&Path]) -> Command {
        let mut cmd = embed_cmd();
        cmd.env("LATTICE_OFFLINE", "1")
            .args(["--json", "--vision-model-dir"])
            .arg(dir);
        for path in paths {
            cmd.arg("--image").arg(path);
        }
        cmd
    }

    fn check(
        cmd: &mut Command,
        model: &str,
        rows: &[Vec<f32>],
        images: bool,
        space: Option<Value>,
    ) {
        if space.is_some() {
            cmd.arg("--identity");
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let mut event: Value =
            serde_json::from_str(stdout.strip_prefix("@@lattice ").unwrap()).unwrap();
        assert_eq!(event.as_object_mut().unwrap().remove("space"), space);
        assert_eq!(event.as_object().unwrap().len(), if images { 8 } else { 7 });
        assert_eq!(event["ev"], "embed_done");
        assert_eq!(event["model"], model);
        assert_eq!(event["dims"], rows[0].len());
        assert_eq!(event["count"], rows.len());
        if images {
            assert_eq!(event["images"], rows.len());
        }
        assert!(event["ms"].is_u64());
        for (key, expected) in [
            (
                "preview",
                rows.iter().map(|r| r[..8].to_vec()).collect::<Vec<_>>(),
            ),
            (
                "cosine",
                rows.iter()
                    .map(|a| {
                        rows.iter()
                            .map(|b| lattice_embed::utils::cosine_similarity(a, b))
                            .collect()
                    })
                    .collect(),
            ),
        ] {
            let actual: Vec<Vec<f32>> = serde_json::from_value(event[key].clone()).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert_eq!(a.len(), b.len());
                assert!(
                    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5),
                    "{key}: {a:?}"
                );
            }
        }
    }

    fn known(space: &EmbeddingSpaceIdentity) -> Value {
        let EmbeddingSpaceIdentity::Known(id) = space else {
            panic!("missing fixture identity");
        };
        assert_eq!(id.mode(), IdentityMode::Full);
        json!({"status":"known","id":id.to_string()})
    }

    #[tokio::test]
    async fn text_identity_matches_the_generic_native_batch() {
        const CHILD: &str = "LATTICE_TEST_EMBED_IDENTITY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let tmp = tempfile::tempdir().unwrap();
            gemma_fixture::write_checkpoint(tmp.path()).unwrap();
            let child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "images::text_identity_matches_the_generic_native_batch",
                ])
                .env(CHILD, "1")
                .env("LATTICE_OFFLINE", "1")
                .env("LATTICE_EMBEDDINGGEMMA2_MODEL_DIR", tmp.path())
                .output()
                .unwrap();
            assert!(
                child.status.success()
                    && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
                "{child:?}"
            );
            return;
        }

        #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
        let _gpu_guard = lattice_metal_runtime::measurement::gpu_test_lock();
        let model = EmbeddingModel::EmbeddingGemma2;
        let texts = ["a b c".to_string(), "c b a".to_string()];
        let direct = NativeEmbeddingService::with_model(model)
            .embed_identified(&texts, model, EmbeddingRole::Generic)
            .await
            .unwrap();
        let mut cmd = embed_cmd();
        cmd.args(["--model", "embeddinggemma-2", "--json"]);
        for text in &texts {
            cmd.arg("--text").arg(text);
        }
        let reply = embed_cmd()
            .args(cmd.get_args())
            .arg("--token-counts")
            .output()
            .unwrap();
        assert!(reply.status.success(), "{reply:?}");
        let text = std::str::from_utf8(&reply.stdout).unwrap();
        let reported: Value =
            serde_json::from_str(text.strip_prefix("@@lattice ").unwrap()).unwrap();
        assert_eq!(
            reported["token_counts"].as_array().unwrap().len(),
            texts.len()
        );
        assert!(matches!(
            reported["backend"].as_str(),
            Some("cpu" | "metal")
        ));
        if !cfg!(all(
            any(target_os = "macos", target_os = "ios"),
            feature = "metal-gpu"
        )) {
            assert_eq!(reported["backend"], "cpu");
        }
        for space in [None, Some(known(&direct.identity))] {
            check(
                &mut cmd,
                "embeddinggemma-2",
                &direct.embeddings,
                false,
                space,
            );
        }
        check(
            embed_cmd()
                .args(["--model", "embeddinggemma-2", "--json", "--input-json"])
                .stdin(json_stdin(&serde_json::to_vec(&texts).unwrap())),
            "embeddinggemma-2",
            &direct.embeddings,
            false,
            Some(known(&direct.identity)),
        );
    }

    #[test]
    fn gemma_images_refuse_bad_inputs_and_text_only_checkpoint() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        gemma_fixture::write_checkpoint(dir).unwrap();
        let path = png(dir, "input.png", [0, 0, 0]);
        let refuses = |reason: &str| {
            let r = batch(dir, &[&path])
                .args(["--model", "embeddinggemma-2"])
                .output()
                .unwrap();
            assert!(!r.status.success() && r.stdout.is_empty());
            let error = String::from_utf8_lossy(&r.stderr);
            assert!(error.contains(reason), "{error}");
        };
        refuses("declares no image token layout");
        let mut bytes = fs::read(&path).unwrap();
        fs::write(&path, []).unwrap();
        refuses("encoded image is empty");
        // Replace the RGB8 IHDR dimensions and their CRC, leaving the tiny payload intact.
        bytes[16..20].copy_from_slice(&8193u32.to_be_bytes());
        bytes[20..24].copy_from_slice(&8192u32.to_be_bytes());
        bytes[29..33].copy_from_slice(&0x120a3630u32.to_be_bytes());
        fs::write(&path, bytes).unwrap();
        refuses("8193x8192");
        fs::write(&path, b"bad").unwrap();
        refuses("encoded image decode failed");
        fs::File::create(&path)
            .unwrap()
            .set_len(64 * 1024 * 1024 + 1)
            .unwrap();
        refuses("exceeds 64 MiB");
    }

    #[test]
    fn image_mode_still_defaults_to_qwen35() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        lattice_model_qwen35::test_support::write_tiny_vlm_checkpoint(dir, false, 512).unwrap();
        let model = VisionEmbeddingModel::from_directory(dir).unwrap();
        let path = png(dir, "a.png", [128, 64, 32]);
        let bytes = fs::read(&path).unwrap();
        for (flags, pooling) in [
            (&[][..], PoolingStrategy::MeanVisualTokens),
            (&["--pooling", "last_token"], PoolingStrategy::LastToken),
        ] {
            let row = model.embed_image(&bytes, "a", pooling).unwrap();
            check(
                batch(dir, &[&path]).args(["--prompt", "a"]).args(flags),
                dir.to_str().unwrap(),
                std::slice::from_ref(&row),
                true,
                None,
            );
            check(
                batch(dir, &[&path])
                    .args(flags)
                    .arg("--input-json")
                    .stdin(json_stdin(br#""a""#)),
                dir.to_str().unwrap(),
                &[row],
                true,
                None,
            );
        }
        let late = batch(dir, &[&path, &dir.join("missing.png")])
            .args(["--prompt", "a"])
            .output()
            .unwrap();
        assert!(!late.status.success() && late.stdout.is_empty());
        assert!(String::from_utf8_lossy(&late.stderr).contains("missing.png"));
    }

    #[test]
    fn image_identity_covers_the_ordered_batch_at_each_pooling() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        lattice_model_qwen35::test_support::write_tiny_vlm_checkpoint(dir, false, 512).unwrap();
        let model = VisionEmbeddingModel::from_directory_identified(dir).unwrap();
        let a = png(dir, "a file.png", [255, 0, 0]);
        let b = png(dir, "b.png", [0, 0, 255]);
        let mut spaces = Vec::new();
        for (flags, pooling) in [
            (&[][..], PoolingStrategy::MeanVisualTokens),
            (&["--pooling", "last_token"], PoolingStrategy::LastToken),
        ] {
            let [mut first, mut second] = [&b, &a].map(|path| {
                model
                    .embed_image_identified(&fs::read(path).unwrap(), "a", pooling)
                    .unwrap()
            });
            assert!(first.identity.known_match(&second.identity));
            let space = known(&first.identity);
            spaces.push(space.clone());
            let rows = [first.embeddings.remove(0), second.embeddings.remove(0)];
            check(
                batch(dir, &[&b, &a]).args(["--prompt", "a"]).args(flags),
                dir.to_str().unwrap(),
                &rows,
                true,
                Some(space),
            );
        }
        assert_ne!(spaces[0], spaces[1]);
        let failed = |cmd: &mut Command, message: &str| {
            let result = cmd.arg("--identity").output().unwrap();
            assert!(!result.status.success() && result.stdout.is_empty());
            let err = String::from_utf8_lossy(&result.stderr);
            assert!(err.contains(message), "{err}");
        };
        failed(
            &mut batch(dir, &[&a, &dir.join("missing.png")]),
            "missing.png",
        );
        failed(
            batch(dir, &[&a]).args(["--prompt", "j"]),
            "image_grids length",
        );
        #[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
        failed(batch(dir, &[&a]).arg("--metal"), "Metal embedding failed");
    }

    #[test]
    #[ignore = "requires a local vision checkpoint in LATTICE_EMBEDDINGGEMMA2_MODEL_DIR"]
    fn gemma_image_order_and_prompt_match_direct_cpu_calls() {
        let dir = PathBuf::from(std::env::var_os("LATTICE_EMBEDDINGGEMMA2_MODEL_DIR").unwrap());
        let tmp = tempfile::tempdir().unwrap();
        let b = png(tmp.path(), "b.png", [0, 0, 255]);
        let a = png(tmp.path(), "a.png", [255, 0, 0]);
        for prompt in ["", " find: blue\n"] {
            let model = EmbeddingGemma2Model::from_model_dir(&dir).unwrap();
            let rows = [&b, &a].map(|path| {
                let image = Image(
                    EmbeddingGemma2Rgb8Image::from_encoded(&fs::read(path).unwrap()).unwrap(),
                );
                let parts = if prompt.is_empty() {
                    vec![image]
                } else {
                    vec![Text(prompt.into()), image]
                };
                model
                    .encode_parts_at_widths(&parts, &[model.dimensions()], &mut || false)
                    .unwrap()
                    .embeddings
                    .remove(0)
            });
            drop(model);
            assert!(
                rows[0][..8]
                    .iter()
                    .zip(&rows[1])
                    .any(|(a, b)| (a - b).abs() > 1e-4)
            );
            let mut cmd = batch(&dir, &[&b, &a]);
            cmd.args(["--model", "embeddinggemma-2"]);
            if !prompt.is_empty() {
                cmd.args(["--prompt", prompt]);
            }
            for space in [None, Some(json!({"status":"unavailable"}))] {
                check(&mut cmd, dir.to_str().unwrap(), &rows, true, space);
            }
        }
    }
}
