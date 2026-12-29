//! `--mapped-weights` from the listing to the served answer.
use super::checkpoint::{checkpoint, open, scores, select};
use super::*;
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;

const FILES: [&str; 4] = [
    "config.json",
    "tokenizer.json",
    "model.safetensors",
    "decider_config.json",
];

struct Setup {
    _tmp: tempfile::TempDir,
    dir: PathBuf,
    listing: PathBuf,
    root: PathBuf,
}

impl Setup {
    fn new() -> Self {
        let (tmp, dir) = checkpoint();
        let base = tmp.path().canonicalize().unwrap();
        let root = base.join("cache");
        fs::create_dir(&root).unwrap();
        let this = Self {
            _tmp: tmp,
            dir,
            listing: base.join("SHA256SUMS"),
            root,
        };
        this.list(&FILES);
        this
    }

    /// Pin `names` at the bytes they hold now.
    fn list(&self, names: &[&str]) {
        let lines: String = names
            .iter()
            .map(|name| {
                let digest = lattice_inference_core::hex_lower(&Sha256::digest(
                    fs::read(self.dir.join(name)).unwrap(),
                ));
                format!("{digest}  {name}\n")
            })
            .collect();
        fs::write(&self.listing, lines).unwrap();
    }

    fn map(
        &self,
        requested: Option<CpuWeightStore>,
    ) -> Result<crate::serving_provider::SelectedProvider<'static>, String> {
        select(&self.dir).with_mapped_weights(&self.listing, &self.root, requested)
    }

    /// What is under the snapshot directory besides its lock, or `None` when it was never made.
    fn copies(&self) -> Option<usize> {
        let entries = fs::read_dir(self.root.join("weight-snapshots")).ok()?;
        Some(entries.count() - 1)
    }
}

#[tokio::test]
async fn mapped_weights_give_the_scores_and_replies_of_owned_ones() {
    let setup = Setup::new();
    let (owned, decider) = select(&setup.dir).prepare_decider().unwrap();
    let owned_decider = Arc::new(decider.unwrap());
    let owned = open(owned, CpuWeightStore::Bf16).unwrap();
    let expected = scores(&owned, &owned_decider).await;
    let reply = post_body(router(owned, owned_decider), TWO_CHOICES).await;
    assert_eq!(reply.0, StatusCode::OK, "{reply:?}");

    for requested in [None, Some(CpuWeightStore::Bf16)] {
        let (plan, decider) = setup.map(requested).unwrap().prepare_decider().unwrap();
        assert_eq!(setup.copies(), Some(1));
        let decider = Arc::new(decider.unwrap());
        assert_eq!(decider.tokenizer.max_seq_len(), usize::MAX);
        let model = open(plan, requested).unwrap();
        assert_eq!(model.tokenizer().unwrap().max_seq_len(), 4096);
        // Nothing is read from the checkpoint directory after the copy.
        for name in FILES {
            fs::rename(setup.dir.join(name), setup.root.join(name)).unwrap();
        }
        assert_eq!(scores(&model, &decider).await, expected);
        let app = router(model, decider);
        assert_eq!(post_body(app.clone(), TWO_CHOICES).await, reply);
        assert_eq!(
            setup.copies(),
            Some(1),
            "the copy lasts as long as the model"
        );
        drop(app);
        assert_eq!(setup.copies(), Some(0), "and no longer");
        for name in FILES {
            fs::rename(setup.root.join(name), setup.dir.join(name)).unwrap();
        }
    }
}

#[test]
fn a_checkpoint_without_a_decider_maps_and_serves_no_decider() {
    let setup = Setup::new();
    fs::remove_file(setup.dir.join("decider_config.json")).unwrap();
    setup.list(&FILES[..3]);
    let (plan, decider) = setup.map(None).unwrap().prepare_decider().unwrap();
    assert!(decider.is_none());
    // An owned load of this checkpoint would default to f32.
    drop(open(plan, None).unwrap());
    assert_eq!(setup.copies(), Some(0));
}

#[test]
fn a_mapped_model_names_no_embedder_of_its_own() {
    let setup = Setup::new();
    let owned = select(&setup.dir).implicit_embeddings("shown");
    assert_eq!(owned.directory_to_try.as_ref(), Some(&setup.dir));
    assert_eq!(owned.disabled_line, None);
    let mapped = setup.map(None).unwrap().implicit_embeddings("shown");
    assert_eq!(mapped.directory_to_try, None);
    assert!(
        mapped
            .disabled_line
            .unwrap()
            .starts_with("Embeddings disabled (shown): --mapped-weights")
    );
}

#[test]
fn what_the_directory_or_the_options_get_wrong_is_refused_before_any_copy() {
    type Break = fn(&Setup);
    let edit_config = |setup: &Setup| {
        let path = setup.dir.join("config.json");
        let mut value: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["num_experts"] = serde_json::json!(4);
        value["num_experts_per_tok"] = serde_json::json!(2);
        value["moe_intermediate_size"] = serde_json::json!(8);
        value["shared_expert_intermediate_size"] = serde_json::json!(8);
        fs::write(path, value.to_string()).unwrap();
    };
    let cases: [(Option<CpuWeightStore>, Break, &str); 9] = [
        (Some(CpuWeightStore::F32), |_| {}, "--cpu-weight-store f32"),
        (
            None,
            |s| fs::remove_file(&s.listing).unwrap(),
            "could not be read",
        ),
        (
            None,
            |s| fs::write(&s.listing, [b'a'; 4097]).unwrap(),
            "longer than 4096 bytes",
        ),
        (
            None,
            |s| fs::write(&s.listing, "nothing\n").unwrap(),
            "line 1: ",
        ),
        (
            None,
            |s| s.list(&FILES[..3]),
            "has a decider_config.json, and it is not listed",
        ),
        (
            None,
            |s| fs::remove_file(s.dir.join("tokenizer.json")).unwrap(),
            "tokenizer.json: ",
        ),
        (
            None,
            |s| fs::write(s.dir.join("tokenizer.json"), "").unwrap(),
            "tokenizer.json is a link, empty or not a regular file",
        ),
        (
            None,
            |s| {
                let file = s.dir.join("model.safetensors");
                let moved = s.dir.join("blob");
                fs::rename(&file, &moved).unwrap();
                std::os::unix::fs::symlink(moved, file).unwrap();
            },
            "model.safetensors is a link, empty or not a regular file",
        ),
        (None, edit_config, "mixture-of-experts"),
    ];
    for (requested, break_it, why) in cases {
        let setup = Setup::new();
        break_it(&setup);
        let error = setup.map(requested).err().expect(why);
        assert!(
            error.starts_with("--mapped-weights ") && error.contains(why),
            "{why}: {error}"
        );
        assert_eq!(setup.copies(), None, "{why}");
    }
}

#[test]
fn a_copy_that_does_not_match_the_listing_is_refused_and_removed() {
    for name in FILES {
        let setup = Setup::new();
        let path = setup.dir.join(name);
        let mut bytes = fs::read(&path).unwrap();
        if name == "model.safetensors" {
            // One payload bit: the header still parses.
            *bytes.last_mut().unwrap() ^= 1;
        } else {
            // Still the same JSON value.
            bytes.push(b' ');
        }
        fs::write(&path, &bytes).unwrap();
        let error = setup.map(None).err().expect(name);
        assert!(error.contains("staged digest mismatch"), "{name}: {error}");
        assert_eq!(setup.copies(), Some(0), "{name}");
    }
}

#[test]
fn a_checkpoint_of_another_family_cannot_be_mapped() {
    let setup = Setup::new();
    fs::write(setup.dir.join("config.json"), r#"{"model_type":"gemma4"}"#).unwrap();
    let error = setup.map(None).err().unwrap();
    assert!(
        error.starts_with("unsupported_feature: --mapped-weights needs"),
        "{error}"
    );
    assert_eq!(setup.copies(), None);
}
