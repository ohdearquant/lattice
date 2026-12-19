#[path = "../benches/support/mtp_input.rs"]
mod mtp_input;

use mtp_input::{active_tap, candidate};
use std::fs;

#[test]
fn admits_both_projection_formats_only_with_config() -> std::io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    assert!(!candidate(root));
    let invalid = root.join("invalid");
    fs::create_dir_all(invalid.join("config.json"))?;
    fs::write(invalid.join("mtp_fc_weight.q4"), [])?;
    assert!(!candidate(&invalid));
    fs::write(root.join("config.json"), "{}")?;
    assert!(!candidate(root));
    for name in ["mtp_fc_weight.q4", "mtp_fc_weight.f16"] {
        let dir = root.join(name);
        fs::create_dir(&dir)?;
        assert!(!candidate(root));
        fs::write(dir.join(name), [])?;
        assert!(!candidate(&dir));
        fs::write(dir.join("config.json"), "{}")?;
        assert!(candidate(&dir));
    }
    Ok(())
}

#[test]
fn mixed_siblings_reach_the_loaders_compatibility_check() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    for name in ["config.json", "mtp_fc_weight.q4", "mtp_fc_weight.f16"] {
        fs::write(dir.path().join(name), [])?;
    }
    assert!(candidate(dir.path()));
    Ok(())
}

#[test]
fn a_loaded_head_and_its_actual_tap_are_both_required() {
    assert_eq!(active_tap(false, Some(1)), None);
    assert_eq!(active_tap(true, None::<u8>), None);
    for tap in [0, 1] {
        assert_eq!(active_tap(true, Some(tap)), Some(tap));
    }
}
