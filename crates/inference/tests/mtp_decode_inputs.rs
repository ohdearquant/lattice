#[path = "../benches/support/mtp_input.rs"]
mod mtp_input;

use mtp_input::{active_tap, arms, candidate, rss_bytes, usable_request};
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

#[test]
fn separate_processes_can_select_one_arm_without_a_silent_fallback() {
    assert_eq!(arms(None), Some(&[false, true][..]));
    assert_eq!(arms(Some("baseline".as_ref())), Some(&[false][..]));
    assert_eq!(arms(Some("mtp".as_ref())), Some(&[true][..]));
    for bad in ["", "MTP", "both"] {
        assert_eq!(arms(Some(bad.as_ref())), None);
    }
}

#[test]
fn rss_is_one_checked_kib_value() {
    assert_eq!(rss_bytes(b"  1234\n"), Some(1234 * 1024));
    for bad in ["", "error", "-1", "5\n6", "18014398509481984"] {
        assert_eq!(rss_bytes(bad.as_bytes()), None);
    }
    assert_eq!(rss_bytes(&[0xff]), None);
}

#[test]
fn a_first_token_stop_cannot_time_a_speculative_round() {
    assert!(!usable_request(0, 32, 32));
    for count in [0, 1, 33] {
        assert!(!usable_request(10, count, 32));
    }
    for count in [2, 31, 32] {
        assert!(usable_request(10, count, 32));
    }
}
