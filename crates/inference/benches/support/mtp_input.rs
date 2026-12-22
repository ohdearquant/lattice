use std::{ffi::OsStr, path::Path};

pub(super) fn candidate(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && (dir.join("mtp_fc_weight.q4").is_file() || dir.join("mtp_fc_weight.f16").is_file())
}

pub(super) fn active_tap<T>(has_mtp: bool, tap: Option<T>) -> Option<T> {
    tap.filter(|_| has_mtp)
}

pub(super) fn arms(value: Option<&OsStr>) -> Option<&'static [bool]> {
    match value {
        None => Some(&[false, true]),
        Some(v) if v == "baseline" => Some(&[false]),
        Some(v) if v == "mtp" => Some(&[true]),
        _ => None,
    }
}

pub(super) fn rss_bytes(output: &[u8]) -> Option<u64> {
    std::str::from_utf8(output)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

pub(super) fn usable_request(prompt: usize, generated: usize, limit: usize) -> bool {
    prompt > 0 && (2..=limit).contains(&generated)
}
