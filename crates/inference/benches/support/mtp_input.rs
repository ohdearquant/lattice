use std::path::Path;

pub(super) fn candidate(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && (dir.join("mtp_fc_weight.q4").is_file() || dir.join("mtp_fc_weight.f16").is_file())
}

pub(super) fn active_tap<T>(has_mtp: bool, tap: Option<T>) -> Option<T> {
    tap.filter(|_| has_mtp)
}
