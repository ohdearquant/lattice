use std::time::{SystemTime, UNIX_EPOCH};

/// Formats an instant as RFC 3339 in UTC: a `+00:00` offset and the shortest of 0, 3, 6 or 9
/// fractional digits that is exact. Years outside `0..=9999` carry a sign.
///
/// Published provenance hashes in `lattice-embed` cover this text, so any change to it changes them.
#[doc(hidden)]
pub fn rfc3339_utc(instant: SystemTime) -> String {
    const SECONDS_PER_DAY: i128 = 86_400;
    const DAYS_PER_ERA: i128 = 146_097;
    // Days from 0000-03-01 to 1970-01-01. Counting years from March puts the leap day last.
    const EPOCH_FROM_MARCH_YEAR_ZERO: i128 = 719_468;

    let (seconds, nanos) = match instant.duration_since(UNIX_EPOCH) {
        Ok(after) => (i128::from(after.as_secs()), after.subsec_nanos()),
        Err(error) => {
            let before = error.duration();
            let seconds = -i128::from(before.as_secs());
            match before.subsec_nanos() {
                0 => (seconds, 0),
                nanos => (seconds - 1, 1_000_000_000 - nanos),
            }
        }
    };

    let days = seconds.div_euclid(SECONDS_PER_DAY) + EPOCH_FROM_MARCH_YEAR_ZERO;
    let second_of_day = seconds.rem_euclid(SECONDS_PER_DAY);
    let era = days.div_euclid(DAYS_PER_ERA);
    let day_of_era = days.rem_euclid(DAYS_PER_ERA);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    let year = era * 400 + year_of_era + i128::from(month <= 2);

    let year = if (0..=9999).contains(&year) {
        format!("{year:04}")
    } else {
        format!("{year:+05}")
    };
    let fraction = if nanos == 0 {
        String::new()
    } else if nanos % 1_000_000 == 0 {
        format!(".{:03}", nanos / 1_000_000)
    } else if nanos % 1_000 == 0 {
        format!(".{:06}", nanos / 1_000)
    } else {
        format!(".{nanos:09}")
    };
    let hour = second_of_day / 3_600;
    let minute = second_of_day / 60 % 60;
    let second = second_of_day % 60;
    format!("{year}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{fraction}+00:00")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// The expected strings are the output of chrono 0.4.45 `DateTime<Utc>::to_rfc3339`, the
    /// format that already published provenance hashes were computed over.
    #[test]
    fn rfc3339_utc_matches_chrono_output() {
        for (seconds, nanos, expected) in [
            (0_i64, 0_u32, "1970-01-01T00:00:00+00:00"),
            (951_782_400, 0, "2000-02-29T00:00:00+00:00"),
            (1_709_210_096, 0, "2024-02-29T12:34:56+00:00"),
            (
                1_704_067_199,
                999_999_999,
                "2023-12-31T23:59:59.999999999+00:00",
            ),
            (1_704_067_200, 0, "2024-01-01T00:00:00+00:00"),
            (1_700_000_000, 0, "2023-11-14T22:13:20+00:00"),
            (1_700_000_000, 120_000_000, "2023-11-14T22:13:20.120+00:00"),
            (1_700_000_000, 1_000_000, "2023-11-14T22:13:20.001+00:00"),
            (
                1_700_000_000,
                123_456_000,
                "2023-11-14T22:13:20.123456+00:00",
            ),
            (1_700_000_000, 1_000, "2023-11-14T22:13:20.000001+00:00"),
            (
                1_700_000_000,
                123_456_789,
                "2023-11-14T22:13:20.123456789+00:00",
            ),
            (1_700_000_000, 1, "2023-11-14T22:13:20.000000001+00:00"),
            (1_700_000_000, 100, "2023-11-14T22:13:20.000000100+00:00"),
            (4_107_542_399, 0, "2100-02-28T23:59:59+00:00"),
            (4_107_542_400, 0, "2100-03-01T00:00:00+00:00"),
            (5_694_710_399, 500_000_000, "2150-06-16T23:59:59.500+00:00"),
            (253_402_300_799, 0, "9999-12-31T23:59:59+00:00"),
            (253_402_300_800, 0, "+10000-01-01T00:00:00+00:00"),
            (-1, 999_999_999, "1969-12-31T23:59:59.999999999+00:00"),
            (-86_400, 0, "1969-12-31T00:00:00+00:00"),
            (-62_167_219_201, 0, "-0001-12-31T23:59:59+00:00"),
        ] {
            let whole = Duration::from_secs(seconds.unsigned_abs());
            let instant = if seconds < 0 {
                UNIX_EPOCH - whole
            } else {
                UNIX_EPOCH + whole
            } + Duration::from_nanos(u64::from(nanos));
            assert_eq!(rfc3339_utc(instant), expected, "{seconds}s {nanos}ns");
        }
    }
}
