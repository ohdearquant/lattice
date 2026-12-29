//! Text and integer forms of the instants in this crate's records.
//!
//! Serialized records carry RFC 3339 text in UTC ending in `Z`, with the shortest of 0, 3, 6 or 9
//! fractional digits that is exact. Any offset is accepted when reading.

use serde::{Deserialize, Deserializer, Serializer, de::Error};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) fn serialize<S: Serializer>(
    instant: &SystemTime,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&to_text(*instant))
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<SystemTime, D::Error> {
    let text = String::deserialize(deserializer)?;
    from_text(&text).ok_or_else(|| D::Error::custom(format!("not an RFC 3339 instant: {text:?}")))
}

/// The same text for a field that may be absent.
pub(crate) mod optional {
    use super::{Deserialize, Deserializer, Error, Serializer, SystemTime, from_text, to_text};

    pub(crate) fn serialize<S: Serializer>(
        instant: &Option<SystemTime>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match instant {
            Some(instant) => serializer.serialize_some(&to_text(*instant)),
            None => serializer.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<SystemTime>, D::Error> {
        Option::<String>::deserialize(deserializer)?
            .map(|text| {
                from_text(&text)
                    .ok_or_else(|| D::Error::custom(format!("not an RFC 3339 instant: {text:?}")))
            })
            .transpose()
    }
}

/// Whole microseconds since the Unix epoch, rounded down.
#[cfg(feature = "sqlite")]
pub(crate) fn unix_micros(instant: SystemTime) -> i64 {
    let nanos = match instant.duration_since(UNIX_EPOCH) {
        Ok(after) => after.as_nanos() as i128,
        Err(before) => -(before.duration().as_nanos() as i128),
    };
    nanos
        .div_euclid(1_000)
        .clamp(i64::MIN.into(), i64::MAX.into()) as i64
}

fn to_text(instant: SystemTime) -> String {
    let mut text = lattice_inference_core::rfc3339_utc(instant);
    text.truncate(text.len() - "+00:00".len());
    text.push('Z');
    text
}

/// Fraction digits past the ninth are dropped, and second 60 is the start of the next minute.
fn from_text(text: &str) -> Option<SystemTime> {
    let mut rest = Rest(text.as_bytes());

    let sign = rest.one_of(b"+-");
    let year_digits = if sign.is_some() { rest.digits() } else { 4 };
    if !(4..=6).contains(&year_digits) {
        return None;
    }
    let year = rest.number(year_digits)?;
    let year = if sign == Some(b'-') { -year } else { year };
    rest.one_of(b"-")?;
    let month = rest.number(2)?;
    rest.one_of(b"-")?;
    let day = rest.number(2)?;
    rest.one_of(b"Tt ")?;
    let hour = rest.number(2)?;
    rest.one_of(b":")?;
    let minute = rest.number(2)?;
    rest.one_of(b":")?;
    let second = rest.number(2)?;
    let mut nanos = 0;
    if rest.one_of(b".").is_some() {
        let digits = rest.digits();
        if digits == 0 {
            return None;
        }
        for place in 0..digits {
            let digit = rest.number(1)?;
            if place < 9 {
                nanos = nanos * 10 + digit;
            }
        }
        for _ in digits..9 {
            nanos *= 10;
        }
    }
    let offset = match rest.one_of(b"Zz+-")? {
        b'Z' | b'z' => 0,
        sign => {
            let hours = rest.number(2)?;
            rest.one_of(b":")?;
            let minutes = rest.number(2)?;
            if hours > 23 || minutes > 59 {
                return None;
            }
            let seconds = (hours * 60 + minutes) * 60;
            if sign == b'-' { -seconds } else { seconds }
        }
    };

    let leap_year = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let month_days = match month {
        2 => 28 + i64::from(leap_year),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    if !rest.0.is_empty()
        || !(1..=month_days).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }

    // Counting years from March puts the leap day last.
    let march_year = year - i64::from(month <= 2);
    let year_of_era = march_year.rem_euclid(400);
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let day_of_era = 365 * year_of_era + year_of_era / 4 - year_of_era / 100 + day_of_year;
    let days = march_year.div_euclid(400) * 146_097 + day_of_era - 719_468;
    let seconds = ((days * 24 + hour) * 60 + minute) * 60 + second - offset;

    let distance = Duration::from_secs(seconds.unsigned_abs());
    let whole = if seconds < 0 {
        UNIX_EPOCH.checked_sub(distance)?
    } else {
        UNIX_EPOCH.checked_add(distance)?
    };
    whole.checked_add(Duration::from_nanos(nanos.unsigned_abs()))
}

struct Rest<'a>(&'a [u8]);

impl Rest<'_> {
    fn digits(&self) -> usize {
        self.0
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count()
    }

    fn number(&mut self, digits: usize) -> Option<i64> {
        let (head, tail) = self.0.split_at_checked(digits)?;
        if !head.iter().all(u8::is_ascii_digit) {
            return None;
        }
        self.0 = tail;
        Some(
            head.iter()
                .fold(0, |number, digit| number * 10 + i64::from(digit - b'0')),
        )
    }

    fn one_of(&mut self, allowed: &[u8]) -> Option<u8> {
        let (first, tail) = self.0.split_first()?;
        if !allowed.contains(first) {
            return None;
        }
        self.0 = tail;
        Some(*first)
    }
}

#[cfg(test)]
mod tests;
