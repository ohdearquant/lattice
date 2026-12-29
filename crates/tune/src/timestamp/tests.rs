use super::*;
use crate::data::ExampleMetadata;
use crate::registry::{ModelStatus, RegisteredModel};

fn at(seconds: i64, nanos: u32) -> SystemTime {
    let whole = Duration::from_secs(seconds.unsigned_abs());
    let base = if seconds < 0 {
        UNIX_EPOCH - whole
    } else {
        UNIX_EPOCH + whole
    };
    base + Duration::from_nanos(u64::from(nanos))
}

#[test]
fn text_round_trips_exactly() {
    for (seconds, nanos, text) in [
        (0, 0, "1970-01-01T00:00:00Z"),
        (1_709_210_096, 0, "2024-02-29T12:34:56Z"),
        (1_700_000_000, 120_000_000, "2023-11-14T22:13:20.120Z"),
        (1_700_000_000, 123_456_000, "2023-11-14T22:13:20.123456Z"),
        (1_700_000_000, 1, "2023-11-14T22:13:20.000000001Z"),
        (4_107_542_400, 0, "2100-03-01T00:00:00Z"),
        (253_402_300_800, 0, "+10000-01-01T00:00:00Z"),
        (-1, 999_999_999, "1969-12-31T23:59:59.999999999Z"),
        (-62_167_219_201, 0, "-0001-12-31T23:59:59Z"),
    ] {
        assert_eq!(to_text(at(seconds, nanos)), text);
        assert_eq!(from_text(text), Some(at(seconds, nanos)), "{text}");
    }
}

#[test]
fn reading_accepts_offsets_long_fractions_and_a_leap_second() {
    for (text, seconds, nanos) in [
        ("2023-11-14T22:13:20+00:00", 1_700_000_000, 0),
        ("2023-11-15T03:43:20+05:30", 1_700_000_000, 0),
        ("2023-11-14t17:13:20.5-05:00", 1_700_000_000, 500_000_000),
        ("2023-11-14 22:13:20z", 1_700_000_000, 0),
        (
            "2023-11-14T22:13:20.1234567899Z",
            1_700_000_000,
            123_456_789,
        ),
        ("2016-12-31T23:59:60Z", 1_483_228_800, 0),
    ] {
        assert_eq!(from_text(text), Some(at(seconds, nanos)), "{text}");
    }
}

#[test]
fn reading_refuses_text_that_names_no_instant() {
    for text in [
        "",
        "2023-11-14",
        "2023-11-14T22:13:20",
        "2023-11-14T22:13Z",
        "2023-11-14T22:13:20.Z",
        "2023-11-14T22:13:20Z ",
        "2023-11-14T22:13:20+24:00",
        "2023-11-14T22:13:20+05:60",
        "2023-11-14T24:00:00Z",
        "2023-11-14T22:60:20Z",
        "2023-11-14T22:13:61Z",
        "2023-00-14T22:13:20Z",
        "2023-13-14T22:13:20Z",
        "2023-11-00T22:13:20Z",
        "2023-11-31T22:13:20Z",
        "2023-02-29T22:13:20Z",
        "1900-02-29T22:13:20Z",
        "+999-01-01T00:00:00Z",
        "+1000000-01-01T00:00:00Z",
        "２023-11-14T22:13:20Z",
    ] {
        assert_eq!(from_text(text), None, "{text}");
    }
}

#[cfg(feature = "sqlite")]
#[test]
fn microseconds_round_down_on_both_sides_of_the_epoch() {
    assert_eq!(
        unix_micros(at(1_700_000_000, 123_456_789)),
        1_700_000_000_123_456
    );
    assert_eq!(unix_micros(at(-1, 999_999_999)), -1);
    assert_eq!(unix_micros(at(-1, 0)), -1_000_000);
}

#[test]
fn records_keep_their_json_text() {
    let mut model = RegisteredModel::new("classifier", "1.0.0");
    model.registered_at = at(1_700_000_000, 123_456_789);
    model.updated_at = at(1_709_210_096, 0);
    let json = serde_json::to_value(&model).unwrap();
    assert_eq!(json["registered_at"], "2023-11-14T22:13:20.123456789Z");
    assert_eq!(json["updated_at"], "2024-02-29T12:34:56Z");
    let read: RegisteredModel = serde_json::from_value(json).unwrap();
    assert_eq!(read.registered_at, model.registered_at);
    assert_eq!(read.updated_at, model.updated_at);
    assert_eq!(read.status, ModelStatus::Pending);

    let metadata = ExampleMetadata::default().timestamp(at(1_700_000_000, 0));
    let json = serde_json::to_value(&metadata).unwrap();
    assert_eq!(json["timestamp"], "2023-11-14T22:13:20Z");
    assert!(json["labeled_at"].is_null());
    let read: ExampleMetadata = serde_json::from_value(json).unwrap();
    assert_eq!(read.timestamp, metadata.timestamp);
    assert_eq!(read.labeled_at, None);

    let absent: ExampleMetadata = serde_json::from_str("{}").unwrap();
    assert_eq!((absent.timestamp, absent.labeled_at), (None, None));
    assert!(serde_json::from_str::<ExampleMetadata>(r#"{"timestamp":"yesterday"}"#).is_err());
}
