use super::*;
use crate::SafetensorsFile;
// The expected digests come from sha2 0.10, the version the rest of the
// workspace hashes with, so these tests compare the two implementations.
use sha2::{Digest, Sha256};

#[test]
fn consumed_digest_matches_sha2_0_10_and_the_fips_180_2_vector() {
    let abc = ConsumedBytes::capture(b"abc", "abc", &mut |_| {}).digest();
    assert_eq!(
        abc,
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ]
    );
    // Lengths on both sides of the one-block and two-block padding boundaries,
    // and one long enough to run many blocks through the compression function.
    for len in [0usize, 1, 55, 56, 63, 64, 65, 119, 120, 1_048_579] {
        let input: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8)
            .collect();
        let expected: [u8; 32] = Sha256::digest(&input).into();
        assert_eq!(
            ConsumedBytes::capture(&input, "input", &mut |_| {}).digest(),
            expected,
            "length {len}"
        );
    }
}

#[test]
fn successful_open_reports_same_header_size_and_digest_path() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let header = b"{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    let mut original = (header.len() as u64).to_le_bytes().to_vec();
    original.extend_from_slice(header);
    original.extend_from_slice(&1f32.to_le_bytes());
    std::fs::write(&path, &original).unwrap();
    for mode in [WeightDigestMode::Full, WeightDigestMode::Header] {
        let mut requests = Vec::new();
        let (parsed, report) =
            SafetensorsFile::open_with_report(&path, "weight", mode, &mut |request| {
                requests.push(request)
            })
            .unwrap();
        assert_eq!(parsed.tensor_shape("x"), Some(&[1][..]));
        assert_eq!(report.header_len(), header.len() as u64);
        assert_eq!(report.header_bytes(), header);
        assert_eq!(report.file_size(), original.len() as u64);
        let mut recipe = (header.len() as u64).to_le_bytes().to_vec();
        recipe.extend_from_slice(header);
        let content: [u8; 32] = Sha256::digest(&original).into();
        if mode == WeightDigestMode::Full {
            recipe.extend_from_slice(&content);
        }
        assert_eq!(
            report.recipe_digest(),
            <[u8; 32]>::from(Sha256::digest(&recipe))
        );
        assert_eq!(
            report.content_digest(),
            (mode == WeightDigestMode::Full).then_some(content)
        );
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.kind == DigestKind::SafetensorsContent)
                .count(),
            usize::from(mode == WeightDigestMode::Full)
        );
        assert!(
            requests
                .iter()
                .filter(|r| r.kind == DigestKind::SafetensorsContent)
                .all(|r| r.bytes == original.len() as u64)
        );
        assert_eq!(requests.last().unwrap().bytes, recipe.len() as u64);
    }
}

#[test]
fn malformed_open_emits_no_successful_digest_requests() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    std::fs::write(&path, b"bad").unwrap();
    let mut requests = Vec::new();
    assert!(
        SafetensorsFile::open_with_report(&path, "weight", WeightDigestMode::Full, &mut |r| {
            requests.push(r)
        })
        .is_err()
    );
    assert!(requests.is_empty());
}

#[cfg(unix)]
#[test]
fn full_report_uses_open_file_even_if_path_is_replaced() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let old_path = temp.path().join("original.safetensors");
    let header = b"{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    let mut original = (header.len() as u64).to_le_bytes().to_vec();
    original.extend_from_slice(header);
    original.extend_from_slice(&1f32.to_le_bytes());
    let mut replacement = original.clone();
    let payload_offset = 8 + header.len();
    replacement[payload_offset..].copy_from_slice(&2f32.to_le_bytes());
    std::fs::write(&path, &original).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    std::fs::rename(&path, old_path).unwrap();
    std::fs::write(&path, &replacement).unwrap();
    let (parsed, report) = crate::__internal::safetensors_from_open_file_with_full_report(
        file,
        &path,
        "weight",
        &mut |_| {},
    )
    .unwrap();
    let expected: [u8; 32] = Sha256::digest(&original).into();
    assert_eq!(report.content_digest(), Some(expected));
    assert_eq!(parsed.get_f32_tensor("x").unwrap().0, &[1.0]);
}
