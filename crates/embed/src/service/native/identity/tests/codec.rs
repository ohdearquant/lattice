use super::*;

#[test]
fn independent_expected_ids_cover_each_codec_component() {
    let mut descriptor = EmbeddingSpaceDescriptor {
        mode: IdentityMode::Full,
        output_revision: "r1".into(),
        producer_family: "bert".into(),
        artifacts: vec![
            Artifact {
                role: ArtifactRole::Safetensors,
                logical_identifier: "w".into(),
                file_size: 64,
                recipe_digest: [0x33; 32],
            },
            Artifact {
                role: ArtifactRole::Config,
                logical_identifier: "c".into(),
                file_size: 3,
                recipe_digest: [0x11; 32],
            },
            Artifact {
                role: ArtifactRole::Tokenizer,
                logical_identifier: "t".into(),
                file_size: 5,
                recipe_digest: [0x22; 32],
            },
        ],
        policy: vec![
            PolicyEntry {
                key: "a".into(),
                value: PolicyValue::Boolean(true),
            },
            PolicyEntry {
                key: "b".into(),
                value: PolicyValue::Unsigned(0x0102030405060708),
            },
            PolicyEntry {
                key: "c".into(),
                value: PolicyValue::Signed(-2),
            },
            PolicyEntry {
                key: "d".into(),
                value: PolicyValue::String("é".into()),
            },
            PolicyEntry {
                key: "e".into(),
                value: PolicyValue::Bytes(vec![0, 255]),
            },
            PolicyEntry {
                key: "f".into(),
                value: PolicyValue::F32(-0.0),
            },
            PolicyEntry {
                key: "g".into(),
                value: PolicyValue::F64(1.5),
            },
        ],
    };
    let records = vec![
        (0, "c".into(), 3, [0x11; 32]),
        (1, "t".into(), 5, [0x22; 32]),
        (2, "w".into(), 64, [0x33; 32]),
    ];
    let values = vec![
        ("a".into(), vec![0, 1]),
        ("b".into(), vec![1, 8, 7, 6, 5, 4, 3, 2, 1]),
        ("c".into(), vec![2, 254, 255, 255, 255, 255, 255, 255, 255]),
        ("d".into(), vec![3, 2, 0, 0, 0, 195, 169]),
        ("e".into(), vec![4, 2, 0, 0, 0, 0, 255]),
        ("f".into(), vec![5, 0, 0, 0, 128]),
        ("g".into(), vec![6, 0, 0, 0, 0, 0, 0, 248, 63]),
    ];
    let expected = oracle(
        IdentityMode::Full,
        "r1",
        "bert",
        records.clone(),
        values.clone(),
    );
    assert_eq!(
        actual_id(&descriptor),
        expected_id(IdentityMode::Full, &expected)
    );
    for index in 0..3 {
        let mut changed = descriptor.clone();
        changed.artifacts[index].file_size += 1;
        let mut expected_records = records.clone();
        let role = changed.artifacts[index].role;
        let position = match role {
            ArtifactRole::Config => 0,
            ArtifactRole::Tokenizer => 1,
            ArtifactRole::Safetensors => 2,
            ArtifactRole::SafetensorsIndex => unreachable!("fixture has no sharded index"),
        };
        expected_records[position].2 += 1;
        assert_eq!(
            actual_id(&changed),
            expected_id(
                IdentityMode::Full,
                &oracle(
                    IdentityMode::Full,
                    "r1",
                    "bert",
                    expected_records,
                    values.clone()
                )
            )
        );
        let mut changed = descriptor.clone();
        changed.artifacts[index].recipe_digest[0] = 0x55;
        let mut expected_records = records.clone();
        expected_records[position].3[0] = 0x55;
        assert_eq!(
            actual_id(&changed),
            expected_id(
                IdentityMode::Full,
                &oracle(
                    IdentityMode::Full,
                    "r1",
                    "bert",
                    expected_records,
                    values.clone()
                )
            )
        );
        let mut changed = descriptor.clone();
        changed.artifacts[index].logical_identifier.push('x');
        let mut expected_records = records.clone();
        expected_records[position].1.push('x');
        assert_eq!(
            actual_id(&changed),
            expected_id(
                IdentityMode::Full,
                &oracle(
                    IdentityMode::Full,
                    "r1",
                    "bert",
                    expected_records,
                    values.clone()
                )
            )
        );
    }
    let alternatives = [
        PolicyValue::Boolean(false),
        PolicyValue::Unsigned(0x0102030405060709),
        PolicyValue::Signed(-3),
        PolicyValue::String("ê".into()),
        PolicyValue::Bytes(vec![0, 1]),
        PolicyValue::F32(0.0),
        PolicyValue::F64(-0.0),
    ];
    let alternate_bytes = [
        vec![0, 0],
        vec![1, 9, 7, 6, 5, 4, 3, 2, 1],
        vec![2, 253, 255, 255, 255, 255, 255, 255, 255],
        vec![3, 2, 0, 0, 0, 195, 170],
        vec![4, 2, 0, 0, 0, 0, 1],
        vec![5, 0, 0, 0, 0],
        vec![6, 0, 0, 0, 0, 0, 0, 0, 128],
    ];
    for (index, value) in alternatives.into_iter().enumerate() {
        let mut changed = descriptor.clone();
        changed.policy[index].value = value;
        let mut expected_values = values.clone();
        expected_values[index].1 = alternate_bytes[index].clone();
        assert_eq!(
            actual_id(&changed),
            expected_id(
                IdentityMode::Full,
                &oracle(
                    IdentityMode::Full,
                    "r1",
                    "bert",
                    records.clone(),
                    expected_values
                )
            )
        );
    }
    descriptor.mode = IdentityMode::Header;
    assert_eq!(
        actual_id(&descriptor),
        expected_id(
            IdentityMode::Header,
            &oracle(
                IdentityMode::Header,
                "r1",
                "bert",
                records.clone(),
                values.clone()
            )
        )
    );
    descriptor.output_revision = "r2".into();
    assert_eq!(
        actual_id(&descriptor),
        expected_id(
            IdentityMode::Header,
            &oracle(
                IdentityMode::Header,
                "r2",
                "bert",
                records.clone(),
                values.clone()
            )
        )
    );
    descriptor.producer_family = "Bert".into();
    assert_eq!(
        actual_id(&descriptor),
        expected_id(
            IdentityMode::Header,
            &oracle(IdentityMode::Header, "r2", "Bert", records, values)
        )
    );
}

#[test]
fn literal_canonical_golden_has_independent_expected_id() {
    let digest = |start: u8| std::array::from_fn(|index| start + index as u8);
    let descriptor = EmbeddingSpaceDescriptor {
        mode: IdentityMode::default(),
        output_revision: "r1".into(),
        producer_family: "bert".into(),
        artifacts: vec![
            Artifact {
                role: ArtifactRole::Safetensors,
                logical_identifier: "w".into(),
                file_size: 64,
                recipe_digest: digest(224),
            },
            Artifact {
                role: ArtifactRole::Tokenizer,
                logical_identifier: "b".into(),
                file_size: 5,
                recipe_digest: digest(192),
            },
            Artifact {
                role: ArtifactRole::Config,
                logical_identifier: "a".into(),
                file_size: 3,
                recipe_digest: digest(160),
            },
            Artifact {
                role: ArtifactRole::Safetensors,
                logical_identifier: "v".into(),
                file_size: 63,
                recipe_digest: digest(0),
            },
        ],
        policy: vec![
            PolicyEntry {
                key: "g".into(),
                value: PolicyValue::F64(1.5),
            },
            PolicyEntry {
                key: "c".into(),
                value: PolicyValue::Signed(-2),
            },
            PolicyEntry {
                key: "a".into(),
                value: PolicyValue::Boolean(true),
            },
            PolicyEntry {
                key: "f".into(),
                value: PolicyValue::F32(-0.0),
            },
            PolicyEntry {
                key: "d".into(),
                value: PolicyValue::String("é".into()),
            },
            PolicyEntry {
                key: "b".into(),
                value: PolicyValue::Unsigned(0x0102030405060708),
            },
            PolicyEntry {
                key: "e".into(),
                value: PolicyValue::Bytes(vec![0, 255]),
            },
        ],
    };
    // Literal stream is independent of the production framing, sorting and tag writers.
    let expected = b"LATTICE_EMBED_SPACE\0\x01\0\x01\x02\0\0\0r1\x04\0\0\0bert\x04\0\0\0\
\0\x01\0\0\0a\x03\0\0\0\0\0\0\0\xa0\xa1\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xab\xac\xad\xae\xaf\xb0\xb1\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xbb\xbc\xbd\xbe\xbf\
\x01\x01\0\0\0b\x05\0\0\0\0\0\0\0\xc0\xc1\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xcb\xcc\xcd\xce\xcf\xd0\xd1\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xdb\xdc\xdd\xde\xdf\
\x02\x01\0\0\0v\x3f\0\0\0\0\0\0\0\0\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f\
\x02\x01\0\0\0w\x40\0\0\0\0\0\0\0\xe0\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xeb\xec\xed\xee\xef\xf0\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xfb\xfc\xfd\xfe\xff\
\x07\0\0\0\x01\0\0\0a\0\x01\x01\0\0\0b\x01\x08\x07\x06\x05\x04\x03\x02\x01\
\x01\0\0\0c\x02\xfe\xff\xff\xff\xff\xff\xff\xff\x01\0\0\0d\x03\x02\0\0\0\xc3\xa9\
\x01\0\0\0e\x04\x02\0\0\0\0\xff\x01\0\0\0f\x05\0\0\0\x80\x01\0\0\0g\x06\0\0\0\0\0\0\xf8\x3f";
    assert_eq!(descriptor.canonical_bytes().unwrap(), expected);
    assert_eq!(
        actual_id(&descriptor),
        expected_id(IdentityMode::Full, expected)
    );
    let mut header = descriptor.clone();
    header.mode = IdentityMode::Header;
    let mut header_expected = expected.to_vec();
    const MODE_OFFSET: usize = b"LATTICE_EMBED_SPACE\0\x01\0".len();
    assert_eq!(header_expected[MODE_OFFSET], 1);
    header_expected[MODE_OFFSET] = 0;
    assert_eq!(header.canonical_bytes().unwrap(), header_expected);
    assert_eq!(
        actual_id(&header),
        expected_id(IdentityMode::Header, &header_expected)
    );
    let mut revision = descriptor.clone();
    revision.output_revision = "r2".into();
    let mut revision_expected = expected.to_vec();
    const REVISION_END: usize = MODE_OFFSET + 1 + size_of::<u32>() + b"r1".len();
    assert_eq!(revision_expected[REVISION_END - 1], b'1');
    revision_expected[REVISION_END - 1] = b'2';
    assert_eq!(revision.canonical_bytes().unwrap(), revision_expected);
    assert_eq!(
        actual_id(&revision),
        expected_id(IdentityMode::Full, &revision_expected)
    );
}
