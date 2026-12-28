use super::*;

fn spec() -> ShardSpec {
    ShardSpec {
        vocab_size: 9,
        eos_id: 2,
        controls: vec![0, 1, 2, 3],
        tokenizer_sha256: [0; 32],
    }
}

/// Controls have no bytes; 4 = "h", 5 = the first byte of "é", 6 = its second byte
/// then "llo", 7 = "he", 8 has no bytes.
fn vocab() -> Vec<Vec<u8>> {
    vec![
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        b"h".to_vec(),
        vec![0xc3],
        vec![0xa9, b'l', b'l', b'o'],
        b"he".to_vec(),
        Vec::new(),
    ]
}

const TEXT: &str = "h\u{e9}llo";

#[test]
fn ends_count_bytes_and_may_split_a_scalar() {
    assert_eq!(
        byte_ends(TEXT, &[4, 5, 6], &vocab(), &spec()),
        Ok(vec![1, 2, 6, 6])
    );
}

#[test]
fn an_encoding_that_does_not_spell_the_text_is_refused() {
    let (v, s) = (vocab(), spec());
    assert_eq!(byte_ends(TEXT, &[], &v, &s), Err(EncodeError::Empty));
    assert_eq!(
        byte_ends(TEXT, &[4, 2, 6], &v, &s),
        Err(EncodeError::NotOrdinary { position: 1, id: 2 })
    );
    assert_eq!(
        byte_ends(TEXT, &[4, 9], &v, &s),
        Err(EncodeError::NotOrdinary { position: 1, id: 9 })
    );
    assert_eq!(
        byte_ends(TEXT, &[4, 8], &v, &s),
        Err(EncodeError::NoBytes { id: 8 })
    );
    assert_eq!(
        byte_ends(TEXT, &[7, 6], &v, &s),
        Err(EncodeError::Mismatch { at: 0 })
    );
    assert_eq!(
        byte_ends(TEXT, &[4, 5], &v, &s),
        Err(EncodeError::Short {
            got: 2,
            expected: 6
        })
    );
    assert_eq!(
        byte_ends("h", &[4, 5], &v, &s),
        Err(EncodeError::Mismatch { at: 1 })
    );
}

#[test]
fn stored_ends_are_checked_against_the_ids() {
    let (v, s) = (vocab(), spec());
    let ids = [4, 5, 6, 2];
    assert_eq!(check_byte_ends(&ids, &[1, 2, 6, 6], 6, &v, &s), Ok(()));
    assert_eq!(
        check_byte_ends(&ids, &[1, 3, 6, 6], 6, &v, &s),
        Err(EncodeError::BadEnds(
            "an end is not the sum of the token lengths"
        ))
    );
    assert_eq!(
        check_byte_ends(&ids, &[1, 2, 6, 7], 6, &v, &s),
        Err(EncodeError::BadEnds(
            "the end-of-text end does not repeat the last end"
        ))
    );
    assert_eq!(
        check_byte_ends(&ids, &[1, 2, 6, 6], 7, &v, &s),
        Err(EncodeError::BadEnds("the last end is not the text length"))
    );
    assert_eq!(
        check_byte_ends(&ids, &[1, 2, 6], 6, &v, &s),
        Err(EncodeError::BadEnds("there is not one end per id"))
    );
    assert_eq!(
        check_byte_ends(&[4, 5, 6], &[1, 2, 6], 6, &v, &s),
        Err(EncodeError::BadEnds(
            "the document does not end with the end-of-text id"
        ))
    );
    assert_eq!(
        check_byte_ends(&[2], &[0], 0, &v, &s),
        Err(EncodeError::Empty)
    );
}

#[test]
fn the_sidecar_round_trips_and_checks_its_length() {
    let first = [1u64, 2, 6, 6];
    let second = [2u64, 2];
    let bytes = write_sidecar([&first[..], &second[..]]);
    assert_eq!(bytes.len(), 48);
    assert_eq!(&bytes[8..16], &2u64.to_le_bytes());
    assert_eq!(read_sidecar(&bytes, 6), Ok(vec![1, 2, 6, 6, 2, 2]));
    assert_eq!(
        read_sidecar(&bytes, 5),
        Err(EncodeError::SidecarLength {
            expected: 40,
            found: 48
        })
    );
    assert_eq!(
        read_sidecar(&bytes[..47], 6),
        Err(EncodeError::SidecarLength {
            expected: 48,
            found: 47
        })
    );
}

#[test]
fn documents_fill_a_shard_up_to_the_cap() {
    assert_eq!(Packer::new(0).err(), Some(EncodeError::ZeroCap));
    let mut packer = Packer::new(10).expect("cap");
    let shards: Vec<u64> = [3, 3, 1, 2, 20, 1]
        .into_iter()
        .map(|ids| packer.place(ids).expect("place"))
        .collect();
    // 4 + 4 + 2 = 10 fits exactly; 3 more starts shard 1; the 21-token document
    // gets shard 2 alone and the next document starts shard 3.
    assert_eq!(shards, vec![0, 0, 0, 1, 2, 3]);
}

#[test]
fn a_document_with_no_ordinary_ids_is_refused_without_using_space() {
    let mut packer = Packer::new(5).expect("cap");
    assert_eq!(packer.place(0), Err(EncodeError::Empty));
    assert_eq!(packer.place(2), Ok(0));
    assert_eq!(packer.place(0), Err(EncodeError::Empty));
    // 3 + 2 = 5 fits only if the refused document took nothing.
    assert_eq!(packer.place(1), Ok(0));
}

#[test]
fn an_oversized_first_document_gets_its_own_shard() {
    let mut packer = Packer::new(4).expect("cap");
    assert_eq!(packer.place(9), Ok(0));
    assert_eq!(packer.place(1), Ok(1));
    assert_eq!(packer.place(u64::MAX), Err(EncodeError::Overflow));
}

#[test]
fn a_document_whose_sum_overflows_a_full_shard_starts_the_next_shard() {
    let mut packer = Packer::new(u64::MAX).expect("cap");
    assert_eq!(packer.place(u64::MAX - 1), Ok(0));
    assert_eq!(packer.place(1), Ok(1));
    assert_eq!(packer.place(3), Ok(1));
}

#[test]
fn finished_documents_are_released_in_ordinal_order() {
    let mut queue = Reorder::new(2);
    assert_eq!(queue.push(2, "c"), Ok(vec![]));
    assert_eq!(queue.push(1, "b"), Ok(vec![]));
    assert_eq!(
        queue.push(3, "d"),
        Err(Refused {
            error: EncodeError::QueueFull(2),
            item: "d"
        })
    );
    assert_eq!(queue.push(0, "a"), Ok(vec!["a", "b", "c"]));
    assert_eq!(queue.next_ordinal(), 3);
    assert_eq!(
        queue.push(1, "again"),
        Err(Refused {
            error: EncodeError::DuplicateOrdinal(1),
            item: "again"
        })
    );
    assert_eq!(queue.push(4, "e"), Ok(vec![]));
    assert_eq!(
        queue.push(4, "e2"),
        Err(Refused {
            error: EncodeError::DuplicateOrdinal(4),
            item: "e2"
        })
    );
    assert_eq!(queue.waiting(), 1);
    assert_eq!(queue.push(3, "d"), Ok(vec!["d", "e"]));
}

#[test]
fn a_document_refused_by_a_full_queue_comes_back_and_lands_when_handed_in_again() {
    let mut queue = Reorder::new(1);
    assert_eq!(queue.push(2, String::from("c")), Ok(vec![]));
    let refused = queue
        .push(1, String::from("b"))
        .expect_err("the queue is full");
    assert_eq!(refused.error, EncodeError::QueueFull(1));
    assert_eq!(refused.item, "b");
    assert_eq!(queue.waiting(), 1);
    assert_eq!(
        queue.push(0, String::from("a")),
        Ok(vec![String::from("a")])
    );
    assert_eq!(
        queue.push(1, refused.item),
        Ok(vec![String::from("b"), String::from("c")])
    );
    assert_eq!(queue.waiting(), 0);
}

#[test]
fn the_last_ordinal_is_refused_with_its_item() {
    let mut queue = Reorder::new(4);
    assert_eq!(
        queue.push(u64::MAX, 7u8),
        Err(Refused {
            error: EncodeError::Overflow,
            item: 7
        })
    );
    assert_eq!(queue.waiting(), 0);
    assert_eq!(queue.push(0, 1u8), Ok(vec![1]));
}

#[test]
fn reversed_completion_gives_the_same_shards_as_one_worker() {
    let lengths = [5u64, 2, 7, 1, 1, 9, 3, 4];
    let assign = |order: &[usize]| {
        let mut queue = Reorder::new(lengths.len());
        let mut packer = Packer::new(8).expect("cap");
        let mut out = Vec::new();
        for &ordinal in order {
            for ids in queue.push(ordinal as u64, lengths[ordinal]).expect("push") {
                out.push(packer.place(ids).expect("place"));
            }
        }
        out
    };
    let forward: Vec<usize> = (0..lengths.len()).collect();
    let reversed: Vec<usize> = forward.iter().rev().copied().collect();
    assert_eq!(assign(&forward), assign(&reversed));
    assert_eq!(assign(&forward), vec![0, 1, 2, 3, 3, 4, 5, 6]);
}
