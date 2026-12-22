use super::*;

fn doc<'a>(id: &'a str, links: &'a [&'a str], text: &'a str) -> Document<'a> {
    Document { id, links, text }
}

fn names(found: &Families) -> Vec<(&str, Vec<&str>)> {
    found
        .families
        .iter()
        .map(|family| {
            (
                family.name.as_str(),
                family.members.iter().map(String::as_str).collect(),
            )
        })
        .collect()
}

#[test]
fn exact_duplicates_keep_the_lowest_identifier() {
    let docs = [
        doc("b", &[], "one two three four five six"),
        doc("c", &[], "seven eight nine ten eleven"),
        doc("a", &[], "one two three four five six"),
        doc("d", &[], "one two three four five six"),
    ];
    let found = screen(&docs).expect("screen");
    assert_eq!(
        found.duplicates,
        vec![DuplicateSet {
            kept: "a".to_owned(),
            dropped: vec!["b".to_owned(), "d".to_owned()],
        }]
    );
    assert!(found.near.is_empty());
    assert!(found.short.is_empty());
}

#[test]
fn a_near_copy_is_flagged_at_four_fifths_of_the_smaller_set() {
    let docs = [
        doc("base", &[], "a b c d e f g h i"),
        doc("four", &[], "A B C D E F G H x"),
        doc("three", &[], "a b c d e f g x y"),
        doc("tabs", &[], "a\tb\nc  d e\r\nf g h i extra"),
    ];
    let found = screen(&docs).expect("screen");
    let pairs: Vec<(&str, &str, u64, u64)> = found
        .near
        .iter()
        .map(|pair| {
            (
                pair.first.as_str(),
                pair.second.as_str(),
                pair.shared,
                pair.smaller,
            )
        })
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("base", "four", 4, 5),
            ("base", "tabs", 5, 5),
            ("four", "tabs", 4, 5),
        ]
    );
}

#[test]
fn common_sequences_alone_need_no_pair_verification() {
    let short = (0..1415).map(|i| format!("a b c d e {i}"));
    // Five unique sequences and fifteen common ones. All five prefix slots are unique.
    let long =
        (0..512).map(|i| format!("{i} {i} {i} {i} {i} a b c d e f g h i j k l m n o p q r s"));
    for texts in [short.collect::<Vec<_>>(), long.collect()] {
        let docs: Vec<_> = texts.iter().map(|text| doc(text, &[], text)).collect();
        assert_eq!(screen_with_limit(&docs, 0), Ok(Screen::default()));
    }
}

#[test]
fn each_verified_pair_counts_once_even_across_multiple_prefix_hits() {
    let docs = [
        doc("a", &[], "a b c d e f g h i"),
        doc("b", &[], "A b c d e f g h i"),
        doc("c", &[], "a B c d e f g h i"),
    ];
    let found = screen_with_limit(&docs, 3).expect("three distinct pairs");
    assert_eq!(found.near.len(), 3);
    assert!(
        found
            .near
            .iter()
            .all(|pair| pair.shared == 5 && pair.smaller == 5)
    );
    assert_eq!(screen_with_limit(&docs, 2), Err(FamilyError::PairLimit));

    // Both sequences in a have two holders. Byte order probes a/b, which misses
    // the threshold. The other verification is c against the full set in a.
    let mixed = [
        doc("a", &[], "a b c d e f"),
        doc("b", &[], "a b c d e g"),
        doc("c", &[], "b c d e f"),
    ];
    assert_eq!(screen_with_limit(&mixed, 1), Err(FamilyError::PairLimit));
    let result = screen_with_limit(&mixed, 2).expect("one miss and one hit");
    assert_eq!(result.near.len(), 1);
    assert_eq!(result.near[0].second, "c");
}

#[test]
fn rare_prefix_matches_all_pairs() {
    let docs = [
        doc("a", &[], "a b c d e f g h i"),
        doc("b", &[], "a b c d e f g h x"),
        doc("c", &[], "A b c d e"),
        doc("d", &[], "a b c d e f"),
        doc("e", &[], "a b c d e f g"),
        doc("f", &[], "a b c d e f g h"),
        doc("g", &[], "a b c d e f g h i j"),
        doc("h", &[], "z a b c d e f g h i"),
        doc("i", &[], "x x x x x x x"),
        doc("j", &[], "x x x x x a b c d e"),
    ];
    let sets: Vec<BTreeSet<_>> = docs
        .iter()
        .map(|document| {
            document
                .text
                .split_ascii_whitespace()
                .collect::<Vec<_>>()
                .windows(5)
                .map(|w| w.join(" ").to_ascii_lowercase())
                .collect()
        })
        .collect();

    // Changing the other documents changes global frequencies and prefix order.
    for mask in 1..(1usize << docs.len()) {
        let ids: Vec<_> = (0..docs.len()).filter(|&i| mask & (1 << i) != 0).collect();
        let sample: Vec<_> = ids.iter().rev().map(|&i| docs[i]).collect();
        let mut expected = Vec::new();
        for (pos, &i) in ids.iter().enumerate() {
            for &j in &ids[pos + 1..] {
                let shared = sets[i].intersection(&sets[j]).count() as u64;
                let smaller = sets[i].len().min(sets[j].len()) as u64;
                if shared * 5 >= smaller * 4 {
                    expected.push(NearPair {
                        first: docs[i].id.to_owned(),
                        second: docs[j].id.to_owned(),
                        shared,
                        smaller,
                    });
                }
            }
        }
        assert_eq!(
            screen(&sample).expect("screen").near,
            expected,
            "mask {mask}"
        );
    }
}

#[test]
fn only_ascii_letters_are_folded_for_the_comparison() {
    let docs = [
        doc("plain", &[], "caf\u{e9} b c d e"),
        doc("upper", &[], "CAF\u{c9} B C D E"),
        doc("same", &[], "CAF\u{e9} B C D E"),
    ];
    let found = screen(&docs).expect("screen");
    let pairs: Vec<(&str, &str)> = found
        .near
        .iter()
        .map(|pair| (pair.first.as_str(), pair.second.as_str()))
        .collect();
    assert_eq!(pairs, vec![("plain", "same")]);
}

#[test]
fn a_text_shorter_than_one_sequence_is_listed_for_review() {
    let docs = [
        doc("four", &[], "a b c d"),
        doc("five", &[], "a b c d e"),
        doc("empty", &[], " \n"),
    ];
    let found = screen(&docs).expect("screen");
    assert_eq!(found.short, vec!["empty".to_owned(), "four".to_owned()]);
    assert!(found.near.is_empty());
}

const LINKED: [Document<'static>; 8] = [
    Document {
        id: "e1",
        links: &["author:x"],
        text: "one two three four five six",
    },
    Document {
        id: "e2",
        links: &["author:x", "series:s"],
        text: "seven eight nine ten eleven twelve",
    },
    Document {
        id: "e3",
        links: &["series:s"],
        text: "thirteen fourteen fifteen sixteen seventeen",
    },
    Document {
        id: "f1",
        links: &[],
        text: "a b c d e f g h i",
    },
    Document {
        id: "f2",
        links: &[],
        text: "a b c d e f g h x",
    },
    Document {
        id: "g1",
        links: &[],
        text: "unique words stand alone here now",
    },
    Document {
        id: "g2",
        links: &[],
        text: "unique words stand alone here now",
    },
    Document {
        id: "h1",
        links: &["edition:h"],
        text: "p q r s t u v",
    },
];

#[test]
fn links_duplicates_and_grouped_pairs_join_families() {
    let found = screen(&LINKED).expect("screen");
    assert_eq!(found.near.len(), 1);
    let grouped = families(
        &LINKED,
        &found,
        &[Review {
            first: "f2",
            second: "f1",
            exclude: None,
        }],
    )
    .expect("families");
    assert_eq!(
        names(&grouped),
        vec![
            ("e1", vec!["e1", "e2", "e3"]),
            ("f1", vec!["f1", "f2"]),
            ("g1", vec!["g1"]),
            ("h1", vec!["h1"]),
        ]
    );
    assert_eq!(grouped.excluded, vec!["g2".to_owned()]);

    let excluded = families(
        &LINKED,
        &found,
        &[Review {
            first: "f1",
            second: "f2",
            exclude: Some("f2"),
        }],
    )
    .expect("families");
    assert_eq!(
        names(&excluded),
        vec![
            ("e1", vec!["e1", "e2", "e3"]),
            ("f1", vec!["f1"]),
            ("g1", vec!["g1"]),
            ("h1", vec!["h1"]),
        ]
    );
    assert_eq!(excluded.excluded, vec!["f2".to_owned(), "g2".to_owned()]);
}

#[test]
fn every_flagged_pair_needs_exactly_one_kind_of_decision() {
    let found = screen(&LINKED).expect("screen");
    assert_eq!(
        families(&LINKED, &found, &[]),
        Err(FamilyError::Unreviewed("f1".to_owned(), "f2".to_owned()))
    );
    assert_eq!(
        families(
            &LINKED,
            &found,
            &[Review {
                first: "g1",
                second: "e1",
                exclude: None,
            }],
        ),
        Err(FamilyError::NotFlagged("e1".to_owned(), "g1".to_owned()))
    );
    assert_eq!(
        families(
            &LINKED,
            &found,
            &[Review {
                first: "f1",
                second: "f2",
                exclude: Some("e1"),
            }],
        ),
        Err(FamilyError::BadExclusion("e1".to_owned()))
    );
    assert_eq!(
        families(
            &LINKED,
            &found,
            &[
                Review {
                    first: "f1",
                    second: "f2",
                    exclude: Some("f1"),
                },
                Review {
                    first: "f2",
                    second: "f1",
                    exclude: Some("f2"),
                },
            ],
        ),
        Err(FamilyError::DuplicateReview(
            "f1".to_owned(),
            "f2".to_owned()
        ))
    );
    assert_eq!(
        families(
            &LINKED,
            &found,
            &[
                Review {
                    first: "f1",
                    second: "f2",
                    exclude: None,
                },
                Review {
                    first: "f1",
                    second: "f2",
                    exclude: None,
                },
            ],
        ),
        Err(FamilyError::DuplicateReview(
            "f1".to_owned(),
            "f2".to_owned()
        ))
    );
}

#[test]
fn the_result_does_not_depend_on_the_input_order() {
    let mut reversed = LINKED;
    reversed.reverse();
    let review = [Review {
        first: "f1",
        second: "f2",
        exclude: None,
    }];
    let forward = screen(&LINKED).expect("screen");
    let backward = screen(&reversed).expect("screen");
    assert_eq!(forward, backward);
    assert_eq!(
        families(&LINKED, &forward, &review),
        families(&reversed, &backward, &review)
    );
}

#[test]
fn identifiers_must_be_present_and_unique() {
    assert_eq!(screen(&[doc("", &[], "text")]), Err(FamilyError::EmptyId));
    assert_eq!(
        screen(&[doc("a", &[], "one"), doc("a", &[], "two")]),
        Err(FamilyError::DuplicateId("a".to_owned()))
    );
}

#[test]
fn a_shared_edition_across_splits_is_refused() {
    let docs = [
        doc("a", &["edition:1"], "one two three four five"),
        doc("b", &["edition:1"], "six seven eight nine ten"),
        doc("c", &[], "eleven twelve thirteen fourteen fifteen"),
    ];
    let found = screen(&docs).expect("screen");
    let grouped = families(&docs, &found, &[]).expect("families");
    let mut splits = BTreeMap::from([
        ("a", Split::Train),
        ("b", Split::Test),
        ("c", Split::Validation),
    ]);
    assert_eq!(
        check_split_table(&grouped, &splits, &[]),
        Err(FamilyError::CrossSplit {
            family: "a".to_owned(),
            first: "train",
            second: "test",
        })
    );
    splits.insert("b", Split::Train);
    assert_eq!(check_split_table(&grouped, &splits, &[]), Ok(()));
}

#[test]
fn an_exact_duplicate_bridging_two_families_joins_them() {
    let docs = [
        doc("w", &["author:p"], "alpha beta gamma delta epsilon"),
        doc("x", &["author:p"], "the same text in two places"),
        doc("y", &["author:q"], "the same text in two places"),
        doc("z", &["author:q"], "zeta eta theta iota kappa"),
    ];
    let found = screen(&docs).expect("screen");
    let grouped = families(&docs, &found, &[]).expect("families");
    assert_eq!(names(&grouped), vec![("w", vec!["w", "x", "z"])]);
    let splits = BTreeMap::from([("w", Split::Train), ("x", Split::Train), ("z", Split::Test)]);
    assert_eq!(
        check_split_table(&grouped, &splits, &[]),
        Err(FamilyError::CrossSplit {
            family: "w".to_owned(),
            first: "train",
            second: "test",
        })
    );
}

#[test]
fn the_split_table_covers_the_encoded_documents_and_nothing_else() {
    let found = screen(&LINKED).expect("screen");
    let review = [Review {
        first: "f1",
        second: "f2",
        exclude: None,
    }];
    let grouped = families(&LINKED, &found, &review).expect("families");
    let mut splits = BTreeMap::from([
        ("e1", Split::Train),
        ("e2", Split::Train),
        ("e3", Split::Train),
        ("f1", Split::Validation),
        ("f2", Split::Validation),
        ("g1", Split::Test),
        ("h1", Split::Train),
    ]);
    assert_eq!(check_split_table(&grouped, &splits, &[]), Ok(()));
    assert_eq!(
        check_split_table(&grouped, &splits, &["g1"]),
        Err(FamilyError::ProbedInTest("g1".to_owned()))
    );
    assert_eq!(check_split_table(&grouped, &splits, &["e2"]), Ok(()));
    splits.insert("g2", Split::Test);
    assert_eq!(
        check_split_table(&grouped, &splits, &[]),
        Err(FamilyError::NotAMember("g2".to_owned()))
    );
    splits.remove("g2");
    splits.remove("h1");
    assert_eq!(
        check_split_table(&grouped, &splits, &[]),
        Err(FamilyError::Unassigned("h1".to_owned()))
    );
}

#[test]
fn probing_an_excluded_copy_counts_against_the_family_it_stands_for() {
    let found = screen(&LINKED).expect("screen");
    let grouped = families(
        &LINKED,
        &found,
        &[Review {
            first: "f1",
            second: "f2",
            exclude: Some("f2"),
        }],
    )
    .expect("families");
    assert_eq!(
        grouped.ties,
        BTreeMap::from([
            ("f2".to_owned(), vec!["f1".to_owned()]),
            ("g2".to_owned(), vec!["g1".to_owned()]),
        ])
    );
    let splits = BTreeMap::from([
        ("e1", Split::Train),
        ("e2", Split::Train),
        ("e3", Split::Train),
        ("f1", Split::Test),
        ("g1", Split::Test),
        ("h1", Split::Train),
    ]);
    assert_eq!(check_split_table(&grouped, &splits, &["e1"]), Ok(()));
    assert_eq!(
        check_split_table(&grouped, &splits, &["g2"]),
        Err(FamilyError::ProbedInTest("g1".to_owned()))
    );
    assert_eq!(
        check_split_table(&grouped, &splits, &["f2"]),
        Err(FamilyError::ProbedInTest("f1".to_owned()))
    );
    assert_eq!(
        check_split_table(&grouped, &splits, &["nowhere"]),
        Err(FamilyError::UnknownDocument("nowhere".to_owned()))
    );
}

#[test]
fn a_dropped_duplicate_stands_for_what_its_kept_copy_was_excluded_against() {
    let text = "one two three four five six seven eight nine ten";
    let documents = [
        doc("a1", &[], text),
        doc("a2", &[], text),
        doc(
            "b1",
            &[],
            "one two three four five six seven eight nine eleven",
        ),
    ];
    let found = screen(&documents).expect("screen");
    assert_eq!(
        found.near.len(),
        1,
        "the kept copy and the near copy are flagged"
    );
    let grouped = families(
        &documents,
        &found,
        &[Review {
            first: "a1",
            second: "b1",
            exclude: Some("a1"),
        }],
    )
    .expect("families");
    assert_eq!(names(&grouped), vec![("b1", vec!["b1"])]);
    assert_eq!(grouped.excluded, vec!["a1".to_owned(), "a2".to_owned()]);
    assert_eq!(
        grouped.ties,
        BTreeMap::from([
            ("a1".to_owned(), vec!["b1".to_owned()]),
            ("a2".to_owned(), vec!["b1".to_owned()]),
        ])
    );
    let splits = BTreeMap::from([("b1", Split::Test)]);
    assert_eq!(
        check_split_table(&grouped, &splits, &["a2"]),
        Err(FamilyError::ProbedInTest("b1".to_owned()))
    );
}

#[test]
fn exclusions_must_leave_a_representative() {
    let docs = [
        doc("a", &["author"], "One two three four five"),
        doc("b", &[], "one Two three four five"),
        doc("c", &[], "one two Three four five"),
        doc("d", &["author"], "other text"),
    ];
    let mut reviews =
        [("a", "b", "a"), ("b", "c", "b"), ("a", "c", "c")].map(|(first, second, gone)| Review {
            first,
            second,
            exclude: Some(gone),
        });
    for documents in [&docs[..3], &docs[..]] {
        let found = screen(documents).expect("screen");
        assert_eq!(found.near.len(), 3);
        assert_eq!(
            families(documents, &found, &reviews),
            Err(FamilyError::NoRepresentative("a".to_owned()))
        );
    }

    reviews[2].exclude = Some("a");
    let documents = &docs[..3];
    let found = screen(documents).expect("screen");
    let grouped = families(documents, &found, &reviews).expect("c survives");
    assert_eq!(names(&grouped), vec![("c", vec!["c"])]);
    let splits = BTreeMap::from([("c", Split::Test)]);
    for id in ["a", "b"] {
        assert_eq!(
            check_split_table(&grouped, &splits, &[id]),
            Err(FamilyError::ProbedInTest("c".to_owned()))
        );
    }
}

#[test]
fn an_excluded_document_requires_a_live_tie_even_before_a_probe() {
    let mut grouped = Families {
        excluded: vec!["a".to_owned()],
        ..Families::default()
    };
    for ties in [None, Some(vec![]), Some(vec!["absent".to_owned()])] {
        if let Some(names) = ties {
            grouped.ties.insert("a".to_owned(), names);
        }
        for probed in [&[][..], &["a"][..]] {
            assert_eq!(
                check_split_table(&grouped, &BTreeMap::new(), probed),
                Err(FamilyError::NoRepresentative("a".to_owned()))
            );
        }
    }
}

fn screen_with_limit(documents: &[Document<'_>], max_pairs: usize) -> Result<Screen, FamilyError> {
    let (result, verified) = screen_budgeted(documents, MAX_SCREEN_WORK)?;
    if verified > max_pairs {
        return Err(FamilyError::PairLimit);
    }
    Ok(result)
}

#[test]
fn boilerplate_charges_every_holder_even_when_skipped() {
    let ids: Vec<_> = (0..16).map(|n| format!("id-{n:02}")).collect();
    let texts: Vec<_> = (0..16)
        .map(|n| format!("{}at the end of the day we went home", " ".repeat(n)))
        .collect();
    let docs: Vec<_> = ids
        .iter()
        .zip(&texts)
        .map(|(id, text)| doc(id, &[], text))
        .collect();

    // Five ranks per document. The two prefix lists visit every holder from
    // every document, but only 120 different pairs reach the intersection.
    let visits = 2 * 16 * 16;
    let budget = visits + 120 * (5 + size_of::<NearPair>() as u64 + 10);
    let (found, verified) = screen_budgeted(&docs, budget).expect("exact work budget");
    assert_eq!((found.near.len(), verified), (120, 120));
    assert_eq!(
        screen_budgeted(&docs, budget - 1),
        Err(FamilyError::PairLimit)
    );
}

#[test]
fn each_rank_comparison_costs_one_unit() {
    let (a, b) = ([0, 2, 4], [1, 2, 5]);
    let mut remaining = 4;
    assert_eq!(shared_ranks(&a, &b, &mut remaining), Ok(1));
    assert_eq!(remaining, 0);
    let mut short = 3;
    assert_eq!(
        shared_ranks(&b, &a, &mut short),
        Err(FamilyError::PairLimit)
    );
}
