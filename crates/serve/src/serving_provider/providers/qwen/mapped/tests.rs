use super::*;

const ONE: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const TWO: &str = "22222222222222222222222222222222222222222222222222222222222222af";

fn lines(names: &[&str]) -> String {
    names
        .iter()
        .map(|name| format!("{ONE}  {name}\n"))
        .collect()
}

#[test]
fn a_listing_gives_its_files_in_order_with_their_digests() {
    let text = format!(
        "{TWO}  tokenizer.json\n{ONE}  decider_config.json\n{ONE}  model.safetensors\n{ONE}  config.json"
    );
    let mut last = [0x22; 32];
    last[31] = 0xaf;
    let expected = [
        ("tokenizer.json", last),
        ("decider_config.json", [0x11; 32]),
        ("model.safetensors", [0x11; 32]),
        ("config.json", [0x11; 32]),
    ];
    // The final newline is optional.
    for listing in [text.clone(), format!("{text}\n")] {
        assert_eq!(parse(listing.as_bytes()).unwrap(), expected);
    }
    assert_eq!(parse(lines(&REQUIRED).as_bytes()).unwrap().len(), 3);
}

#[test]
fn a_listing_is_refused_at_the_line_that_is_wrong() {
    const FORM: &str = "expected a lower-case SHA-256, two spaces and a file name";
    let good = format!("{ONE}  config.json\n");
    let at_two = |line: &str| format!("{good}{line}\n{ONE}  tokenizer.json\n");
    let cases = [
        (String::new(), 1, "the listing is empty"),
        ("\n".into(), 1, "the listing is empty"),
        (at_two(""), 2, FORM),
        (format!("{}\n", lines(&REQUIRED)), 4, FORM),
        (at_two(ONE), 2, FORM),
        (at_two(&format!("{ONE}  ")), 2, FORM),
        (at_two(&format!("{ONE} model.safetensors")), 2, FORM),
        (at_two(&format!("{ONE} *model.safetensors")), 2, FORM),
        (at_two(&format!("{ONE}\tmodel.safetensors")), 2, FORM),
        (
            at_two(&format!("{}  model.safetensors", &ONE[1..])),
            2,
            FORM,
        ),
        (at_two(&format!("{ONE}1  model.safetensors")), 2, FORM),
        (
            at_two(&format!("{}  model.safetensors", TWO.to_uppercase())),
            2,
            FORM,
        ),
        (
            at_two(&format!("{}g  model.safetensors", &ONE[1..])),
            2,
            FORM,
        ),
        (
            at_two(&format!("{ONE}   model.safetensors")),
            2,
            "\" model.safetensors\" is not read by this mode",
        ),
        (
            at_two(&format!("{ONE}  model.safetensors\r")),
            2,
            "\"model.safetensors\\r\" is not read by this mode",
        ),
        (
            at_two(&format!("{ONE}  ./model.safetensors")),
            2,
            "\"./model.safetensors\" is a path",
        ),
        (
            at_two(&format!("{ONE}  ..\\model.safetensors")),
            2,
            "is a path",
        ),
        (
            at_two(&format!("{ONE}  model-00001-of-00002.safetensors")),
            2,
            "is not read by this mode",
        ),
        (
            at_two(&format!("{TWO}  config.json")),
            2,
            "config.json is listed twice",
        ),
    ];
    for (listing, line, why) in cases {
        let error = parse(listing.as_bytes()).unwrap_err();
        assert!(
            error.starts_with(&format!("line {line}: ")) && error.contains(why),
            "{listing:?}: {error}"
        );
    }
    let mut not_text = good.into_bytes();
    not_text.extend_from_slice(ONE.as_bytes());
    not_text.extend_from_slice(b"  \xff\n");
    assert!(parse(&not_text).unwrap_err().starts_with("line 2: "));
}

#[test]
fn a_listing_without_a_required_file_is_refused() {
    for missing in REQUIRED {
        let rest: Vec<_> = REQUIRED
            .into_iter()
            .filter(|name| *name != missing)
            .chain([DECIDER])
            .collect();
        assert_eq!(
            parse(lines(&rest).as_bytes()).unwrap_err(),
            format!("{missing} is not listed")
        );
    }
}

#[test]
fn the_revision_is_the_digest_of_the_listing() {
    assert_eq!(
        revision(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
