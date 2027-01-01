//! Peak heap while a Gemma tokenizer with long vocabulary and merge lists loads.

use lattice_tokenizer::{GemmaBpeTokenizer, Tokenizer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn grow(bytes: isize) {
    let _ = LIVE.try_with(|live| {
        live.set(live.get() + bytes);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(live.get())));
    });
}

struct Counting;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

// SAFETY: every call forwards the caller's pointer and layout to System unchanged; the
// constant-initialized thread-local counters do not allocate or unwind.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grow(layout.size() as isize);
        // SAFETY: the caller supplied a valid layout, forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        grow(-(layout.size() as isize));
        // SAFETY: the caller supplies a live System allocation and its original layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}

const PIECES: usize = 65_000;

/// The layout of the published files, with one merge for every second piece.
fn tokenizer_json() -> String {
    let mut vocab = String::from("\"<pad>\": 0");
    let mut merges = String::new();
    for id in 1..PIECES {
        write!(vocab, ",\n      \"\u{2581}p{id:05}\": {id}").unwrap();
        if id % 2 == 0 {
            let comma = if id == 2 { "" } else { "," };
            write!(
                merges,
                "{comma}\n      [\n        \"\u{2581}p\",\n        \"{id:05}\"\n      ]"
            )
            .unwrap();
        }
    }
    format!(
        r#"{{
            "normalizer":{{"type":"Replace","pattern":{{"String":" "}},"content":"▁"}},
            "pre_tokenizer":{{"type":"Split","pattern":{{"String":" "}},
                "behavior":"MergedWithPrevious","invert":false}},
            "decoder":{{"type":"Sequence","decoders":[
                {{"type":"Replace","pattern":{{"String":"▁"}},"content":" "}},
                {{"type":"ByteFallback"}},{{"type":"Fuse"}}
            ]}},
            "model":{{"type":"BPE","byte_fallback":true,"fuse_unk":true,
                "ignore_merges":false,"vocab":{{{vocab}}},"merges":[{merges}]}},
            "added_tokens":[]
        }}"#
    )
}

#[test]
fn loading_keeps_no_second_form_of_the_vocabulary_or_the_merges() {
    let text = tokenizer_json();
    let before = LIVE.get();
    PEAK.set(before);
    let tokenizer = GemmaBpeTokenizer::from_tokenizer_json_str(&text)
        .unwrap()
        .with_max_seq_len(usize::MAX);
    let peak = (PEAK.get() - before) as f64 / text.len() as f64;
    let kept = (LIVE.get() - before) as f64 / text.len() as f64;
    assert_eq!(tokenizer.vocab_size(), PIECES);
    println!("file {} bytes, peak {peak:.3}, kept {kept:.3}", text.len());
    assert!(
        peak < 2.0,
        "the load peaked at {peak:.2} times the size of tokenizer.json"
    );
}
