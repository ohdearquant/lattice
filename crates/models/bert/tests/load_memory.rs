//! Peak heap while a model with a large Unigram `tokenizer.json` loads, next to what it keeps.

use lattice_model_bert::bert::BertModel;
use lattice_weights::test_fixtures::bert_namespace::{
    HIDDEN, INTERMEDIATE, LAYERS, Tensor, checkpoint, safetensors_bytes,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::path::Path;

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

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Both blocks can exist while the bytes are copied.
        grow(new_size as isize);
        // SAFETY: the live System pointer, its layout and the new size are forwarded unchanged.
        let moved = unsafe { System.realloc(pointer, layout, new_size) };
        grow(-(layout.size() as isize));
        moved
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        grow(-(layout.size() as isize));
        // SAFETY: the caller supplies a live System allocation and its original layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}

/// Enough for the vocabulary to dominate, and just under a power of two so that a growing
/// vector of pieces ends nearly full.
const PIECES: usize = 65_000;

fn write_model(dir: &Path) -> usize {
    let mut tokenizer = String::from(
        r#"{"added_tokens":[],"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0]"#,
    );
    for i in 1..PIECES {
        // The layout of the multilingual-e5-small file, about 68 bytes for each piece.
        write!(
            tokenizer,
            ",\n      [\n        \"\u{2581}p{i:05}\",\n        -{}.{i:015}\n      ]",
            3 + i % 11
        )
        .unwrap();
    }
    tokenizer.push_str("]}}");
    std::fs::write(dir.join("tokenizer.json"), &tokenizer).unwrap();

    let config = serde_json::json!({
        "vocab_size": PIECES,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "intermediate_size": INTERMEDIATE,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-5,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut tensors = checkpoint("", true);
    let words = "embeddings.word_embeddings.weight";
    let table = tensors.iter_mut().find(|t| t.name == words).unwrap();
    *table = Tensor::new(words, &[PIECES, HIDDEN], vec![0.5; PIECES * HIDDEN]);
    std::fs::write(dir.join("model.safetensors"), safetensors_bytes(&tensors)).unwrap();
    tokenizer.len()
}

#[test]
fn loading_a_large_vocabulary_needs_little_more_than_the_model_keeps() {
    let dir = tempfile::tempdir().unwrap();
    let file = write_model(dir.path()) as f64;
    type Load = fn(&Path) -> Result<BertModel, lattice_inference_core::InferenceError>;
    let loads: [(&str, Load); 2] = [
        ("plain", BertModel::from_directory),
        ("reported", BertModel::from_directory_with_report),
    ];
    for (name, load) in loads {
        let before = LIVE.get();
        PEAK.set(before);
        let model = load(dir.path()).unwrap();
        let peak = (PEAK.get() - before) as f64 / file;
        let kept = (LIVE.get() - before) as f64 / file;
        assert_eq!(model.tokenizer().vocab_size(), PIECES);
        println!("{name}: file {file} bytes, peak {peak:.3}, kept {kept:.3}");
        assert!(
            peak < 2.0,
            "{name}: the load peaked at {peak:.2} times the size of tokenizer.json"
        );
    }
}
