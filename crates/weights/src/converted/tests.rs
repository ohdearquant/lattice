use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::{TempDir, tempdir};

use super::destination::INDEX;
use super::*;

const FAMILY: &str = "Test";
const RECORDS: &str = ".records";
const CONFIG: &str = "{\"any\": \"text\"}";

fn layout(outputs: &[Output]) -> Layout<'static> {
    Layout {
        family: FAMILY,
        records: RECORDS,
        config: CONFIG,
        outputs: outputs.to_vec(),
    }
}

fn plain(name: &str, shape: &[usize], stored: Stored) -> Output {
    Output {
        name: name.into(),
        shape: shape.to_vec(),
        stored,
        packed: None,
        parts: Vec::new(),
    }
}

fn packed(name: &str, shape: &[usize], packing: Packing) -> Output {
    Output {
        packed: Some(packing),
        ..plain(name, shape, Stored::Bf16)
    }
}

fn stacked(name: &str, shape: &[usize], parts: &[&str], packing: Packing) -> Output {
    Output {
        parts: parts.iter().map(|&part| part.to_owned()).collect(),
        ..packed(name, shape, packing)
    }
}

struct Tensor {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn tensor(name: &'static str, dtype: &'static str, shape: &[usize], data: Vec<u8>) -> Tensor {
    Tensor {
        name,
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

fn bits(count: usize) -> Vec<u16> {
    let value = |i: usize| ((i * 7919 % 4093) as f32 - 2046.0) / 1024.0;
    (0..count)
        .map(|i| (value(i).to_bits() >> 16) as u16)
        .collect()
}

fn bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().copied().flat_map(u16::to_le_bytes).collect()
}

fn shard(tensors: &[Tensor]) -> Vec<u8> {
    let mut header = json!({});
    let mut data = Vec::new();
    for tensor in tensors {
        let start = data.len();
        data.extend_from_slice(&tensor.data);
        header[tensor.name] = json!({
            "dtype": tensor.dtype,
            "shape": tensor.shape,
            "data_offsets": [start, data.len()],
        });
    }
    let mut head = header.to_string().into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat()
}

/// A checkpoint with one file for each group of tensors.
fn checkpoint(files: &[(&str, &[Tensor])]) -> TempDir {
    let root = tempdir().unwrap();
    let mut map = BTreeMap::new();
    for (file, tensors) in files {
        fs::write(root.path().join(file), shard(tensors)).unwrap();
        map.extend(tensors.iter().map(|tensor| (tensor.name, *file)));
    }
    let index = json!({ "weight_map": map });
    let path = root.path().join("model.safetensors.index.json");
    fs::write(path, index.to_string()).unwrap();
    root
}

fn digest(bytes: &[u8]) -> String {
    lattice_inference_core::hex_lower(&Sha256::digest(bytes))
}

fn records(root: &Path) -> Vec<Value> {
    serde_json::from_slice(&fs::read(root.join(INDEX)).unwrap()).unwrap()
}

/// A window splits a row, a part and an expert here, and the parts lie in two files in another order.
#[test]
fn stacked_parts_give_the_blocks_of_the_whole_array() {
    for packing in [Packing::Q4, Packing::U8] {
        check_stacked_parts(packing);
    }
}

fn check_stacked_parts(packing: Packing) {
    const SHAPE: [usize; 3] = [3, 1024, 544];
    let part = SHAPE[1] * SHAPE[2];
    assert!(2 * part > WINDOW);
    assert_ne!(WINDOW % (2 * SHAPE[2]), 0);
    let all = bits(3 * part);
    let one = |name, i: usize| {
        let values = &all[i * part..(i + 1) * part];
        tensor(name, "BF16", &SHAPE[1..], bytes(values))
    };
    let root = checkpoint(&[
        ("a.safetensors", &[one("e.2.w", 2), one("e.0.w", 0)]),
        (
            "b.safetensors",
            &[
                tensor("whole", "BF16", &SHAPE, bytes(&all)),
                one("e.1.w", 1),
            ],
        ),
    ]);
    let outputs = [
        stacked("e.w", &SHAPE, &["e.0.w", "e.1.w", "e.2.w"], packing),
        packed("whole", &SHAPE, packing),
    ];
    let out = root.path().join("out");
    let report = convert(&layout(&outputs), root.path(), &out).unwrap();
    assert_eq!((report.written, report.reused), (2, 0));
    let (label, extension, first) = match packing {
        Packing::Q4 => ("Q4", "q4", 44),
        Packing::U8 => ("U8", "safetensors", PAGE),
    };
    let read = |name: &str| fs::read(out.join(format!("{name}.{extension}"))).unwrap();
    let (stacked, whole) = (read("e_w"), read("whole"));
    let expected = match packing {
        Packing::Q4 => {
            let tensor = quantize_bf16_to_q4(&all, &SHAPE).unwrap();
            q4_block_bytes(&tensor.blocks).to_vec()
        }
        Packing::U8 => {
            let file = SafetensorsFile::open(&out.join("e_w.safetensors")).unwrap();
            assert_eq!(file.tensor_dtype("e.w"), Some("U8"));
            assert_eq!(file.tensor_shape("e.w"), Some(&[3, 1024, 612][..]));
            let mut blocks = Vec::new();
            pack_bf16(&bytes(&all), &mut blocks).unwrap();
            blocks
        }
    };
    assert!(stacked[first..] == expected);
    assert!(whole[first..] == expected);
    for (record, file) in records(&out).iter().zip([&stacked, &whole]) {
        assert_eq!(record["dtype"], label);
        assert_eq!(record["quantized"], true);
        assert_eq!(record["shape"], json!(SHAPE));
        assert_eq!(record["numel"], 3 * part);
        assert_eq!(record["source_sha256"], digest(&bytes(&all)));
        assert_eq!(record["sha256"], digest(file));
    }
    let files = Converted::open(FAMILY, &out, &outputs).unwrap();
    let (map, start) = files.packed("e.w", &SHAPE, packing).unwrap();
    assert_eq!(start as usize, first);
    assert!(map[..] == stacked);

    let report = convert(&layout(&outputs), root.path(), &out).unwrap();
    assert_eq!((report.written, report.reused), (0, 2));
    let mut seen = Vec::new();
    let entries = verify(&layout(&outputs), root.path(), &out, |dir, file, meta| {
        assert_eq!(meta.len(), fs::metadata(dir.join(file)).unwrap().len());
        seen.push(file.to_owned());
        Ok(())
    });
    assert_eq!(entries.unwrap().len(), 2);
    seen.sort_unstable();
    assert_eq!(
        seen,
        [
            "a.safetensors".into(),
            "b.safetensors".into(),
            format!("e_w.{extension}"),
            format!("whole.{extension}"),
        ]
    );
}

fn entry_of<'a>(files: &'a Converted, name: &str) -> &'a Entry {
    let mut entries = files.entries().iter();
    entries.find(|entry| entry.name == name).unwrap()
}

fn small() -> (TempDir, Vec<Output>) {
    let floats: Vec<u8> = [0.5_f32, -1.0, f32::MIN_POSITIVE]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let integers: Vec<u8> = [i64::MIN, -1, i64::MAX]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let root = checkpoint(&[(
        "a.safetensors",
        &[
            tensor("norm", "BF16", &[33], bytes(&bits(33))),
            tensor("bias", "F32", &[3], floats),
            tensor("ids", "I64", &[3, 1], integers),
            tensor("matrix", "BF16", &[2, 64], bytes(&bits(128))),
            tensor("eight", "BF16", &[4, 32], bytes(&bits(128))),
        ],
    )]);
    let outputs = vec![
        plain("norm", &[33], Stored::Bf16),
        plain("bias", &[3], Stored::F32),
        plain("ids", &[3, 1], Stored::I64),
        packed("matrix", &[2, 64], Packing::Q4),
        packed("eight", &[4, 32], Packing::U8),
    ];
    (root, outputs)
}

#[test]
fn a_tensor_that_is_not_packed_keeps_its_bytes_at_a_page() {
    let (root, outputs) = small();
    let source = SafetensorsFile::open(&root.path().join("a.safetensors")).unwrap();
    let out = root.path().join("out");
    convert(&layout(&outputs), root.path(), &out).unwrap();
    assert_eq!(fs::read_to_string(out.join("config.json")).unwrap(), CONFIG);
    let files = Converted::open(FAMILY, &out, &outputs).unwrap();
    for output in &outputs[..3] {
        let (name, label) = (output.name.as_str(), output.stored.label());
        let path = out.join(format!("{name}.safetensors"));
        let copied = SafetensorsFile::open(&path).unwrap();
        assert_eq!(copied.tensor_dtype(name), Some(label));
        assert_eq!(copied.tensor_shape(name), Some(output.shape.as_slice()));
        assert_eq!(copied.tensor_file_range(name).unwrap().start, PAGE);
        let raw = source.raw_payload(name, label).unwrap();
        let (map, start) = files.plain(name, &output.shape, output.stored).unwrap();
        assert_eq!((start, &map[start..]), (PAGE, raw));
        let entry = entry_of(&files, name);
        files.check_plain_file(entry, &mut Vec::new()).unwrap();
    }
    // Another name, shape, element type or format.
    assert!(files.plain("absent", &[33], Stored::Bf16).is_err());
    assert!(files.plain("norm", &[1, 33], Stored::Bf16).is_err());
    assert!(files.plain("bias", &[3], Stored::Bf16).is_err());
    assert!(files.plain("matrix", &[2, 64], Stored::Bf16).is_err());
    let (q4, u8) = (Packing::Q4, Packing::U8);
    for (name, shape, packing) in [
        ("matrix", &[64, 2][..], q4),
        ("matrix", &[2, 64], u8),
        ("eight", &[4, 32], q4),
        ("eight", &[4, 36], u8),
        ("norm", &[33], q4),
        ("norm", &[33], u8),
    ] {
        let error = files.packed(name, shape, packing).unwrap_err().to_string();
        assert!(error.contains("expected"), "{name} {shape:?}: {error}");
    }
    for name in ["matrix", "eight"] {
        let entry = entry_of(&files, name);
        let error = files.check_plain_file(entry, &mut Vec::new()).unwrap_err();
        assert!(error.to_string().contains("is packed"), "{error}");
    }
}

#[test]
fn a_finished_conversion_is_unlocked_while_a_copy_of_its_lock_is_open() {
    let (root, outputs) = small();
    let (layout, out) = (layout(&outputs), root.path().join("out"));
    convert(&layout, root.path(), &out).unwrap();
    for open in [Destination::open, Destination::published] {
        let first = open(&out, &layout).unwrap();
        // What a child process has between its fork and its exec.
        let copy = first.lock.try_clone().unwrap();
        assert!(Destination::open(&out, &layout).is_err());
        drop(first);
        Destination::open(&out, &layout).unwrap();
        drop(copy);
    }
}

#[test]
fn a_wrong_layout_is_refused_before_anything_is_written() {
    let (root, good) = small();
    let out = root.path().join("out");
    let refuse = |outputs: &[Output], why: &str| {
        let error = convert(&layout(outputs), root.path(), &out).unwrap_err();
        assert!(error.to_string().contains(why), "{why}: {error}");
        assert!(!out.exists(), "{why}");
    };
    let with = |output: Output| {
        let mut outputs = good.clone();
        outputs.push(output);
        outputs
    };
    let changed = |i: usize, output: Output| {
        let mut outputs = good.clone();
        outputs[i] = output;
        outputs
    };
    refuse(&good[1..], "1 unknown: norm");
    refuse(&with(plain("more", &[1], Stored::F32)), "1 missing: more");
    refuse(
        &changed(1, plain("bias", &[3], Stored::Bf16)),
        "expected BF16",
    );
    refuse(&changed(2, plain("ids", &[3], Stored::I64)), "expected I64");
    refuse(
        &with(plain("norm", &[33], Stored::Bf16)),
        "two outputs are named",
    );
    refuse(
        &with(stacked("other", &[1, 2, 64], &["matrix"], Packing::Q4)),
        "matrix is the source of two",
    );
    refuse(
        &with(plain("NORM", &[33], Stored::Bf16)),
        "two outputs are named",
    );
    for packing in [Packing::Q4, Packing::U8] {
        refuse(&changed(0, packed("norm", &[33], packing)), "whole blocks");
        let bias = Output {
            packed: Some(packing),
            ..plain("bias", &[32], Stored::F32)
        };
        refuse(&changed(1, bias), "whole blocks");
    }
    refuse(
        &changed(3, stacked("m", &[2, 2, 64], &["matrix"], Packing::Q4)),
        "count the stacked tensors",
    );
    refuse(
        &changed(3, stacked("m", &[1, 64], &["matrix"], Packing::Q4)),
        "expected BF16 [64]",
    );
    refuse(
        &changed(0, plain("norm", &[usize::MAX, 2], Stored::Bf16)),
        "too many elements",
    );
    let error = convert(&layout(&good), root.path(), root.path()).unwrap_err();
    assert!(error.to_string().contains("must differ"), "{error}");
    assert!(!root.path().join(RECORDS).exists());
    fs::remove_file(root.path().join("a.safetensors")).unwrap();
    assert!(convert(&layout(&good), root.path(), &out).is_err());
    assert!(!out.exists());
}

#[test]
fn a_value_that_is_not_finite_stops_the_conversion() {
    let (root, outputs) = small();
    let path = root.path().join("a.safetensors");
    let good = fs::read(&path).unwrap();
    let source = SafetensorsFile::open(&path).unwrap();
    for (name, value) in [
        ("norm", &0x7f80_u16.to_le_bytes()[..]),
        ("bias", &f32::NAN.to_le_bytes()[..]),
        ("bias", &f32::NEG_INFINITY.to_le_bytes()[..]),
        ("matrix", &0xffc1_u16.to_le_bytes()[..]),
    ] {
        // The last value of the tensor.
        let end = source.tensor_file_range(name).unwrap().end;
        let mut bytes = good.clone();
        bytes[end - value.len()..end].copy_from_slice(value);
        fs::write(&path, bytes).unwrap();
        let out = tempdir().unwrap();
        let error = convert(&layout(&outputs), root.path(), out.path()).unwrap_err();
        let error = error.to_string();
        assert!(
            error.contains(name) && error.contains("non-finite"),
            "{error}"
        );
        assert!(!out.path().join(INDEX).exists());
    }
}

#[test]
fn the_index_must_be_the_one_that_the_layout_gives() {
    let (root, outputs) = small();
    let out = root.path().join("out");
    let open = || Converted::open(FAMILY, &out, &outputs);
    assert!(open().is_err());
    convert(&layout(&outputs), root.path(), &out).unwrap();
    let names = |files: &Converted| -> Vec<String> {
        let entries = files.entries().iter();
        entries.map(|entry| entry.name.clone()).collect()
    };
    assert_eq!(
        names(&open().unwrap()),
        ["bias", "eight", "ids", "matrix", "norm"]
    );
    assert!(Converted::open(FAMILY, &out, &outputs[1..]).is_err());

    let index = out.join(INDEX);
    let good = fs::read_to_string(&index).unwrap();
    let refuse = |text: &str| {
        assert_ne!(text, good);
        fs::write(&index, text).unwrap();
        assert!(open().is_err(), "{text}");
    };
    let record = |i: usize| records_text(&good)[i].clone();
    let join = |rows: &[String]| format!("[{}]", rows.join(","));
    assert_eq!(join(&records_text(&good)), good);
    refuse(&join(&records_text(&good)[1..]));
    refuse(&join(&[1, 0, 2, 3, 4].map(record)));
    refuse(&good.replace("bias.safetensors", "norm.safetensors"));
    refuse(&good.replace("\"numel\":128", "\"numel\":64"));
    refuse(&format!("{good} "));
    let hash = open_digest(&good, "matrix");
    refuse(&good.replace(&hash, &hash[1..]));
    refuse(&good.replace(&hash, &format!("{}G", &hash[1..])));
    refuse(&good.replace(&hash, &format!("{}A", &hash[1..])));
    fs::write(&index, &good).unwrap();
    open().unwrap();
}

/// The text of each record of an index.
fn records_text(index: &str) -> Vec<String> {
    let inner = index
        .strip_prefix("[{")
        .unwrap()
        .strip_suffix("}]")
        .unwrap();
    let rows = inner.split("},{");
    rows.map(|row| format!("{{{row}}}")).collect()
}

/// The file digest that an index holds for a tensor.
fn open_digest(index: &str, name: &str) -> String {
    let rows: Vec<Value> = serde_json::from_str(index).unwrap();
    let row = rows.iter().find(|row| row["name"] == name).unwrap();
    row["sha256"].as_str().unwrap().to_owned()
}

#[test]
fn malformed_data_is_refused_even_with_a_matching_digest() {
    let (root, outputs) = small();
    let out = root.path().join("out");
    convert(&layout(&outputs), root.path(), &out).unwrap();
    let index = out.join(INDEX);
    let text = fs::read_to_string(&index).unwrap();
    for output in &outputs {
        let (name, shape) = (output.name.as_str(), output.shape.as_slice());
        let entry = Entry::new(output).unwrap();
        let path = out.join(&entry.file);
        let good = fs::read(&path).unwrap();
        let khq4 = output.packed == Some(Packing::Q4);
        let start = if khq4 { 36 } else { PAGE };
        let read = |files: &Converted| match output.packed {
            Some(packing) => files.packed(name, shape, packing).map(drop),
            None => files.plain(name, shape, output.stored).map(drop),
        };
        let refuse = |bytes: &[u8], matching: bool, why: &str| {
            fs::write(&path, bytes).unwrap();
            let old = open_digest(&text, name);
            let new = if matching { digest(bytes) } else { old.clone() };
            fs::write(&index, text.replace(&old, &new)).unwrap();
            let files = Converted::open(FAMILY, &out, &outputs).unwrap();
            let error = read(&files).unwrap_err().to_string();
            assert!(error.contains(why), "{name} {why}: {error}");
        };
        let mut changed = good.clone();
        changed[start + 4] ^= 1;
        refuse(&changed, false, "digest mismatch");
        let size_error = if khq4 { "truncated" } else { "wrong file size" };
        refuse(&good[..good.len() - 1], true, size_error);
        changed.copy_from_slice(&good);
        if !khq4 {
            changed[PAGE - 1] = 0;
            let layout_error = format!("wrong {} layout", entry.dtype);
            refuse(&changed, true, &layout_error);
            changed.copy_from_slice(&good);
        }
        let infinity: &[u8] = match (output.packed, output.stored) {
            (Some(packing), _) => {
                let [offset, scale] = match packing {
                    Packing::Q4 => ["non-finite bias", "invalid scale"],
                    Packing::U8 => ["offset inf", "scale 0"],
                };
                changed[start + 2..start + 4].copy_from_slice(&0x7c00_u16.to_le_bytes());
                refuse(&changed, true, offset);
                changed[start..start + 2].fill(0);
                refuse(&changed, true, scale);
                &[]
            }
            (None, Stored::Bf16) => &0x7f80_u16.to_le_bytes(),
            (None, Stored::F32) => &f32::INFINITY.to_le_bytes(),
            (None, Stored::I64) => &[],
        };
        if !infinity.is_empty() {
            changed[start..start + infinity.len()].copy_from_slice(infinity);
            refuse(&changed, true, "non-finite");
        }
        fs::write(&path, &good).unwrap();
        fs::write(&index, &text).unwrap();
        read(&Converted::open(FAMILY, &out, &outputs).unwrap()).unwrap();
    }
}
