//! A model supplies the path to its numbered layers and a lookup for the
//! whole projection path in a layer. Never infer a block from a leaf name.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use safetensors::tensor::{TensorView, View};
use serde::de::{Deserializer, Error, IgnoredAny, MapAccess, Visitor};

use super::{
    DecodedAdapter, Dtype, LoraError, LoraLayer, LoraMatrix, MAX_ADAPTER_FILE_BYTES, SafeTensors,
    check_finite, factor_suffix, header_alpha, read_tensor_f32, serialize,
};
use crate::LoraLayout;

const WRAPPER: &str = "base_model.model.";

fn invalid(name: &str, reason: impl fmt::Display) -> LoraError {
    LoraError::Format(format!("LoRA tensor '{name}': {reason}"))
}

// The safetensors deserializer collects names into a map. Check the JSON keys
// before trusting that map, including equivalent spellings with escaped bytes.
struct Header<'a, 'data>(HashMap<&'a str, TensorView<'data>>);

impl<'de, 'a, 'data> Visitor<'de> for Header<'a, 'data> {
    type Value = (Option<String>, Vec<(&'a str, TensorView<'data>)>);

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safetensors header")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        #[derive(serde::Deserialize)]
        struct Metadata {
            alpha: Option<String>,
        }

        let mut by_name = self.0;
        let mut ordered = Vec::with_capacity(by_name.len());
        let mut metadata = None;
        while let Some(name) = map.next_key::<String>()? {
            if name == "__metadata__" {
                if metadata.is_some() {
                    return Err(M::Error::custom("duplicate __metadata__"));
                }
                metadata = Some(map.next_value::<Metadata>()?);
            } else {
                let entry = by_name.remove_entry(name.as_str()).ok_or_else(|| {
                    M::Error::custom(format!("duplicate safetensors key '{name}'"))
                })?;
                ordered.push(entry);
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok((metadata.and_then(|m| m.alpha), ordered))
    }
}

struct Pair<'a> {
    key: (usize, &'a str),
    a: &'a str,
    b: &'a str,
}

struct Plan<'a> {
    pairs: Vec<Pair<'a>>,
    rank: usize,
    mlx: bool,
}

fn valid_path(path: &str) -> bool {
    path.split('.').all(|segment| !segment.is_empty())
}

impl LoraLayout<'_> {
    fn key<'a>(&self, name: &'a str) -> Result<(usize, &'a str, LoraMatrix, bool), LoraError> {
        let bad = || {
            invalid(
                name,
                format_args!("expected a factor under '{}'", self.layers),
            )
        };
        let (stem, matrix, mlx) = factor_suffix(name).ok_or_else(bad)?;
        let (index, path) = stem
            .strip_prefix(WRAPPER)
            .unwrap_or(stem)
            .strip_prefix(self.layers)
            .and_then(|rest| rest.strip_prefix('.'))
            .and_then(|rest| rest.split_once('.'))
            .ok_or_else(bad)?;
        let layer = index.parse::<usize>().map_err(|_| bad())?;
        if !valid_path(self.layers)
            || self.layers.starts_with(WRAPPER)
            || !valid_path(path)
            || index.starts_with('+')
            || (index.len() > 1 && index.starts_with('0'))
        {
            return Err(bad());
        }
        if layer >= self.targets.num_layers() {
            return Err(invalid(name, "layer out of range"));
        }
        Ok((layer, path, matrix, mlx))
    }

    // Validate all names and dimensions before expanding even the first FP16 tensor.
    fn plan<'a, V: View>(
        &self,
        tensors: impl IntoIterator<Item = (&'a str, V)>,
    ) -> Result<Plan<'a>, LoraError> {
        let mut pending = BTreeMap::new();
        let mut form = None;
        let mut rank = 0;
        let mut bytes = 0usize;
        for (name, view) in tensors {
            let (layer, module, matrix, mlx) = self.key(name)?;
            let style = (name.starts_with(WRAPPER), mlx);
            if let Some((first, previous)) = form {
                if previous != style {
                    return Err(invalid(
                        name,
                        format_args!("different wrapper or factor orientation from '{first}'"),
                    ));
                }
            } else {
                form = Some((name, style));
            }
            let shape = self
                .targets
                .projection_shape(layer, module)
                .map_err(|e| invalid(name, e))?;
            let [rows, cols] = *view.shape() else {
                return Err(invalid(name, "expected a matrix"));
            };
            let (rows, cols) = if mlx { (cols, rows) } else { (rows, cols) };
            let (slot, r, width, expected) = match matrix {
                LoraMatrix::A => (0, rows, cols, shape.d_in),
                LoraMatrix::B => (1, cols, rows, shape.d_out),
            };
            if r == 0 || (rank != 0 && r != rank) {
                return Err(invalid(
                    name,
                    format_args!("rank {r}, expected one positive rank throughout the file"),
                ));
            }
            rank = r;
            if width == 0 || width != expected {
                return Err(invalid(
                    name,
                    format_args!("width {width}, expected {expected}"),
                ));
            }
            let dtype = view.dtype();
            if !matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                return Err(invalid(name, format_args!("unsupported dtype {dtype:?}")));
            }
            let elements = r
                .checked_mul(width)
                .ok_or_else(|| invalid(name, "shape overflow"))?;
            if elements.checked_mul(dtype.size()) != Some(view.data_len()) {
                return Err(invalid(name, "buffer length does not match shape"));
            }
            bytes = elements
                .checked_mul(size_of::<f32>())
                .and_then(|n| bytes.checked_add(n))
                .filter(|&n| n <= isize::MAX as usize && n as u64 <= MAX_ADAPTER_FILE_BYTES)
                .ok_or_else(|| invalid(name, "expanded factors exceed adapter size limit"))?;
            let pair = pending.entry((layer, module)).or_insert([None; 2]);
            if let Some(first) = pair[slot].replace(name) {
                return Err(invalid(name, format_args!("duplicate factor of '{first}'")));
            }
        }

        let Some((_, (_, mlx))) = form else {
            return Err(LoraError::Format("no LoRA tensors".into()));
        };
        let pairs = pending
            .into_iter()
            .map(|(key, names)| match names {
                [Some(a), Some(b)] => Ok(Pair { key, a, b }),
                [Some(name), None] | [None, Some(name)] => {
                    Err(invalid(name, "missing other factor"))
                }
                [None, None] => Err(LoraError::Format("empty LoRA pair".into())),
            })
            .collect::<Result<_, _>>()?;
        Ok(Plan { pairs, rank, mlx })
    }

    /// Decode an adapter, keyed by layer and the full path within that layer.
    ///
    /// Accepts PEFT or transposed MLX factors, with or without a trailing
    /// `.weight`. The entire file must use one orientation and one spelling of
    /// the optional `base_model.model.` wrapper. Every tensor must be a factor.
    /// For PEFT, apply any accompanying config with [`crate::codec::apply_peft_sidecar`].
    ///
    /// # Errors
    ///
    /// Returns [`LoraError::Format`] for invalid files, unsupported paths, missing
    /// or duplicate factors, inconsistent shapes or ranks, or non-finite values.
    pub fn decode(&self, bytes: &[u8]) -> Result<DecodedAdapter, LoraError> {
        check_size(bytes.len() as u64)?;
        let tensors = SafeTensors::deserialize(bytes)
            .map_err(|e| LoraError::Format(format!("failed to parse safetensors: {e}")))?;
        // The container has checked the length prefix. Read just the header object.
        let (metadata, ordered) = serde_json::Deserializer::from_slice(&bytes[8..])
            .deserialize_map(Header(tensors.iter().collect()))
            .map_err(|e| LoraError::Format(format!("invalid adapter header: {e}")))?;
        let Plan { pairs, rank, mlx } = self.plan(ordered)?;
        let (alpha, alpha_source) = header_alpha(metadata, rank)?;
        let mut layers = HashMap::with_capacity(pairs.len());
        let mut modules = BTreeSet::new();
        let mut paths = Vec::new();
        for Pair {
            key: (layer, module),
            a,
            b,
        } in pairs
        {
            let (a, sa) = read_tensor_f32(&tensors, a, mlx)?;
            let (b, sb) = read_tensor_f32(&tensors, b, mlx)?;
            layers.insert(
                (layer, module.to_owned()),
                LoraLayer {
                    a,
                    b,
                    rank,
                    d_in: sa[1],
                    d_out: sb[0],
                },
            );
            modules.insert(module);
            if !mlx {
                paths.push(format!("{}.{layer}.{module}", self.layers));
            }
        }
        paths.sort_unstable();
        Ok(DecodedAdapter {
            layers,
            rank,
            alpha,
            alpha_source,
            has_mlx_factors: mlx,
            peft_module_paths: paths,
            target_modules: modules.into_iter().map(str::to_owned).collect(),
            skipped: Vec::new(),
        })
    }

    /// Encode complete, nonempty pairs as F32 PEFT tensors. Pass the path
    /// within the layer, e.g. `mlp.shared_expert.gate_proj`. Output keys
    /// include the PEFT wrapper and end in `.lora_A.weight` or `.lora_B.weight`.
    ///
    /// # Errors
    ///
    /// Returns [`LoraError::Format`] for targets, dimensions, ranks or values
    /// that [`Self::decode`] would reject, or if serialization fails.
    pub fn encode<'a>(
        &self,
        layers: impl IntoIterator<Item = (usize, &'a str, &'a LoraLayer)>,
        metadata: HashMap<String, String>,
    ) -> Result<Vec<u8>, LoraError> {
        let mut views = Vec::new();
        for (index, module, layer) in layers {
            for (side, shape, values) in [
                ('A', [layer.rank, layer.d_in], &layer.a),
                ('B', [layer.d_out, layer.rank], &layer.b),
            ] {
                let name = format!(
                    "{WRAPPER}{}.{index}.{module}.lora_{side}.weight",
                    self.layers
                );
                views.push((name, Matrix { shape, values }));
            }
        }
        let tensors = || views.iter().map(|(name, view)| (name.as_str(), view));
        let rank = self.plan(tensors())?.rank;
        header_alpha(metadata.get("alpha").cloned(), rank)?;
        for (name, view) in tensors() {
            check_finite(name, view.values)?;
        }
        let bytes = serialize(tensors(), &Some(metadata))
            .map_err(|e| LoraError::Format(format!("failed to serialize LoRA adapter: {e}")))?;
        check_size(bytes.len() as u64)?;
        SafeTensors::read_metadata(&bytes)
            .map_err(|e| LoraError::Format(format!("invalid encoded adapter: {e}")))?;
        Ok(bytes)
    }
}

fn check_size(len: u64) -> Result<(), LoraError> {
    if len > MAX_ADAPTER_FILE_BYTES {
        return Err(LoraError::Format("adapter exceeds file size limit".into()));
    }
    Ok(())
}

// The serializer consumes one view at a time. Keep just that factor's LE
// bytes alive alongside the output, even when the adapter covers every layer.
struct Matrix<'a> {
    shape: [usize; 2],
    values: &'a [f32],
}

impl View for &Matrix<'_> {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data_len(&self) -> usize {
        std::mem::size_of_val(self.values)
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Owned(self.values.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

#[cfg(test)]
mod tests;
