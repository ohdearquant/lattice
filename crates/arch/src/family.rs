//! Decoder families (ADR-103 Amendment 21 item 3).
//!
//! A family declares the exact names it serves, the backends it accepts and its loader.
//! A consumer builds a [`Registry`] from its own set of static descriptors. Resolution
//! does no I/O. Loading checks the backend before opening the requested checkpoint.
//!
//! **Unstable.** This public contract may change in a minor release.

use crate::decoder::DecoderModel;
use crate::error::InferenceError;
use std::fmt;
use std::path::{Path, PathBuf};

/// The execution backend a load fixes for the loaded model's life.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// CPU execution.
    Cpu,
    /// Metal execution on Apple silicon.
    Metal,
}

impl Backend {
    /// The backend's lowercase name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The checkpoint directory and the backend to run it on.
///
/// Owned, so a consumer can move it with a loader to the worker that loads and keeps the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadRequest {
    model_dir: PathBuf,
    backend: Backend,
}

impl LoadRequest {
    /// Loads the checkpoint in `model_dir` on the CPU.
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            backend: Backend::Cpu,
        }
    }

    /// Sets the backend.
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// The checkpoint directory.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// The backend the loaded model runs on.
    pub const fn backend(&self) -> Backend {
        self.backend
    }
}

/// Loads a decoder. The loaded owner stays on the thread that called the loader.
pub type DecoderLoader = fn(&LoadRequest) -> Result<Box<dyn DecoderModel>, InferenceError>;

/// How a consumer names the family it wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResolveKey<'a> {
    /// A family name, compared exactly.
    Family(&'a str),
    /// A `config.json` `model_type` value the consumer read, compared exactly.
    ModelType(&'a str),
}

const CPU_ONLY: &[Backend] = &[Backend::Cpu];

/// A decoder family. Only the CPU is enabled until [`FamilyDescriptor::with_backends`]
/// selects the supported backends.
#[derive(Clone, Copy)]
pub struct FamilyDescriptor {
    name: &'static str,
    model_types: &'static [&'static str],
    backends: &'static [Backend],
    decoder: DecoderLoader,
}

impl FamilyDescriptor {
    /// A family that offers a decoder.
    pub const fn decoder(
        name: &'static str,
        model_types: &'static [&'static str],
        loader: DecoderLoader,
    ) -> Self {
        Self {
            name,
            model_types,
            backends: CPU_ONLY,
            decoder: loader,
        }
    }

    /// Replaces the decoder loader.
    pub const fn with_decoder(mut self, loader: DecoderLoader) -> Self {
        self.decoder = loader;
        self
    }

    /// Sets the backends the loader accepts.
    pub const fn with_backends(mut self, backends: &'static [Backend]) -> Self {
        self.backends = backends;
        self
    }

    /// The family name.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The `model_type` values the family claims.
    pub const fn model_types(&self) -> &'static [&'static str] {
        self.model_types
    }

    /// The backends declared for this decoder.
    pub const fn backends(&self) -> &'static [Backend] {
        self.backends
    }

    /// Loads the family's decoder.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::UnsupportedModel`] before opening files on an
    /// unsupported backend. Otherwise propagates the loader's error.
    pub fn load_decoder(
        &self,
        request: &LoadRequest,
    ) -> Result<Box<dyn DecoderModel>, InferenceError> {
        if !self.backends.contains(&request.backend()) {
            return Err(InferenceError::UnsupportedModel(format!(
                "family {} does not offer the {} backend",
                self.name,
                request.backend()
            )));
        }
        (self.decoder)(request)
    }
}

impl fmt::Debug for FamilyDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FamilyDescriptor")
            .field("name", &self.name)
            .field("model_types", &self.model_types)
            .field("backends", &self.backends)
            .finish_non_exhaustive()
    }
}

/// Why a registry could not be built or could not resolve a key.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegistryError {
    /// Two entries carry the same family name, or one descriptor was listed twice.
    DuplicateFamily {
        /// The repeated name.
        name: &'static str,
    },
    /// More than one entry claims the same `model_type`.
    DuplicateClaim {
        /// The contested `model_type`.
        model_type: &'static str,
        /// The claiming families, sorted.
        families: Vec<&'static str>,
    },
    /// No entry has this family name.
    UnavailableFamily {
        /// The requested name.
        name: String,
    },
    /// No entry claims this `model_type`.
    UnregisteredModelType {
        /// The requested `model_type`.
        model_type: String,
    },
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateFamily { name } => write!(f, "family {name} is registered twice"),
            Self::DuplicateClaim {
                model_type,
                families,
            } => write!(
                f,
                "model_type {model_type} is claimed for decoder by more than one family: {}",
                families.join(", ")
            ),
            Self::UnavailableFamily { name } => {
                write!(f, "family {name} is not available in this registry")
            }
            Self::UnregisteredModelType { model_type } => {
                write!(
                    f,
                    "no family in this registry claims model_type {model_type}"
                )
            }
        }
    }
}

impl std::error::Error for RegistryError {}

impl From<RegistryError> for InferenceError {
    fn from(value: RegistryError) -> Self {
        match value {
            RegistryError::DuplicateFamily { .. } | RegistryError::DuplicateClaim { .. } => {
                InferenceError::InvalidInput(value.to_string())
            }
            RegistryError::UnavailableFamily { .. }
            | RegistryError::UnregisteredModelType { .. } => {
                InferenceError::UnsupportedModel(value.to_string())
            }
        }
    }
}

/// A validated table of family descriptors, owned by the consumer that built it.
#[derive(Debug, Clone)]
pub struct Registry {
    entries: Vec<&'static FamilyDescriptor>,
}

impl Registry {
    /// Validates `entries` and keeps them in the order given.
    ///
    /// # Errors
    ///
    /// [`RegistryError::DuplicateFamily`] when two entries share a name, including one
    /// descriptor listed twice; [`RegistryError::DuplicateClaim`] when two entries, or one entry
    /// twice, claim a `model_type`. The first conflict in sorted order is reported.
    pub fn new(entries: &[&'static FamilyDescriptor]) -> Result<Self, RegistryError> {
        let mut names: Vec<&'static str> = entries.iter().map(|d| d.name).collect();
        names.sort_unstable();
        if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(RegistryError::DuplicateFamily { name: pair[0] });
        }
        let mut claims: Vec<_> = entries
            .iter()
            .flat_map(|d| d.model_types.iter().map(move |&key| (key, d.name)))
            .collect();
        claims.sort_unstable();
        if let Some(group) = claims.chunk_by(|a, b| a.0 == b.0).find(|g| g.len() > 1) {
            return Err(RegistryError::DuplicateClaim {
                model_type: group[0].0,
                families: group.iter().map(|pair| pair.1).collect(),
            });
        }
        Ok(Self {
            entries: entries.to_vec(),
        })
    }

    /// The descriptors, in the order given to [`Registry::new`].
    pub fn entries(&self) -> &[&'static FamilyDescriptor] {
        &self.entries
    }

    /// Resolves an exact family name or model type.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::UnavailableFamily`] for a missing name or
    /// [`RegistryError::UnregisteredModelType`] for a missing model type.
    pub fn resolve(&self, key: ResolveKey<'_>) -> Result<&'static FamilyDescriptor, RegistryError> {
        self.entries
            .iter()
            .copied()
            .find(|d| match key {
                ResolveKey::Family(name) => d.name == name,
                ResolveKey::ModelType(model_type) => d.model_types.contains(&model_type),
            })
            .ok_or_else(|| match key {
                ResolveKey::Family(name) => RegistryError::UnavailableFamily {
                    name: name.to_owned(),
                },
                ResolveKey::ModelType(model_type) => RegistryError::UnregisteredModelType {
                    model_type: model_type.to_owned(),
                },
            })
    }
}

#[cfg(test)]
mod tests;
