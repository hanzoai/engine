//! Pinned Zen models, verified by digest in the shared Hugging Face cache: chosen for the machine,
//! pulled or imported from an offline bundle, activated, rolled back, and loaded without a network.

mod bundle;
mod catalog;
mod select;
mod state;
mod store;

use std::path::PathBuf;

pub use bundle::{export_bundle, import_bundle, BundleManifest, BUNDLE_FORMAT, BUNDLE_MANIFEST};
pub use catalog::{Catalog, PinnedFile, ZenPin, ALLOWED_LICENSES};
pub use select::{select, Hardware};
pub use state::{default_state_path, ZenState};
pub use store::{disk_free_bytes, ModelStore, VerifiedModel, DISK_HEADROOM_BYTES};

/// The `-m` prefix that names a pinned Zen model instead of a Hugging Face repo or a path.
pub const ZEN_MODEL_PREFIX: &str = "zen:";

/// `-m zen:auto` loads the active pin.
pub const ZEN_AUTO: &str = "auto";

/// Resolve `auto` (the active pin) or a pin id to its freshly verified snapshot, after checking the
/// machine has the memory for it. Reads only local files: a missing or corrupt model is an error
/// here, never a download and never a remote model.
pub fn resolve_local(name: &str) -> Result<(&'static ZenPin, VerifiedModel), ZenError> {
    let catalog = Catalog::embedded()?;
    let pin = if name == ZEN_AUTO {
        catalog.get(ZenState::load(&default_state_path()?)?.active()?)?
    } else {
        catalog.get(name)?
    };
    Hardware::from_system(&crate::collect_system_info()).fits(pin)?;
    let model = ModelStore::shared()?.verify(pin)?;
    Ok((pin, model))
}

#[derive(Debug, thiserror::Error)]
pub enum ZenError {
    #[error("Zen catalog is invalid: {0}")]
    Catalog(String),

    #[error("no pinned Zen model `{id}`; the catalog has: {}", known.join(", "))]
    UnknownModel { id: String, known: Vec<String> },

    #[error(
        "no pinned Zen model fits this machine: the smallest, `{smallest}`, needs {} and {} is available",
        gib(*needed), gib(*budget)
    )]
    NoFit {
        smallest: String,
        needed: u64,
        budget: u64,
    },

    #[error(
        "`{id}` needs {} of memory and this machine has {} available",
        gib(*needed), gib(*budget)
    )]
    InsufficientMemory { id: String, needed: u64, budget: u64 },

    #[error(
        "not enough disk for `{id}` in {}: {} needed, {} free",
        dir.display(), gib(*needed), gib(*free)
    )]
    InsufficientDisk {
        id: String,
        dir: PathBuf,
        needed: u64,
        free: u64,
    },

    #[error("`{id}` is not installed: {} is missing. Run `hanzo-engine zen pull {id}` or `hanzo-engine zen import <bundle>`", path.display())]
    Missing { id: String, path: PathBuf },

    #[error(
        "`{id}` failed verification: {} has sha256 {actual} ({actual_size} bytes), the pin is {expected} ({expected_size} bytes)",
        path.display()
    )]
    Corrupt {
        id: String,
        path: PathBuf,
        expected: String,
        actual: String,
        expected_size: u64,
        actual_size: u64,
    },

    #[error("the hub served `{file}` of `{id}` from revision `{served}`, not the pinned `{pinned}`")]
    WrongRevision {
        id: String,
        file: String,
        pinned: String,
        served: String,
    },

    #[error("could not download `{file}` of `{id}`: {message}")]
    Download {
        id: String,
        file: String,
        message: String,
    },

    #[error("bundle {}: {message}", dir.display())]
    Bundle { dir: PathBuf, message: String },

    #[error("no Zen model is active. Run `hanzo-engine zen pull` first")]
    NoneActive,

    #[error("there is no previous Zen model to roll back to")]
    NoPrevious,

    #[error("cannot resolve {0}")]
    NoDirectory(&'static str),

    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
}

pub(crate) fn io_err(context: impl Into<String>) -> impl FnOnce(std::io::Error) -> ZenError {
    let context = context.into();
    move |source| ZenError::Io { context, source }
}

pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}
