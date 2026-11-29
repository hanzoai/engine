use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::catalog::is_safe_path;
use super::{io_err, Catalog, ModelStore, PinnedFile, VerifiedModel, ZenError, ZenPin};

pub const BUNDLE_FORMAT: &str = "hanzo-zen-bundle/1";
pub const BUNDLE_MANIFEST: &str = "hanzo-zen-bundle.json";

/// What a bundle says it carries. It is checked against the binary's catalog, never trusted alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    pub format: String,
    pub pin: String,
    pub repo: String,
    pub revision: String,
    pub files: Vec<PinnedFile>,
}

impl BundleManifest {
    fn of(pin: &ZenPin) -> Self {
        Self {
            format: BUNDLE_FORMAT.to_string(),
            pin: pin.id.clone(),
            repo: pin.repo.clone(),
            revision: pin.revision.clone(),
            files: pin.all_files().cloned().collect(),
        }
    }
}

fn bundle_err(dir: &Path, message: impl Into<String>) -> ZenError {
    ZenError::Bundle {
        dir: dir.to_path_buf(),
        message: message.into(),
    }
}

/// Write a verified pin to `dir` (which must not exist yet) as files plus a manifest.
pub fn export_bundle(store: &ModelStore, pin: &ZenPin, dir: &Path) -> Result<(), ZenError> {
    let model = store.verify(pin)?;
    if dir.exists() {
        return Err(bundle_err(
            dir,
            "already exists; export writes a new directory",
        ));
    }
    fs::create_dir_all(dir).map_err(io_err(format!("creating {}", dir.display())))?;
    for file in pin.all_files() {
        let dst = dir.join(&file.path);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(io_err(format!("creating {}", parent.display())))?;
        }
        fs::copy(model.dir.join(&file.path), &dst)
            .map_err(io_err(format!("writing {}", dst.display())))?;
    }
    let manifest = serde_json::to_string_pretty(&BundleManifest::of(pin)).expect("serializes");
    let path = dir.join(BUNDLE_MANIFEST);
    fs::write(&path, manifest).map_err(io_err(format!("writing {}", path.display())))
}

/// Install a bundle into the store. The pin must be in `catalog` at the same revision, and every
/// file is hashed against the catalog's digest, not the manifest's.
pub fn import_bundle<'c>(
    store: &ModelStore,
    catalog: &'c Catalog,
    dir: &Path,
) -> Result<(&'c ZenPin, VerifiedModel), ZenError> {
    let path = dir.join(BUNDLE_MANIFEST);
    let raw = fs::read_to_string(&path).map_err(io_err(format!("reading {}", path.display())))?;
    let manifest: BundleManifest =
        serde_json::from_str(&raw).map_err(|e| bundle_err(dir, format!("bad manifest: {e}")))?;
    if manifest.format != BUNDLE_FORMAT {
        return Err(bundle_err(
            dir,
            format!("format `{}` is not `{BUNDLE_FORMAT}`", manifest.format),
        ));
    }
    let pin = catalog.get(&manifest.pin)?;
    if manifest.repo != pin.repo || manifest.revision != pin.revision {
        return Err(bundle_err(
            dir,
            format!(
                "carries {}@{}, this engine pins `{}` to {}@{}",
                manifest.repo, manifest.revision, pin.id, pin.repo, pin.revision
            ),
        ));
    }
    if manifest.files.iter().any(|f| !is_safe_path(&f.path)) {
        return Err(bundle_err(dir, "manifest names an unsafe path"));
    }
    for file in pin.all_files() {
        if !dir.join(&file.path).is_file() {
            return Err(bundle_err(dir, format!("`{}` is missing", file.path)));
        }
    }
    store.check_disk(pin, store.missing_bytes(pin))?;
    for file in pin.all_files() {
        store.install(pin, file, &dir.join(&file.path))?;
    }
    let model = store.verify(pin)?;
    Ok((pin, model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zen::store::tests::{pin, source_dir, WEIGHTS};

    fn catalog() -> Catalog {
        Catalog {
            version: 1,
            pins: vec![pin()],
        }
    }

    fn store() -> (tempfile::TempDir, ModelStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path());
        (dir, store)
    }

    fn bundle(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        source_dir(dir);
        let manifest = serde_json::to_string(&BundleManifest::of(&pin())).unwrap();
        fs::write(dir.join(BUNDLE_MANIFEST), manifest).unwrap();
    }

    #[test]
    fn export_then_import_on_another_store_round_trips() {
        let (_ga, a) = store();
        let (_gb, b) = store();
        let src = tempfile::tempdir().unwrap();
        bundle(src.path());
        let catalog = catalog();
        import_bundle(&a, &catalog, src.path()).unwrap();

        let out_root = tempfile::tempdir().unwrap();
        let out = out_root.path().join("bundle");
        export_bundle(&a, &pin(), &out).unwrap();
        let (got, model) = import_bundle(&b, &catalog, &out).unwrap();
        assert_eq!(got.id, "zen-test-1b");
        assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    }

    #[test]
    fn a_tampered_bundle_is_refused_even_when_its_manifest_agrees() {
        let src = tempfile::tempdir().unwrap();
        bundle(src.path());
        let tampered = b"GGUF tampered weights!";
        fs::write(src.path().join("zen-test.gguf"), tampered).unwrap();
        let path = src.path().join(BUNDLE_MANIFEST);
        let mut manifest: BundleManifest =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        manifest.files[0].size = tampered.len() as u64;
        manifest.files[0].sha256 = crate::zen::store::tests::sha(tampered);
        fs::write(&path, serde_json::to_string(&manifest).unwrap()).unwrap();

        let (_g, store) = store();
        let err = import_bundle(&store, &catalog(), src.path()).unwrap_err();
        assert!(matches!(err, ZenError::Corrupt { .. }), "{err}");
        assert!(store.verify(&pin()).is_err());
    }

    #[test]
    fn a_bundle_for_a_pin_this_engine_does_not_know_is_refused() {
        let src = tempfile::tempdir().unwrap();
        bundle(src.path());
        let path = src.path().join(BUNDLE_MANIFEST);
        let raw = fs::read_to_string(&path)
            .unwrap()
            .replace("zen-test-1b", "zen-evil-1b");
        fs::write(&path, raw).unwrap();
        let (_g, store) = store();
        assert!(matches!(
            import_bundle(&store, &catalog(), src.path()).unwrap_err(),
            ZenError::UnknownModel { .. }
        ));
    }

    #[test]
    fn a_bundle_at_another_revision_is_refused() {
        let src = tempfile::tempdir().unwrap();
        bundle(src.path());
        let path = src.path().join(BUNDLE_MANIFEST);
        let raw = fs::read_to_string(&path)
            .unwrap()
            .replace("0123456789abcdef0123456789abcdef01234567", &"f".repeat(40));
        fs::write(&path, raw).unwrap();
        let (_g, store) = store();
        let err = import_bundle(&store, &catalog(), src.path()).unwrap_err();
        assert!(err.to_string().contains("this engine pins"), "{err}");
    }

    #[test]
    fn export_refuses_an_unverified_pin_and_an_existing_dir() {
        let (_g, store) = store();
        let out = tempfile::tempdir().unwrap();
        assert!(matches!(
            export_bundle(&store, &pin(), &out.path().join("b")).unwrap_err(),
            ZenError::Missing { .. }
        ));
        let src = tempfile::tempdir().unwrap();
        bundle(src.path());
        import_bundle(&store, &catalog(), src.path()).unwrap();
        assert!(export_bundle(&store, &pin(), out.path()).is_err());
    }
}
