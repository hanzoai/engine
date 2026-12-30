use std::io;
use std::path::{Path, PathBuf};

const WEIGHTS: &str = "model.safetensors";
const CONFIG: &str = "config.json";

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Select once, before hashing. The loader takes this exact file even if the directory changes.
pub(crate) fn resolve(path: &Path) -> io::Result<PathBuf> {
    if path.metadata()?.is_file() {
        if is_gguf(path) {
            return Ok(path.to_owned());
        }
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a DFlash checkpoint file must be a .gguf archive",
        ));
    }
    if path.join(CONFIG).try_exists()? {
        // An incomplete safetensors checkpoint cannot fall back to a sibling archive.
        return Ok(path.join(WEIGHTS));
    }
    let mut selected = None;
    for entry in std::fs::read_dir(path)? {
        let candidate = entry?.path();
        if is_gguf(&candidate) && candidate.metadata()?.is_file() {
            if selected.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "multiple DFlash .gguf files and no config.json; pass the .gguf path directly",
                ));
            }
            selected = Some(candidate);
        }
    }
    selected.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "DFlash requires config.json and model.safetensors or a single .gguf archive",
        )
    })
}

/// The GGUF archive carries its own config. Only the safetensors loader opens a sidecar.
pub(crate) fn config_for(weights: &Path) -> Option<PathBuf> {
    (weights.file_name()? == WEIGHTS).then(|| weights.with_file_name(CONFIG))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;

    #[test]
    fn explicit_archive_disambiguates_a_directory() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let first = root.path().join("draft.GGuF");
        let other = root.path().join("other.gguf");
        assert_eq!(
            resolve(root.path()).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        File::create(&first)?;
        assert_eq!(resolve(root.path())?, first);
        assert_eq!(config_for(&first), None);
        File::create(&other)?;
        assert_eq!(
            resolve(root.path()).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(resolve(&first)?, first);
        assert_eq!(resolve(&other)?, other);
        Ok(())
    }

    #[test]
    fn safetensors_selection_ignores_siblings_and_does_not_fall_back() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let weights = root.path().join(WEIGHTS);
        let config = root.path().join(CONFIG);
        let archive = root.path().join("draft.gguf");
        File::create(&archive)?;
        File::create(root.path().join("other.safetensors"))?;
        File::create(&config)?;
        assert_eq!(resolve(root.path())?, weights);
        File::create(&weights)?;
        let selected = resolve(root.path())?;
        assert_eq!(selected, weights);
        assert_eq!(
            resolve(&weights).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        std::fs::remove_file(&config)?;
        assert_eq!(config_for(&selected), Some(config));
        assert_eq!(resolve(root.path())?, archive);
        Ok(())
    }
}
