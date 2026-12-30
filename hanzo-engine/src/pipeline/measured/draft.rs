use std::path::Path;

use anyhow::{anyhow, Result};

use super::{hash_files, measure_path, Measured, Opened, Role};
use crate::models::qwen3_dflash::checkpoint;
use crate::speculative::SpeculativeConfig;

impl Measured {
    /// Record the files of an already selected drafter without changing the caller's config.
    pub fn attach_drafter(&self, config: &SpeculativeConfig) -> Result<()> {
        let pending = Self::prepare_drafter(&mut config.clone())?;
        self.commit_drafter(pending);
        Ok(())
    }

    /// Hold pins during the load. The pipeline commits the evidence only after activation.
    pub(in crate::pipeline) fn prepare_drafter(
        config: &mut SpeculativeConfig,
    ) -> Result<Vec<Opened>> {
        use crate::speculative::SpeculativeConfig as C;
        let mut pending = Vec::new();
        match config {
            C::Off | C::PromptLookup { .. } => {}
            C::Dflash { path, .. } => {
                Self::attach_to(&mut pending, "draft", dflash_files(path)?);
            }
            C::Dspark { path, .. } => {
                let dir = Path::new(path);
                let files = hash_files(vec![
                    (Role::Weights, dir.join("model.safetensors"), true),
                    (Role::Config, dir.join("config.json"), true),
                ])?;
                Self::attach_to(&mut pending, "draft", files);
            }
            C::DraftModel { draft, .. } => {
                let draft = draft
                    .try_lock()
                    .map_err(|_| anyhow!("draft pipeline is not exclusively owned"))?;
                match draft.measured() {
                    Some(m) => Self::attach_to(&mut pending, "draft", m.files()),
                    None => pending.push(Opened::unmeasured(
                        "draft",
                        "the draft pipeline does not measure its files",
                    )),
                }
            }
            C::Mtp(mtp) if mtp.model != "self" => {
                let path = Path::new(&mtp.model);
                if path.exists() {
                    Self::attach_to(&mut pending, "mtp", measure_path(path)?);
                } else {
                    pending.push(Opened::unmeasured("mtp", &mtp.model));
                }
            }
            C::Mtp(_) => {}
        }
        Ok(pending)
    }

    pub(in crate::pipeline) fn clear_drafter(&self) {
        self.commit_drafter(Vec::new());
    }

    pub(in crate::pipeline) fn commit_drafter(&self, pending: Vec<Opened>) {
        replace_drafter(&mut self.files.write().expect("files lock"), pending);
    }
}

fn dflash_files(path: &mut String) -> Result<Vec<Opened>> {
    let weights = checkpoint::resolve(Path::new(path))?;
    let mut files = vec![(Role::Weights, weights.clone(), true)];
    if let Some(config) = checkpoint::config_for(&weights) {
        files.push((Role::Config, config, true));
    }
    *path = weights
        .into_os_string()
        .into_string()
        .map_err(|_| anyhow!("DFlash checkpoint path is not UTF-8"))?;
    hash_files(files)
}

/// Keep the base and unrelated companions, even when their file names overlap.
fn replace_drafter(files: &mut Vec<Opened>, pending: Vec<Opened>) {
    files.retain(|f| {
        let draft = f.name.starts_with("draft/")
            || f.name.starts_with("mtp/")
            || matches!(f.name.as_str(), "unmeasured/draft" | "unmeasured/mtp");
        !(f.companion && draft)
    });
    files.extend(pending);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacement_and_detach_retain_the_target_and_other_companions() {
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let mut files = hash_files(vec![(Role::Config, config, true)]).unwrap();
        let digest = files[0].sha256.clone();
        files.push(Opened::unmeasured("anymoe", "unrelated"));
        files.push(Opened::unmeasured("mtp", "prior"));
        let mut draft = Vec::new();
        Measured::attach_to(&mut draft, "draft", vec![files[0].clone()]);
        replace_drafter(&mut files, draft);
        assert_eq!(files.len(), 3);
        assert_eq!(files[2].name, "draft/Cargo.toml");
        assert!(files[2].companion);
        replace_drafter(&mut files, vec![Opened::unmeasured("draft", "prior")]);
        assert_eq!(files.len(), 3);
        replace_drafter(&mut files, Vec::new());
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].sha256, digest);
        assert_eq!(files[1].name, "unmeasured/anymoe");
    }

    #[test]
    fn missing_selected_weights_cannot_silently_measure_a_sibling() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::File::create(dir.path().join("config.json")).unwrap();
        std::fs::File::create(dir.path().join("sibling.gguf")).unwrap();
        let mut path = dir.path().to_str().unwrap().to_owned();
        assert!(dflash_files(&mut path).is_err());
    }
}
