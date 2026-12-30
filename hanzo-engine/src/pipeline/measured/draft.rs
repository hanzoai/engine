use std::path::Path;

use anyhow::{anyhow, Result};

use super::{hash_files, measure_dir, measure_path, Measured, Opened, Role};
use crate::models::qwen3_dflash::checkpoint;
use crate::speculative::SpeculativeConfig;

impl Measured {
    /// Measure what a speculative decoder drafts with, before it is loaded, and record it beside
    /// this model: a run that used the drafter ran those weights too. A drafter that names no
    /// file this load can hash is recorded as unmeasured.
    pub fn attach_drafter(&self, config: &SpeculativeConfig) -> Result<()> {
        let pending = self.prepare_drafter(&mut config.clone())?;
        self.commit_dflash(pending);
        Ok(())
    }

    /// Keep the selected files pinned through loading. A failed load drops the pins only.
    pub(in crate::pipeline) fn prepare_drafter(
        &self,
        config: &mut SpeculativeConfig,
    ) -> Result<Option<Vec<Opened>>> {
        use crate::speculative::SpeculativeConfig as C;
        match config {
            C::Off | C::PromptLookup { .. } => {}
            C::Dflash { path, .. } => {
                let weights = checkpoint::resolve(Path::new(path))?;
                let mut files = vec![(Role::Weights, weights.clone(), true)];
                if let Some(config) = checkpoint::config_for(&weights) {
                    files.push((Role::Config, config, true));
                }
                *path = weights
                    .into_os_string()
                    .into_string()
                    .map_err(|_| anyhow!("DFlash checkpoint path is not UTF-8"))?;
                return Ok(Some(hash_files(files)?));
            }
            C::Dspark { path, .. } => {
                self.attach("draft", measure_dir(Path::new(path))?);
            }
            C::DraftModel { draft, .. } => {
                let draft = draft
                    .try_lock()
                    .map_err(|_| anyhow!("draft pipeline is not exclusively owned"))?;
                match draft.measured() {
                    Some(m) => self.attach("draft", m.files()),
                    None => self.attach_unmeasured(
                        "draft",
                        "the draft pipeline does not measure its files",
                    ),
                }
            }
            C::Mtp(mtp) if mtp.model != "self" => {
                let path = Path::new(&mtp.model);
                if path.exists() {
                    self.attach("mtp", measure_path(path)?);
                } else {
                    self.attach_unmeasured("mtp", &mtp.model);
                }
            }
            C::Mtp(_) => {}
        }
        Ok(None)
    }

    /// Replace the previous companion atomically, including files the new format lacks.
    pub(in crate::pipeline) fn commit_dflash(&self, pending: Option<Vec<Opened>>) {
        let Some(draft) = pending else { return };
        let mut files = self.files.write().expect("files lock");
        files.retain(|f| {
            !f.companion
                || !(f.name.starts_with("draft/")
                    || f.name.starts_with("mtp/")
                    || matches!(f.name.as_str(), "unmeasured/draft" | "unmeasured/mtp"))
        });
        Self::attach_to(&mut files, "draft", draft);
    }
}
