//! Storage backend for checkpoints, utilizing atomic operations
//! to ensure robustness.

use std::path::{Path, PathBuf};
use std::fs;
use crate::checkpointing::error::CheckpointError;

pub struct CheckpointStorage {
    base_path: PathBuf,
}

impl CheckpointStorage {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            base_path: path.as_ref().to_path_buf(),
        }
    }

    pub fn save_checkpoint(&self, id: u64, data: &[u8]) -> Result<(), CheckpointError> {
        let path = self.base_path.join(format!("ckpt_{}.bin", id));
        let tmp_path = self.base_path.join(format!("ckpt_{}.tmp", id));
        
        fs::write(&tmp_path, data)?;
        fs::rename(tmp_path, path)?;
        
        Ok(())
    }
}
