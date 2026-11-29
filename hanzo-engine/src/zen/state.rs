use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{io_err, ZenError};

/// Which pin `zen:auto` loads, and the one it replaced, for rollback.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZenState {
    pub active: Option<String>,
    pub previous: Option<String>,
}

/// `~/.cache/hanzo/zen/state.json`, beside the engine's other per-user caches.
pub fn default_state_path() -> Result<PathBuf, ZenError> {
    dirs::home_dir()
        .map(|h| h.join(".cache/hanzo/zen/state.json"))
        .ok_or(ZenError::NoDirectory("the home directory"))
}

impl ZenState {
    pub fn load(path: &Path) -> Result<Self, ZenError> {
        match fs::read_to_string(path) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| ZenError::Io {
                context: format!("reading {}", path.display()),
                source: std::io::Error::new(std::io::ErrorKind::InvalidData, e),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(io_err(format!("reading {}", path.display()))(e)),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), ZenError> {
        let dir = path.parent().ok_or(ZenError::NoDirectory("the state directory"))?;
        fs::create_dir_all(dir).map_err(io_err(format!("creating {}", dir.display())))?;
        let tmp = path.with_extension("json.tmp");
        let json = serde_json::to_string_pretty(self).expect("state serializes");
        fs::write(&tmp, json).map_err(io_err(format!("writing {}", tmp.display())))?;
        fs::rename(&tmp, path).map_err(io_err(format!("replacing {}", path.display())))
    }

    /// Make `id` active; the pin it replaces becomes the rollback target. Re-activating is a no-op.
    pub fn activate(&mut self, id: &str) {
        if self.active.as_deref() == Some(id) {
            return;
        }
        self.previous = self.active.replace(id.to_string());
    }

    /// Swap active and previous, so a second rollback undoes the first.
    pub fn rollback(&mut self) -> Result<&str, ZenError> {
        let previous = self.previous.take().ok_or(ZenError::NoPrevious)?;
        self.previous = self.active.replace(previous);
        Ok(self.active.as_deref().expect("just set"))
    }

    pub fn active(&self) -> Result<&str, ZenError> {
        self.active.as_deref().ok_or(ZenError::NoneActive)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activate_keeps_the_replaced_pin_for_rollback() {
        let mut s = ZenState::default();
        s.activate("a");
        assert_eq!(s.previous, None);
        s.activate("b");
        s.activate("b");
        assert_eq!((s.active().unwrap(), s.previous.as_deref()), ("b", Some("a")));
        assert_eq!(s.rollback().unwrap(), "a");
        assert_eq!(s.previous.as_deref(), Some("b"));
        assert_eq!(s.rollback().unwrap(), "b");
    }

    #[test]
    fn rollback_without_history_is_an_error() {
        let mut s = ZenState::default();
        s.activate("a");
        assert!(matches!(s.rollback(), Err(ZenError::NoPrevious)));
        assert_eq!(s.active().unwrap(), "a");
    }

    #[test]
    fn round_trips_through_disk_and_missing_file_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zen/state.json");
        assert_eq!(ZenState::load(&path).unwrap(), ZenState::default());
        let mut s = ZenState::default();
        s.activate("a");
        s.activate("b");
        s.save(&path).unwrap();
        assert_eq!(ZenState::load(&path).unwrap(), s);
    }
}
