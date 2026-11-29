use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{io_err, lock_file, ZenError};

const STATE_PATH: &str = ".cache/hanzo/zen/state.json";
const LOCK_EXT: &str = "json.lock";

/// Which pin `zen:auto` loads, and the one it replaced, for rollback.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZenState {
    pub active: Option<String>,
    pub previous: Option<String>,
}

/// `~/.cache/hanzo/zen/state.json`, beside the engine's other per-user caches.
pub fn default_state_path() -> Result<PathBuf, ZenError> {
    dirs::home_dir()
        .map(|h| h.join(STATE_PATH))
        .ok_or(ZenError::NoDirectory("the home directory"))
}

impl ZenState {
    /// Held by every command that may change the state, so a read-modify-write never loses one.
    pub fn lock(path: &Path) -> Result<fd_lock::RwLock<fs::File>, ZenError> {
        lock_file(&path.with_extension(LOCK_EXT))
    }

    pub fn load(path: &Path) -> Result<Self, ZenError> {
        let unreadable = |e: String| ZenError::State {
            path: path.to_path_buf(),
            message: e,
        };
        match fs::read_to_string(path) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| unreadable(e.to_string())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(unreadable(e.to_string())),
        }
    }

    /// Write to a per-process temp file, sync it, then rename over the state.
    pub fn save(&self, path: &Path) -> Result<(), ZenError> {
        let dir = path
            .parent()
            .ok_or(ZenError::NoDirectory("the state directory"))?;
        fs::create_dir_all(dir).map_err(io_err(format!("creating {}", dir.display())))?;
        let tmp = path.with_extension(format!("json.{}", std::process::id()));
        let json = serde_json::to_string_pretty(self).expect("state serializes");
        let mut file =
            fs::File::create(&tmp).map_err(io_err(format!("creating {}", tmp.display())))?;
        file.write_all(json.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(io_err(format!("writing {}", tmp.display())))?;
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
        assert_eq!(
            (s.active().unwrap(), s.previous.as_deref()),
            ("b", Some("a"))
        );
        assert_eq!(s.rollback().unwrap(), "a");
        assert_eq!(s.previous.as_deref(), Some("b"));
        assert_eq!(s.rollback().unwrap(), "b");
    }

    #[test]
    fn the_state_lock_excludes_a_second_holder() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zen/state.json");
        let mut first = ZenState::lock(&path).unwrap();
        let _held = first.write().unwrap();
        let mut second = ZenState::lock(&path).unwrap();
        assert!(second.try_write().is_err());
    }

    #[test]
    fn rollback_without_history_is_an_error() {
        let mut s = ZenState::default();
        s.activate("a");
        assert!(matches!(s.rollback(), Err(ZenError::NoPrevious)));
        assert_eq!(s.active().unwrap(), "a");
    }

    #[test]
    fn an_unreadable_state_file_names_itself_and_the_fix() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.json");
        fs::write(&path, "{\"active\": ").unwrap();
        let err = ZenState::load(&path).unwrap_err().to_string();
        assert!(
            err.contains("state.json") && err.contains("delete it"),
            "{err}"
        );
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
