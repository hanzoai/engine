use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Cache, Repo, RepoType};
use sha2::{Digest, Sha256};

use super::{io_err, PinnedFile, ZenError, ZenPin};

/// Disk left free after a pull or import, so the cache never fills the volume.
pub const DISK_HEADROOM_BYTES: u64 = 512 << 20;

const HASH_CHUNK: usize = 1 << 20;
const DOWNLOAD_RETRIES: usize = 5;
// hf-hub's in-progress suffix; a partial blob it can resume sits at `blobs/<etag>.incomplete`.
const HUB_PARTIAL_EXT: &str = "incomplete";
const IMPORT_PARTIAL_EXT: &str = "import";

/// A pin whose every file was just hashed and matched: `dir` is its snapshot, a plain local path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedModel {
    pub dir: PathBuf,
    pub weights: PathBuf,
}

/// The shared Hugging Face hub cache, read and written in the hub's own layout so the files are
/// the ones every other hub client sees: `models--org--name/{blobs,snapshots/<rev>}`.
#[derive(Debug, Clone)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn shared() -> Result<Self, ZenError> {
        crate::hf_hub_cache_dir()
            .map(Self::new)
            .ok_or(ZenError::NoDirectory("the Hugging Face hub cache"))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn repo_dir(&self, pin: &ZenPin) -> PathBuf {
        self.root
            .join(format!("models--{}", pin.repo.replace('/', "--")))
    }

    pub fn snapshot_dir(&self, pin: &ZenPin) -> PathBuf {
        self.repo_dir(pin).join("snapshots").join(&pin.revision)
    }

    fn blob(&self, pin: &ZenPin, file: &PinnedFile) -> PathBuf {
        self.repo_dir(pin).join("blobs").join(&file.sha256)
    }

    /// Hash every file of the pin; any missing or different file fails the whole pin.
    pub fn verify(&self, pin: &ZenPin) -> Result<VerifiedModel, ZenError> {
        for file in pin.all_files() {
            self.verify_file(pin, file)?;
        }
        let dir = self.snapshot_dir(pin);
        Ok(VerifiedModel {
            weights: dir.join(&pin.weights.path),
            dir,
        })
    }

    fn verify_file(&self, pin: &ZenPin, file: &PinnedFile) -> Result<(), ZenError> {
        let path = self.snapshot_dir(pin).join(&file.path);
        let size = match fs::metadata(&path) {
            Ok(m) => m.len(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(ZenError::Missing {
                    id: pin.id.clone(),
                    path,
                })
            }
            Err(e) => return Err(io_err(format!("reading {}", path.display()))(e)),
        };
        let actual = if size == file.size {
            hash_file(&path)?
        } else {
            "not hashed: size differs".to_string()
        };
        if size != file.size || actual != file.sha256 {
            return Err(ZenError::Corrupt {
                id: pin.id.clone(),
                path,
                expected: file.sha256.clone(),
                actual,
                expected_size: file.size,
                actual_size: size,
            });
        }
        Ok(())
    }

    /// Bytes a pull still has to fetch: files absent or the wrong size, less any resumable part.
    pub fn missing_bytes(&self, pin: &ZenPin) -> u64 {
        pin.all_files()
            .filter(|f| {
                fs::metadata(self.snapshot_dir(pin).join(&f.path)).map(|m| m.len()) != Ok(f.size)
            })
            .map(|f| {
                let partial = fs::metadata(self.blob(pin, f).with_extension(HUB_PARTIAL_EXT))
                    .map(|m| m.len())
                    .unwrap_or(0);
                f.size.saturating_sub(partial.min(f.size))
            })
            .sum()
    }

    fn check_disk(&self, pin: &ZenPin, needed: u64) -> Result<(), ZenError> {
        if needed == 0 {
            return Ok(());
        }
        fs::create_dir_all(&self.root).map_err(io_err(format!("creating {}", self.root.display())))?;
        disk_preflight(pin, &self.root, needed, disk_free_bytes(&self.root))
    }

    /// Fetch the pin's files from `endpoint` at the pinned commit, resuming partial downloads, and
    /// keep a file only if its digest matches. Files already verified are not fetched again.
    pub fn pull(
        &self,
        pin: &ZenPin,
        endpoint: &str,
        progress: bool,
    ) -> Result<VerifiedModel, ZenError> {
        self.check_disk(pin, self.missing_bytes(pin))?;
        let api = ApiBuilder::from_cache(Cache::new(self.root.clone()))
            .with_endpoint(endpoint.to_string())
            .with_progress(progress)
            .with_retries(DOWNLOAD_RETRIES)
            .build()
            .map_err(|e| ZenError::Download {
                id: pin.id.clone(),
                file: pin.weights.path.clone(),
                message: e.to_string(),
            })?;
        let repo = api.repo(Repo::with_revision(
            pin.repo.clone(),
            RepoType::Model,
            pin.revision.clone(),
        ));
        for file in pin.all_files() {
            match self.verify_file(pin, file) {
                Ok(()) => continue,
                Err(ZenError::Missing { .. }) => {}
                Err(ZenError::Corrupt { .. }) => self.remove_entry(&self.snapshot_dir(pin).join(&file.path))?,
                Err(e) => return Err(e),
            }
            let served = repo.download(&file.path).map_err(|e| ZenError::Download {
                id: pin.id.clone(),
                file: file.path.clone(),
                message: e.to_string(),
            })?;
            let expected = self.snapshot_dir(pin).join(&file.path);
            if served != expected {
                let revision = served
                    .strip_prefix(self.repo_dir(pin).join("snapshots"))
                    .ok()
                    .and_then(|rest| rest.components().next())
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .unwrap_or_else(|| served.display().to_string());
                self.remove_entry(&served)?;
                // hf-hub also recorded `refs/<pinned>` -> the served commit; leave no such ref.
                let reference = self.repo_dir(pin).join("refs").join(&pin.revision);
                match fs::remove_file(&reference) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(io_err(format!("removing {}", reference.display()))(e)),
                }
                return Err(ZenError::WrongRevision {
                    id: pin.id.clone(),
                    file: file.path.clone(),
                    pinned: pin.revision.clone(),
                    served: revision,
                });
            }
            if let Err(e) = self.verify_file(pin, file) {
                self.remove_entry(&expected)?;
                return Err(e);
            }
        }
        self.verify(pin)
    }

    /// Copy one pinned file from `src` into the cache, hashing as it goes; nothing lands in the
    /// snapshot unless the bytes match the pin.
    pub fn install(&self, pin: &ZenPin, file: &PinnedFile, src: &Path) -> Result<(), ZenError> {
        let blob = self.blob(pin, file);
        let blobs = blob.parent().expect("blob has a parent");
        fs::create_dir_all(blobs).map_err(io_err(format!("creating {}", blobs.display())))?;
        let part = blob.with_extension(IMPORT_PARTIAL_EXT);
        let copied = copy_hashing(src, &part);
        let (actual, size) = match copied {
            Ok(v) => v,
            Err(e) => {
                let _ = fs::remove_file(&part);
                return Err(e);
            }
        };
        if size != file.size || actual != file.sha256 {
            let _ = fs::remove_file(&part);
            return Err(ZenError::Corrupt {
                id: pin.id.clone(),
                path: src.to_path_buf(),
                expected: file.sha256.clone(),
                actual,
                expected_size: file.size,
                actual_size: size,
            });
        }
        // The old entry may link to this same blob path, so it goes before the new blob arrives.
        let pointer = self.snapshot_dir(pin).join(&file.path);
        self.remove_entry(&pointer)?;
        fs::rename(&part, &blob).map_err(io_err(format!("placing {}", blob.display())))?;
        let dir = pointer.parent().expect("pointer has a parent");
        fs::create_dir_all(dir).map_err(io_err(format!("creating {}", dir.display())))?;
        link(&blob, &pointer, file)
    }

    /// Remove a snapshot entry and, when it is a link, the blob it points at.
    fn remove_entry(&self, pointer: &Path) -> Result<(), ZenError> {
        let meta = match fs::symlink_metadata(pointer) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(io_err(format!("reading {}", pointer.display()))(e)),
        };
        if meta.file_type().is_symlink() {
            if let Ok(target) = fs::read_link(pointer) {
                let target = pointer.parent().expect("pointer has a parent").join(target);
                match fs::remove_file(&target) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(io_err(format!("removing {}", target.display()))(e)),
                }
            }
        }
        fs::remove_file(pointer).map_err(io_err(format!("removing {}", pointer.display())))
    }
}

#[cfg(unix)]
fn link(blob: &Path, pointer: &Path, file: &PinnedFile) -> Result<(), ZenError> {
    // snapshots/<rev>/<path> back to the repo dir, then into blobs, as the hub writes it.
    let ups = 2 + file.path.split('/').count() - 1;
    let target = PathBuf::from("../".repeat(ups))
        .join("blobs")
        .join(blob.file_name().expect("blob has a name"));
    std::os::unix::fs::symlink(target, pointer)
        .map_err(io_err(format!("linking {}", pointer.display())))
}

#[cfg(not(unix))]
fn link(blob: &Path, pointer: &Path, _file: &PinnedFile) -> Result<(), ZenError> {
    fs::rename(blob, pointer).map_err(io_err(format!("placing {}", pointer.display())))
}

pub(crate) fn hash_file(path: &Path) -> Result<String, ZenError> {
    let mut f = fs::File::open(path).map_err(io_err(format!("opening {}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(io_err(format!("reading {}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn copy_hashing(src: &Path, dst: &Path) -> Result<(String, u64), ZenError> {
    let mut input = fs::File::open(src).map_err(io_err(format!("opening {}", src.display())))?;
    let mut out = fs::File::create(dst).map_err(io_err(format!("creating {}", dst.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK];
    let mut size = 0u64;
    loop {
        let n = input
            .read(&mut buf)
            .map_err(io_err(format!("reading {}", src.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])
            .map_err(io_err(format!("writing {}", dst.display())))?;
        size += n as u64;
    }
    out.sync_all()
        .map_err(io_err(format!("flushing {}", dst.display())))?;
    Ok((hex::encode(hasher.finalize()), size))
}

/// Refuse when `free` cannot hold `needed` plus the headroom. An unknown free size is not refused:
/// the write itself then reports a full disk.
fn disk_preflight(
    pin: &ZenPin,
    dir: &Path,
    needed: u64,
    free: Option<u64>,
) -> Result<(), ZenError> {
    match free {
        Some(free) if free < needed + DISK_HEADROOM_BYTES => Err(ZenError::InsufficientDisk {
            id: pin.id.clone(),
            dir: dir.to_path_buf(),
            needed: needed + DISK_HEADROOM_BYTES,
            free,
        }),
        _ => Ok(()),
    }
}

/// Free space on the volume holding `path`, from the mount point that is its longest prefix.
pub fn disk_free_bytes(path: &Path) -> Option<u64> {
    let path = fs::canonicalize(path).ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .iter()
        .filter(|d| path.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::zen::Catalog;

    pub(crate) const WEIGHTS: &[u8] = b"GGUF zen test weights";
    pub(crate) const LICENSE: &[u8] = b"Apache License 2.0";
    pub(crate) const NOTICE: &[u8] = b"Zen test NOTICE";

    pub(crate) fn sha(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    pub(crate) fn pin() -> ZenPin {
        let f = |path: &str, bytes: &[u8]| {
            serde_json::json!({"path": path, "size": bytes.len(), "sha256": sha(bytes)})
        };
        let json = serde_json::json!({
            "version": 1,
            "pins": [{
                "id": "zen-test-1b", "repo": "zenlm/zen-test",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "license": "apache-2.0", "params": "1B", "rank": 1, "memory_bytes": 1,
                "weights": f("zen-test.gguf", WEIGHTS),
                "files": [f("LICENSE", LICENSE), f("NOTICE", NOTICE)]
            }]
        });
        Catalog::parse(&json.to_string()).unwrap().pins.remove(0)
    }

    pub(crate) fn source_dir(dir: &Path) {
        fs::write(dir.join("zen-test.gguf"), WEIGHTS).unwrap();
        fs::write(dir.join("LICENSE"), LICENSE).unwrap();
        fs::write(dir.join("NOTICE"), NOTICE).unwrap();
    }

    fn installed(store: &ModelStore, pin: &ZenPin) {
        let src = tempfile::tempdir().unwrap();
        source_dir(src.path());
        for f in pin.all_files() {
            store.install(pin, f, &src.path().join(&f.path)).unwrap();
        }
    }

    #[test]
    fn installed_files_verify_and_sit_in_the_hub_layout() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let model = store.verify(&pin).unwrap();
        assert_eq!(
            model.weights,
            root.path()
                .join("models--zenlm--zen-test/snapshots")
                .join(&pin.revision)
                .join("zen-test.gguf")
        );
        assert_eq!(fs::read(&model.weights).unwrap(), WEIGHTS);
        assert!(root
            .path()
            .join("models--zenlm--zen-test/blobs")
            .join(sha(WEIGHTS))
            .is_file());
        assert_eq!(store.missing_bytes(&pin), 0);
    }

    #[test]
    fn a_flipped_byte_is_rejected() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let weights = store.snapshot_dir(&pin).join("zen-test.gguf");
        let mut bytes = fs::read(&weights).unwrap();
        bytes[0] ^= 1;
        fs::write(&weights, bytes).unwrap();
        match store.verify(&pin).unwrap_err() {
            ZenError::Corrupt { expected, actual, .. } => {
                assert_eq!(expected, sha(WEIGHTS));
                assert_ne!(actual, expected);
            }
            other => panic!("{other}"),
        }
    }

    #[test]
    fn reinstalling_over_a_corrupt_copy_repairs_it() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        fs::write(store.snapshot_dir(&pin).join("zen-test.gguf"), b"bad").unwrap();
        installed(&store, &pin);
        store.verify(&pin).unwrap();
    }

    #[test]
    fn a_truncated_file_is_rejected_without_hashing() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let notice = store.snapshot_dir(&pin).join("NOTICE");
        fs::write(&notice, &NOTICE[..3]).unwrap();
        assert!(matches!(
            store.verify(&pin).unwrap_err(),
            ZenError::Corrupt { actual_size: 3, .. }
        ));
    }

    #[test]
    fn a_missing_pin_is_a_local_error() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let err = store.verify(&pin).unwrap_err();
        assert!(matches!(err, ZenError::Missing { .. }));
        assert!(err.to_string().contains("hanzo-engine zen pull zen-test-1b"));
        assert_eq!(store.missing_bytes(&pin), pin.total_bytes());
    }

    #[test]
    fn install_refuses_bytes_that_do_not_match_and_leaves_nothing() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let src = tempfile::tempdir().unwrap();
        let bad = src.path().join("zen-test.gguf");
        fs::write(&bad, b"GGUF something else entirely").unwrap();
        assert!(matches!(
            store.install(&pin, &pin.weights, &bad).unwrap_err(),
            ZenError::Corrupt { .. }
        ));
        assert!(!store.snapshot_dir(&pin).join("zen-test.gguf").exists());
        let blobs = root.path().join("models--zenlm--zen-test/blobs");
        assert_eq!(fs::read_dir(blobs).unwrap().count(), 0);
    }

    #[test]
    fn missing_bytes_credits_a_resumable_partial() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let partial = store.blob(&pin, &pin.weights).with_extension(HUB_PARTIAL_EXT);
        fs::create_dir_all(partial.parent().unwrap()).unwrap();
        fs::write(&partial, &WEIGHTS[..5]).unwrap();
        assert_eq!(store.missing_bytes(&pin), pin.total_bytes() - 5);
    }

    #[test]
    fn disk_preflight_refuses_a_short_volume_and_allows_an_unknown_one() {
        let pin = pin();
        let dir = Path::new("/cache");
        let err = disk_preflight(&pin, dir, 10, Some(DISK_HEADROOM_BYTES)).unwrap_err();
        assert!(matches!(err, ZenError::InsufficientDisk { needed, .. } if needed == 10 + DISK_HEADROOM_BYTES));
        disk_preflight(&pin, dir, 10, Some(DISK_HEADROOM_BYTES + 10)).unwrap();
        disk_preflight(&pin, dir, 10, None).unwrap();
    }

    /// A minimal hub: serves `resolve/<rev>/<file>` with the headers hf-hub reads, honouring Range,
    /// and records every Range it was asked for.
    struct FakeHub {
        endpoint: String,
        ranges: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl FakeHub {
        fn start(commit: &str, files: Vec<(&'static str, Vec<u8>, String)>) -> Self {
            use std::io::{BufRead, BufReader};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let ranges = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let seen = ranges.clone();
            let commit = commit.to_string();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let mut stream = stream.unwrap();
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                    let mut range = None;
                    loop {
                        let mut h = String::new();
                        if reader.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
                            break;
                        }
                        if let Some(v) = h.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            range = Some(v.trim().to_string());
                        }
                    }
                    let name = path.rsplit('/').next().unwrap_or("");
                    let Some((_, body, etag)) = files.iter().find(|(n, _, _)| *n == name) else {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                        continue;
                    };
                    let spec = range.clone().unwrap_or_else(|| "0-".to_string());
                    seen.lock().unwrap().push(spec.clone());
                    let (a, b) = spec.split_once('-').unwrap();
                    let start: usize = a.parse().unwrap();
                    let end: usize = if b.is_empty() { body.len() - 1 } else { b.parse().unwrap() };
                    let chunk = &body[start..=end.min(body.len() - 1)];
                    let head = format!(
                        "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {commit}\r\netag: \"{etag}\"\r\n\
                         content-range: bytes {start}-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        start + chunk.len() - 1,
                        body.len(),
                        chunk.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(chunk);
                }
            });
            Self { endpoint, ranges }
        }

        fn honest(pin: &ZenPin) -> Self {
            Self::start(
                &pin.revision,
                vec![
                    ("zen-test.gguf", WEIGHTS.to_vec(), sha(WEIGHTS)),
                    ("LICENSE", LICENSE.to_vec(), sha(LICENSE)),
                    ("NOTICE", NOTICE.to_vec(), sha(NOTICE)),
                ],
            )
        }

        fn body_requests(&self) -> Vec<String> {
            self.ranges
                .lock()
                .unwrap()
                .iter()
                .filter(|r| r.as_str() != "0-0")
                .cloned()
                .collect()
        }
    }

    #[test]
    fn pull_fetches_the_pin_and_a_second_pull_downloads_nothing() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let hub = FakeHub::honest(&pin);
        let model = store.pull(&pin, &hub.endpoint, false).unwrap();
        assert_eq!(fs::read(&model.weights).unwrap(), WEIGHTS);
        let fetched = hub.body_requests().len();
        assert_eq!(fetched, 3);
        store.pull(&pin, &hub.endpoint, false).unwrap();
        assert_eq!(hub.body_requests().len(), fetched);
    }

    #[test]
    fn pull_rejects_tampered_bytes_and_keeps_none_of_them() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let tampered = b"GGUF zen evil weights".to_vec();
        assert_eq!(tampered.len(), WEIGHTS.len());
        let hub = FakeHub::start(
            &pin.revision,
            vec![("zen-test.gguf", tampered, sha(WEIGHTS))],
        );
        let err = store.pull(&pin, &hub.endpoint, false).unwrap_err();
        assert!(matches!(err, ZenError::Corrupt { .. }), "{err}");
        assert!(fs::symlink_metadata(store.snapshot_dir(&pin).join("zen-test.gguf")).is_err());
        assert!(!store.blob(&pin, &pin.weights).exists());
    }

    #[test]
    fn pull_rejects_a_hub_that_serves_another_revision() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let other = "f".repeat(40);
        let hub = FakeHub::start(&other, vec![("zen-test.gguf", WEIGHTS.to_vec(), sha(WEIGHTS))]);
        match store.pull(&pin, &hub.endpoint, false).unwrap_err() {
            ZenError::WrongRevision { served, .. } => assert_eq!(served, other),
            e => panic!("{e}"),
        }
        let served = store.repo_dir(&pin).join("snapshots").join(&other).join("zen-test.gguf");
        assert!(fs::symlink_metadata(served).is_err());
        assert!(!store.repo_dir(&pin).join("refs").join(&pin.revision).exists());
    }

    #[test]
    fn pull_resumes_a_partial_download_from_where_it_stopped() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let partial = store.blob(&pin, &pin.weights).with_extension(HUB_PARTIAL_EXT);
        fs::create_dir_all(partial.parent().unwrap()).unwrap();
        fs::write(&partial, &WEIGHTS[..7]).unwrap();
        let hub = FakeHub::honest(&pin);
        let model = store.pull(&pin, &hub.endpoint, false).unwrap();
        assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
        assert!(hub.body_requests().contains(&"7-".to_string()), "{:?}", hub.body_requests());
    }

    #[test]
    fn pull_repairs_a_corrupt_copy_already_in_the_cache() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        fs::write(store.snapshot_dir(&pin).join("zen-test.gguf"), b"bad").unwrap();
        let hub = FakeHub::honest(&pin);
        store.pull(&pin, &hub.endpoint, false).unwrap();
        assert_eq!(hub.body_requests().len(), 1);
    }

    #[test]
    fn disk_free_is_known_for_a_real_directory() {
        let root = tempfile::tempdir().unwrap();
        assert!(disk_free_bytes(root.path()).is_some_and(|b| b > 0));
    }
}
