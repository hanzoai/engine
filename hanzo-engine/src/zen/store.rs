use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use reqwest::blocking::Response;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};

use super::{io_err, lock_file, PinnedFile, ZenError, ZenPin};

/// Disk left free after a pull or import, so the cache never fills the volume.
pub const DISK_HEADROOM_BYTES: u64 = 512 << 20;

const HASH_CHUNK: usize = 1 << 20;
const DOWNLOAD_ATTEMPTS: usize = 5;
const RETRY_WAIT: Duration = Duration::from_secs(2);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const USER_AGENT: &str = concat!("hanzo-engine/", env!("CARGO_PKG_VERSION"));
const PART_EXT: &str = "part";
const LINK_EXT: &str = "link";
// Beside the `models--*` repos, so it shares their volume and hub tools skip it.
const LOAD_DIR: &str = "hanzo-zen";
const IMPORT_EXT: &str = "import";
const LOCK_EXT: &str = "lock";
const PROGRESS_TEMPLATE: &str = "{msg} [{bar:30}] {bytes}/{total_bytes} {bytes_per_sec}";

/// A pin whose every file was just hashed and matched: `dir` is its snapshot, a plain local path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedModel {
    pub dir: PathBuf,
    pub weights: PathBuf,
}

/// The shared hub cache in the hub's own layout; nothing a server sends decides a path in it.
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

    fn blobs_dir(&self, pin: &ZenPin) -> PathBuf {
        self.repo_dir(pin).join("blobs")
    }

    pub fn snapshot_dir(&self, pin: &ZenPin) -> PathBuf {
        self.repo_dir(pin).join("snapshots").join(&pin.revision)
    }

    fn blob(&self, pin: &ZenPin, file: &PinnedFile) -> PathBuf {
        self.blobs_dir(pin).join(&file.sha256)
    }

    fn pointer(&self, pin: &ZenPin, file: &PinnedFile) -> PathBuf {
        self.snapshot_dir(pin).join(&file.path)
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

    // The GGUF loader reads optional configs beside the weights, so a load reads only pinned links.
    pub fn load_dir(&self, pin: &ZenPin) -> PathBuf {
        self.root.join(LOAD_DIR).join(&pin.id)
    }

    fn load_lock(&self, pin: &ZenPin) -> PathBuf {
        self.root
            .join(LOAD_DIR)
            .join(format!("{}.{LOCK_EXT}", pin.id))
    }

    /// `hanzo-zen/`, made a real directory: a link there would aim every load dir outside the cache.
    fn load_root(&self) -> Result<PathBuf, ZenError> {
        let root = self.root.join(LOAD_DIR);
        if fs::symlink_metadata(&root).is_ok_and(|m| !m.is_dir()) {
            remove_if_present(&root)?;
        }
        fs::create_dir_all(&root).map_err(io_err(format!("creating {}", root.display())))?;
        Ok(root)
    }

    /// Verify the pin, then point its load directory at exactly those files.
    pub fn prepare_load(&self, pin: &ZenPin) -> Result<VerifiedModel, ZenError> {
        self.verify(pin)?;
        self.load_root()?;
        let dir = self.load_dir(pin);
        let mut lock = lock_file(&self.load_lock(pin))?;
        let _held = lock
            .write()
            .map_err(io_err(format!("locking {}", dir.display())))?;
        if fs::symlink_metadata(&dir).is_ok_and(|m| !m.is_dir()) {
            remove_if_present(&dir)?;
        }
        let pinned: HashSet<&str> = pin.all_files().map(|f| f.path.as_str()).collect();
        for rel in list_files(&dir)? {
            if !pinned.contains(rel.as_str()) {
                remove_if_present(&dir.join(rel))?;
            }
        }
        for file in pin.all_files() {
            let source = fs::canonicalize(self.pointer(pin, file)).map_err(io_err(format!(
                "resolving {}",
                self.pointer(pin, file).display()
            )))?;
            let target = dir.join(&file.path);
            let parent = target.parent().expect("target has a parent");
            fs::create_dir_all(parent).map_err(io_err(format!("creating {}", parent.display())))?;
            let tmp = target.with_extension(format!("{LINK_EXT}.{}", std::process::id()));
            remove_if_present(&tmp)?;
            fs::hard_link(&source, &tmp).map_err(io_err(format!(
                "linking {} (the load directory must be on the cache's volume)",
                tmp.display()
            )))?;
            fs::rename(&tmp, &target).map_err(io_err(format!("placing {}", target.display())))?;
            // rename is a no-op when both names already link the same file, leaving tmp behind.
            remove_if_present(&tmp)?;
        }
        Ok(VerifiedModel {
            weights: dir.join(&pin.weights.path),
            dir,
        })
    }

    fn verify_file(&self, pin: &ZenPin, file: &PinnedFile) -> Result<(), ZenError> {
        let path = self.pointer(pin, file);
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
        check_digest(pin, file, &path, size)
    }

    /// Bytes a pull still has to fetch: files absent or the wrong size, less any resumable part.
    pub fn missing_bytes(&self, pin: &ZenPin) -> u64 {
        pin.all_files()
            .filter(|f| fs::metadata(self.pointer(pin, f)).map(|m| m.len()).ok() != Some(f.size))
            .map(|f| f.size - self.resumable(pin, f))
            .sum()
    }

    /// Bytes an import has to copy: every file that does not verify, in full.
    pub(crate) fn absent_bytes(&self, pin: &ZenPin) -> u64 {
        pin.all_files()
            .filter(|f| self.verify_file(pin, f).is_err())
            .map(|f| f.size)
            .sum()
    }

    fn resumable(&self, pin: &ZenPin, file: &PinnedFile) -> u64 {
        part_len(&self.blob(pin, file).with_extension(PART_EXT))
            .filter(|&len| len <= file.size)
            .unwrap_or(0)
    }

    /// Drop the pins' load dirs: their hard links would keep a deleted snapshot's blobs on disk.
    pub fn remove_load_dirs<'p>(
        &self,
        pins: impl IntoIterator<Item = &'p ZenPin>,
    ) -> Result<(), ZenError> {
        for pin in pins {
            let dir = self.load_dir(pin);
            if fs::symlink_metadata(&dir).is_err() {
                continue;
            }
            self.load_root()?;
            let mut lock = lock_file(&self.load_lock(pin))?;
            let _held = lock
                .write()
                .map_err(io_err(format!("locking {}", dir.display())))?;
            match fs::symlink_metadata(&dir) {
                Ok(m) if m.is_dir() => fs::remove_dir_all(&dir)
                    .map_err(io_err(format!("removing {}", dir.display())))?,
                Ok(_) => remove_if_present(&dir)?,
                Err(_) => {}
            }
        }
        Ok(())
    }

    pub(crate) fn check_disk(&self, pin: &ZenPin, needed: u64) -> Result<(), ZenError> {
        if needed == 0 {
            return Ok(());
        }
        fs::create_dir_all(&self.root)
            .map_err(io_err(format!("creating {}", self.root.display())))?;
        disk_preflight(pin, &self.root, needed, disk_free_bytes(&self.root))
    }

    /// Fetch every file that does not verify, at the pinned commit; only matching digests are kept.
    pub fn pull(
        &self,
        pin: &ZenPin,
        endpoint: &str,
        progress: bool,
    ) -> Result<VerifiedModel, ZenError> {
        let mut todo = Vec::new();
        for file in pin.all_files() {
            match self.verify_file(pin, file) {
                Ok(()) => {}
                Err(ZenError::Missing { .. } | ZenError::Corrupt { .. }) => {
                    self.remove_entry(pin, file)?;
                    todo.push(file);
                }
                Err(e) => return Err(e),
            }
        }
        let needed = todo.iter().map(|f| f.size - self.resumable(pin, f)).sum();
        self.check_disk(pin, needed)?;
        if !todo.is_empty() {
            let client = Client::builder()
                .user_agent(USER_AGENT)
                .connect_timeout(CONNECT_TIMEOUT)
                .build()
                .map_err(|e| ZenError::Client(e.to_string()))?;
            let blobs = self.blobs_dir(pin);
            fs::create_dir_all(&blobs).map_err(io_err(format!("creating {}", blobs.display())))?;
            for file in todo {
                let url = format!(
                    "{}/{}/resolve/{}/{}",
                    endpoint.trim_end_matches('/'),
                    pin.repo,
                    pin.revision,
                    file.path
                );
                let part = self.blob(pin, file).with_extension(PART_EXT);
                let resumed = self.resumable(pin, file) > 0;
                download(&client, &url, &part, pin, file, progress)?;
                let mut checked = check_digest(pin, file, &part, file.size);
                if checked.is_err() && resumed {
                    // The kept part was bad, not necessarily the hub: fetch the whole file once more.
                    remove_if_present(&part)?;
                    download(&client, &url, &part, pin, file, progress)?;
                    checked = check_digest(pin, file, &part, file.size);
                }
                if let Err(e) = checked {
                    remove_if_present(&part)?;
                    return Err(e);
                }
                self.place(pin, file, &part)?;
            }
        }
        self.verify(pin)
    }

    /// Copy one pinned file into the cache; nothing lands in the snapshot unless its bytes match.
    pub fn install(&self, pin: &ZenPin, file: &PinnedFile, src: &Path) -> Result<(), ZenError> {
        if self.verify_file(pin, file).is_ok() {
            return Ok(());
        }
        let size = fs::metadata(src)
            .map_err(io_err(format!("reading {}", src.display())))?
            .len();
        check_size(pin, file, src, size)?;
        let blobs = self.blobs_dir(pin);
        fs::create_dir_all(&blobs).map_err(io_err(format!("creating {}", blobs.display())))?;
        let tmp = self.blob(pin, file).with_extension(IMPORT_EXT);
        let copied = copy_hashing(src, &tmp);
        let checked = copied.and_then(|(actual, size)| {
            if size == file.size && actual == file.sha256 {
                Ok(())
            } else {
                Err(corrupt(pin, file, src, actual, size))
            }
        });
        if let Err(e) = checked {
            remove_if_present(&tmp)?;
            return Err(e);
        }
        self.remove_entry(pin, file)?;
        self.place(pin, file, &tmp)
    }

    /// Move a checked temp file to its blob and link the snapshot entry to it.
    fn place(&self, pin: &ZenPin, file: &PinnedFile, tmp: &Path) -> Result<(), ZenError> {
        let blob = self.blob(pin, file);
        fs::rename(tmp, &blob).map_err(io_err(format!("placing {}", blob.display())))?;
        let pointer = self.pointer(pin, file);
        let dir = pointer.parent().expect("pointer has a parent");
        fs::create_dir_all(dir).map_err(io_err(format!("creating {}", dir.display())))?;
        link(&blob, &pointer, file)
    }

    /// Remove a snapshot entry; a linked blob goes too only when it is this pin's own blob.
    fn remove_entry(&self, pin: &ZenPin, file: &PinnedFile) -> Result<(), ZenError> {
        let pointer = self.pointer(pin, file);
        let meta = match fs::symlink_metadata(&pointer) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(io_err(format!("reading {}", pointer.display()))(e)),
        };
        if meta.file_type().is_symlink() {
            let own = self.blob(pin, file);
            let target = fs::read_link(&pointer)
                .ok()
                .map(|t| pointer.parent().expect("pointer has a parent").join(t));
            let is_own = matches!(
                (target.as_deref().map(fs::canonicalize), fs::canonicalize(&own)),
                (Some(Ok(t)), Ok(o)) if t == o
            );
            if is_own {
                remove_if_present(&own)?;
            }
        }
        fs::remove_file(&pointer).map_err(io_err(format!("removing {}", pointer.display())))
    }
}

/// GET `url` into `part`, resuming from its length, never writing past `file.size`.
fn download(
    client: &Client,
    url: &str,
    part: &Path,
    pin: &ZenPin,
    file: &PinnedFile,
    progress: bool,
) -> Result<(), ZenError> {
    let bar = progress.then(|| {
        let bar = ProgressBar::new(file.size);
        bar.set_style(
            ProgressStyle::with_template(PROGRESS_TEMPLATE)
                .expect("template parses")
                .progress_chars("=> "),
        );
        bar.set_message(file.path.clone());
        bar
    });
    let fail = |message: String| ZenError::Download {
        id: pin.id.clone(),
        file: file.path.clone(),
        message,
    };
    let mut last_error = String::new();
    for attempt in 0..DOWNLOAD_ATTEMPTS {
        if attempt > 0 {
            std::thread::sleep(RETRY_WAIT);
        }
        let mut start = match fs::symlink_metadata(part) {
            Ok(m) if m.is_file() => m.len(),
            Ok(_) => {
                remove_if_present(part)?;
                0
            }
            Err(_) => 0,
        };
        if start > file.size {
            remove_if_present(part)?;
            start = 0;
        }
        if start == file.size {
            break;
        }
        let mut request = client.get(url);
        if start > 0 {
            request = request.header(RANGE, format!("bytes={start}-"));
        }
        let mut response = match request.send() {
            Ok(r) => r,
            Err(e) => {
                last_error = e.to_string();
                continue;
            }
        };
        let append = match response.status() {
            StatusCode::PARTIAL_CONTENT if start > 0 => match content_range_start(&response) {
                Some(s) if s == start => true,
                Some(0) => false,
                other => {
                    remove_if_present(part)?;
                    last_error =
                        format!("asked for byte {start}, got a partial answer from {other:?}");
                    continue;
                }
            },
            StatusCode::OK | StatusCode::PARTIAL_CONTENT => false,
            status if status.is_server_error() => {
                last_error = format!("HTTP {status}");
                continue;
            }
            status => return Err(fail(format!("HTTP {status} from {url}"))),
        };
        if !append {
            start = 0;
        }
        let mut out = open_part(part, append)?;
        if let Some(bar) = &bar {
            bar.set_position(start);
        }
        let mut body = (&mut response).take(file.size - start);
        let mut buf = vec![0u8; HASH_CHUNK];
        loop {
            let n = match body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) => {
                    last_error = e.to_string();
                    break;
                }
            };
            out.write_all(&buf[..n])
                .map_err(io_err(format!("writing {}", part.display())))?;
            if let Some(bar) = &bar {
                bar.inc(n as u64);
            }
        }
        out.sync_all()
            .map_err(io_err(format!("flushing {}", part.display())))?;
    }
    if let Some(bar) = bar {
        bar.finish();
    }
    let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if have == file.size {
        Ok(())
    } else {
        Err(fail(format!(
            "stopped at {have} of {} bytes after {DOWNLOAD_ATTEMPTS} attempts: {last_error}; run the pull again to resume",
            file.size
        )))
    }
}

fn corrupt(pin: &ZenPin, file: &PinnedFile, path: &Path, actual: String, size: u64) -> ZenError {
    ZenError::Corrupt {
        id: pin.id.clone(),
        path: path.to_path_buf(),
        expected: file.sha256.clone(),
        actual,
        expected_size: file.size,
        actual_size: size,
    }
}

fn check_size(pin: &ZenPin, file: &PinnedFile, path: &Path, size: u64) -> Result<(), ZenError> {
    if size == file.size {
        Ok(())
    } else {
        Err(corrupt(
            pin,
            file,
            path,
            "not hashed: size differs".into(),
            size,
        ))
    }
}

fn check_digest(pin: &ZenPin, file: &PinnedFile, path: &Path, size: u64) -> Result<(), ZenError> {
    check_size(pin, file, path, size)?;
    let actual = hash_file(path)?;
    if actual == file.sha256 {
        Ok(())
    } else {
        Err(corrupt(pin, file, path, actual, size))
    }
}

fn remove_if_present(path: &Path) -> Result<(), ZenError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_err(format!("removing {}", path.display()))(e)),
    }
}

/// The start offset a 206's `Content-Range: bytes <start>-<end>/<size>` names.
fn content_range_start(response: &Response) -> Option<u64> {
    let value = response.headers().get(CONTENT_RANGE)?.to_str().ok()?;
    value
        .strip_prefix("bytes ")?
        .split('-')
        .next()?
        .parse()
        .ok()
}

/// A partial download's length; anything but a plain file is not one, so it is never followed.
fn part_len(part: &Path) -> Option<u64> {
    fs::symlink_metadata(part)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len())
}

/// Append to the plain file `part`, or start it afresh; neither opens through a link.
fn open_part(part: &Path, append: bool) -> Result<fs::File, ZenError> {
    let mut options = fs::OpenOptions::new();
    if append {
        options.append(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
    } else {
        remove_if_present(part)?;
        options.write(true).create_new(true);
    }
    options
        .open(part)
        .map_err(io_err(format!("opening {}", part.display())))
}

/// Every entry under `dir` that is not a directory, links included and never followed.
fn list_files(dir: &Path) -> Result<Vec<String>, ZenError> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                walk(root, &path, out)?;
            } else if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    match walk(dir, dir, &mut out) {
        Ok(()) => Ok(out),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(out),
        Err(e) => Err(io_err(format!("listing {}", dir.display()))(e)),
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
    remove_if_present(dst)?;
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)
        .map_err(io_err(format!("creating {}", dst.display())))?;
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

/// Refuse when `free` cannot hold `needed` plus headroom; an unknown free size is left to the write.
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

/// Space available to this user on the filesystem holding `path`.
#[cfg(unix)]
#[allow(clippy::useless_conversion)] // statvfs field widths differ by platform (u32 on macOS)
pub fn disk_free_bytes(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: c_path is a valid NUL-terminated string and stat a writable statvfs.
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    Some(u64::from(stat.f_bavail) * u64::from(stat.f_frsize))
}

/// Space available on the volume holding `path`, from the mount point that is its longest prefix.
#[cfg(not(unix))]
pub fn disk_free_bytes(path: &Path) -> Option<u64> {
    let path = std::path::absolute(path).ok()?;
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
        let f = |path: &str, bytes: &[u8]| serde_json::json!({"path": path, "size": bytes.len(), "sha256": sha(bytes)});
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

    pub(crate) fn installed(store: &ModelStore, pin: &ZenPin) {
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
        assert!(store.blob(&pin, &pin.weights).is_file());
        assert_eq!(store.missing_bytes(&pin), 0);
    }

    #[test]
    fn a_flipped_byte_is_rejected() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let weights = store.pointer(&pin, &pin.weights);
        let mut bytes = fs::read(&weights).unwrap();
        bytes[0] ^= 1;
        fs::write(&weights, bytes).unwrap();
        match store.verify(&pin).unwrap_err() {
            ZenError::Corrupt {
                expected, actual, ..
            } => {
                assert_eq!(expected, sha(WEIGHTS));
                assert_ne!(actual, expected);
            }
            other => panic!("{other}"),
        }
    }

    #[test]
    fn the_load_dir_holds_only_the_pinned_files() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        fs::write(
            store.snapshot_dir(&pin).join("generation_config.json"),
            b"{}",
        )
        .unwrap();
        fs::create_dir_all(store.load_dir(&pin)).unwrap();
        fs::write(store.load_dir(&pin).join("stale.json"), b"{}").unwrap();
        let model = store.prepare_load(&pin).unwrap();
        assert_eq!(model.dir, store.load_dir(&pin));
        let mut files = list_files(&model.dir).unwrap();
        files.sort();
        assert_eq!(files, ["LICENSE", "NOTICE", "zen-test.gguf"]);
        assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    }

    #[test]
    fn loading_again_leaves_only_the_pinned_files() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        store.prepare_load(&pin).unwrap();
        let model = store.prepare_load(&pin).unwrap();
        let mut files = list_files(&model.dir).unwrap();
        files.sort();
        assert_eq!(files, ["LICENSE", "NOTICE", "zen-test.gguf"]);
    }

    #[test]
    fn the_load_dir_follows_a_repaired_blob_and_refuses_a_corrupt_one() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        store.prepare_load(&pin).unwrap();
        fs::write(store.pointer(&pin, &pin.weights), b"bad").unwrap();
        assert!(store.prepare_load(&pin).is_err());
        installed(&store, &pin);
        let model = store.prepare_load(&pin).unwrap();
        assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    }

    #[test]
    fn reinstalling_over_a_corrupt_copy_repairs_it() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        fs::write(store.pointer(&pin, &pin.weights), b"bad").unwrap();
        installed(&store, &pin);
        store.verify(&pin).unwrap();
    }

    #[test]
    fn reinstalling_a_verified_pin_leaves_its_blobs_alone() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let before = fs::metadata(store.blob(&pin, &pin.weights))
            .unwrap()
            .modified()
            .unwrap();
        installed(&store, &pin);
        let after = fs::metadata(store.blob(&pin, &pin.weights))
            .unwrap()
            .modified()
            .unwrap();
        assert_eq!(before, after);
    }

    #[test]
    fn a_truncated_file_is_rejected_without_hashing() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        fs::write(store.snapshot_dir(&pin).join("NOTICE"), &NOTICE[..3]).unwrap();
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
        assert!(err
            .to_string()
            .contains("hanzo-engine zen pull zen-test-1b"));
        assert_eq!(store.missing_bytes(&pin), pin.total_bytes());
    }

    #[test]
    fn install_refuses_bytes_that_do_not_match_and_leaves_nothing() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let src = tempfile::tempdir().unwrap();
        let same_size = src.path().join("same-size.gguf");
        fs::write(&same_size, b"GGUF zen evil weights").unwrap();
        let longer = src.path().join("longer.gguf");
        fs::write(&longer, b"GGUF something else entirely").unwrap();
        for bad in [same_size, longer] {
            assert!(matches!(
                store.install(&pin, &pin.weights, &bad).unwrap_err(),
                ZenError::Corrupt { .. }
            ));
        }
        assert!(fs::symlink_metadata(store.pointer(&pin, &pin.weights)).is_err());
        assert_eq!(fs::read_dir(store.blobs_dir(&pin)).unwrap().count(), 0);
    }

    #[test]
    fn missing_bytes_credits_a_resumable_part_and_ignores_an_oversized_one() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let part = store.blob(&pin, &pin.weights).with_extension(PART_EXT);
        fs::create_dir_all(part.parent().unwrap()).unwrap();
        fs::write(&part, &WEIGHTS[..5]).unwrap();
        assert_eq!(store.missing_bytes(&pin), pin.total_bytes() - 5);
        fs::write(&part, [0u8; 64]).unwrap();
        assert_eq!(store.missing_bytes(&pin), pin.total_bytes());
    }

    #[cfg(unix)]
    #[test]
    fn loading_never_deletes_through_a_link_in_the_load_dir() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("thesis.tex"), b"user data").unwrap();
        fs::create_dir_all(store.load_dir(&pin)).unwrap();
        std::os::unix::fs::symlink(outside.path(), store.load_dir(&pin).join("evil")).unwrap();
        let model = store.prepare_load(&pin).unwrap();
        assert_eq!(
            fs::read(outside.path().join("thesis.tex")).unwrap(),
            b"user data"
        );
        let mut files = list_files(&model.dir).unwrap();
        files.sort();
        assert_eq!(files, ["LICENSE", "NOTICE", "zen-test.gguf"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_load_dir_that_is_a_link_is_replaced_not_followed() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("thesis.tex"), b"user data").unwrap();
        fs::create_dir_all(store.load_dir(&pin).parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(outside.path(), store.load_dir(&pin)).unwrap();
        let model = store.prepare_load(&pin).unwrap();
        assert_eq!(
            fs::read(outside.path().join("thesis.tex")).unwrap(),
            b"user data"
        );
        assert!(!fs::symlink_metadata(&model.dir)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    }

    #[cfg(unix)]
    #[test]
    fn a_load_root_that_is_a_link_is_replaced_not_followed() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join(&pin.id);
        fs::create_dir_all(&victim).unwrap();
        fs::write(victim.join("thesis.tex"), b"user data").unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join(LOAD_DIR)).unwrap();
        store.prepare_load(&pin).unwrap();
        assert_eq!(fs::read(victim.join("thesis.tex")).unwrap(), b"user data");
        fs::remove_dir_all(root.path().join(LOAD_DIR)).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join(LOAD_DIR)).unwrap();
        store.remove_load_dirs([&pin]).unwrap();
        assert_eq!(fs::read(victim.join("thesis.tex")).unwrap(), b"user data");
    }

    #[test]
    fn removing_load_dirs_drops_the_links_and_skips_pins_never_loaded() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        store.remove_load_dirs([&pin]).unwrap();
        assert!(!root.path().join(LOAD_DIR).exists());
        installed(&store, &pin);
        store.prepare_load(&pin).unwrap();
        store.remove_load_dirs([&pin]).unwrap();
        assert!(!store.load_dir(&pin).exists());
    }

    #[test]
    fn concurrent_loads_of_one_pin_all_succeed() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        std::thread::scope(|s| {
            let loads: Vec<_> = (0..8)
                .map(|_| s.spawn(|| (0..25).try_for_each(|_| store.prepare_load(&pin).map(drop))))
                .collect();
            for load in loads {
                load.join().unwrap().unwrap();
            }
        });
    }

    #[cfg(unix)]
    #[test]
    fn import_never_writes_through_a_planted_temp_link() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        let outside = tempfile::tempdir().unwrap();
        let precious = outside.path().join("precious.txt");
        fs::write(&precious, b"user data").unwrap();
        let tmp = store.blob(&pin, &pin.weights).with_extension(IMPORT_EXT);
        fs::create_dir_all(tmp.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&precious, &tmp).unwrap();
        installed(&store, &pin);
        assert_eq!(fs::read(&precious).unwrap(), b"user data");
        store.verify(&pin).unwrap();
    }

    #[test]
    fn import_counts_a_same_size_corrupt_file_as_needing_a_copy() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let pin = pin();
        installed(&store, &pin);
        assert_eq!(store.absent_bytes(&pin), 0);
        let mut bytes = WEIGHTS.to_vec();
        bytes[0] ^= 1;
        fs::write(store.pointer(&pin, &pin.weights), bytes).unwrap();
        assert_eq!(store.absent_bytes(&pin), pin.weights.size);
    }

    #[test]
    fn disk_preflight_refuses_a_short_volume_and_allows_an_unknown_one() {
        let pin = pin();
        let dir = Path::new("/cache");
        let err = disk_preflight(&pin, dir, 10, Some(DISK_HEADROOM_BYTES)).unwrap_err();
        assert!(
            matches!(err, ZenError::InsufficientDisk { needed, .. } if needed == 10 + DISK_HEADROOM_BYTES)
        );
        disk_preflight(&pin, dir, 10, Some(DISK_HEADROOM_BYTES + 10)).unwrap();
        disk_preflight(&pin, dir, 10, None).unwrap();
    }

    #[test]
    fn disk_free_is_known_for_a_real_directory() {
        let root = tempfile::tempdir().unwrap();
        assert!(disk_free_bytes(root.path()).is_some_and(|b| b > 0));
    }
}
