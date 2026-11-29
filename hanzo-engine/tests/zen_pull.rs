//! `ModelStore::pull` against a local hub: fetch, idempotence, tampering, a lying revision, resume,
//! repair. One test function, because it clears the proxy variables for the whole process: the hub
//! client sends every request through `HTTPS_PROXY` and does not read `NO_PROXY`.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Mutex};

use hanzo_engine::zen::{Catalog, ModelStore, ZenError, ZenPin};
use sha2::{Digest, Sha256};

const WEIGHTS: &[u8] = b"GGUF zen test weights";
const TAMPERED: &[u8] = b"GGUF zen evil weights";
const LICENSE: &[u8] = b"Apache License 2.0";
const NOTICE: &[u8] = b"Zen test NOTICE";
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const PROXY_VARS: &[&str] = &[
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "ALL_PROXY",
    "all_proxy",
];

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn pin() -> ZenPin {
    let f = |path: &str, bytes: &[u8]| {
        serde_json::json!({"path": path, "size": bytes.len(), "sha256": sha(bytes)})
    };
    let json = serde_json::json!({
        "version": 1,
        "pins": [{
            "id": "zen-test-1b", "repo": "zenlm/zen-test", "revision": REVISION,
            "license": "apache-2.0", "params": "1B", "rank": 1, "memory_bytes": 1,
            "weights": f("zen-test.gguf", WEIGHTS),
            "files": [f("LICENSE", LICENSE), f("NOTICE", NOTICE)]
        }]
    });
    Catalog::parse(&json.to_string()).unwrap().pins.remove(0)
}

/// Serves `.../resolve/<rev>/<file>` with the headers the hub client reads, honours Range, and
/// records every Range it was asked for. `etag` is what the hub claims the content hashes to.
struct FakeHub {
    endpoint: String,
    ranges: Arc<Mutex<Vec<String>>>,
}

impl FakeHub {
    fn start(commit: &str, files: Vec<(&'static str, &'static [u8], String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let ranges = Arc::new(Mutex::new(Vec::new()));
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
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                    continue;
                };
                let spec = range.unwrap_or_else(|| "0-".to_string());
                seen.lock().unwrap().push(spec.clone());
                let (a, b) = spec.split_once('-').unwrap();
                let start: usize = a.parse().unwrap();
                let end = if b.is_empty() {
                    body.len() - 1
                } else {
                    b.parse::<usize>().unwrap().min(body.len() - 1)
                };
                let chunk = &body[start..=end];
                let head = format!(
                    "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {commit}\r\netag: \"{etag}\"\r\n\
                     content-range: bytes {start}-{end}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len(),
                    chunk.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(chunk);
            }
        });
        Self { endpoint, ranges }
    }

    fn honest() -> Self {
        Self::start(
            REVISION,
            vec![
                ("zen-test.gguf", WEIGHTS, sha(WEIGHTS)),
                ("LICENSE", LICENSE, sha(LICENSE)),
                ("NOTICE", NOTICE, sha(NOTICE)),
            ],
        )
    }

    /// Body requests only; the client's `0-0` probe for size and commit is not a download.
    fn downloads(&self) -> Vec<String> {
        let ranges = self.ranges.lock().unwrap();
        ranges.iter().filter(|r| r.as_str() != "0-0").cloned().collect()
    }
}

fn repo(root: &Path) -> std::path::PathBuf {
    root.join("models--zenlm--zen-test")
}

fn fetches_then_downloads_nothing_the_second_time() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::honest();
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(&model.weights).unwrap(), WEIGHTS);
    assert_eq!(hub.downloads().len(), 3);
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(hub.downloads().len(), 3, "a verified pin is not fetched again");
}

fn rejects_tampered_bytes_and_keeps_none_of_them() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::start(REVISION, vec![("zen-test.gguf", TAMPERED, sha(WEIGHTS))]);
    let err = store.pull(&pin(), &hub.endpoint, false).unwrap_err();
    assert!(matches!(err, ZenError::Corrupt { .. }), "{err}");
    let pointer = store.snapshot_dir(&pin()).join("zen-test.gguf");
    assert!(fs::symlink_metadata(pointer).is_err());
    assert!(!repo(root.path()).join("blobs").join(sha(WEIGHTS)).exists());
}

fn rejects_a_hub_that_serves_another_revision() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let other = "f".repeat(40);
    let hub = FakeHub::start(&other, vec![("zen-test.gguf", WEIGHTS, sha(WEIGHTS))]);
    match store.pull(&pin(), &hub.endpoint, false).unwrap_err() {
        ZenError::WrongRevision { served, .. } => assert_eq!(served, other),
        e => panic!("{e}"),
    }
    let served = repo(root.path()).join("snapshots").join(&other).join("zen-test.gguf");
    assert!(fs::symlink_metadata(served).is_err());
    assert!(!repo(root.path()).join("refs").join(REVISION).exists());
}

fn resumes_a_partial_download() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let blobs = repo(root.path()).join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    fs::write(blobs.join(format!("{}.part", sha(WEIGHTS))), &WEIGHTS[..7]).unwrap();
    assert_eq!(store.missing_bytes(&pin()), pin().total_bytes() - 7);
    let hub = FakeHub::honest();
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    assert!(hub.downloads().contains(&"7-".to_string()), "{:?}", hub.downloads());
}

fn repairs_a_corrupt_copy_and_fetches_only_that_file() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::honest();
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    fs::write(store.snapshot_dir(&pin()).join("zen-test.gguf"), b"bad").unwrap();
    assert!(store.verify(&pin()).is_err());
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(hub.downloads().len(), 4);
    store.verify(&pin()).unwrap();
}

#[test]
fn pull_against_a_local_hub() {
    for var in PROXY_VARS {
        std::env::remove_var(var);
    }
    fetches_then_downloads_nothing_the_second_time();
    rejects_tampered_bytes_and_keeps_none_of_them();
    rejects_a_hub_that_serves_another_revision();
    resumes_a_partial_download();
    repairs_a_corrupt_copy_and_fetches_only_that_file();
}
