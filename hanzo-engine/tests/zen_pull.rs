//! `ModelStore::pull` against a local hub: what it fetches, what it keeps, and what it never touches.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hanzo_engine::zen::{Catalog, ModelStore, ZenError, ZenPin};
use sha2::{Digest, Sha256};

const WEIGHTS: &[u8] = b"GGUF zen test weights";
const TAMPERED: &[u8] = b"GGUF zen evil weights";
const LICENSE: &[u8] = b"Apache License 2.0";
const NOTICE: &[u8] = b"Zen test NOTICE";
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn pin() -> ZenPin {
    let f = |path: &str, bytes: &[u8]| serde_json::json!({"path": path, "size": bytes.len(), "sha256": sha(bytes)});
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

/// How the fake hub answers a Range request.
#[derive(Clone, Copy, PartialEq)]
enum Range {
    Honour,
    Ignore,
    // 206 Partial Content, but the whole file from byte 0, as `Content-Range` then says.
    FromZero,
    // 206 one byte before the asked offset, as `Content-Range` then says.
    OneEarly,
    // 206 from the asked offset with no `Content-Range` at all.
    NoContentRange,
}

/// Serves `/<repo>/resolve/<rev>/<file>` and records each request as `<path> <range start or ->`.
struct FakeHub {
    endpoint: String,
    requests: Arc<Mutex<Vec<String>>>,
}

impl FakeHub {
    fn start(files: Vec<(&'static str, Vec<u8>)>, mode: Range) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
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
                        range = Some(v.trim().trim_end_matches('-').to_string());
                    }
                }
                seen.lock().unwrap().push(format!(
                    "{path} {}",
                    range.clone().unwrap_or_else(|| "-".into())
                ));
                let name = path.rsplit('/').next().unwrap_or("");
                let Some((_, body)) = files.iter().find(|(n, _)| *n == name) else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                    continue;
                };
                let asked = range.map(|r| r.parse::<usize>().unwrap()).unwrap_or(0);
                let start = match mode {
                    Range::Honour | Range::NoContentRange => asked,
                    Range::OneEarly => asked.saturating_sub(1),
                    Range::Ignore | Range::FromZero => 0,
                };
                let partial = asked > 0 && mode != Range::Ignore;
                let chunk = &body[start.min(body.len())..];
                let status = if partial && mode == Range::NoContentRange {
                    "206 Partial Content".to_string()
                } else if partial {
                    format!(
                        "206 Partial Content\r\ncontent-range: bytes {start}-{}/{}",
                        body.len() - 1,
                        body.len()
                    )
                } else {
                    "200 OK".to_string()
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    chunk.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(chunk);
            }
        });
        Self { endpoint, requests }
    }

    fn honest() -> Self {
        Self::start(
            vec![
                ("zen-test.gguf", WEIGHTS.to_vec()),
                ("LICENSE", LICENSE.to_vec()),
                ("NOTICE", NOTICE.to_vec()),
            ],
            Range::Honour,
        )
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

fn repo(root: &Path) -> PathBuf {
    root.join("models--zenlm--zen-test")
}

fn blob(root: &Path, bytes: &[u8]) -> PathBuf {
    repo(root).join("blobs").join(sha(bytes))
}

fn part(root: &Path) -> PathBuf {
    blob(root, WEIGHTS).with_extension("part")
}

fn weights_link(store: &ModelStore) -> PathBuf {
    store.snapshot_dir(&pin()).join("zen-test.gguf")
}

#[test]
fn fetches_the_pin_at_its_commit_and_a_second_pull_downloads_nothing() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::honest();
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(&model.weights).unwrap(), WEIGHTS);
    let requests = hub.requests();
    assert_eq!(requests.len(), 3);
    let prefix = format!("/zenlm/zen-test/resolve/{REVISION}/");
    assert!(
        requests.iter().all(|r| r.starts_with(&prefix)),
        "{requests:?}"
    );
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(
        hub.requests().len(),
        3,
        "a verified pin is not fetched again"
    );
}

#[test]
fn rejects_tampered_bytes_and_keeps_none_of_them() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::start(vec![("zen-test.gguf", TAMPERED.to_vec())], Range::Honour);
    let err = store.pull(&pin(), &hub.endpoint, false).unwrap_err();
    assert!(matches!(err, ZenError::Corrupt { .. }), "{err}");
    assert!(fs::symlink_metadata(weights_link(&store)).is_err());
    assert!(!blob(root.path(), WEIGHTS).exists());
    assert!(!part(root.path()).exists());
}

#[test]
fn never_writes_more_than_the_pinned_size() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let mut padded = WEIGHTS.to_vec();
    padded.extend_from_slice(&[0u8; 4096]);
    let hub = FakeHub::start(
        vec![
            ("zen-test.gguf", padded),
            ("LICENSE", LICENSE.to_vec()),
            ("NOTICE", NOTICE.to_vec()),
        ],
        Range::Honour,
    );
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
}

#[test]
fn resumes_a_partial_download_from_where_it_stopped() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
    fs::write(part(root.path()), &WEIGHTS[..7]).unwrap();
    assert_eq!(store.missing_bytes(&pin()), pin().total_bytes() - 7);
    let hub = FakeHub::honest();
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    let wanted = format!("/zenlm/zen-test/resolve/{REVISION}/zen-test.gguf 7");
    assert!(hub.requests().contains(&wanted), "{:?}", hub.requests());
}

#[test]
fn starts_over_when_the_hub_ignores_range() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
    fs::write(part(root.path()), &WEIGHTS[..7]).unwrap();
    let hub = FakeHub::start(
        vec![
            ("zen-test.gguf", WEIGHTS.to_vec()),
            ("LICENSE", LICENSE.to_vec()),
            ("NOTICE", NOTICE.to_vec()),
        ],
        Range::Ignore,
    );
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
}

#[test]
fn a_part_longer_than_the_file_is_discarded() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
    fs::write(part(root.path()), [7u8; 4096]).unwrap();
    let hub = FakeHub::honest();
    store.pull(&pin(), &hub.endpoint, false).unwrap();
}

#[test]
fn a_part_with_wrong_bytes_is_fetched_again_from_the_start() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
    fs::write(part(root.path()), b"XXXXXXX").unwrap();
    let hub = FakeHub::honest();
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
    let weights = format!("/zenlm/zen-test/resolve/{REVISION}/zen-test.gguf");
    assert_eq!(
        hub.requests()
            .iter()
            .filter(|r| r.starts_with(&weights))
            .count(),
        2,
        "{:?}",
        hub.requests()
    );
}

#[test]
fn a_partial_answer_from_the_wrong_offset_is_not_appended() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
    fs::write(part(root.path()), &WEIGHTS[..7]).unwrap();
    let hub = FakeHub::start(
        vec![
            ("zen-test.gguf", WEIGHTS.to_vec()),
            ("LICENSE", LICENSE.to_vec()),
            ("NOTICE", NOTICE.to_vec()),
        ],
        Range::FromZero,
    );
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
}

#[test]
fn a_partial_answer_at_another_offset_or_without_a_range_restarts_the_file() {
    for mode in [Range::OneEarly, Range::NoContentRange] {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
        fs::write(part(root.path()), &WEIGHTS[..7]).unwrap();
        let hub = FakeHub::start(
            vec![
                ("zen-test.gguf", WEIGHTS.to_vec()),
                ("LICENSE", LICENSE.to_vec()),
                ("NOTICE", NOTICE.to_vec()),
            ],
            mode,
        );
        let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
        assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
        let fresh = format!("/zenlm/zen-test/resolve/{REVISION}/zen-test.gguf -");
        assert!(hub.requests().contains(&fresh), "{:?}", hub.requests());
    }
}

#[cfg(unix)]
#[test]
fn a_planted_part_link_is_never_written_through() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let outside = tempfile::tempdir().unwrap();
    let precious = outside.path().join("precious.txt");
    fs::write(&precious, b"user data").unwrap();
    fs::create_dir_all(repo(root.path()).join("blobs")).unwrap();
    std::os::unix::fs::symlink(&precious, part(root.path())).unwrap();
    let hub = FakeHub::honest();
    let model = store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(&precious).unwrap(), b"user data");
    assert_eq!(fs::read(model.weights).unwrap(), WEIGHTS);
}

#[test]
fn repairs_a_corrupt_copy_and_fetches_only_that_file() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::honest();
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    fs::write(weights_link(&store), b"bad").unwrap();
    assert!(store.verify(&pin()).is_err());
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(hub.requests().len(), 4);
    store.verify(&pin()).unwrap();
}

#[test]
fn recovers_from_a_link_whose_blob_was_deleted() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::honest();
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    fs::remove_file(blob(root.path(), WEIGHTS)).unwrap();
    assert!(matches!(
        store.verify(&pin()).unwrap_err(),
        ZenError::Missing { .. }
    ));
    store.pull(&pin(), &hub.endpoint, false).unwrap();
}

#[cfg(unix)]
#[test]
fn replacing_a_bad_entry_never_deletes_what_it_links_to_outside_the_pin() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let outside = tempfile::tempdir().unwrap();
    let precious = outside.path().join("precious.txt");
    fs::write(&precious, b"user data").unwrap();
    let link = weights_link(&store);
    fs::create_dir_all(link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&precious, &link).unwrap();
    let hub = FakeHub::honest();
    store.pull(&pin(), &hub.endpoint, false).unwrap();
    assert_eq!(fs::read(&precious).unwrap(), b"user data");
    assert_eq!(fs::read(&link).unwrap(), WEIGHTS);
}

#[test]
fn a_hub_without_the_file_is_an_error_that_leaves_nothing() {
    let root = tempfile::tempdir().unwrap();
    let store = ModelStore::new(root.path());
    let hub = FakeHub::start(vec![], Range::Honour);
    let err = store.pull(&pin(), &hub.endpoint, false).unwrap_err();
    assert!(matches!(err, ZenError::Download { .. }), "{err}");
    assert!(err.to_string().contains("404"), "{err}");
    assert!(fs::symlink_metadata(weights_link(&store)).is_err());
}
