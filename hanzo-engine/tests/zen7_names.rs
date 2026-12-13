//! The Zen 7 standard: the upstream name appears in LICENSE, NOTICE, the provenance manifests,
//! and the files that must match published checkpoints, which keep the base's `config.json`
//! identifiers until vLLM and transformers register Zen 7 (`src/legacy.rs`,
//! `scripts/zen7_convert.py`, the checkpoint qualification workflow).

use std::fs;
use std::path::{Path, PathBuf};

const ALLOWED: [&str; 8] = [
    "LICENSE",
    "LICENSE-APACHE",
    "NOTICE",
    "models/manifests",
    "hanzo-engine/src/legacy.rs",
    "scripts/zen7_convert.py",
    ".github/workflows/zenlm-qualify.yml",
    "hanzo-engine/tests/zen7_names.rs",
];
const SKIP_DIRS: [&str; 3] = ["target", ".git", "node_modules"];

fn walk(root: &Path, dir: &Path, hits: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let path: PathBuf = entry.path();
        let rel = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let name = entry.file_name().to_string_lossy().into_owned();
        if ALLOWED.contains(&rel.as_str()) || SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        if name.to_ascii_lowercase().contains("qwen4") {
            hits.push(format!("{rel}: file name"));
        }
        if path.is_dir() {
            walk(root, &path, hits);
        } else if let Ok(text) = fs::read_to_string(&path) {
            for (i, line) in text.lines().enumerate() {
                if line.to_ascii_lowercase().contains("qwen4") {
                    hits.push(format!("{rel}:{}", i + 1));
                }
            }
        }
    }
}

#[test]
fn no_upstream_name_outside_attribution_and_legacy_matching() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut hits = Vec::new();
    walk(root, root, &mut hits);
    assert!(
        hits.is_empty(),
        "upstream name remains:\n{}",
        hits.join("\n")
    );
}
