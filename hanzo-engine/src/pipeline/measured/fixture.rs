//! Shared checkpoint used by measurement and persistent prefix tests.

use std::path::{Path, PathBuf};

use crate::pipeline::{AdapterPaths, LocalModelPaths, ModelPaths};

pub(super) fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// A checkpoint of two shards in `dir`, opened by a loader that names every file.
pub(crate) fn checkpoint(dir: &Path) -> Box<dyn ModelPaths> {
    Box::new(LocalModelPaths::new(
        write(dir, "tokenizer.json", b"tok"),
        write(dir, "config.json", b"cfg"),
        write(dir, "tokenizer_config.json", b"tcfg"),
        vec![
            write(dir, "model-00002.safetensors", b"w2"),
            write(dir, "model-00001.safetensors", b"w1"),
        ],
        AdapterPaths::None,
        Some(write(dir, "generation_config.json", b"gen")),
        None,
        None,
        None,
    ))
}
