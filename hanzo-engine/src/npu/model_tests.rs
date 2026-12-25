use super::*;
use crate::npu::manifest::Manifest;
use crate::npu::test_utils::{MockExecutor, MockShared, MockTokenizer};
use std::sync::atomic::Ordering;
use tempfile::TempDir;

/// Fresh model directory for build/selection tests; cleaned up when dropped.
fn fresh_model_dir() -> (std::path::PathBuf, TempDir) {
    let temp = TempDir::new().unwrap();
    let dir = temp.path().to_path_buf();
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "hi": 3},
            "unk_token": "[UNK]",
            "merges": []
        }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tokenizer_json).unwrap(),
    )
    .unwrap();
    (dir, temp)
}

fn write_manifest(dir: &std::path::Path, executor: &str) {
    std::fs::write(
        dir.join(NPU_MANIFEST_FILE),
        format!(
            r#"model_id = "build-test-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "{executor}"
numerics = "mock-fp32"
max_seq_len = 16
hidden_dim = 4

[[graphs]]
batch = 1
seq = 8
dtype = "f16"
file_name = "graph_1_8.cix"

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph_1_16.cix"
"#
        ),
    )
    .unwrap();
}

fn manifest_with_normalize() -> Manifest {
    Manifest::from_toml(
        r#"
model_id = "mock-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "mock"
numerics = "mock-fp32"
max_seq_len = 16
hidden_dim = 4

[[graphs]]
batch = 1
seq = 8
dtype = "f16"
file_name = "graph_1_8.cix"

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph_1_16.cix"

[[graphs]]
batch = 2
seq = 16
dtype = "f16"
file_name = "graph_2_16.cix"
"#,
    )
    .unwrap()
}

#[test]
fn exact_bucket_selection() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let bucket = model.select_bucket(1, 8).unwrap();
    assert_eq!((bucket.batch, bucket.seq), (1, 8));
}

#[test]
fn rounds_up_to_next_bucket() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let bucket = model.select_bucket(1, 10).unwrap();
    assert_eq!((bucket.batch, bucket.seq), (1, 16));
}

#[test]
fn picks_smallest_capacity_bucket() {
    let mut manifest = manifest_with_normalize();
    manifest.graphs.push(crate::npu::manifest::ManifestBucket {
        batch: 1,
        seq: 128,
        dtype: "f16".into(),
        file_name: "graph_1_128.cix".into(),
    });
    manifest.graphs.push(crate::npu::manifest::ManifestBucket {
        batch: 2,
        seq: 128,
        dtype: "f16".into(),
        file_name: "graph_2_128.cix".into(),
    });
    manifest.max_seq_len = 128;
    let mut model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    model.load_graphs().unwrap();
    // Both buckets fit (1, 128); capacity 128 < 256 so the batch-1 bucket wins.
    let bucket = model.select_bucket(1, 128).unwrap();
    assert_eq!((bucket.batch, bucket.seq), (1, 128));
}

#[test]
fn fails_when_no_bucket_fits() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    assert!(model.select_bucket(4, 16).is_err());
}

#[test]
fn embed_sentence_normalizes_output() {
    let mut model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let out = model.embed_sentence("hello").unwrap();
    assert_eq!(out.len(), 4);
    let norm: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
    model.close().unwrap();
}

#[test]
fn startup_self_check_passes_with_matching_reference() {
    let mut manifest = manifest_with_normalize();
    manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
        sentence: "hello".to_string(),
        // The mock executor's normalized "hello" embedding.
        expected: vec![0.19135326, 0.36952206, 0.5476908, 0.7258596],
        cosine_gate: 0.98,
    });
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    assert!(model.startup_self_check().is_ok());
}

#[test]
fn startup_self_check_fails_below_gate() {
    let mut manifest = manifest_with_normalize();
    manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
        sentence: "hello".to_string(),
        expected: vec![1.0, 0.0, 0.0, 0.0],
        cosine_gate: 0.99,
    });
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    assert!(model.startup_self_check().is_err());
}

#[test]
fn startup_self_check_accepts_prefix_reference() {
    let mut manifest = manifest_with_normalize();
    manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
        sentence: "hello".to_string(),
        // First two components of the normalized "hello" embedding, which is
        // [0.1914, 0.3695, 0.5477, 0.7259]; the cosine gate compares the prefix.
        expected: vec![0.19135326, 0.36952206],
        cosine_gate: 0.98,
    });
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    assert!(model.startup_self_check().is_ok());
}

#[test]
fn startup_self_check_rejects_reference_longer_than_embedding() {
    let mut manifest = manifest_with_normalize();
    manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
        sentence: "hello".to_string(),
        expected: vec![0.9; 5],
        cosine_gate: 0.98,
    });
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    let err = model.startup_self_check().err().unwrap().to_string();
    assert!(err.contains("longer than the produced embedding"));
}

#[test]
fn load_graphs_is_idempotent() {
    let mut model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    model.load_graphs().unwrap();
    model.load_graphs().unwrap();
    let bucket = model.select_bucket(1, 8).unwrap();
    assert_eq!((bucket.batch, bucket.seq), (1, 8));
}

#[test]
fn response_includes_model_id_and_numerics() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let rows = model.embed_sentences(&["hello", "world"]).unwrap();
    let resp = model.embedding_response(rows, 2);
    assert_eq!(resp.model_id, "mock-npu-model");
    assert_eq!(resp.numerics, "mock-fp32");
    assert_eq!(resp.embeddings.len(), 2);
}

#[test]
fn truncation_is_flagged_when_input_exceeds_max_seq() {
    let mut manifest = manifest_with_normalize();
    manifest.max_seq_len = 4;
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    let encoded = model
        .encode(&["this sentence is much longer than four tokens"], 4)
        .unwrap();
    assert!(encoded.truncated);
}

#[test]
fn response_truncation_flag_is_available() {
    let mut manifest = manifest_with_normalize();
    manifest.max_seq_len = 4;
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    let encoded = model
        .encode(&["this is longer than four tokens"], 4)
        .unwrap();
    assert!(encoded.truncated);
    let _ = model.embed_encoded(&encoded).unwrap();
}

#[test]
fn embed_sentences_errors_when_flat_too_short() {
    let mut manifest = manifest_with_normalize();
    manifest.graphs.clear();
    manifest.graphs.push(crate::npu::manifest::ManifestBucket {
        batch: 1,
        seq: 16,
        dtype: "f16".into(),
        file_name: "graph_1_16.cix".into(),
    });
    manifest.hidden_dim = 768;
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    assert!(model.embed_sentences(&["hello", "world"]).is_err());
}

#[test]
fn encode_rejects_mask_shorter_than_ids() {
    struct ShortMaskTokenizer;
    impl NpuTokenizer for ShortMaskTokenizer {
        fn encode(&self, text: &str) -> anyhow::Result<(Vec<u32>, Vec<u8>)> {
            let ids: Vec<u32> = text.chars().map(|c| c as u32).collect();
            let mask: Vec<u8> = vec![1; ids.len().saturating_sub(1)];
            Ok((ids, mask))
        }
    }
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(ShortMaskTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    assert!(model.encode(&["hello"], 16).is_err());
}

#[test]
fn encode_refuses_more_rows_than_any_bucket_holds() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let widest = model.manifest.graphs.iter().map(|g| g.batch).max().unwrap();
    let rows = vec!["a"; widest + 1];
    assert!(model.encode(&rows, 8).is_err());
}

#[test]
fn trim_keeps_only_columns_some_row_uses() {
    let trimmed = trim_to_longest(NpuEncodedBatch {
        input_ids: vec![1, 2, 0, 0, 3, 0, 0, 0],
        attention_mask: vec![1, 1, 0, 0, 1, 0, 0, 0],
        batch: 2,
        seq: 4,
        truncated: false,
    });
    assert_eq!(trimmed.seq, 2);
    assert_eq!(trimmed.input_ids, [1, 2, 3, 0]);
    assert_eq!(trimmed.attention_mask, [1, 1, 1, 0]);
}

#[test]
fn prompt_tokens_counts_batch_total() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let encoded = model.encode(&["abc", "de"], 8).unwrap();
    assert_eq!(model.prompt_tokens(&encoded), 5);
}

#[test]
fn prompt_tokens_ignores_entries_past_the_batch_shape() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let encoded = NpuEncodedBatch {
        input_ids: vec![1, 2],
        attention_mask: vec![1, 1],
        batch: 1,
        seq: 1,
        truncated: false,
    };
    assert_eq!(model.prompt_tokens(&encoded), 1);
}

#[test]
fn rejects_absolute_tokenizer_path() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let manifest_path = dir.join(NPU_MANIFEST_FILE);
    let content = std::fs::read_to_string(&manifest_path).unwrap();
    let content = content.replace(
        r#"tokenizer_path = "tokenizer.json""#,
        r#"tokenizer_path = "/etc/passwd""#,
    );
    std::fs::write(manifest_path, content).unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("relative"));
}

#[test]
fn rejects_parent_traversal_tokenizer_path() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let manifest_path = dir.join(NPU_MANIFEST_FILE);
    let content = std::fs::read_to_string(&manifest_path).unwrap();
    let content = content.replace(
        r#"tokenizer_path = "tokenizer.json""#,
        r#"tokenizer_path = "../escape.json""#,
    );
    std::fs::write(manifest_path, content).unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("escapes"));
}

#[test]
fn concurrency_serializes_through_lock_and_does_not_mix_results() {
    let shared = Arc::new(MockShared::default());
    let model = Arc::new(
        NpuEmbeddingModel::new(
            Box::new(MockExecutor::with_shared(shared.clone())),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap(),
    );
    let mut handles = Vec::new();
    for i in 0..8 {
        let m = model.clone();
        handles.push(std::thread::spawn(move || {
            let sentence = format!("sentence {i}");
            let baseline = m.embed_sentence(&sentence).unwrap();
            let concurrent = m.embed_sentence(&sentence).unwrap();
            (baseline, concurrent)
        }));
    }
    for h in handles {
        let (baseline, concurrent) = h.join().unwrap();
        assert_eq!(baseline, concurrent);
    }
    assert!(shared.max_concurrent.load(Ordering::SeqCst) <= 1);
    assert_eq!(shared.runs.load(Ordering::SeqCst), 16);
}

#[test]
fn embed_encoded_rejects_short_flat_inputs() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let encoded = NpuEncodedBatch {
        input_ids: vec![1, 2],
        attention_mask: vec![1, 1],
        batch: 2,
        seq: 4,
        truncated: false,
    };
    let err = model.embed_encoded(&encoded).err().unwrap().to_string();
    assert!(err.contains("shorter than batch * seq"), "{err}");
}

#[test]
fn embed_encoded_rejects_short_attention_mask() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let encoded = NpuEncodedBatch {
        input_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
        attention_mask: vec![1, 1, 1],
        batch: 1,
        seq: 8,
        truncated: false,
    };
    let err = model.embed_encoded(&encoded).err().unwrap().to_string();
    assert!(err.contains("shorter than batch * seq"), "{err}");
}

#[test]
fn embed_encoded_returns_empty_without_running_for_zero_batch() {
    let shared = Arc::new(MockShared::default());
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::with_shared(shared.clone())),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let encoded = NpuEncodedBatch {
        input_ids: Vec::new(),
        attention_mask: Vec::new(),
        batch: 0,
        seq: 8,
        truncated: false,
    };
    // A zero-row batch yields no rows without running a graph.
    let rows = model.embed_encoded(&encoded).unwrap();
    assert!(rows.is_empty());
    assert_eq!(shared.runs.load(Ordering::SeqCst), 0);
}

#[test]
fn executor_probe_reports_unknown_executor() {
    let err = super::executor_probe("nonexistent")
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("nonexistent"));
}

#[test]
fn executor_probe_accepts_mock_in_test_cfg() {
    assert!(super::executor_probe("mock").is_ok());
}

#[test]
fn build_model_from_dir_rejects_bucket_parent_traversal() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let manifest_path = dir.join(NPU_MANIFEST_FILE);
    let content = std::fs::read_to_string(&manifest_path).unwrap();
    let content = content.replace("graph_1_8.cix", "../escape.cix");
    std::fs::write(manifest_path, content).unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("escapes"), "{err}");
}

#[test]
fn build_model_from_dir_rejects_absolute_bucket_file_name() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let manifest_path = dir.join(NPU_MANIFEST_FILE);
    let content = std::fs::read_to_string(&manifest_path).unwrap();
    let content = content.replace("graph_1_8.cix", "/etc/passwd");
    std::fs::write(manifest_path, content).unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("relative"), "{err}");
}

#[test]
fn build_model_from_dir_rejects_zero_max_seq_len() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let manifest_path = dir.join(NPU_MANIFEST_FILE);
    let content = std::fs::read_to_string(&manifest_path).unwrap();
    let content = content.replace("max_seq_len = 16", "max_seq_len = 0");
    std::fs::write(manifest_path, content).unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("max_seq_len"), "{err}");
}

#[test]
fn build_model_from_dir_rejects_zero_hidden_dim() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let manifest_path = dir.join(NPU_MANIFEST_FILE);
    let content = std::fs::read_to_string(&manifest_path).unwrap();
    let content = content.replace("hidden_dim = 4", "hidden_dim = 0");
    std::fs::write(manifest_path, content).unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("hidden_dim"), "{err}");
}

#[test]
fn build_model_from_dir_propagates_tokenizer_load_error() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    std::fs::write(dir.join("tokenizer.json"), "{ not json").unwrap();
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("tokenizer"), "{err}");
}

#[test]
fn take_pooled_rows_drops_padding_rows() {
    let pooled = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(
        take_pooled_rows(pooled.clone(), 2, 3, 2).unwrap(),
        pooled[..4]
    );
    // A shape that is not `bucket_rows x hidden_dim` is rejected.
    assert!(take_pooled_rows(pooled.clone(), 2, 2, 2).is_err());
    assert!(take_pooled_rows(pooled, 4, 3, 2).is_err());
}

#[test]
fn build_model_from_dir_rejects_unknown_executor() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "nope");
    let err = build_model_from_dir(&dir).err().unwrap().to_string();
    assert!(err.contains("nope"), "{err}");
    assert!(err.contains("unknown executor"), "{err}");
}

#[test]
fn builds_model_from_dir_with_mock_executor() {
    let (dir, _temp) = fresh_model_dir();
    write_manifest(&dir, "mock");
    let mut model = build_model_from_dir(&dir).unwrap();
    assert_eq!(model.model_id(), "build-test-npu-model");
    assert_eq!(model.numerics(), "mock-fp32");
    let out = model.embed_sentence("hello world").unwrap();
    assert_eq!(out.len(), 4);
    model.close().unwrap();
}

#[test]
fn encode_reports_overflowing_shape_instead_of_panicking() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    // batch 2 * max_seq usize::MAX overflows; must be an error, not a panic.
    let err = model
        .encode(&["a", "b"], usize::MAX)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("overflow"), "{err}");
}

#[test]
fn select_bucket_reports_overflowing_bucket_shape() {
    let mut manifest = manifest_with_normalize();
    manifest.graphs.push(crate::npu::manifest::ManifestBucket {
        batch: usize::MAX,
        seq: 16,
        dtype: "f16".into(),
        file_name: "graph_overflow.cix".into(),
    });
    manifest.max_seq_len = 16;
    let mut model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest,
    )
    .unwrap();
    model.load_graphs().unwrap();
    let err = model.select_bucket(1, 16).err().unwrap().to_string();
    assert!(err.contains("overflow"), "{err}");
}

#[test]
fn pad_to_bucket_rejects_sequence_wider_than_bucket() {
    let model = NpuEmbeddingModel::new(
        Box::new(MockExecutor::new()),
        Arc::new(MockTokenizer),
        manifest_with_normalize(),
    )
    .unwrap();
    let bucket = BucketSpec {
        batch: 1,
        seq: 8,
        dtype: "f16".into(),
        hidden_dim: 4,
        file_name: "graph_1_8.cix".into(),
    };
    let err = model
        .pad_to_bucket(&[1u32; 12], &[1u8; 12], 1, 12, &bucket)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("shorter than the request sequence"), "{err}");
}
