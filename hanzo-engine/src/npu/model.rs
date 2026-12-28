use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(feature = "cix-npu")]
use crate::npu::cix::CixZhouyiExecutor;
use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};
use crate::npu::manifest::Manifest;
#[cfg(feature = "openvino-npu")]
use crate::npu::openvino::OpenVinoExecutor;
use crate::npu::response::NpuEmbeddingResponse;
use crate::npu::utils::{cosine_similarity, l2_normalize_batch, masked_mean_pool};
#[cfg(feature = "xdna-npu")]
use crate::npu::xdna::XdnaExecutor;
use anyhow::Result;

/// Canonical manifest file name inside an NPU model directory.
pub const NPU_MANIFEST_FILE: &str = "npu-manifest.toml";

/// Resolve and instantiate the executor named by a manifest.
///
/// If the executor probe fails, return an error that names the executor and the probe reason;
/// do not fall back to another numerics space.
pub fn create_executor(kind: &str) -> Result<Box<dyn GraphExecutor>> {
    let executor: Box<dyn GraphExecutor> = match executor_ctor(kind)? {
        Some(executor) => executor,
        None => anyhow::bail!("unknown executor `{kind}`"),
    };
    match executor.probe() {
        ProbeStatus::Available => Ok(executor),
        ProbeStatus::Unavailable(reason) => {
            anyhow::bail!("executor `{kind}` probe failed: {reason}")
        }
    }
}

/// Instantiate the executor named by `kind`, or `None` for an unknown name.
///
/// The known arms return without diverging so the caller's probe check is
/// reachable and type-checked; only an unknown name yields `Ok(None)`.
fn executor_ctor(kind: &str) -> Result<Option<Box<dyn GraphExecutor>>> {
    match kind {
        #[cfg(feature = "cix-npu")]
        "cix-zhouyi" => Ok(Some(Box::new(CixZhouyiExecutor::new()))),
        #[cfg(not(feature = "cix-npu"))]
        "cix-zhouyi" => Err(anyhow::anyhow!(
            "executor `cix-zhouyi` requires the `cix-npu` cargo feature; rebuild hanzo-engine with --features cix-npu"
        )),
        #[cfg(feature = "openvino-npu")]
        "openvino" => Ok(Some(Box::new(OpenVinoExecutor::new()))),
        #[cfg(not(feature = "openvino-npu"))]
        "openvino" => Err(anyhow::anyhow!(
            "executor `openvino` requires the `openvino-npu` cargo feature; rebuild hanzo-engine with --features openvino-npu"
        )),
        #[cfg(feature = "xdna-npu")]
        "xdna" => Ok(Some(Box::new(XdnaExecutor::new()))),
        #[cfg(feature = "xdna-npu")]
        "xdna-cpu-reference" => Ok(Some(Box::new(XdnaExecutor::reference()))),
        #[cfg(not(feature = "xdna-npu"))]
        "xdna" | "xdna-cpu-reference" => Err(anyhow::anyhow!(
            "executor `{kind}` requires the `xdna-npu` cargo feature; rebuild hanzo-engine with --features xdna-npu"
        )),
        #[cfg(test)]
        "mock" => Ok(Some(Box::new(
            crate::npu::test_utils::MockExecutor::new(),
        ))),
        #[cfg(not(test))]
        "mock" => Err(anyhow::anyhow!(
            "executor `mock` is test-only; it is unavailable in non-test builds"
        )),
        _ => Ok(None),
    }
}

/// Build a probed executor for a manifest executor kind.
///
/// Fails clearly when the executor is unknown or its probe reports unavailable,
/// naming the executor and the probe reason. The probe result is plain data so a
/// caller outside the crate can ask "is this executor usable" without importing
/// the `GraphExecutor` trait.
pub fn executor_probe(executor_kind: &str) -> Result<()> {
    create_executor(executor_kind).map(|_| ())
}

#[cfg(test)]
mod create_executor_tests {
    use super::create_executor;
    #[cfg(feature = "cix-npu")]
    use crate::npu::cix::{EnvVarGuard, CIX_LIB_ENV};

    #[test]
    fn rejects_unknown_executor() {
        let err = create_executor("nonexistent").err().unwrap().to_string();
        assert!(err.contains("nonexistent"));
    }

    #[test]
    fn accepts_mock_executor_in_test_cfg() {
        let ex = create_executor("mock").unwrap();
        assert_eq!(ex.name(), "mock");
    }

    #[cfg(not(feature = "cix-npu"))]
    #[test]
    fn rejects_cix_when_feature_disabled() {
        let err = create_executor("cix-zhouyi").err().unwrap().to_string();
        assert!(err.contains("cix-npu"));
    }

    #[cfg(feature = "cix-npu")]
    #[test]
    fn rejects_cix_when_library_missing() {
        let _lock = crate::npu::cix::env_test_lock();
        let _guard = EnvVarGuard::set(CIX_LIB_ENV, "/definitely/not/a/lib.so");
        match create_executor("cix-zhouyi") {
            Ok(_) => panic!("expected unavailable"),
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains("cix-zhouyi"));
                assert!(msg.contains("probe failed"));
            }
        }
    }
}

/// Keep the first `rows` pooled vectors of a graph that returns `bucket_rows`.
fn take_pooled_rows(
    mut pooled: Vec<f32>,
    rows: usize,
    bucket_rows: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>> {
    // A per-token output here would otherwise be read as pooled vectors.
    if Some(pooled.len()) != bucket_rows.checked_mul(hidden_dim) || rows > bucket_rows {
        anyhow::bail!(
            "pooled output has {} values; expected {bucket_rows} x {hidden_dim}",
            pooled.len()
        );
    }
    let need = rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| anyhow::anyhow!("pooled output shape overflow"))?;
    pooled.truncate(need);
    Ok(pooled)
}

/// A row without tokens would pool to a zero vector.
fn reject_empty_rows(encoded: &NpuEncodedBatch) -> Result<()> {
    if (encoded.seq == 0 && encoded.batch > 0)
        || encoded
            .attention_mask
            .chunks(encoded.seq.max(1))
            .take(encoded.batch)
            .any(|row| row.iter().all(|&m| m == 0))
    {
        anyhow::bail!("input has no tokens");
    }
    Ok(())
}

/// Drop the padding columns no row uses, so bucket selection sees the real length.
fn trim_to_longest(encoded: NpuEncodedBatch) -> NpuEncodedBatch {
    let seq = encoded.seq.max(1);
    let longest = encoded
        .attention_mask
        .chunks(seq)
        .filter_map(|row| row.iter().rposition(|&m| m != 0))
        .max()
        .map_or(seq, |last| last + 1);
    if longest >= seq {
        return encoded;
    }
    NpuEncodedBatch {
        input_ids: encoded
            .input_ids
            .chunks(seq)
            .flat_map(|row| &row[..longest])
            .copied()
            .collect(),
        attention_mask: encoded
            .attention_mask
            .chunks(seq)
            .flat_map(|row| &row[..longest])
            .copied()
            .collect(),
        seq: longest,
        ..encoded
    }
}

/// Build an [`NpuEmbeddingModel`] from a model directory manifest.
///
/// Flow: parse manifest, create and probe executor (fail clearly on probe failure, never
/// falling back to another numerics space), load the tokenizer (errors propagated),
/// construct the model, load the manifest graph buckets into the executor via
/// [`NpuEmbeddingModel::load_graphs`], then run the manifest startup self-check
/// via [`NpuEmbeddingModel::startup_self_check`] when a reference is present.
pub fn build_model_from_dir(model_dir: &std::path::Path) -> Result<NpuEmbeddingModel> {
    let manifest_path = model_dir.join(NPU_MANIFEST_FILE);
    let manifest = Manifest::parse(&manifest_path)?;
    let mut executor = create_executor(&manifest.executor)?;
    executor.set_model_dir(model_dir);
    let tokenizer_path = validate_tokenizer_path(model_dir, &manifest.tokenizer_path)?;
    let tokenizer = hanzo_tokenizer::Tokenizer::from_file(&tokenizer_path).map_err(|e| {
        anyhow::anyhow!(
            "failed to load tokenizer `{}`: {e}",
            tokenizer_path.display()
        )
    })?;
    let mut model = NpuEmbeddingModel::new(executor, Arc::new(FastTokenizer(tokenizer)), manifest)?;
    model.load_graphs()?;
    model.startup_self_check()?;
    Ok(model)
}

/// Reject `tokenizer_path` values that are absolute or escape `model_dir`.
///
/// Path shape is validated lexically *before* the filesystem is touched, so a
/// traversal such as `../escape.json` is reported as an escape even when the
/// target does not exist.
fn validate_tokenizer_path(
    model_dir: &std::path::Path,
    tokenizer_path: &str,
) -> Result<std::path::PathBuf> {
    let path = std::path::Path::new(tokenizer_path);
    if path.is_absolute() {
        anyhow::bail!("tokenizer_path must be relative: {tokenizer_path}");
    }
    if !path.components().all(|c| {
        matches!(
            c,
            std::path::Component::Normal(_) | std::path::Component::CurDir
        )
    }) {
        anyhow::bail!("tokenizer_path escapes the model directory: {tokenizer_path}");
    }
    let resolved = model_dir
        .join(path)
        .canonicalize()
        .map_err(|e| anyhow::anyhow!("failed to resolve tokenizer path `{tokenizer_path}`: {e}"))?;
    let canonical_dir = model_dir.canonicalize().map_err(|e| {
        anyhow::anyhow!("failed to resolve model dir `{}`: {e}", model_dir.display())
    })?;
    if !resolved.starts_with(canonical_dir) {
        anyhow::bail!("tokenizer_path escapes the model directory: {tokenizer_path}");
    }
    Ok(resolved)
}

/// Adapter from the engine's fast tokenizer to [`NpuTokenizer`].
///
/// Returns raw token ids (no padding) with an all-ones mask for those ids.
/// `NpuEmbeddingModel::encode()` pads rows to the request max length with zeros
/// and appends zero mask entries for the padding, so masked mean pooling only
/// averages real tokens.
pub struct FastTokenizer(pub hanzo_tokenizer::Tokenizer);

impl NpuTokenizer for FastTokenizer {
    fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<u8>)> {
        let ids = self
            .0
            .encode(text)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        let mask = vec![1u8; ids.len()];
        Ok((ids, mask))
    }
}

/// Tokenized input prepared for an NPU embedding run.
pub struct NpuEncodedBatch {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
    pub batch: usize,
    pub seq: usize,
    pub truncated: bool,
}

/// Tokenizer contract used by the NPU embedding path.
pub trait NpuTokenizer: Send + Sync {
    fn encode(&self, text: &str) -> anyhow::Result<(Vec<u32>, Vec<u8>)>;
}

/// Embedding model backed by a `GraphExecutor` and manifest-driven bucketing.
pub struct NpuEmbeddingModel {
    executor: Arc<Mutex<Box<dyn GraphExecutor>>>,
    lock: Mutex<()>,
    tokenizer: Arc<dyn NpuTokenizer>,
    manifest: Manifest,
}

impl NpuEmbeddingModel {
    pub fn new(
        executor: Box<dyn GraphExecutor>,
        tokenizer: Arc<dyn NpuTokenizer>,
        manifest: Manifest,
    ) -> Result<Self> {
        Ok(Self {
            executor: Arc::new(Mutex::new(executor)),
            lock: Mutex::new(()),
            tokenizer,
            manifest,
        })
    }

    fn lock_executor(&self) -> Result<MutexGuard<'_, ()>> {
        self.lock
            .lock()
            .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))
    }

    /// Load the manifest's compiled graph buckets into the executor.
    ///
    /// Holds the model lock through graph loading so concurrent requests do not
    /// race a half-initialized executor. The inner executor mutex provides
    /// mutable access required by `GraphExecutor::load`.
    pub fn load_graphs(&mut self) -> Result<()> {
        let _g = self.lock_executor()?;
        let mut exec = self
            .executor
            .lock()
            .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
        let bundle = GraphBundle {
            executor: self.manifest.executor.clone(),
            numerics: self.manifest.numerics.clone(),
            graphs: self
                .manifest
                .graphs
                .iter()
                .map(|b| BucketSpec {
                    batch: b.batch,
                    seq: b.seq,
                    dtype: b.dtype.clone(),
                    hidden_dim: self.manifest.hidden_dim,
                    file_name: b.file_name.clone(),
                })
                .collect(),
        };
        exec.load(&bundle)?;
        Ok(())
    }

    pub fn numerics(&self) -> &str {
        &self.manifest.numerics
    }

    pub fn model_id(&self) -> &str {
        &self.manifest.model_id
    }

    /// Smallest compiled bucket that fits `(batch, seq)` by total capacity.
    pub fn select_bucket(&self, batch: usize, seq: usize) -> Result<BucketSpec> {
        let shapes = {
            let exec = self
                .executor
                .lock()
                .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
            exec.shapes().to_vec()
        };
        let mut best: Option<BucketSpec> = None;
        let mut best_capacity = usize::MAX;
        for bucket in shapes {
            if bucket.batch < batch || bucket.seq < seq {
                continue;
            }
            let capacity = bucket.batch.checked_mul(bucket.seq).ok_or_else(|| {
                anyhow::anyhow!(
                    "bucket shape overflow: batch={} seq={}",
                    bucket.batch,
                    bucket.seq
                )
            })?;
            if capacity < best_capacity {
                best_capacity = capacity;
                best = Some(bucket);
            }
        }
        best.ok_or_else(|| anyhow::anyhow!("no compiled bucket fits batch={batch} seq={seq}"))
    }

    /// Pad a flat batch row-major into `bucket` shape, honoring the caller-provided mask.
    ///
    /// Returns an error when the bucket shape overflows or a row is narrower than
    /// the bucket (`cols > bucket.seq`), instead of panicking in `copy_from_slice`.
    fn pad_to_bucket(
        &self,
        ids: &[u32],
        mask: &[u8],
        rows: usize,
        cols: usize,
        bucket: &BucketSpec,
    ) -> Result<(Vec<u32>, Vec<u8>)> {
        let cap = bucket.batch.checked_mul(bucket.seq).ok_or_else(|| {
            anyhow::anyhow!(
                "bucket shape overflow: batch={} seq={}",
                bucket.batch,
                bucket.seq
            )
        })?;
        if cols > bucket.seq {
            anyhow::bail!(
                "bucket seq ({}) is shorter than the request sequence ({cols})",
                bucket.seq
            );
        }
        let mut out_ids = vec![0u32; cap];
        let mut out_mask = vec![0u8; cap];
        for r in 0..rows.min(bucket.batch) {
            let src_start = r * cols;
            let src_end = src_start + cols;
            // A row is copied only when it is complete in both flat slices; the
            // remaining slots stay zero (padding) so pooling ignores them.
            if src_end > ids.len() || src_end > mask.len() {
                break;
            }
            let dst_start = r * bucket.seq;
            let dst_end = dst_start + cols;
            out_ids[dst_start..dst_end].copy_from_slice(&ids[src_start..src_end]);
            out_mask[dst_start..dst_end].copy_from_slice(&mask[src_start..src_end]);
        }
        Ok((out_ids, out_mask))
    }

    pub fn encode(&self, sentences: &[&str], max_seq: usize) -> Result<NpuEncodedBatch> {
        let batch = sentences.len();
        let cap = batch.checked_mul(max_seq).ok_or_else(|| {
            anyhow::anyhow!("encoded batch shape overflow: batch={batch} max_seq={max_seq}")
        })?;
        // Refuse what no compiled graph can hold before allocating for it.
        let graphs = &self.manifest.graphs;
        let max_batch = graphs.iter().map(|g| g.batch).max().unwrap_or(0);
        let widest = graphs.iter().map(|g| g.seq).max().unwrap_or(0);
        if batch > max_batch || max_seq > widest {
            anyhow::bail!(
                "no compiled bucket fits batch={batch} seq={max_seq} (largest batch {max_batch}, seq {widest})"
            );
        }
        let mut all_ids = Vec::with_capacity(cap);
        let mut all_mask = Vec::with_capacity(cap);
        let mut truncation = false;

        for sentence in sentences {
            let (ids, mask) = self.tokenizer.encode(sentence)?;
            if mask.len() < ids.len() {
                anyhow::bail!(
                    "tokenizer returned a shorter mask ({}) than ids ({})",
                    mask.len(),
                    ids.len()
                );
            }
            let len = ids.len().min(max_seq);
            if ids.len() > max_seq {
                truncation = true;
            }
            let mut row_ids = ids[..len].to_vec();
            let mut row_mask = mask[..len].to_vec();
            row_ids.resize(max_seq, 0);
            row_mask.resize(max_seq, 0);
            all_ids.extend(row_ids);
            all_mask.extend(row_mask);
        }

        Ok(NpuEncodedBatch {
            input_ids: all_ids,
            attention_mask: all_mask,
            batch,
            seq: max_seq,
            truncated: truncation,
        })
    }

    /// Run encode -> bucket select -> pad -> executor -> masked mean pool -> L2 normalize.
    ///
    /// `pad_to_bucket` fills the bucket with zeros (id 0) for padding slots and leaves the
    /// corresponding attention-mask slots at 0, so masked mean pooling below only averages
    /// real tokens.
    pub fn embed_encoded(&self, encoded: &NpuEncodedBatch) -> Result<Vec<f32>> {
        // Never trust the shape of a caller-built batch: a flat slice shorter than
        // `batch * seq` would make the padding copy and pooling index out of bounds.
        let flat = encoded.batch.checked_mul(encoded.seq).ok_or_else(|| {
            anyhow::anyhow!(
                "encoded batch shape overflow: batch={} seq={}",
                encoded.batch,
                encoded.seq
            )
        })?;
        if encoded.input_ids.len() < flat || encoded.attention_mask.len() < flat {
            anyhow::bail!(
                "encoded batch shorter than batch * seq: input_ids={}, attention_mask={}, need {flat}",
                encoded.input_ids.len(),
                encoded.attention_mask.len()
            );
        }
        reject_empty_rows(encoded)?;
        if encoded.batch == 0 {
            return Ok(Vec::new());
        }
        let bucket = self.select_bucket(encoded.batch, encoded.seq)?;
        let (padded_ids, padded_mask) = self.pad_to_bucket(
            &encoded.input_ids,
            &encoded.attention_mask,
            encoded.batch,
            encoded.seq,
            &bucket,
        )?;
        let hidden = {
            let _g = self.lock_executor()?;
            let exec = self
                .executor
                .lock()
                .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
            exec.run(&padded_ids, &padded_mask, &bucket)?
        };
        // `pooling = "graph"`: the compiled graph already pooled, so it returns
        // one vector per bucket row instead of per-token hidden states.
        let mut out = if self.manifest.pooling.as_deref() == Some("graph") {
            take_pooled_rows(
                hidden,
                encoded.batch,
                bucket.batch,
                self.manifest.hidden_dim,
            )?
        } else {
            // A pooled output is shorter than this and must not be averaged as token states.
            let states = bucket
                .batch
                .checked_mul(bucket.seq)
                .and_then(|n| n.checked_mul(self.manifest.hidden_dim));
            if Some(hidden.len()) != states {
                anyhow::bail!(
                    "graph returned {} values, not per-token states for batch={} seq={}; set `pooling = \"graph\"` for a pooled graph",
                    hidden.len(),
                    bucket.batch,
                    bucket.seq
                );
            }
            masked_mean_pool(
                &hidden,
                encoded.batch,
                bucket.seq,
                self.manifest.hidden_dim,
                &padded_mask,
            )?
        };
        if self.manifest.normalize {
            l2_normalize_batch(&mut out, encoded.batch, self.manifest.hidden_dim)?;
        }
        Ok(out)
    }

    /// A vector of a cut-off input looks valid, so over-long text is an error here.
    fn reject_truncated(&self, encoded: &NpuEncodedBatch) -> Result<()> {
        if encoded.truncated {
            anyhow::bail!(
                "input is longer than the model's {} tokens",
                self.manifest.max_seq_len
            );
        }
        Ok(())
    }

    pub fn embed_sentence(&self, sentence: &str) -> Result<Vec<f32>> {
        let encoded = self.encode(&[sentence], self.manifest.max_seq_len)?;
        self.reject_truncated(&encoded)?;
        let encoded = trim_to_longest(encoded);
        self.embed_encoded(&encoded)
    }

    pub fn embed_sentences(&self, sentences: &[&str]) -> Result<Vec<Vec<f32>>> {
        let encoded = self.encode(sentences, self.manifest.max_seq_len)?;
        self.reject_truncated(&encoded)?;
        let encoded = trim_to_longest(encoded);
        let flat = self.embed_encoded(&encoded)?;
        let need = sentences
            .len()
            .checked_mul(self.manifest.hidden_dim)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "embedding output shape overflow: rows={} hidden_dim={}",
                    sentences.len(),
                    self.manifest.hidden_dim
                )
            })?;
        if flat.len() < need {
            anyhow::bail!(
                "embedding output shorter than expected: got {}, need {need}",
                flat.len()
            );
        }
        let mut rows = Vec::with_capacity(sentences.len());
        for r in 0..sentences.len() {
            let start = r * self.manifest.hidden_dim;
            rows.push(flat[start..start + self.manifest.hidden_dim].to_vec());
        }
        Ok(rows)
    }

    pub fn prompt_tokens(&self, encoded: &NpuEncodedBatch) -> usize {
        encoded
            .attention_mask
            .iter()
            .take(encoded.batch.saturating_mul(encoded.seq))
            .filter(|&&m| m != 0)
            .count()
    }

    /// Align a self-check reference vector with the produced embedding.
    ///
    /// The manifest documents `expected` as either a full-length vector or a
    /// prefix of the embedding. Compare `expected` against the matching leading
    /// slice of the produced vector, so a short reference does not fail on a
    /// length mismatch. A reference longer than the produced embedding cannot be
    /// a prefix and is reported as a configuration error.
    fn check_reference<'a>(
        &self,
        got: &'a [f32],
        expected: &'a [f32],
    ) -> Result<(&'a [f32], &'a [f32])> {
        if expected.len() > got.len() {
            anyhow::bail!(
                "self-check `expected` vector is longer than the produced embedding ({} > {})",
                expected.len(),
                got.len()
            );
        }
        Ok((&got[..expected.len()], expected))
    }

    pub fn startup_self_check(&self) -> Result<()> {
        let Some(check) = self.manifest.self_check.as_ref() else {
            return Ok(());
        };
        let got = self.embed_sentence(&check.sentence)?;
        let (probe, reference) = self.check_reference(&got, &check.expected)?;
        let sim = cosine_similarity(probe, reference)?;
        // A NaN similarity must fail the gate instead of slipping through; the
        // explicit `is_nan` check keeps the intent readable for clippy.
        if sim.is_nan() || sim < check.cosine_gate {
            anyhow::bail!(
                "NPU startup self-check failed: cosine {sim:.4} < gate {:.4}",
                check.cosine_gate
            );
        }
        Ok(())
    }

    /// Construct the canonical NPU embedding response envelope with model id and numerics.
    pub fn embedding_response(
        &self,
        rows: Vec<Vec<f32>>,
        prompt_tokens: usize,
    ) -> NpuEmbeddingResponse {
        let mut resp = NpuEmbeddingResponse::new(
            self.manifest.model_id.clone(),
            self.manifest.numerics.clone(),
        );
        resp.embeddings = rows;
        resp.prompt_tokens = prompt_tokens;
        resp
    }

    pub fn close(&mut self) -> Result<()> {
        let _g = self.lock_executor()?;
        let mut exec = self
            .executor
            .lock()
            .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
        exec.close()?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
