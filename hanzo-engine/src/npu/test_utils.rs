use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
#[cfg(any(feature = "cix-npu", feature = "openvino-npu", feature = "xdna-npu"))]
use std::sync::{Mutex, MutexGuard};

use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};
use crate::npu::model::NpuTokenizer;

/// Process-wide lock for tests that mutate `ENGINE_NPU_*` / `HANZO_NPU_*` env vars.
#[cfg(any(feature = "cix-npu", feature = "openvino-npu", feature = "xdna-npu"))]
pub(crate) fn env_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Restores an environment variable on drop; callers must hold [`env_test_lock`].
#[cfg(any(feature = "cix-npu", feature = "openvino-npu", feature = "xdna-npu"))]
pub(crate) struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

#[cfg(any(feature = "cix-npu", feature = "openvino-npu", feature = "xdna-npu"))]
impl EnvVarGuard {
    pub(crate) fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, prev }
    }

    pub(crate) fn unset(key: &'static str) -> Self {
        let prev = std::env::var_os(key);
        std::env::remove_var(key);
        Self { key, prev }
    }
}

#[cfg(any(feature = "cix-npu", feature = "openvino-npu", feature = "xdna-npu"))]
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

/// Deterministic mock tokenizer: word ids from character codes, padded by the model.
pub struct MockTokenizer;

impl NpuTokenizer for MockTokenizer {
    fn encode(&self, text: &str) -> anyhow::Result<(Vec<u32>, Vec<u8>)> {
        let ids: Vec<u32> = text.chars().map(|c| c as u32).collect();
        let mask: Vec<u8> = vec![1; ids.len()];
        Ok((ids, mask))
    }
}

/// Shared deterministic mock executor state for concurrency tests.
#[derive(Default)]
pub struct MockShared {
    pub runs: AtomicUsize,
    pub max_concurrent: AtomicUsize,
    pub concurrent: AtomicUsize,
}

/// Deterministic mock executor for tests without hardware.
pub struct MockExecutor {
    pub available: bool,
    pub reason: String,
    pub loaded: Vec<BucketSpec>,
    pub reentrant: bool,
    pub shared: Arc<MockShared>,
}

impl MockExecutor {
    pub fn new() -> Self {
        Self {
            available: true,
            reason: String::new(),
            loaded: vec![
                BucketSpec {
                    batch: 1,
                    seq: 8,
                    dtype: "f16".into(),
                    hidden_dim: 4,
                    file_name: "graph_1_8.cix".into(),
                },
                BucketSpec {
                    batch: 1,
                    seq: 16,
                    dtype: "f16".into(),
                    hidden_dim: 4,
                    file_name: "graph_1_16.cix".into(),
                },
                BucketSpec {
                    batch: 2,
                    seq: 16,
                    dtype: "f16".into(),
                    hidden_dim: 4,
                    file_name: "graph_2_16.cix".into(),
                },
            ],
            reentrant: false,
            shared: Arc::new(MockShared::default()),
        }
    }

    pub fn with_shared(shared: Arc<MockShared>) -> Self {
        Self {
            shared,
            ..Self::new()
        }
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            reason: reason.into(),
            ..Self::new()
        }
    }

    pub fn run_count(&self) -> usize {
        self.shared.runs.load(Ordering::SeqCst)
    }

    pub fn max_concurrent(&self) -> usize {
        self.shared.max_concurrent.load(Ordering::SeqCst)
    }
}

impl Default for MockExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphExecutor for MockExecutor {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn tier(&self) -> &'static str {
        "native"
    }

    fn probe(&self) -> ProbeStatus {
        if self.available {
            ProbeStatus::Available
        } else {
            ProbeStatus::Unavailable(self.reason.clone())
        }
    }

    fn is_reentrant(&self) -> bool {
        self.reentrant
    }

    fn load(&mut self, bundle: &GraphBundle) -> anyhow::Result<()> {
        self.loaded = bundle.graphs.clone();
        Ok(())
    }

    fn shapes(&self) -> &[BucketSpec] {
        &self.loaded
    }

    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> anyhow::Result<Vec<f32>> {
        let depth = self.shared.concurrent.fetch_add(1, Ordering::SeqCst) + 1;
        self.shared
            .max_concurrent
            .fetch_max(depth, Ordering::SeqCst);
        self.shared.runs.fetch_add(1, Ordering::SeqCst);

        let hidden_dim = bucket.hidden_dim.max(4);
        let mut out = vec![0.0f32; bucket.batch * bucket.seq * hidden_dim];
        let mut idx = 0;
        for _b in 0..bucket.batch {
            for _s in 0..bucket.seq {
                let token = input_ids.get(idx).copied().unwrap_or(0);
                let seed = f32::from(u16::try_from(token).unwrap_or(u16::MAX));
                let active = attention_mask.get(idx).copied().unwrap_or(0);
                let base = (seed + 1.0) * 0.01 + if active == 0 { 100.0 } else { 0.0 };
                for h in 0..hidden_dim {
                    out[idx * hidden_dim + h] =
                        base + f32::from(u16::try_from(h).unwrap_or(u16::MAX));
                }
                idx += 1;
            }
        }
        self.shared.concurrent.fetch_sub(1, Ordering::SeqCst);
        Ok(out)
    }

    fn close(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
}
