//! OpenVINO executor: runs a fixed-shape IR graph on an Intel NPU, GPU or CPU.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, Context, Result};
use openvino::{
    CompiledModel, Core, DeviceType, ElementType, InferRequest, PropertyKey, RwPropertyKey, Shape,
    Tensor,
};

use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};

/// Primary environment variable naming the OpenVINO device; falls back to
/// [`OPENVINO_DEVICE_ENV_LEGACY`], then `NPU` when unset.
pub const OPENVINO_DEVICE_ENV: &str = "ENGINE_NPU_OV_DEVICE";
pub const OPENVINO_DEVICE_ENV_LEGACY: &str = "HANZO_NPU_OV_DEVICE";
const DEFAULT_DEVICE: &str = "NPU";
const JOB_TIMEOUT_MS: i64 = 5_000;
const NUMERICS_PREFIX: &str = "openvino-";

struct Loaded {
    request: InferRequest,
    ids_type: ElementType,
    mask_type: ElementType,
    // Declared after `request` so the request is released first.
    _compiled: CompiledModel,
    _core: Core,
}

/// Executor for one fixed-shape OpenVINO graph.
pub struct OpenVinoExecutor {
    device: String,
    model_dir: PathBuf,
    shapes: Vec<BucketSpec>,
    loaded: Mutex<Option<Loaded>>,
}

// SAFETY: the OpenVINO handles are only reached through the `loaded` mutex.
unsafe impl Send for OpenVinoExecutor {}
// SAFETY: as above; no handle is used without holding the lock.
unsafe impl Sync for OpenVinoExecutor {}

fn resolved_device() -> String {
    crate::engine_env_var(OPENVINO_DEVICE_ENV, OPENVINO_DEVICE_ENV_LEGACY)
        .ok()
        .filter(|d| !d.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_DEVICE.to_string())
}

impl OpenVinoExecutor {
    pub fn new() -> Self {
        Self {
            device: resolved_device(),
            model_dir: PathBuf::new(),
            shapes: Vec::new(),
            loaded: Mutex::new(None),
        }
    }

    fn check_device(&self) -> Result<()> {
        let core = Core::new().map_err(|e| anyhow!("OpenVINO runtime not loadable: {e}"))?;
        let devices: Vec<String> = core
            .available_devices()
            .context("listing OpenVINO devices")?
            .iter()
            .map(|d| d.as_ref().to_string())
            .collect();
        // Devices with several instances are listed as `GPU.0`, `GPU.1`.
        let wanted = self.device.as_str();
        if devices
            .iter()
            .any(|d| d == wanted || d.split('.').next() == Some(wanted))
        {
            return Ok(());
        }
        Err(anyhow!(
            "OpenVINO device `{wanted}` not present; available: {}",
            devices.join(", ")
        ))
    }

    fn compile(&self, bucket: &BucketSpec, precision: &str) -> Result<Loaded> {
        let xml = self.model_dir.join(&bucket.file_name);
        let bin = xml.with_extension("bin");
        let as_str = |p: &Path| -> Result<String> {
            p.to_str()
                .map(str::to_string)
                .ok_or_else(|| anyhow!("graph path is not UTF-8: {}", p.display()))
        };
        let mut core = Core::new().map_err(|e| anyhow!("OpenVINO runtime not loadable: {e}"))?;
        let model = core
            .read_model_from_file(&as_str(&xml)?, &as_str(&bin)?)
            .with_context(|| format!("reading graph {}", xml.display()))?;
        if model.is_dynamic() {
            anyhow::bail!(
                "graph {} has dynamic shapes; export it fixed",
                xml.display()
            );
        }
        // Devices pick their own precision unless told, which would change the numerics class.
        let device = DeviceType::from(self.device.as_str());
        core.set_property(&device, &RwPropertyKey::HintInferencePrecision, precision)
            .with_context(|| format!("{} cannot run at {precision}", self.device))?;
        let compiled = core
            .compile_model(&model, device)
            .with_context(|| format!("compiling {} for {}", xml.display(), self.device))?;
        let got = compiled
            .get_property(&PropertyKey::Rw(RwPropertyKey::HintInferencePrecision))
            .context("reading the compiled precision")?
            .into_owned();
        if precision_name(&got) != Some(precision) {
            anyhow::bail!("{} compiled at {got}, not {precision}", self.device);
        }
        let ids_type = input_type(&compiled, "input_ids")?;
        let mask_type = input_type(&compiled, "attention_mask")?;
        let request = compiled
            .create_infer_request()
            .context("creating the inference request")?;
        Ok(Loaded {
            request,
            ids_type,
            mask_type,
            _compiled: compiled,
            _core: core,
        })
    }
}

impl Default for OpenVinoExecutor {
    fn default() -> Self {
        Self::new()
    }
}

fn precision_name(reported: &str) -> Option<&'static str> {
    match reported {
        "f16" | "float16" => Some("f16"),
        "f32" | "float32" => Some("f32"),
        _ => None,
    }
}

fn declared_precision(numerics: &str) -> Result<&'static str> {
    numerics
        .strip_prefix(NUMERICS_PREFIX)
        .and_then(precision_name)
        .ok_or_else(|| {
            anyhow!("openvino numerics must be `openvino-f16` or `openvino-f32`, got `{numerics}`")
        })
}

fn input_type(compiled: &CompiledModel, name: &str) -> Result<ElementType> {
    let kind = compiled
        .get_input_by_name(name)
        .and_then(|node| node.get_element_type())
        .with_context(|| format!("reading the type of graph input `{name}`"))?;
    if kind != ElementType::I32 && kind != ElementType::I64 {
        anyhow::bail!("graph input `{name}` must be i32 or i64, got {kind:?}");
    }
    Ok(kind)
}

fn input_tensor(shape: &Shape, kind: ElementType, values: &[u32]) -> Result<Tensor> {
    let mut tensor = Tensor::new(kind, shape).context("allocating an input")?;
    if kind == ElementType::I32 {
        let data = tensor.get_data_mut::<i32>().context("mapping an input")?;
        for (slot, &value) in data.iter_mut().zip(values) {
            *slot = i32::try_from(value).context("input value does not fit i32")?;
        }
    } else {
        let data = tensor.get_data_mut::<i64>().context("mapping an input")?;
        for (slot, &value) in data.iter_mut().zip(values) {
            *slot = i64::from(value);
        }
    }
    Ok(tensor)
}

impl GraphExecutor for OpenVinoExecutor {
    fn name(&self) -> &'static str {
        "openvino"
    }

    fn tier(&self) -> &'static str {
        "native"
    }

    fn probe(&self) -> ProbeStatus {
        match self.check_device() {
            Ok(()) => ProbeStatus::Available,
            Err(e) => ProbeStatus::Unavailable(format!("{e:#}")),
        }
    }

    fn is_reentrant(&self) -> bool {
        false
    }

    fn set_model_dir(&mut self, dir: &Path) {
        self.model_dir = dir.to_path_buf();
    }

    fn load(&mut self, bundle: &GraphBundle) -> Result<()> {
        // Several compiled shapes in one process fail on the NPU and iGPU.
        let [bucket] = bundle.graphs.as_slice() else {
            anyhow::bail!(
                "the openvino executor takes exactly one graph per model directory, got {}",
                bundle.graphs.len()
            );
        };
        let precision = declared_precision(&bundle.numerics)?;
        // The NPU and iGPU cannot hold the old graph while the new one compiles.
        self.close()?;
        let loaded = self.compile(bucket, precision)?;
        *self
            .loaded
            .lock()
            .map_err(|_| anyhow!("OpenVINO state lock poisoned"))? = Some(loaded);
        self.shapes = vec![bucket.clone()];
        Ok(())
    }

    fn shapes(&self) -> &[BucketSpec] {
        &self.shapes
    }

    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> Result<Vec<f32>> {
        if bucket.batch == 0 || bucket.seq == 0 {
            anyhow::bail!("bucket batch and seq must be greater than zero");
        }
        let cells = bucket
            .batch
            .checked_mul(bucket.seq)
            .ok_or_else(|| anyhow!("bucket shape overflow"))?;
        if input_ids.len() != cells || attention_mask.len() != cells {
            anyhow::bail!(
                "input length {} and mask length {} must both equal {cells}",
                input_ids.len(),
                attention_mask.len()
            );
        }
        // Either per-token states or one pooled vector per row; the model checks which.
        let states = cells
            .checked_mul(bucket.hidden_dim)
            .ok_or_else(|| anyhow!("output size overflow"))?;
        let pooled = bucket
            .batch
            .checked_mul(bucket.hidden_dim)
            .ok_or_else(|| anyhow!("output size overflow"))?;
        let shape = Shape::new(&[i64::try_from(bucket.batch)?, i64::try_from(bucket.seq)?])?;
        let mut guard = self
            .loaded
            .lock()
            .map_err(|_| anyhow!("OpenVINO state lock poisoned"))?;
        let loaded = guard
            .as_mut()
            .ok_or_else(|| anyhow!("no OpenVINO graph is loaded"))?;
        let mask_values: Vec<u32> = attention_mask.iter().map(|&v| u32::from(v)).collect();
        let ids = input_tensor(&shape, loaded.ids_type, input_ids)?;
        let mask = input_tensor(&shape, loaded.mask_type, &mask_values)?;
        loaded.request.set_tensor("input_ids", &ids)?;
        loaded.request.set_tensor("attention_mask", &mask)?;
        loaded.request.infer_async().context("OpenVINO inference")?;
        if let Err(e) = loaded.request.wait(JOB_TIMEOUT_MS) {
            match loaded.request.cancel() {
                // Cancelling is asynchronous; if the job outlasts this wait, runs fail until it settles.
                Ok(()) => drop(loaded.request.wait(JOB_TIMEOUT_MS)),
                Err(cancel) => tracing::warn!("cancelling the OpenVINO job failed: {cancel}"),
            }
            return Err(anyhow!(
                "OpenVINO inference failed or took longer than {JOB_TIMEOUT_MS} ms: {e}"
            ));
        }
        let output = loaded.request.get_output_tensor_by_index(0)?;
        if output.get_element_type()? != ElementType::F32 {
            anyhow::bail!("graph output must be f32");
        }
        let got = output.get_size()?;
        if got != states && got != pooled {
            anyhow::bail!("graph returned {got} values, expected {states} or {pooled}");
        }
        Ok(output.get_data::<f32>()?.to_vec())
    }

    fn close(&mut self) -> Result<()> {
        *self
            .loaded
            .lock()
            .map_err(|_| anyhow!("OpenVINO state lock poisoned"))? = None;
        self.shapes.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bucket(file_name: &str) -> BucketSpec {
        BucketSpec {
            batch: 1,
            seq: 8,
            dtype: "f32".to_string(),
            hidden_dim: 4,
            file_name: file_name.to_string(),
        }
    }

    #[test]
    fn rejects_more_than_one_graph() {
        let mut executor = OpenVinoExecutor::new();
        let bundle = GraphBundle {
            executor: "openvino".to_string(),
            numerics: "openvino-f32".to_string(),
            graphs: vec![bucket("a.xml"), bucket("b.xml")],
        };
        let err = executor.load(&bundle).unwrap_err().to_string();
        assert!(err.contains("exactly one graph"), "{err}");
    }

    #[test]
    fn rejects_wrong_input_length_before_loading() {
        let executor = OpenVinoExecutor::new();
        let err = executor.run(&[1], &[1], &bucket("a.xml")).unwrap_err();
        assert!(err.to_string().contains("must both equal 8"));
    }

    #[test]
    fn numerics_names_the_compiled_precision() {
        assert_eq!(declared_precision("openvino-f16").unwrap(), "f16");
        assert_eq!(declared_precision("openvino-f32").unwrap(), "f32");
        assert_eq!(precision_name("float16"), Some("f16"));
        assert_eq!(precision_name("float32"), Some("f32"));
        assert!(declared_precision("openvino-i8").is_err());
        assert!(declared_precision("f32").is_err());
    }

    #[test]
    fn rejects_empty_bucket_shape() {
        let executor = OpenVinoExecutor::new();
        let mut empty_seq = bucket("a.xml");
        empty_seq.seq = 0;
        let err = executor.run(&[], &[], &empty_seq).unwrap_err();
        assert!(err.to_string().contains("greater than zero"));

        let mut empty_batch = bucket("a.xml");
        empty_batch.batch = 0;
        let err = executor.run(&[], &[], &empty_batch).unwrap_err();
        assert!(err.to_string().contains("greater than zero"));
    }

    #[test]
    fn engine_device_override_wins_over_legacy() {
        use crate::npu::test_utils::{env_test_lock, EnvVarGuard};

        let _lock = env_test_lock();
        let _legacy = EnvVarGuard::set(OPENVINO_DEVICE_ENV_LEGACY, "CPU");
        let primary = EnvVarGuard::set(OPENVINO_DEVICE_ENV, "GPU");
        assert_eq!(resolved_device(), "GPU");
        drop(primary);
        let _unset_primary = EnvVarGuard::unset(OPENVINO_DEVICE_ENV);
        assert_eq!(resolved_device(), "CPU");
        drop(_legacy);
        let _unset_legacy = EnvVarGuard::unset(OPENVINO_DEVICE_ENV_LEGACY);
        assert_eq!(resolved_device(), DEFAULT_DEVICE);
    }
}
