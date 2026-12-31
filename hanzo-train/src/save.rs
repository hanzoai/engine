//! Write a trained adapter in PEFT layout so the engine loads it for inference.
//!
//! Tensor names match `hanzo_quant::lora::merge_lora_weights`, which looks up
//! `base_model.model.<module_prefix>.lora_A.weight` / `.lora_B.weight`. The
//! `adapter_config.json` deserializes into the engine's `hanzo_quant::lora::LoraConfig`
//! (`r`, `lora_alpha`, `target_modules`).

use std::{collections::HashMap, fs, path::Path, path::PathBuf};

use hanzo_ml::Tensor;

use crate::lora::LoraDelta;
use crate::provenance::{
    sha256_file_streaming, HardwareFingerprint, ProvenanceReceiptInput, TrainingProvenanceReceipt,
};
use crate::types::{LoraConfig, PeftAdapterConfig};

/// Metadata supplied when saving an adapter with a canonical provenance receipt.
#[derive(Clone, Debug)]
pub struct SaveProvenanceContext<'a> {
    pub base_model_sha256: &'a str,
    pub dataset_sha256: Option<&'a str>,
    pub steps: usize,
    pub loss_curve: &'a [f32],
    pub trainable_params: usize,
    pub hardware: HardwareFingerprint,
    pub signing_seed: Option<&'a [u8; 32]>,
    pub chain_id: Option<u64>,
}

/// PEFT tensor key for a LoRA factor. `factor` is `"lora_A"` or `"lora_B"`.
pub fn adapter_key(module_prefix: &str, factor: &str) -> String {
    format!("base_model.model.{module_prefix}.{factor}.weight")
}

/// Sibling temporary path `<path>.tmp` on the same filesystem so `fs::rename` is atomic.
fn tmp_sibling(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Atomically save safetensors via `<dest>.tmp` -> `fs::rename`.
fn atomic_save_safetensors(tensors: &HashMap<String, Tensor>, dest: &Path) -> anyhow::Result<()> {
    let tmp = tmp_sibling(dest);
    if let Err(err) = hanzo_ml::safetensors::save(tensors, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// Atomically write bytes via `<dest>.tmp` -> `fs::rename`.
fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let tmp = tmp_sibling(dest);
    if let Err(err) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// Write `adapter_model.safetensors` + `adapter_config.json` into `dir` atomically. Returns `dir`.
pub fn write_adapter(
    dir: impl AsRef<Path>,
    adapters: &[LoraDelta],
    lora: &LoraConfig,
) -> anyhow::Result<PathBuf> {
    write_adapter_inner(dir, adapters, lora, None)
}

fn write_adapter_inner(
    dir: impl AsRef<Path>,
    adapters: &[LoraDelta],
    lora: &LoraConfig,
    parent_base_sha256: Option<String>,
) -> anyhow::Result<PathBuf> {
    if adapters.is_empty() {
        anyhow::bail!("no LoRA adapters to save");
    }
    let dir = dir.as_ref().to_path_buf();
    fs::create_dir_all(&dir)?;

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for delta in adapters {
        tensors.insert(
            adapter_key(&delta.name, "lora_A"),
            delta.a.detach().contiguous()?,
        );
        tensors.insert(
            adapter_key(&delta.name, "lora_B"),
            delta.b.detach().contiguous()?,
        );
    }
    atomic_save_safetensors(&tensors, &dir.join("adapter_model.safetensors"))?;

    let cfg = PeftAdapterConfig::with_parent_base(lora, parent_base_sha256);
    let cfg_json = serde_json::to_string_pretty(&cfg)?;
    atomic_write_bytes(&dir.join("adapter_config.json"), cfg_json.as_bytes())?;
    Ok(dir)
}

/// Export dense FP32 weight deltas `scale * (B @ A)` keyed by `<module_prefix>.weight` into a
/// single `.safetensors` file atomically, ready for pure-Rust `hanzo-packager fuse-delta` and
/// `hanzo-evo soup`.
pub fn write_dense_delta(
    path: impl AsRef<Path>,
    adapters: &[LoraDelta],
) -> anyhow::Result<PathBuf> {
    if adapters.is_empty() {
        anyhow::bail!("no LoRA adapters to export as dense delta");
    }
    let path = path.as_ref().to_path_buf();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(adapters.len());
    for delta in adapters {
        let a = delta.a.detach().to_dtype(hanzo_ml::DType::F32)?;
        let b = delta.b.detach().to_dtype(hanzo_ml::DType::F32)?;
        let merged = (b.matmul(&a)? * delta.scale)?.contiguous()?;
        tensors.insert(format!("{}.weight", delta.name), merged);
    }
    atomic_save_safetensors(&tensors, &path)?;
    Ok(path)
}

/// Write `adapter_model.safetensors`, `adapter_config.json` (with `parent_base_sha256`),
/// and a verified canonical `provenance_receipt.json` (with optional ML-DSA-65 attestation)
/// into `dir`. Fails closed if any digest measurement or integrity check fails.
pub fn write_adapter_with_provenance(
    dir: impl AsRef<Path>,
    adapters: &[LoraDelta],
    lora: &LoraConfig,
    ctx: &SaveProvenanceContext<'_>,
) -> anyhow::Result<(PathBuf, TrainingProvenanceReceipt)> {
    let dir = write_adapter_inner(
        dir,
        adapters,
        lora,
        Some(ctx.base_model_sha256.to_ascii_lowercase()),
    )?;

    let adapter_sha256 = sha256_file_streaming(dir.join("adapter_model.safetensors"))?;
    let adapter_config_sha256 = sha256_file_streaming(dir.join("adapter_config.json"))?;

    let mut receipt = TrainingProvenanceReceipt::build(ProvenanceReceiptInput {
        base_model_sha256: ctx.base_model_sha256.to_string(),
        adapter_sha256,
        adapter_config_sha256,
        dataset_sha256: ctx.dataset_sha256.map(str::to_string),
        steps: ctx.steps,
        loss_curve: ctx.loss_curve.to_vec(),
        trainable_params: ctx.trainable_params,
        lora_config: lora.clone(),
        hardware: ctx.hardware.clone(),
    })?;

    if let Some(seed) = ctx.signing_seed {
        receipt.sign_mldsa65(seed, ctx.chain_id)?;
    }

    receipt.write_to_dir(&dir)?;
    receipt.verify_against_dir(&dir)?;
    Ok((dir, receipt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{DType, Device, Var};

    #[test]
    fn adapter_round_trips_in_engine_layout() {
        let dev = Device::Cpu;
        let rank = 4;
        let (in_dim, out_dim) = (16usize, 12usize);
        let a = Var::randn(0f32, 0.02f32, (rank, in_dim), &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let b = Var::zeros((out_dim, rank), DType::F32, &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let delta = LoraDelta {
            name: "model.layers.0.self_attn.q_proj".into(),
            a,
            b,
            scale: 2.0,
            base_frob: 0.0,
        };
        let lora = LoraConfig {
            rank,
            alpha: 8.0,
            target_modules: vec!["q_proj".into()],
            ..LoraConfig::default()
        };

        let dir = std::env::temp_dir().join(format!("hanzo-train-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_adapter(&dir, std::slice::from_ref(&delta), &lora).unwrap();

        // Weights: exact engine-facing keys + shapes.
        let loaded =
            hanzo_ml::safetensors::load(dir.join("adapter_model.safetensors"), &dev).unwrap();
        let ka = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
        let kb = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";
        assert_eq!(loaded.get(ka).unwrap().dims(), &[rank, in_dim]);
        assert_eq!(loaded.get(kb).unwrap().dims(), &[out_dim, rank]);

        // Config: PEFT field names the engine deserializes.
        let cfg: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("adapter_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(cfg["r"], 4);
        assert_eq!(cfg["lora_alpha"], 8.0);
        assert_eq!(cfg["target_modules"][0], "q_proj");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn adapter_with_provenance_writes_verified_receipt_and_detects_tamper() {
        let dev = Device::Cpu;
        let rank = 4;
        let (in_dim, out_dim) = (16usize, 12usize);
        let a = Var::randn(0f32, 0.02f32, (rank, in_dim), &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let b = Var::zeros((out_dim, rank), DType::F32, &dev)
            .unwrap()
            .as_tensor()
            .clone();
        let delta = LoraDelta {
            name: "model.layers.0.self_attn.q_proj".into(),
            a,
            b,
            scale: 2.0,
            base_frob: 0.0,
        };
        let lora = LoraConfig {
            rank,
            alpha: 8.0,
            target_modules: vec!["q_proj".into()],
            ..LoraConfig::default()
        };

        let dir = tempfile::tempdir().unwrap();
        let base_sha = "a".repeat(64);
        let dataset_sha = "b".repeat(64);
        let seed = [0x7au8; 32];
        let ctx = SaveProvenanceContext {
            base_model_sha256: &base_sha,
            dataset_sha256: Some(&dataset_sha),
            steps: 2,
            loss_curve: &[1.85, 1.42],
            trainable_params: rank * (in_dim + out_dim),
            hardware: HardwareFingerprint::detect(&dev, DType::F32),
            signing_seed: Some(&seed),
            chain_id: Some(36963),
        };

        let (saved_dir, receipt) =
            write_adapter_with_provenance(dir.path(), std::slice::from_ref(&delta), &lora, &ctx)
                .unwrap();
        assert_eq!(saved_dir, dir.path());

        // Reload and verify from disk (including ML-DSA-65 attestation).
        let loaded = TrainingProvenanceReceipt::read_from_dir(dir.path()).unwrap();
        assert_eq!(loaded, receipt);
        assert_eq!(loaded.base_model_sha256, base_sha);
        assert_eq!(loaded.dataset_sha256.as_deref(), Some(dataset_sha.as_str()));
        assert_eq!(loaded.steps, 2);
        assert_eq!(loaded.loss_curve, vec![1.85, 1.42]);
        assert!(loaded.attestation.is_some());

        // PEFT adapter_config.json also carries parent_base_sha256 for engine lineage verification.
        let cfg: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("adapter_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(cfg["parent_base_sha256"], base_sha);

        // Tampering with saved adapter bytes causes fail-closed verification error.
        let mut bytes = std::fs::read(dir.path().join("adapter_model.safetensors")).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(dir.path().join("adapter_model.safetensors"), bytes).unwrap();
        assert!(TrainingProvenanceReceipt::read_from_dir(dir.path()).is_err());
    }

    #[test]
    fn atomic_checkpoint_write_leaves_no_tmp_and_overwrites_cleanly() {
        let dev = Device::Cpu;
        let dir = tempfile::tempdir().unwrap();
        let make_delta = |val: f32| LoraDelta {
            name: "model.layers.0.self_attn.q_proj".into(),
            a: Tensor::full(val, (4, 8), &dev).unwrap(),
            b: Tensor::full(val * 2.0, (6, 4), &dev).unwrap(),
            scale: 2.0,
            base_frob: 0.0,
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".into()],
            ..LoraConfig::default()
        };

        let first = make_delta(1.0);
        write_adapter(dir.path(), std::slice::from_ref(&first), &lora).unwrap();
        assert!(!dir.path().join("adapter_model.safetensors.tmp").exists());
        assert!(!dir.path().join("adapter_config.json.tmp").exists());

        // Overwrite existing checkpoint atomically with updated weights.
        let second = make_delta(3.5);
        write_adapter(dir.path(), std::slice::from_ref(&second), &lora).unwrap();
        assert!(!dir.path().join("adapter_model.safetensors.tmp").exists());
        assert!(!dir.path().join("adapter_config.json.tmp").exists());

        let loaded =
            hanzo_ml::safetensors::load(dir.path().join("adapter_model.safetensors"), &dev)
                .unwrap();
        let ka = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
        let vals = loaded
            .get(ka)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(vals.iter().all(|&v| (v - 3.5).abs() < 1e-6));

        // Dense delta export is also atomic and leaves no .tmp file behind.
        let delta_path = dir.path().join("dense_delta.safetensors");
        write_dense_delta(&delta_path, std::slice::from_ref(&second)).unwrap();
        assert!(delta_path.exists());
        assert!(!dir.path().join("dense_delta.safetensors.tmp").exists());
    }
}
