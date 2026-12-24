// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![deny(warnings)]
//! Live hot-mountable 1-bit `BitDelta` / `CompressedDeltaBundle` runtime manager.
//!
//! Validates that zero MoE routed-expert tensors are touched, parses the `.safetensors`
//! bundle via [`hanzo_quant::CompressedDeltaBundle`] without materializing dense `[N, K]`
//! matrices, mounts residuals onto any compatible registered [`LowBitResidualLinear`]
//! layers (and/or the live Zen pipeline), and restores bit-exact `0.0` base execution
//! on unload.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use hanzo_ml::Device;
use hanzo_quant::{CompressedDeltaBundle, FactorEncoding, LowBitResidualLinear};
use parking_lot::RwLock;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::is_routed_expert_tensor_name;

/// Request payload for loading a live 1-bit `BitDelta` / `CompressedDeltaBundle` overlay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterLoadRequest {
    pub path: PathBuf,
    #[serde(default)]
    pub sku: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default = "default_set_default")]
    pub set_default: bool,
}

const fn default_set_default() -> bool {
    true
}

/// Active overlay status returned by `GET /v1/adapters/status`, `POST /v1/adapters/load`,
/// and `POST /v1/adapters/unload`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterRuntimeStatus {
    pub loaded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sku: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_sha256: Option<String>,
    pub module_count: usize,
    pub bitdelta_module_count: usize,
    pub low_rank_module_count: usize,
    pub sparse_module_count: usize,
    pub covered_layers: Vec<usize>,
    pub module_names: Vec<String>,
    pub source_bytes: usize,
    pub resident_bytes: usize,
    pub routed_experts_touched: usize,
    pub pipeline_attached: bool,
    pub mounted_residual_layers: usize,
    pub registered_residual_layers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl AdapterRuntimeStatus {
    pub fn unloaded(registered_residual_layers: usize) -> Self {
        Self {
            loaded: false,
            sku: None,
            path: None,
            content_sha256: None,
            module_count: 0,
            bitdelta_module_count: 0,
            low_rank_module_count: 0,
            sparse_module_count: 0,
            covered_layers: Vec::new(),
            module_names: Vec::new(),
            source_bytes: 0,
            resident_bytes: 0,
            routed_experts_touched: 0,
            pipeline_attached: false,
            mounted_residual_layers: 0,
            registered_residual_layers,
            load_ms: None,
            note: None,
        }
    }
}

/// Validated zero-routed-expert metadata extracted from a `.safetensors` header.
pub fn validate_zero_routed_experts_safetensors(bytes: &[u8]) -> Result<usize, String> {
    let (_, meta) = SafeTensors::read_metadata(bytes)
        .map_err(|e| format!("FAIL-CLOSED invalid safetensors header: {e}"))?;
    let mut tensor_count = 0usize;
    for name in meta.tensors().keys() {
        tensor_count += 1;
        if is_routed_expert_tensor_name(name) {
            return Err(format!(
                "FAIL-CLOSED BitDelta/CompressedDelta bundle touches routed MoE expert tensor '{name}' (0 routed experts allowed)"
            ));
        }
    }
    if tensor_count == 0 {
        return Err("FAIL-CLOSED safetensors bundle contains zero tensors".to_string());
    }
    Ok(tensor_count)
}

struct MountedAdapterEntry {
    sku: String,
    path: PathBuf,
    content_sha256: String,
    bundle: Arc<CompressedDeltaBundle>,
    pipeline_attached: bool,
    mounted_residual_layers: usize,
    load_ms: f64,
    note: Option<String>,
}

impl MountedAdapterEntry {
    fn status(&self, registered_residual_layers: usize) -> AdapterRuntimeStatus {
        let mut bitdelta_module_count = 0usize;
        let mut low_rank_module_count = 0usize;
        let mut sparse_module_count = 0usize;
        let mut module_names = Vec::with_capacity(self.bundle.len());

        for name in self.bundle.module_names() {
            module_names.push(name.to_string());
            if let Some(m) = self.bundle.get(name) {
                if m.bitdelta.is_some() || m.factor_encoding == FactorEncoding::BitDelta1Bit {
                    bitdelta_module_count += 1;
                }
                if m.low_rank.is_some() {
                    low_rank_module_count += 1;
                }
                if m.sparse.is_some() {
                    sparse_module_count += 1;
                }
            }
        }

        AdapterRuntimeStatus {
            loaded: true,
            sku: Some(self.sku.clone()),
            path: Some(self.path.display().to_string()),
            content_sha256: Some(self.content_sha256.clone()),
            module_count: self.bundle.len(),
            bitdelta_module_count,
            low_rank_module_count,
            sparse_module_count,
            covered_layers: self.bundle.covered_layers(),
            module_names,
            source_bytes: self.bundle.source_bytes(),
            resident_bytes: self.bundle.resident_bytes(),
            routed_experts_touched: 0,
            pipeline_attached: self.pipeline_attached,
            mounted_residual_layers: self.mounted_residual_layers,
            registered_residual_layers,
            load_ms: Some(self.load_ms),
            note: self.note.clone(),
        }
    }
}

/// Thread-safe runtime registry for hot-swappable 1-bit `BitDelta` / `CompressedDeltaBundle`
/// overlays and optional [`LowBitResidualLinear`] layer handles.
#[derive(Default)]
pub struct AdapterRuntime {
    active: RwLock<Option<MountedAdapterEntry>>,
    residual_layers: RwLock<HashMap<String, Arc<LowBitResidualLinear>>>,
}

impl AdapterRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`LowBitResidualLinear`] layer handle under `module_name` so subsequent
    /// [`Self::load_from_path`] / [`Self::unload`] calls atomically mount/clear its 1-bit
    /// `BitDelta` / low-rank / sparse residuals with zero base weight reload.
    pub fn register_residual_layer(
        &self,
        module_name: impl Into<String>,
        layer: Arc<LowBitResidualLinear>,
    ) {
        self.residual_layers
            .write()
            .insert(module_name.into(), layer);
    }

    pub fn registered_residual_layer_count(&self) -> usize {
        self.residual_layers.read().len()
    }

    pub fn active_sku(&self) -> Option<String> {
        self.active.read().as_ref().map(|e| e.sku.clone())
    }

    pub fn active_bundle(&self) -> Option<Arc<CompressedDeltaBundle>> {
        self.active.read().as_ref().map(|e| Arc::clone(&e.bundle))
    }

    pub fn status(&self) -> AdapterRuntimeStatus {
        let reg_count = self.registered_residual_layer_count();
        match self.active.read().as_ref() {
            Some(entry) => entry.status(reg_count),
            None => AdapterRuntimeStatus::unloaded(reg_count),
        }
    }

    /// Resolves a `.safetensors` file (or directory containing one), enforces 0 routed experts
    /// touched, parses via [`CompressedDeltaBundle::from_safetensors_bytes`], and mounts onto
    /// any registered [`LowBitResidualLinear`] layers.
    pub fn load_validated(
        &self,
        path: &Path,
        sku_override: Option<String>,
        device: &Device,
        pipeline_attached: bool,
        note: Option<String>,
    ) -> Result<AdapterRuntimeStatus, String> {
        let t0 = Instant::now();
        let resolved_path = resolve_adapter_safetensors_path(path)?;
        let bytes = std::fs::read(&resolved_path).map_err(|e| {
            format!(
                "FAIL-CLOSED unable to read adapter bundle '{}': {e}",
                resolved_path.display()
            )
        })?;
        let _tensor_count = validate_zero_routed_experts_safetensors(&bytes)?;

        let content_sha256 = hex::encode(Sha256::digest(&bytes));
        let bundle = Arc::new(
            CompressedDeltaBundle::from_safetensors_bytes(&bytes, device).map_err(|e| {
                format!(
                    "FAIL-CLOSED invalid BitDelta/CompressedDeltaBundle '{}': {e}",
                    resolved_path.display()
                )
            })?,
        );

        // Double-check every decoded module name for routed-expert isolation.
        for mname in bundle.module_names() {
            if is_routed_expert_tensor_name(mname) {
                return Err(format!(
                    "FAIL-CLOSED bundle module '{mname}' targets a routed MoE expert (0 allowed)"
                ));
            }
        }

        let sku = sku_override
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                resolved_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("bitdelta-active")
                    .to_string()
            });

        // Atomically mount onto any registered LowBitResidualLinear layers.
        let (mounted_residual_layers, registered_residual_layers) = {
            let layers = self.residual_layers.read();
            let reg_count = layers.len();
            // Clear any prior residuals first, then mount matching modules from the new bundle.
            for linear in layers.values() {
                CompressedDeltaBundle::unmount_from(linear).map_err(|e| {
                    format!("FAIL-CLOSED failed to clear prior residual before swap: {e}")
                })?;
            }
            let mut mounted = 0usize;
            for (name, linear) in layers.iter() {
                let matched = bundle.mount_into(name, linear).map_err(|e| {
                    format!("FAIL-CLOSED failed to mount adapter module '{name}': {e}")
                })?;
                if matched {
                    mounted += 1;
                }
            }
            (mounted, reg_count)
        };

        let effective_note = note.or_else(|| {
            if !pipeline_attached && mounted_residual_layers == 0 {
                Some(
                    "validated and staged in AdapterRuntime (active pipeline has no residual-wrapped layers registered yet)"
                        .to_string(),
                )
            } else {
                None
            }
        });

        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let entry = MountedAdapterEntry {
            sku,
            path: resolved_path,
            content_sha256,
            bundle,
            pipeline_attached,
            mounted_residual_layers,
            load_ms,
            note: effective_note,
        };
        let status = entry.status(registered_residual_layers);
        *self.active.write() = Some(entry);
        Ok(status)
    }

    /// Updates `pipeline_attached` / `note` metadata on the currently mounted adapter entry.
    pub fn set_pipeline_attachment(&self, pipeline_attached: bool, note: Option<String>) -> AdapterRuntimeStatus {
        let reg_count = self.registered_residual_layer_count();
        let mut guard = self.active.write();
        if let Some(entry) = guard.as_mut() {
            entry.pipeline_attached = pipeline_attached;
            entry.note = note;
            entry.status(reg_count)
        } else {
            AdapterRuntimeStatus::unloaded(reg_count)
        }
    }

    /// Unmounts the active overlay from every registered [`LowBitResidualLinear`] layer
    /// (restoring bit-exact `0.0` residual) and clears active overlay metadata.
    pub fn unload(&self) -> Result<AdapterRuntimeStatus, String> {
        let reg_count = {
            let layers = self.residual_layers.read();
            for (name, linear) in layers.iter() {
                CompressedDeltaBundle::unmount_from(linear).map_err(|e| {
                    format!("FAIL-CLOSED failed to unmount residual from '{name}': {e}")
                })?;
            }
            layers.len()
        };
        *self.active.write() = None;
        Ok(AdapterRuntimeStatus::unloaded(reg_count))
    }
}

/// Resolves a direct `.safetensors` path or directory containing a compact delta `.safetensors`.
pub fn resolve_adapter_safetensors_path(path: &Path) -> Result<PathBuf, String> {
    if !path.exists() {
        return Err(format!(
            "FAIL-CLOSED adapter bundle path '{}' does not exist",
            path.display()
        ));
    }
    if path.is_file() {
        let is_st = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        if !is_st {
            return Err(format!(
                "FAIL-CLOSED adapter path '{}' must be a .safetensors file",
                path.display()
            ));
        }
        return std::fs::canonicalize(path)
            .map_err(|e| format!("FAIL-CLOSED cannot canonicalize '{}': {e}", path.display()));
    }
    if path.is_dir() {
        if let Some(found) =
            crate::models::zen7_adapters::resolve_compressed_delta_safetensors_file(path)
        {
            return std::fs::canonicalize(&found)
                .map_err(|e| format!("FAIL-CLOSED cannot canonicalize '{}': {e}", found.display()));
        }
        return Err(format!(
            "FAIL-CLOSED directory '{}' contains no valid BitDelta/CompressedDelta .safetensors file",
            path.display()
        ));
    }
    Err(format!(
        "FAIL-CLOSED adapter path '{}' is neither a file nor a directory",
        path.display()
    ))
}

/// Encodes a dense row-major FP32 delta `[n_out, k_in]` into a compact 1-bit `BitDelta`
/// `.safetensors` bundle (`<module>.bd.bits` `U8` + `<module>.bd.scale` `F16` + `bd_k_in` metadata).
pub fn serialize_bitdelta_safetensors_bytes(
    module_name: &str,
    delta: &[f32],
    n_out: usize,
    k_in: usize,
) -> Result<Vec<u8>, String> {
    use half::f16;
    use hanzo_quant::BitDeltaResidual;
    use safetensors::tensor::{Dtype as StDtype, TensorView};

    let bd = BitDeltaResidual::encode_from_f32(delta, n_out, k_in, 1.0, &Device::Cpu)
        .map_err(|e| format!("encode BitDelta failed: {e}"))?;
    let bits_raw = bd
        .packed_bits
        .flatten_all()
        .and_then(|t| t.to_vec1::<u8>())
        .map_err(|e| format!("extract packed_bits failed: {e}"))?;
    let scales_f16 = bd
        .row_scales
        .flatten_all()
        .and_then(|t| t.to_vec1::<f16>())
        .map_err(|e| format!("extract row_scales failed: {e}"))?;
    let mut scale_raw = Vec::with_capacity(n_out * 2);
    for &v in &scales_f16 {
        scale_raw.extend_from_slice(&v.to_le_bytes());
    }
    let packed_cols = k_in.div_ceil(8);
    let bits_view = TensorView::new(StDtype::U8, vec![n_out, packed_cols], &bits_raw)
        .map_err(|e| format!("bits TensorView failed: {e}"))?;
    let scale_view = TensorView::new(StDtype::F16, vec![n_out], &scale_raw)
        .map_err(|e| format!("scale TensorView failed: {e}"))?;

    let mut metadata = HashMap::new();
    metadata.insert(format!("bd_k_in.{module_name}"), k_in.to_string());

    safetensors::serialize(
        [
            (format!("{module_name}.bd.bits"), bits_view),
            (format!("{module_name}.bd.scale"), scale_view),
        ],
        Some(metadata),
    )
    .map_err(|e| format!("serialize BitDelta safetensors failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use hanzo_ml::quantized::GgmlDType;
    use hanzo_ml::{DType, Tensor};
    use hanzo_quant::BitDeltaResidual;
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use std::collections::HashMap as StdHashMap;

    fn serialize_bitdelta_bundle(
        module_name: &str,
        delta: &[f32],
        n_out: usize,
        k_in: usize,
    ) -> Vec<u8> {
        let bd = BitDeltaResidual::encode_from_f32(delta, n_out, k_in, 1.0, &Device::Cpu)
            .expect("encode BitDelta");
        let bits_raw = bd
            .packed_bits
            .flatten_all()
            .unwrap()
            .to_vec1::<u8>()
            .unwrap();
        let scales_f16 = bd
            .row_scales
            .flatten_all()
            .unwrap()
            .to_vec1::<f16>()
            .unwrap();
        let mut scale_raw = Vec::with_capacity(n_out * 2);
        for &v in &scales_f16 {
            scale_raw.extend_from_slice(&v.to_le_bytes());
        }
        let packed_cols = k_in.div_ceil(8);
        let bits_view = TensorView::new(StDtype::U8, vec![n_out, packed_cols], &bits_raw).unwrap();
        let scale_view = TensorView::new(StDtype::F16, vec![n_out], &scale_raw).unwrap();

        let mut metadata = StdHashMap::new();
        metadata.insert(format!("bd_k_in.{module_name}"), k_in.to_string());

        safetensors::serialize(
            [
                (format!("{module_name}.bd.bits"), bits_view),
                (format!("{module_name}.bd.scale"), scale_view),
            ],
            Some(metadata),
        )
        .expect("serialize BitDelta safetensors")
    }

    #[test]
    fn bitdelta_bundle_load_mount_accuracy_and_bit_exact_unload_restore() {
        let dev = Device::Cpu;
        let n_out = 32usize;
        let k_in = 64usize;
        let module_name = "model.layers.0.self_attn.q_proj";

        // Build base Q8_0 LowBitResidualLinear (zero initial residuals)
        #[allow(clippy::cast_precision_loss)]
        let base_w_vec: Vec<f32> = (0..n_out * k_in)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let base_w = Tensor::from_vec(base_w_vec, (n_out, k_in), &dev).unwrap();
        let (linear, _) =
            LowBitResidualLinear::from_weight(&base_w, GgmlDType::Q8_0, 0, 0, 0, 0.0, None, &dev)
                .expect("LowBitResidualLinear");
        let linear = Arc::new(linear);

        #[allow(clippy::cast_precision_loss)]
        let x_vec: Vec<f32> = (0..4 * k_in)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let x = Tensor::from_vec(x_vec, (4, k_in), &dev).unwrap();
        let y_base = linear
            .forward(&x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // Construct an exact 1-bit signed delta ΔW = diag(α) * sign(ΔW) so 1-bit encoding matches < 1e-4!
        let mut delta = vec![0.0f32; n_out * k_in];
        for r in 0..n_out {
            #[allow(clippy::cast_precision_loss)]
            let alpha = 0.03 + (r as f32) * 0.001;
            for c in 0..k_in {
                let sign = if ((r * 7 + c * 13) % 2) == 0 {
                    1.0f32
                } else {
                    -1.0f32
                };
                delta[r * k_in + c] = alpha * sign;
            }
        }
        let expected_delta_t = Tensor::from_vec(delta.clone(), (n_out, k_in), &dev).unwrap();
        let expected_y_delta = x
            .matmul(&expected_delta_t.t().unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let dir = tempfile::tempdir().expect("tempdir");
        let bundle_path = dir.path().join("zen_bitdelta_test.safetensors");
        let st_bytes = serialize_bitdelta_bundle(module_name, &delta, n_out, k_in);
        std::fs::write(&bundle_path, &st_bytes).expect("write bundle");

        let rt = AdapterRuntime::new();
        rt.register_residual_layer(module_name, Arc::clone(&linear));
        assert!(!rt.status().loaded);

        let st = rt
            .load_validated(&bundle_path, Some("bitdelta-unit".into()), &dev, false, None)
            .expect("load BitDelta bundle");
        assert!(st.loaded);
        assert_eq!(st.sku.as_deref(), Some("bitdelta-unit"));
        assert_eq!(st.module_count, 1);
        assert_eq!(st.bitdelta_module_count, 1);
        assert_eq!(st.routed_experts_touched, 0);
        assert_eq!(st.mounted_residual_layers, 1);

        // Verify forward parity against exact ΔW within < 1e-4 (F16 scale rounding only)
        let y_mounted = linear
            .forward(&x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut max_err = 0.0f32;
        let mut max_delta_mag = 0.0f32;
        for i in 0..y_base.len() {
            let got_delta = y_mounted[i] - y_base[i];
            max_delta_mag = max_delta_mag.max(got_delta.abs());
            max_err = max_err.max((got_delta - expected_y_delta[i]).abs());
        }
        assert!(max_delta_mag > 1e-2, "BitDelta must visibly shift output");
        assert!(
            max_err < 1e-4,
            "BitDelta forward error {max_err:.6e} exceeded 1e-4"
        );

        // Unload -> bit-exact 0.0 restoration to base output!
        let unloaded = rt.unload().expect("unload adapter");
        assert!(!unloaded.loaded);
        assert_eq!(unloaded.mounted_residual_layers, 0);
        let y_restored = linear
            .forward(&x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_restore_diff = y_restored
            .iter()
            .zip(y_base.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_restore_diff, 0.0,
            "unload must restore bit-exact 0.0 base output (got {max_restore_diff})"
        );
    }

    #[test]
    fn bitdelta_loader_fails_closed_when_routed_expert_is_touched() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bad_path = dir.path().join("bad_routed_expert.safetensors");
        let delta = vec![0.05f32; 16 * 32];
        let st_bytes = serialize_bitdelta_bundle(
            "model.layers.3.mlp.experts.12.down_proj",
            &delta,
            16,
            32,
        );
        std::fs::write(&bad_path, &st_bytes).expect("write bad bundle");

        let rt = AdapterRuntime::new();
        let err = rt
            .load_validated(&bad_path, None, &Device::Cpu, false, None)
            .expect_err("routed expert tensor must fail closed");
        assert!(err.contains("routed MoE expert"));
        assert!(!rt.status().loaded);
    }
}
