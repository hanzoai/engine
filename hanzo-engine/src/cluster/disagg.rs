//! `HZHS` v1 Disaggregated Prefill/Decode Runtime Plumbing & Break-Even Policy.
//!
//! Bridges live [`CacheEngine`] (PagedAttention KV blocks) and [`HybridCache`] (Gated DeltaNet
//! F32 recurrent state + causal Conv1D tail state) to the deterministic `HZHS` v1 binary wire
//! contract ([`super::hybrid_state`]), and provides a pure deterministic [`DisaggBreakEvenPolicy`]
//! deciding when remote prefill beats local execution.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use hanzo_ml::{DType, Tensor};

use crate::kv_cache::{HybridCache, HybridLayerCache};
use crate::paged_attention::{
    allocate_and_import_paged_kv_blocks, export_paged_kv_blocks, import_paged_kv_blocks,
    ml_dtype_to_state_dtype, tensor_from_le_bytes, tensor_to_le_bytes, CacheEngine, KVCacheManager,
    PagedCacheType,
};

use super::hybrid_state::{
    hash_token_ids, AdapterStateBinding, Conv1dLayerState, Conv1dStatePlane,
    GdnRecurrentLayerState, GdnRecurrentPlane, HybridStateContractKey, HybridStateError,
    HybridStateSnapshot, PleOverlayBinding, PositionRange, QsaSparseHistoryPlane,
    SpeculativeStatePlane, StateDType, StateIncompatibilityReason, TenantScope,
    HZHS_FORMAT_VERSION, MAX_HZHS_PAYLOAD_BYTES,
};

#[path = "disagg_policy.rs"]
mod policy;
#[path = "disagg_runtime.rs"]
mod runtime;

pub use policy::{
    DisaggBreakEvenPolicy, DisaggDecision, DisaggKeepLocalReason, DisaggWorkloadProfile,
    LinkBreakEvenThreshold, STANDARD_DISAGG_LINK_GBPS,
};
pub use runtime::DisaggRuntimeEngine;

/// Fail-closed errors produced during disaggregated prefill/decode export, verification, and
/// state hydration.
#[derive(Debug, Error)]
pub enum DisaggError {
    #[error("disagg contract mismatch: {reason}")]
    DisaggContractMismatch { reason: String },
    #[error("disagg integrity error: {reason}")]
    DisaggIntegrityError { reason: String },
    #[error("disagg state capture/hydrate error: {reason}")]
    StateIo { reason: String },
    #[error("disagg unsupported model/cache configuration: {reason}")]
    Unsupported { reason: String },
}

impl DisaggError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::DisaggContractMismatch { .. } => "disagg_contract_mismatch",
            Self::DisaggIntegrityError { .. } => "disagg_integrity_error",
            Self::StateIo { .. } => "disagg_state_io_error",
            Self::Unsupported { .. } => "disagg_unsupported",
        }
    }

    pub fn is_contract_mismatch(&self) -> bool {
        matches!(self, Self::DisaggContractMismatch { .. })
    }

    pub fn is_integrity_error(&self) -> bool {
        matches!(self, Self::DisaggIntegrityError { .. })
    }
}

/// Normalizes an adapter digest into the canonical `delta_bundle:<64-hex>` wire form.
fn normalize_delta_bundle_ref(adapter_sha256: Option<&str>) -> Option<String> {
    adapter_sha256.map(|s| {
        if s.starts_with("delta_bundle:") {
            s.to_string()
        } else {
            format!("delta_bundle:{s}")
        }
    })
}

fn hex_lower_32(bytes: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(char::from(LUT[usize::from(b >> 4)]));
        out.push(char::from(LUT[usize::from(b & 0x0f)]));
    }
    out
}

/// Cryptographic contract bindings attached to an exported `HZHS` v1 prefill snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisaggContractBinding {
    pub checkpoint_sha256: String,
    pub tokenizer_sha256: String,
    pub weight_revision: String,
    pub ple_sha256: String,
    pub ple_overlay_sha256: Option<String>,
    pub ple_overlay_rev: u32,
    pub mounted_bank_ids: Vec<String>,
    pub adapter_sha256: Option<String>,
    pub switch_linear_sku: Option<String>,
    pub adapter_rank: Option<u32>,
    pub tenant_scope: TenantScope,
    pub loop_pass_count: u32,
    pub draft_checkpoint_id: String,
    pub rollback_epoch: u64,
}

impl DisaggContractBinding {
    pub fn build_plane_bindings(&self) -> (PleOverlayBinding, AdapterStateBinding) {
        let ple_overlay = PleOverlayBinding::new(
            self.ple_sha256.clone(),
            self.ple_overlay_sha256.clone(),
            self.ple_overlay_rev,
            self.tenant_scope.canonical_namespaces(),
            self.mounted_bank_ids.clone(),
        );
        let adapter_state = AdapterStateBinding {
            switch_linear_sku: self.switch_linear_sku.clone(),
            delta_bundle_ref: normalize_delta_bundle_ref(self.adapter_sha256.as_deref()),
            parent_base_sha256: self.checkpoint_sha256.clone(),
            adapter_rank: self.adapter_rank,
        };
        (ple_overlay, adapter_state)
    }
}

/// Local target decode engine contract verified fail-closed before hydrating any incoming
/// `HZHS` v1 payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalEngineContract {
    pub checkpoint_sha256: String,
    pub tokenizer_sha256: String,
    pub weight_revision: String,
    pub ple_sha256: String,
    pub ple_overlay_sha256: Option<String>,
    pub ple_overlay_rev: u32,
    pub mounted_bank_ids: Vec<String>,
    pub adapter_sha256: Option<String>,
    pub switch_linear_sku: Option<String>,
    pub adapter_rank: Option<u32>,
    pub supported_kv_dtypes: Vec<StateDType>,
    pub loop_pass_count: u32,
    pub tenant_scope: TenantScope,
}

impl LocalEngineContract {
    pub fn from_binding(
        binding: &DisaggContractBinding,
        supported_kv_dtypes: Vec<StateDType>,
    ) -> Self {
        Self {
            checkpoint_sha256: binding.checkpoint_sha256.clone(),
            tokenizer_sha256: binding.tokenizer_sha256.clone(),
            weight_revision: binding.weight_revision.clone(),
            ple_sha256: binding.ple_sha256.clone(),
            ple_overlay_sha256: binding.ple_overlay_sha256.clone(),
            ple_overlay_rev: binding.ple_overlay_rev,
            mounted_bank_ids: binding.mounted_bank_ids.clone(),
            adapter_sha256: binding.adapter_sha256.clone(),
            switch_linear_sku: binding.switch_linear_sku.clone(),
            adapter_rank: binding.adapter_rank,
            supported_kv_dtypes,
            loop_pass_count: binding.loop_pass_count,
            tenant_scope: binding.tenant_scope.clone(),
        }
    }

    /// Computes expected `(ple_digest, adapter_digest)` for this local decode engine.
    pub fn expected_plane_digests(&self) -> (String, String) {
        let ple = PleOverlayBinding::new(
            self.ple_sha256.clone(),
            self.ple_overlay_sha256.clone(),
            self.ple_overlay_rev,
            self.tenant_scope.canonical_namespaces(),
            self.mounted_bank_ids.clone(),
        );
        let adapter = AdapterStateBinding {
            switch_linear_sku: self.switch_linear_sku.clone(),
            delta_bundle_ref: normalize_delta_bundle_ref(self.adapter_sha256.as_deref()),
            parent_base_sha256: self.checkpoint_sha256.clone(),
            adapter_rank: self.adapter_rank,
        };
        (ple.binding_digest(), adapter.binding_digest())
    }

    /// Verifies fail-closed that `snapshot` matches this local decode engine's exact checkpoint,
    /// tokenizer, weight revision, PLE table/overlay, adapter, tenant scope, loop pass count,
    /// KV dtype, and F32 GDN recurrent floor.
    pub fn verify_snapshot(&self, snapshot: &HybridStateSnapshot) -> Result<(), DisaggError> {
        if !snapshot.key.gdn_dtype.meets_f32_floor() {
            return Err(DisaggError::DisaggIntegrityError {
                reason: format!(
                    "snapshot key gdn_dtype {:?} violates mandatory F32 recurrent floor",
                    snapshot.key.gdn_dtype
                ),
            });
        }
        for layer in &snapshot.gdn_recurrent.layers {
            if !layer.dtype.meets_f32_floor() {
                return Err(DisaggError::DisaggIntegrityError {
                    reason: format!(
                        "GDN recurrent layer {} dtype {:?} violates mandatory F32 floor",
                        layer.layer_index, layer.dtype
                    ),
                });
            }
        }
        if !self.supported_kv_dtypes.contains(&snapshot.key.kv_dtype) {
            return Err(DisaggError::DisaggContractMismatch {
                reason: format!(
                    "target engine does not support snapshot kv_dtype {:?}",
                    snapshot.key.kv_dtype
                ),
            });
        }
        if snapshot.key.model_sha256 != self.checkpoint_sha256 {
            return Err(DisaggError::DisaggContractMismatch {
                reason: format!(
                    "checkpoint_sha256 mismatch: local={}, incoming={}",
                    self.checkpoint_sha256, snapshot.key.model_sha256
                ),
            });
        }
        if snapshot.ple_overlay.ple_table_sha256 != self.ple_sha256 {
            return Err(DisaggError::DisaggContractMismatch {
                reason: format!(
                    "ple_sha256 mismatch: local={}, incoming={}",
                    self.ple_sha256, snapshot.ple_overlay.ple_table_sha256
                ),
            });
        }
        let expected_bundle = normalize_delta_bundle_ref(self.adapter_sha256.as_deref());
        if snapshot.adapter_state.delta_bundle_ref != expected_bundle {
            return Err(DisaggError::DisaggContractMismatch {
                reason: format!(
                    "adapter_sha256 mismatch: local={expected_bundle:?}, incoming={:?}",
                    snapshot.adapter_state.delta_bundle_ref
                ),
            });
        }

        let (expected_ple_digest, expected_adapter_digest) = self.expected_plane_digests();
        let expected_key = HybridStateContractKey {
            model_sha256: self.checkpoint_sha256.clone(),
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            weight_revision: self.weight_revision.clone(),
            authorized_tenant_scope: self.tenant_scope.clone(),
            prefix_tokens_sha256: snapshot.key.prefix_tokens_sha256.clone(),
            position_range: snapshot.key.position_range,
            state_format_version: HZHS_FORMAT_VERSION,
            gdn_dtype: StateDType::F32,
            kv_dtype: snapshot.key.kv_dtype,
            ple_digest: expected_ple_digest,
            adapter_digest: expected_adapter_digest,
            loop_pass_count: self.loop_pass_count,
        };

        snapshot
            .key
            .can_share_with(&expected_key, &self.tenant_scope)
            .map_err(|reason| DisaggError::DisaggContractMismatch {
                reason: reason.to_string(),
            })
    }
}

/// Parameters for exporting a sequence's live state into an `HZHS` v1 wire payload.
pub struct HzhsExportParams<'a> {
    pub prompt_tokens: &'a [u32],
    pub block_size: usize,
    pub cache_type: PagedCacheType,
    pub block_ids: &'a [usize],
    pub recurrent_slot_idx: Option<usize>,
    pub contract: &'a DisaggContractBinding,
}

/// Result returned by [`export_hzhs_state`].
#[derive(Clone, Debug)]
pub struct HzhsExportResult {
    pub wire_bytes: Vec<u8>,
    pub payload_sha256: String,
    pub contract_digest: String,
    pub prompt_tokens: usize,
    pub snapshot: HybridStateSnapshot,
}

/// Verified `HZHS` v1 envelope ready for hydration into a local decode engine.
#[derive(Clone, Debug)]
pub struct HzhsVerifiedEnvelope {
    pub snapshot: HybridStateSnapshot,
    pub payload_sha256: String,
    pub contract_digest: String,
    pub prompt_len: usize,
}

/// Parameters for hydrating an `HZHS` v1 wire payload into a local decode engine.
pub struct HzhsImportParams<'a> {
    pub block_size: usize,
    pub cache_type: PagedCacheType,
    pub target_block_ids: &'a [usize],
    pub local_contract: &'a LocalEngineContract,
    pub max_payload_bytes: usize,
}

/// Result returned by [`import_hzhs_state`] / [`import_hzhs_state_allocating`].
#[derive(Clone, Debug)]
pub struct HzhsHydrationResult {
    pub prompt_len: usize,
    pub accepted_token_cursor: u64,
    pub contract_digest: String,
    pub payload_sha256: String,
    pub recurrent_slot_idx: Option<usize>,
    pub restored_kv_layers: usize,
    pub restored_gdn_layers: usize,
    pub restored_conv1d_layers: usize,
    pub snapshot: HybridStateSnapshot,
}

fn map_hybrid_wire_err(err: HybridStateError) -> DisaggError {
    match err {
        HybridStateError::IntegrityChecksumMismatch
        | HybridStateError::PayloadExceedsLimit { .. }
        | HybridStateError::WireFormat(_)
        | HybridStateError::SubF32GdnRecurrentState { .. }
        | HybridStateError::Validation(_) => DisaggError::DisaggIntegrityError {
            reason: err.to_string(),
        },
        HybridStateError::Incompatible(
            reason @ (StateIncompatibilityReason::FormatVersionMismatch { .. }
            | StateIncompatibilityReason::SubF32GdnPrecision { .. }
            | StateIncompatibilityReason::InvalidContractField(_)),
        ) => DisaggError::DisaggIntegrityError {
            reason: reason.to_string(),
        },
        HybridStateError::Incompatible(reason) => DisaggError::DisaggContractMismatch {
            reason: reason.to_string(),
        },
        HybridStateError::TargetNodeIncompatible { reason, .. } => {
            DisaggError::DisaggContractMismatch { reason }
        }
        other => DisaggError::StateIo {
            reason: other.to_string(),
        },
    }
}

/// Captures a sequence's live PagedAttention KV blocks + `HybridCache` GDN F32 recurrent state
/// and Conv1D tail state + cryptographic contract bindings into a verified `HZHS` v1 binary
/// payload (`Vec<u8>`).
pub fn export_hzhs_state(
    cache_engine: &CacheEngine,
    hybrid_cache: Option<&HybridCache>,
    params: &HzhsExportParams<'_>,
) -> Result<HzhsExportResult, DisaggError> {
    let prompt_len = params.prompt_tokens.len();
    let attention_kv = export_paged_kv_blocks(
        cache_engine,
        params.cache_type,
        params.block_size,
        params.block_ids,
    )
    .map_err(|e| DisaggError::StateIo {
        reason: format!("failed to export PagedAttention KV blocks: {e}"),
    })?;

    let kv_dtype = attention_kv
        .layers
        .first()
        .map(|l| l.dtype)
        .ok_or_else(|| DisaggError::Unsupported {
            reason: "CacheEngine has no materialized KV layers to export".to_string(),
        })?;

    let mut gdn_layers = Vec::new();
    let mut conv1d_layers = Vec::new();

    if let (Some(hc), Some(slot_idx)) = (hybrid_cache, params.recurrent_slot_idx) {
        let slot_u32 = u32::try_from(slot_idx).map_err(|_| DisaggError::StateIo {
            reason: format!("recurrent slot_idx {slot_idx} exceeds u32"),
        })?;
        for (layer_idx, layer_cache) in hc.caches.iter().enumerate() {
            let HybridLayerCache::Recurrent(pool) = layer_cache else {
                continue;
            };
            if !pool.is_materialized() {
                continue;
            }
            if slot_idx >= pool.capacity() {
                return Err(DisaggError::StateIo {
                    reason: format!(
                        "recurrent slot_idx {slot_idx} out of range for layer {layer_idx} (capacity={})",
                        pool.capacity()
                    ),
                });
            }
            let layer_idx_u32 = u32::try_from(layer_idx).map_err(|_| DisaggError::StateIo {
                reason: format!("recurrent layer_index {layer_idx} exceeds u32"),
            })?;
            let idx_tensor =
                Tensor::from_vec(vec![slot_u32], (1,), pool.device()).map_err(|e| {
                    DisaggError::StateIo {
                        reason: format!("failed to build slot index tensor: {e}"),
                    }
                })?;

            // Capture Conv1D tail state (must be >=16-bit float per HZHS v1).
            let conv_dtype =
                ml_dtype_to_state_dtype(pool.config().conv_dtype, PagedCacheType::Auto).map_err(
                    |e| DisaggError::DisaggIntegrityError {
                        reason: format!("Conv1D layer {layer_idx} unsupported dtype: {e}"),
                    },
                )?;
            let conv_tensor =
                pool.gather_conv_state(&idx_tensor)
                    .map_err(|e| DisaggError::StateIo {
                        reason: format!("gather_conv_state layer {layer_idx} failed: {e}"),
                    })?;
            let conv_bytes =
                tensor_to_le_bytes(&conv_tensor).map_err(|e| DisaggError::StateIo {
                    reason: format!("serialize Conv1D layer {layer_idx} failed: {e}"),
                })?;
            let conv_width = pool.config().conv_width.max(1);
            let ring_cursor = pool.get_seqlen_offset(slot_idx) % conv_width;
            conv1d_layers.push(Conv1dLayerState {
                layer_index: layer_idx_u32,
                channels: u32::try_from(pool.config().conv_dim).map_err(|_| {
                    DisaggError::StateIo {
                        reason: "conv_dim exceeds u32".to_string(),
                    }
                })?,
                kernel_size: u32::try_from(conv_width).map_err(|_| DisaggError::StateIo {
                    reason: "conv_width exceeds u32".to_string(),
                })?,
                ring_cursor: u32::try_from(ring_cursor).map_err(|_| DisaggError::StateIo {
                    reason: "ring_cursor exceeds u32".to_string(),
                })?,
                dtype: conv_dtype,
                tail_bytes: conv_bytes,
            });

            // Capture GDN recurrent state (strictly enforces F32 precision floor).
            if !pool.conv_only() {
                let state_dtype =
                    ml_dtype_to_state_dtype(pool.config().state_dtype, PagedCacheType::Auto)
                        .map_err(|e| DisaggError::DisaggIntegrityError {
                            reason: format!("GDN layer {layer_idx} unsupported dtype: {e}"),
                        })?;
                if !state_dtype.meets_f32_floor() {
                    return Err(DisaggError::DisaggIntegrityError {
                        reason: format!(
                            "refusing to export GDN recurrent layer {layer_idx} with sub-F32 dtype {state_dtype:?}"
                        ),
                    });
                }
                let dims = &pool.config().state_dims;
                if dims.len() != 3 {
                    return Err(DisaggError::Unsupported {
                        reason: format!(
                            "GDN recurrent layer {layer_idx} expected 3D state_dims [H,K,V], got {dims:?}"
                        ),
                    });
                }
                let rec_tensor =
                    pool.gather_recurrent_state(&idx_tensor)
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("gather_recurrent_state layer {layer_idx} failed: {e}"),
                        })?;
                let rec_bytes =
                    tensor_to_le_bytes(&rec_tensor).map_err(|e| DisaggError::StateIo {
                        reason: format!("serialize GDN layer {layer_idx} failed: {e}"),
                    })?;
                gdn_layers.push(GdnRecurrentLayerState {
                    layer_index: layer_idx_u32,
                    num_heads: u32::try_from(dims[0]).map_err(|_| DisaggError::StateIo {
                        reason: "GDN num_heads exceeds u32".to_string(),
                    })?,
                    key_dim: u32::try_from(dims[1]).map_err(|_| DisaggError::StateIo {
                        reason: "GDN key_dim exceeds u32".to_string(),
                    })?,
                    value_dim: u32::try_from(dims[2]).map_err(|_| DisaggError::StateIo {
                        reason: "GDN value_dim exceeds u32".to_string(),
                    })?,
                    dtype: StateDType::F32,
                    state_bytes: rec_bytes,
                });
            }
        }
    }

    let (ple_overlay, adapter_state) = params.contract.build_plane_bindings();
    let prefix_sha = hash_token_ids(params.prompt_tokens);
    let prompt_len_u64 = u64::try_from(prompt_len).map_err(|_| DisaggError::StateIo {
        reason: "prompt_len exceeds u64".to_string(),
    })?;

    let key = HybridStateContractKey {
        model_sha256: params.contract.checkpoint_sha256.clone(),
        tokenizer_sha256: params.contract.tokenizer_sha256.clone(),
        weight_revision: params.contract.weight_revision.clone(),
        authorized_tenant_scope: params.contract.tenant_scope.clone(),
        prefix_tokens_sha256: prefix_sha.clone(),
        position_range: PositionRange {
            start: 0,
            end: prompt_len_u64,
        },
        state_format_version: HZHS_FORMAT_VERSION,
        gdn_dtype: StateDType::F32,
        kv_dtype,
        ple_digest: ple_overlay.binding_digest(),
        adapter_digest: adapter_state.binding_digest(),
        loop_pass_count: params.contract.loop_pass_count,
    };

    let snapshot = HybridStateSnapshot {
        key,
        attention_kv,
        gdn_recurrent: GdnRecurrentPlane { layers: gdn_layers },
        qsa_sparse_history: QsaSparseHistoryPlane::default(),
        conv1d_state: Conv1dStatePlane {
            layers: conv1d_layers,
        },
        ple_overlay,
        adapter_state,
        speculative: SpeculativeStatePlane {
            accepted_token_cursor: prompt_len_u64,
            draft_checkpoint_id: params.contract.draft_checkpoint_id.clone(),
            rollback_epoch: params.contract.rollback_epoch,
            pending_draft_tokens: Vec::new(),
            verified_prefix_sha256: prefix_sha,
        },
    };

    let wire_bytes = snapshot.to_bytes().map_err(map_hybrid_wire_err)?;
    let digest_arr: [u8; 32] =
        wire_bytes[16..48]
            .try_into()
            .map_err(|_| DisaggError::DisaggIntegrityError {
                reason: "exported HZHS frame missing 32-byte header digest".to_string(),
            })?;
    let payload_sha256 = hex_lower_32(&digest_arr);
    let contract_digest = snapshot.key.contract_digest();

    Ok(HzhsExportResult {
        wire_bytes,
        payload_sha256,
        contract_digest,
        prompt_tokens: prompt_len,
        snapshot,
    })
}

/// Strictly verifies an `HZHS` v1 binary envelope (magic, version, anti-OOM limit, SHA-256
/// digest, F32 recurrent floor, and exact local contract compatibility) without mutating any
/// runtime cache state.
pub fn verify_hzhs_envelope(
    wire_bytes: &[u8],
    local_contract: &LocalEngineContract,
    max_payload_bytes: usize,
) -> Result<HzhsVerifiedEnvelope, DisaggError> {
    let snapshot = HybridStateSnapshot::from_bytes_with_limit(wire_bytes, max_payload_bytes)
        .map_err(map_hybrid_wire_err)?;
    local_contract.verify_snapshot(&snapshot)?;

    let digest_arr: [u8; 32] =
        wire_bytes[16..48]
            .try_into()
            .map_err(|_| DisaggError::DisaggIntegrityError {
                reason: "HZHS frame missing 32-byte header digest".to_string(),
            })?;
    let payload_sha256 = hex_lower_32(&digest_arr);
    let contract_digest = snapshot.key.contract_digest();
    let prompt_len =
        usize::try_from(snapshot.key.position_range.end).map_err(|_| DisaggError::StateIo {
            reason: "snapshot position_range.end exceeds usize".to_string(),
        })?;

    Ok(HzhsVerifiedEnvelope {
        snapshot,
        payload_sha256,
        contract_digest,
        prompt_len,
    })
}

fn hydrate_hybrid_recurrent(
    hc: &mut HybridCache,
    snapshot: &HybridStateSnapshot,
    prompt_len: usize,
) -> Result<(usize, usize, usize), DisaggError> {
    let slot_idx = hc.allocate_seq().ok_or_else(|| DisaggError::StateIo {
        reason: "HybridCache has no available recurrent state slot for hydration".to_string(),
    })?;
    let slot_u32 = u32::try_from(slot_idx).map_err(|_| {
        hc.free_seq(slot_idx);
        DisaggError::StateIo {
            reason: format!("allocated recurrent slot {slot_idx} exceeds u32"),
        }
    })?;

    let restore = (|| -> Result<(usize, usize), DisaggError> {
        // Hydrate Conv1D tail states.
        for conv in &snapshot.conv1d_state.layers {
            let idx = usize::try_from(conv.layer_index).map_err(|_| DisaggError::StateIo {
                reason: "Conv1D layer_index overflow".to_string(),
            })?;
            let Some(HybridLayerCache::Recurrent(pool)) = hc.get_mut(idx) else {
                return Err(DisaggError::DisaggContractMismatch {
                    reason: format!("target HybridCache missing recurrent layer {idx} for Conv1D"),
                });
            };
            pool.ensure_materialized()
                .map_err(|e| DisaggError::StateIo {
                    reason: format!("ensure_materialized layer {idx} failed: {e}"),
                })?;
            let target_dtype =
                ml_dtype_to_state_dtype(pool.config().conv_dtype, PagedCacheType::Auto).map_err(
                    |e| DisaggError::DisaggIntegrityError {
                        reason: format!("Conv1D layer {idx} target dtype error: {e}"),
                    },
                )?;
            if target_dtype != conv.dtype {
                return Err(DisaggError::DisaggContractMismatch {
                    reason: format!(
                        "Conv1D layer {idx} dtype mismatch: snapshot={:?}, target={target_dtype:?}",
                        conv.dtype
                    ),
                });
            }
            let shape = [
                1usize,
                usize::try_from(conv.channels).unwrap_or(0),
                usize::try_from(conv.kernel_size).unwrap_or(0),
            ];
            if shape[1] != pool.config().conv_dim || shape[2] != pool.config().conv_width {
                return Err(DisaggError::DisaggContractMismatch {
                    reason: format!(
                        "Conv1D layer {idx} shape mismatch: snapshot={:?}, target=({}, {})",
                        &shape[1..],
                        pool.config().conv_dim,
                        pool.config().conv_width
                    ),
                });
            }
            let tensor = tensor_from_le_bytes(
                &conv.tail_bytes,
                &shape,
                pool.config().conv_dtype,
                pool.device(),
            )
            .map_err(|e| DisaggError::DisaggIntegrityError {
                reason: format!("decode Conv1D layer {idx} failed: {e}"),
            })?;
            pool.scatter_conv_state(&[slot_u32], &tensor)
                .map_err(|e| DisaggError::StateIo {
                    reason: format!("scatter_conv_state layer {idx} failed: {e}"),
                })?;
            pool.set_seqlen_offset(slot_idx, prompt_len);
            pool.set_trail(None);
        }

        // Hydrate GDN F32 recurrent states.
        for gdn in &snapshot.gdn_recurrent.layers {
            if !gdn.dtype.meets_f32_floor() {
                return Err(DisaggError::DisaggIntegrityError {
                    reason: format!(
                        "refusing to hydrate sub-F32 GDN layer {} ({:?})",
                        gdn.layer_index, gdn.dtype
                    ),
                });
            }
            let idx = usize::try_from(gdn.layer_index).map_err(|_| DisaggError::StateIo {
                reason: "GDN layer_index overflow".to_string(),
            })?;
            let Some(HybridLayerCache::Recurrent(pool)) = hc.get_mut(idx) else {
                return Err(DisaggError::DisaggContractMismatch {
                    reason: format!("target HybridCache missing recurrent layer {idx} for GDN"),
                });
            };
            if pool.config().state_dtype != DType::F32 {
                return Err(DisaggError::DisaggIntegrityError {
                    reason: format!(
                        "target GDN layer {idx} pool dtype {:?} violates F32 floor",
                        pool.config().state_dtype
                    ),
                });
            }
            pool.ensure_materialized()
                .map_err(|e| DisaggError::StateIo {
                    reason: format!("ensure_materialized layer {idx} failed: {e}"),
                })?;
            let expected_dims = [
                usize::try_from(gdn.num_heads).unwrap_or(0),
                usize::try_from(gdn.key_dim).unwrap_or(0),
                usize::try_from(gdn.value_dim).unwrap_or(0),
            ];
            if pool.config().state_dims.as_slice() != expected_dims {
                return Err(DisaggError::DisaggContractMismatch {
                    reason: format!(
                        "GDN layer {idx} dims mismatch: snapshot={expected_dims:?}, target={:?}",
                        pool.config().state_dims
                    ),
                });
            }
            let shape = [1usize, expected_dims[0], expected_dims[1], expected_dims[2]];
            let tensor = tensor_from_le_bytes(&gdn.state_bytes, &shape, DType::F32, pool.device())
                .map_err(|e| DisaggError::DisaggIntegrityError {
                    reason: format!("decode GDN layer {idx} failed: {e}"),
                })?;
            pool.scatter_recurrent_state(&[slot_u32], &tensor)
                .map_err(|e| DisaggError::StateIo {
                    reason: format!("scatter_recurrent_state layer {idx} failed: {e}"),
                })?;
            pool.set_seqlen_offset(slot_idx, prompt_len);
            pool.set_trail(None);
        }

        Ok((
            snapshot.gdn_recurrent.layers.len(),
            snapshot.conv1d_state.layers.len(),
        ))
    })();

    match restore {
        Ok((gdn_count, conv_count)) => Ok((slot_idx, gdn_count, conv_count)),
        Err(err) => {
            hc.free_seq(slot_idx);
            Err(err)
        }
    }
}

/// Strictly verifies an `HZHS` v1 wire payload and hydrates its PagedAttention KV blocks and
/// `HybridCache` GDN/Conv1D recurrent tensors into the local target engine.
pub fn import_hzhs_state(
    wire_bytes: &[u8],
    cache_engine: &CacheEngine,
    hybrid_cache: Option<&mut HybridCache>,
    params: &HzhsImportParams<'_>,
) -> Result<HzhsHydrationResult, DisaggError> {
    let verified =
        verify_hzhs_envelope(wire_bytes, params.local_contract, params.max_payload_bytes)?;
    let restored_kv_layers = import_paged_kv_blocks(
        cache_engine,
        params.cache_type,
        params.block_size,
        &verified.snapshot.attention_kv,
        params.target_block_ids,
    )
    .map_err(|e| DisaggError::StateIo {
        reason: format!("failed to hydrate PagedAttention KV blocks: {e}"),
    })?;

    let has_recurrent = !verified.snapshot.gdn_recurrent.layers.is_empty()
        || !verified.snapshot.conv1d_state.layers.is_empty();

    let (recurrent_slot_idx, restored_gdn_layers, restored_conv1d_layers) = if has_recurrent {
        let Some(hc) = hybrid_cache else {
            return Err(DisaggError::DisaggContractMismatch {
                reason: "snapshot contains GDN/Conv1D recurrent planes, but target engine has no HybridCache".to_string(),
            });
        };
        let (slot, gdn_n, conv_n) =
            hydrate_hybrid_recurrent(hc, &verified.snapshot, verified.prompt_len)?;
        (Some(slot), gdn_n, conv_n)
    } else {
        (None, 0, 0)
    };

    let accepted_token_cursor = verified.snapshot.speculative.accepted_token_cursor;
    Ok(HzhsHydrationResult {
        prompt_len: verified.prompt_len,
        accepted_token_cursor,
        contract_digest: verified.contract_digest,
        payload_sha256: verified.payload_sha256,
        recurrent_slot_idx,
        restored_kv_layers,
        restored_gdn_layers,
        restored_conv1d_layers,
        snapshot: verified.snapshot,
    })
}

/// Allocates fresh blocks from `kv_manager` for `request_id` and hydrates an `HZHS` v1 wire
/// payload atomically (rolling back KV blocks on any error).
#[allow(clippy::too_many_arguments)]
pub fn import_hzhs_state_allocating(
    wire_bytes: &[u8],
    cache_engine: &CacheEngine,
    kv_manager: &mut KVCacheManager,
    request_id: usize,
    hybrid_cache: Option<&mut HybridCache>,
    cache_type: PagedCacheType,
    local_contract: &LocalEngineContract,
    max_payload_bytes: usize,
) -> Result<(Vec<usize>, HzhsHydrationResult), DisaggError> {
    let verified = verify_hzhs_envelope(wire_bytes, local_contract, max_payload_bytes)?;
    let block_ids = allocate_and_import_paged_kv_blocks(
        cache_engine,
        cache_type,
        kv_manager,
        request_id,
        verified.prompt_len.max(1),
        &verified.snapshot.attention_kv,
    )
    .map_err(|e| DisaggError::StateIo {
        reason: format!("failed to allocate/hydrate PagedAttention blocks: {e}"),
    })?;

    let has_recurrent = !verified.snapshot.gdn_recurrent.layers.is_empty()
        || !verified.snapshot.conv1d_state.layers.is_empty();

    let (recurrent_slot_idx, restored_gdn_layers, restored_conv1d_layers) = if has_recurrent {
        let Some(hc) = hybrid_cache else {
            kv_manager.free(request_id);
            return Err(DisaggError::DisaggContractMismatch {
                reason: "snapshot contains GDN/Conv1D recurrent planes, but target engine has no HybridCache".to_string(),
            });
        };
        match hydrate_hybrid_recurrent(hc, &verified.snapshot, verified.prompt_len) {
            Ok((slot, gdn_n, conv_n)) => (Some(slot), gdn_n, conv_n),
            Err(err) => {
                kv_manager.free(request_id);
                return Err(err);
            }
        }
    } else {
        (None, 0, 0)
    };

    let accepted_token_cursor = verified.snapshot.speculative.accepted_token_cursor;
    let restored_kv_layers = verified.snapshot.attention_kv.layers.len();
    Ok((
        block_ids,
        HzhsHydrationResult {
            prompt_len: verified.prompt_len,
            accepted_token_cursor,
            contract_digest: verified.contract_digest,
            payload_sha256: verified.payload_sha256,
            recurrent_slot_idx,
            restored_kv_layers,
            restored_gdn_layers,
            restored_conv1d_layers,
            snapshot: verified.snapshot,
        },
    ))
}

/// Default maximum `HZHS` v1 payload size accepted by disaggregated decode endpoints.
pub const DEFAULT_DISAGG_MAX_PAYLOAD_BYTES: usize = MAX_HZHS_PAYLOAD_BYTES;

#[cfg(test)]
#[path = "disagg_tests.rs"]
mod tests;
