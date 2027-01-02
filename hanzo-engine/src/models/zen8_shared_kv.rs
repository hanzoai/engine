#![deny(warnings)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Zen 8 Koku (HIP-1657): Shared Global KV, Dual-Subspace Adapters, and Separated Residency.
//!
//! Across Zen 8's 40-layer hybrid architecture (`30` GDN linear-attention layers + `10` full
//! attention layers), full-attention global KV dominates long-context VRAM while the 30 GDN
//! layers already operate in constant `O(1)` recurrent state.
//!
//! Koku collapses the `10` independent full-attention global KV banks into **1 single donor
//! global KV bank** (`donor_layer`) shared read-only across all remaining `9` consumer
//! full-attention layers, while keeping all `30` GDN layers completely untouched:
//!
//! - **Global donor (`donor_layer`)**: owns and writes the single full-context global KV cache
//!   (and optional QSA sparse index when `share_qsa_index` is enabled).
//! - **Consumer full-attention layers (`l != donor_layer`)**:
//!   1. Maintain a tiny bounded rotating local KV scratchpad (`local_window`, default `256` tokens,
//!      `4.5 MiB` total across 9 consumers in BF16).
//!   2. Hold a lightweight [`DualSubspaceAdapter`] per consumer layer:
//!      - Cross-layer key/value subspace projections `(P_K, P_V)` initialized to exact identity `I`,
//!        absorbing `P_K^T` into the query (`q @ P_K^T`) and applying `P_V` post-attention
//!        (`O_d_raw @ P_V`) so donor KV blocks remain 100% read-only and never mutated or copied.
//!      - Rank-`adapter_rank` (default `128`) gated residual adapter `g(u) ⊙ (u A B)` with
//!        zero-initialized `B` for exact identity warm-start.
//!   3. Merge the global donor branch and local rotating scratchpad under **ONE unified online
//!      softmax** (`online_softmax_merge`), numerically equivalent to concatenated attention
//!      `softmax([q·(K_d P_K), q·K_loc]) · [V_d P_V; V_loc]`.
//!
//! At `1M` (`1,048,576`) tokens on Zen 8 `35B-A3B` (`n_kv = 2`, `d = 256`, `10` full-attn layers),
//! this achieves an exact **10.0×** reduction in global KV memory:
//! - BF16: `20.00 GiB -> 2.00 GiB`
//! - FP8: `10.00 GiB -> 1.00 GiB`
//! - Q4 (group-64): `5.625 GiB -> 0.5625 GiB`
//! with only `4.5 MiB` of bounded local BF16 scratchpads across all 9 consumers and `0 B` GPU
//! VRAM for the NVMe SSD-mmapped PLE table.

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use crate::attention::AttentionMask;
use crate::kv_cache::{HybridCache, KvCache};
use crate::models::quantized_qwen3_5_moe::GatedFullAttention;
use crate::models::zen7_adapters::RowDeltaStack;
use crate::models::zen8_vram_budget::Zen8ArchSpec;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::utils::gguf_metadata::ContentMetadata;

/// Default bounded local rotating scratchpad window per consumer full-attention layer.
pub const DEFAULT_LOCAL_WINDOW: usize = 256;

/// Default rank of the per-consumer gated residual adapter `g(u) ⊙ (u A B)`.
pub const DEFAULT_ADAPTER_RANK: usize = 128;

/// Default dual-subspace head width matching Zen 8 `head_dim = 256`.
pub const DEFAULT_DUAL_SUBSPACE_DIM: usize = 256;

const fn default_local_window() -> usize {
    DEFAULT_LOCAL_WINDOW
}

const fn default_adapter_rank() -> usize {
    DEFAULT_ADAPTER_RANK
}

const fn default_share_qsa_index() -> bool {
    true
}

const fn default_dual_subspace_dim() -> usize {
    DEFAULT_DUAL_SUBSPACE_DIM
}

/// Configuration for Zen 8 Koku (HIP-1657) shared global KV + dual-subspace adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedGlobalKvConfig {
    /// Physical decoder layer index that owns the single global KV bank.
    /// Must refer to a full-attention layer (never a linear/GDN layer).
    pub donor_layer: usize,
    /// Bounded rotating local KV window per consumer full-attention layer (must be `>= 1`).
    #[serde(default = "default_local_window")]
    pub local_window: usize,
    /// Rank of the per-consumer gated residual adapter (must be `>= 1`, default `128`).
    #[serde(default = "default_adapter_rank")]
    pub adapter_rank: usize,
    /// Whether consumer full-attention layers share the donor layer's QSA sparse index.
    #[serde(default = "default_share_qsa_index")]
    pub share_qsa_index: bool,
    /// Head subspace dimension for cross-layer `(P_K, P_V)` projections (must be `>= 1`).
    #[serde(default = "default_dual_subspace_dim")]
    pub dual_subspace_dim: usize,
}

impl SharedGlobalKvConfig {
    /// Construct a Koku configuration with canonical HIP-1657 defaults (`W=256`, `rank=128`,
    /// `share_qsa_index=true`, `dual_subspace_dim=256`).
    pub const fn new(donor_layer: usize) -> Self {
        Self {
            donor_layer,
            local_window: DEFAULT_LOCAL_WINDOW,
            adapter_rank: DEFAULT_ADAPTER_RANK,
            share_qsa_index: true,
            dual_subspace_dim: DEFAULT_DUAL_SUBSPACE_DIM,
        }
    }

    /// Fail-closed validation against the decoder's full-attention layer schedule.
    ///
    /// Rejects:
    /// - empty layer schedule or schedule with no full-attention layers,
    /// - out-of-range `donor_layer`,
    /// - `donor_layer` pointing to a linear/GDN layer,
    /// - `donor_layer` not equal to the FIRST full-attention layer (causal ordering invariant:
    ///   every consumer layer must execute strictly AFTER the donor writes global KV),
    /// - `local_window == 0`,
    /// - `adapter_rank == 0`,
    /// - `dual_subspace_dim == 0`.
    pub fn validate_against_schedule(&self, is_full_attention: &[bool]) -> Result<()> {
        if is_full_attention.is_empty() {
            hanzo_ml::bail!("ERR_KOKU_EMPTY_SCHEDULE: shared_global_kv requires >= 1 layer");
        }
        let Some(first_full_attn) = is_full_attention.iter().position(|&is_attn| is_attn) else {
            hanzo_ml::bail!(
                "ERR_KOKU_NO_FULL_ATTN: shared_global_kv requires >= 1 full-attention layer"
            );
        };
        if self.donor_layer >= is_full_attention.len() {
            hanzo_ml::bail!(
                "ERR_KOKU_DONOR_OUT_OF_RANGE: shared_global_kv.donor_layer ({}) >= num_layers ({})",
                self.donor_layer,
                is_full_attention.len()
            );
        }
        if !is_full_attention[self.donor_layer] {
            hanzo_ml::bail!(
                "ERR_KOKU_DONOR_NOT_FULL_ATTN: shared_global_kv.donor_layer ({}) refers to a linear/GDN layer; must be a full-attention layer",
                self.donor_layer
            );
        }
        if self.donor_layer != first_full_attn {
            hanzo_ml::bail!(
                "ERR_KOKU_DONOR_NOT_FIRST_FULL_ATTN: shared_global_kv.donor_layer ({}) must equal the first full-attention layer ({first_full_attn}) so every consumer runs strictly after the donor writes global KV",
                self.donor_layer
            );
        }
        if self.local_window == 0 {
            hanzo_ml::bail!(
                "ERR_KOKU_INVALID_LOCAL_WINDOW: shared_global_kv.local_window must be >= 1"
            );
        }
        if self.adapter_rank == 0 {
            hanzo_ml::bail!(
                "ERR_KOKU_INVALID_ADAPTER_RANK: shared_global_kv.adapter_rank must be >= 1"
            );
        }
        if self.dual_subspace_dim == 0 {
            hanzo_ml::bail!(
                "ERR_KOKU_INVALID_SUBSPACE_DIM: shared_global_kv.dual_subspace_dim must be >= 1"
            );
        }
        Ok(())
    }

    /// Fail-closed validation that `dual_subspace_dim` matches the model's `head_dim`.
    pub fn validate_head_dim(&self, head_dim: usize) -> Result<()> {
        if self.dual_subspace_dim != head_dim {
            hanzo_ml::bail!(
                "ERR_KOKU_SUBSPACE_DIM_MISMATCH: shared_global_kv.dual_subspace_dim ({}) != model head_dim ({head_dim})",
                self.dual_subspace_dim
            );
        }
        Ok(())
    }

    /// Parse optional Koku metadata keys from a GGUF header (`attention.shared_global_kv.*`).
    /// Returns `Ok(None)` when `attention.shared_global_kv.donor_layer` is absent so legacy
    /// checkpoints run with zero behavioral change.
    pub(crate) fn from_gguf(md: &ContentMetadata<'_>, default_head_dim: usize) -> Result<Option<Self>> {
        let msg = |e: anyhow::Error| hanzo_ml::Error::Msg(e.to_string());
        let Some(donor_u32) = md
            .get_option_value::<u32>("attention.shared_global_kv.donor_layer")
            .map_err(msg)?
        else {
            return Ok(None);
        };
        let local_window = md
            .get_option_value::<u32>("attention.shared_global_kv.local_window")
            .map_err(msg)?
            .map_or(DEFAULT_LOCAL_WINDOW, |v| v as usize);
        let adapter_rank = md
            .get_option_value::<u32>("attention.shared_global_kv.adapter_rank")
            .map_err(msg)?
            .map_or(DEFAULT_ADAPTER_RANK, |v| v as usize);
        let share_qsa_index = md
            .get_option_value::<bool>("attention.shared_global_kv.share_qsa_index")
            .map_err(msg)?
            .unwrap_or(true);
        let dual_subspace_dim = md
            .get_option_value::<u32>("attention.shared_global_kv.dual_subspace_dim")
            .map_err(msg)?
            .map_or(default_head_dim.max(1), |v| v as usize);
        Ok(Some(Self {
            donor_layer: donor_u32 as usize,
            local_window,
            adapter_rank,
            share_qsa_index,
            dual_subspace_dim,
        }))
    }
}

/// Per-layer role in a Koku (HIP-1657) shared global KV schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SharedGlobalKvRole {
    /// Linear/GDN recurrent layer — untouched by Koku; keeps its own independent recurrent pool.
    Recurrent,
    /// Single full-attention donor layer that owns and writes the global KV bank.
    GlobalDonor,
    /// Consumer full-attention layer reading `donor_layer` read-only + local rotating scratchpad.
    Consumer { donor_layer: usize },
}

/// Verified layer-to-donor execution plan for Zen 8 Koku (HIP-1657).
///
/// Guarantees:
/// - Exactly `1` global KV donor bank across all full-attention layers.
/// - Every non-donor full-attention layer maps to `donor_layer` as a read-only consumer.
/// - Every linear/GDN layer remains completely untouched (`SharedGlobalKvRole::Recurrent`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedGlobalKvPlan {
    config: SharedGlobalKvConfig,
    roles: Vec<SharedGlobalKvRole>,
    full_attn_layers: Vec<usize>,
    consumer_layers: Vec<usize>,
    recurrent_layers: Vec<usize>,
    consumer_ordinal_by_layer: Vec<Option<usize>>,
}

impl SharedGlobalKvPlan {
    /// Build and fail-closed validate a Koku plan from a boolean full-attention layer schedule.
    pub fn build(config: SharedGlobalKvConfig, is_full_attention: &[bool]) -> Result<Self> {
        config.validate_against_schedule(is_full_attention)?;

        let num_layers = is_full_attention.len();
        let mut roles = Vec::with_capacity(num_layers);
        let mut full_attn_layers = Vec::new();
        let mut consumer_layers = Vec::new();
        let mut recurrent_layers = Vec::new();
        let mut consumer_ordinal_by_layer = vec![None; num_layers];

        for (layer_idx, &is_attn) in is_full_attention.iter().enumerate() {
            if !is_attn {
                roles.push(SharedGlobalKvRole::Recurrent);
                recurrent_layers.push(layer_idx);
            } else if layer_idx == config.donor_layer {
                roles.push(SharedGlobalKvRole::GlobalDonor);
                full_attn_layers.push(layer_idx);
            } else {
                let ord = consumer_layers.len();
                roles.push(SharedGlobalKvRole::Consumer {
                    donor_layer: config.donor_layer,
                });
                full_attn_layers.push(layer_idx);
                consumer_layers.push(layer_idx);
                consumer_ordinal_by_layer[layer_idx] = Some(ord);
            }
        }

        let donor_count = roles
            .iter()
            .filter(|r| matches!(r, SharedGlobalKvRole::GlobalDonor))
            .count();
        if donor_count != 1 {
            hanzo_ml::bail!(
                "ERR_KOKU_INVARIANT: expected exactly 1 global KV donor layer, found {donor_count}"
            );
        }

        Ok(Self {
            config,
            roles,
            full_attn_layers,
            consumer_layers,
            recurrent_layers,
            consumer_ordinal_by_layer,
        })
    }

    /// Build from config.json / Zen `layer_types` strings (`"full_attention"` vs `"linear_attention"`).
    pub fn from_layer_type_names(
        config: SharedGlobalKvConfig,
        layer_types: &[String],
    ) -> Result<Self> {
        let is_full: Vec<bool> = layer_types
            .iter()
            .map(|ty| ty == "full_attention")
            .collect();
        Self::build(config, &is_full)
    }

    pub const fn config(&self) -> SharedGlobalKvConfig {
        self.config
    }

    pub const fn donor_layer(&self) -> usize {
        self.config.donor_layer
    }

    pub const fn local_window(&self) -> usize {
        self.config.local_window
    }

    pub const fn adapter_rank(&self) -> usize {
        self.config.adapter_rank
    }

    pub const fn share_qsa_index(&self) -> bool {
        self.config.share_qsa_index
    }

    pub fn num_layers(&self) -> usize {
        self.roles.len()
    }

    /// Number of global KV banks allocated under Koku — ALWAYS exactly `1`.
    pub const fn num_global_kv_banks(&self) -> usize {
        1
    }

    /// Physical layers owning global KV banks (`vec![donor_layer]`).
    pub fn global_kv_layers(&self) -> Vec<usize> {
        vec![self.config.donor_layer]
    }

    pub fn full_attn_layers(&self) -> &[usize] {
        &self.full_attn_layers
    }

    pub fn consumer_layers(&self) -> &[usize] {
        &self.consumer_layers
    }

    pub fn recurrent_layers(&self) -> &[usize] {
        &self.recurrent_layers
    }

    pub fn role(&self, layer_idx: usize) -> Option<SharedGlobalKvRole> {
        self.roles.get(layer_idx).copied()
    }

    pub fn is_donor(&self, layer_idx: usize) -> bool {
        matches!(self.role(layer_idx), Some(SharedGlobalKvRole::GlobalDonor))
    }

    pub fn is_consumer(&self, layer_idx: usize) -> bool {
        matches!(
            self.role(layer_idx),
            Some(SharedGlobalKvRole::Consumer { .. })
        )
    }

    pub fn consumer_ordinal(&self, layer_idx: usize) -> Option<usize> {
        self.consumer_ordinal_by_layer
            .get(layer_idx)
            .copied()
            .flatten()
    }
}

/// Per-consumer lightweight Dual-Subspace Adapter for Koku (HIP-1657).
///
/// Each consumer full-attention layer holds:
/// - `p_k`: `[head_dim, head_dim]` cross-layer key subspace projection (absorbed into `q_l` as
///   `q_l @ P_K^T` so donor keys `K_d` are never modified or copied), identity-initialized.
/// - `p_v`: `[head_dim, head_dim]` cross-layer value subspace projection (applied post-attention
///   to the global branch `O_d_raw @ P_V` by linearity so donor values `V_d` stay read-only),
///   identity-initialized.
/// - `(a, b, gate_w, gate_bias)`: rank-`adapter_rank` gated residual adapter
///   `g(u) ⊙ ((u @ A) @ B)` where `g(u) = sigmoid(u @ gate_w + gate_bias)`, zero-initialized on
///   `B` (and zero `gate_w`/`gate_bias`) for exact identity warm-start.
#[derive(Debug, Clone)]
pub struct DualSubspaceAdapter {
    p_k: Tensor,
    p_v: Tensor,
    a: Tensor,
    b: Tensor,
    gate_w: Tensor,
    gate_bias: Tensor,
    head_dim: usize,
    hidden_size: usize,
    adapter_rank: usize,
}

impl DualSubspaceAdapter {
    /// Construct an identity warm-start adapter:
    /// - `P_K = I_{head_dim}`, `P_V = I_{head_dim}`
    /// - `A` initialized with deterministic small orthogonal-like entries for non-zero gradients
    /// - `B = 0`, `gate_w = 0`, `gate_bias = 0` so `g(u) ⊙ (u A B) == 0` identically at step 0.
    pub fn new_identity(
        head_dim: usize,
        hidden_size: usize,
        adapter_rank: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if head_dim == 0 || hidden_size == 0 || adapter_rank == 0 {
            hanzo_ml::bail!(
                "ERR_KOKU_INVALID_ADAPTER_DIMS: head_dim={head_dim}, hidden_size={hidden_size}, adapter_rank={adapter_rank} must all be >= 1"
            );
        }
        let p_k = Tensor::eye(head_dim, dtype, device)?;
        let p_v = Tensor::eye(head_dim, dtype, device)?;

        // Deterministic small scaled init for A (`[hidden_size, adapter_rank]`) while B is exact
        // zero so initial residual output is bit-for-bit zero and first-step gradients flow cleanly.
        let scale = (1.0f64 / (hidden_size as f64).sqrt()) as f32;
        let mut a_vals = vec![0.0f32; hidden_size * adapter_rank];
        for r in 0..adapter_rank {
            let row = r % hidden_size;
            a_vals[row * adapter_rank + r] = scale;
        }
        let a = Tensor::from_vec(a_vals, (hidden_size, adapter_rank), device)?.to_dtype(dtype)?;
        let b = Tensor::zeros((adapter_rank, hidden_size), dtype, device)?;
        let gate_w = Tensor::zeros((hidden_size, 1), dtype, device)?;
        let gate_bias = Tensor::zeros((1,), dtype, device)?;

        Ok(Self {
            p_k,
            p_v,
            a,
            b,
            gate_w,
            gate_bias,
            head_dim,
            hidden_size,
            adapter_rank,
        })
    }

    /// Construct a validated [`DualSubspaceAdapter`] from explicit tensors.
    ///
    /// Supports both scalar-per-token gate `gate_w: [H, 1], gate_bias: [1]` and
    /// channel-wise gate `gate_w: [H, H], gate_bias: [H]`.
    pub fn from_tensors(
        p_k: Tensor,
        p_v: Tensor,
        a: Tensor,
        b: Tensor,
        gate_w: Tensor,
        gate_bias: Tensor,
    ) -> Result<Self> {
        let (pk_d0, pk_d1) = p_k.dims2()?;
        let (pv_d0, pv_d1) = p_v.dims2()?;
        if pk_d0 == 0 || pk_d0 != pk_d1 || pv_d0 != pk_d0 || pv_d1 != pk_d0 {
            hanzo_ml::bail!(
                "ERR_KOKU_SUBSPACE_SHAPE: P_K ({pk_d0}x{pk_d1}) and P_V ({pv_d0}x{pv_d1}) must be matching non-empty squares"
            );
        }
        let (a_h, a_r) = a.dims2()?;
        let (b_r, b_h) = b.dims2()?;
        if a_h == 0 || a_r == 0 || a_r != b_r || a_h != b_h {
            hanzo_ml::bail!(
                "ERR_KOKU_ADAPTER_SHAPE: A ({a_h}x{a_r}) and B ({b_r}x{b_h}) must match [H, R] and [R, H]"
            );
        }
        let (gw_h, gw_out) = gate_w.dims2()?;
        let gb_len = gate_bias.dims1()?;
        if gw_h != a_h || (gw_out != 1 && gw_out != a_h) || gb_len != gw_out {
            hanzo_ml::bail!(
                "ERR_KOKU_GATE_SHAPE: gate_w ({gw_h}x{gw_out}) and gate_bias ({gb_len}) incompatible with hidden_size={a_h}"
            );
        }
        Ok(Self {
            p_k,
            p_v,
            a,
            b,
            gate_w,
            gate_bias,
            head_dim: pk_d0,
            hidden_size: a_h,
            adapter_rank: a_r,
        })
    }

    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub const fn adapter_rank(&self) -> usize {
        self.adapter_rank
    }

    pub fn p_k(&self) -> &Tensor {
        &self.p_k
    }

    pub fn p_v(&self) -> &Tensor {
        &self.p_v
    }

    /// Total scalar parameter count for this consumer adapter.
    pub fn param_count(&self) -> usize {
        self.p_k.elem_count()
            + self.p_v.elem_count()
            + self.a.elem_count()
            + self.b.elem_count()
            + self.gate_w.elem_count()
            + self.gate_bias.elem_count()
    }

    /// Absorb `P_K^T` into consumer query `q` (`[B, H_q, S, D]`):
    /// `q_global = q @ P_K^T`, so `q_global · K_d^T == q · (K_d @ P_K)^T` while donor `K_d` stays
    /// 100% read-only and untouched.
    pub fn project_query_for_donor(&self, q: &Tensor) -> Result<Tensor> {
        let (b, hq, s, d) = q.dims4()?;
        if d != self.head_dim {
            hanzo_ml::bail!(
                "ERR_KOKU_HEAD_DIM_MISMATCH: query head_dim={d} != adapter head_dim={}",
                self.head_dim
            );
        }
        let q_2d = q.to_dtype(DType::F32)?.reshape((b * hq * s, d))?;
        let pk_t = self.p_k.to_dtype(DType::F32)?.t()?.contiguous()?;
        q_2d.matmul(&pk_t)?
            .reshape((b, hq, s, d))?
            .to_dtype(q.dtype())
    }

    /// Apply `P_V` post-attention to the global donor branch output (`[B, H_q, S, D]`):
    /// `(W_d @ V_d) @ P_V == W_d @ (V_d @ P_V)` by linearity, keeping donor `V_d` read-only.
    pub fn project_donor_value_output(&self, donor_attn_out: &Tensor) -> Result<Tensor> {
        let (b, hq, s, d) = donor_attn_out.dims4()?;
        if d != self.head_dim {
            hanzo_ml::bail!(
                "ERR_KOKU_HEAD_DIM_MISMATCH: output head_dim={d} != adapter head_dim={}",
                self.head_dim
            );
        }
        let o_2d = donor_attn_out.to_dtype(DType::F32)?.reshape((b * hq * s, d))?;
        let pv = self.p_v.to_dtype(DType::F32)?.contiguous()?;
        o_2d.matmul(&pv)?
            .reshape((b, hq, s, d))?
            .to_dtype(donor_attn_out.dtype())
    }

    /// Compute the rank-`adapter_rank` gated residual `g(u) ⊙ ((u @ A) @ B)` for `u: [B, S, H]`.
    pub fn gated_residual(&self, u: &Tensor) -> Result<Tensor> {
        let (b, s, h) = u.dims3()?;
        if h != self.hidden_size {
            hanzo_ml::bail!(
                "ERR_KOKU_HIDDEN_MISMATCH: input hidden_size={h} != adapter hidden_size={}",
                self.hidden_size
            );
        }
        let u_2d = u.to_dtype(DType::F32)?.reshape((b * s, h))?;
        let a = self.a.to_dtype(DType::F32)?;
        let b_mat = self.b.to_dtype(DType::F32)?;
        let low_rank = u_2d.matmul(&a)?.matmul(&b_mat)?;

        let gw = self.gate_w.to_dtype(DType::F32)?;
        let gb = self.gate_bias.to_dtype(DType::F32)?;
        let gate_logits = u_2d.matmul(&gw)?.broadcast_add(&gb)?;
        let gate = hanzo_nn::ops::sigmoid(&gate_logits)?;

        low_rank
            .broadcast_mul(&gate)?
            .reshape((b, s, h))?
            .to_dtype(u.dtype())
    }
}

/// Runtime container holding the validated [`SharedGlobalKvPlan`] and one [`DualSubspaceAdapter`]
/// per consumer full-attention layer (indexed by physical layer).
#[derive(Debug, Clone)]
pub struct SharedGlobalKvRuntime {
    pub plan: SharedGlobalKvPlan,
    adapters: Vec<Option<DualSubspaceAdapter>>,
}

impl SharedGlobalKvRuntime {
    /// Initialize a Koku runtime with exact identity warm-start adapters on every consumer layer.
    /// Fails closed if `plan.config().dual_subspace_dim != head_dim`.
    pub fn new_identity(
        plan: SharedGlobalKvPlan,
        head_dim: usize,
        hidden_size: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        plan.config().validate_head_dim(head_dim)?;
        let mut adapters = Vec::with_capacity(plan.num_layers());
        for layer_idx in 0..plan.num_layers() {
            if plan.is_consumer(layer_idx) {
                adapters.push(Some(DualSubspaceAdapter::new_identity(
                    head_dim,
                    hidden_size,
                    plan.adapter_rank(),
                    dtype,
                    device,
                )?));
            } else {
                adapters.push(None);
            }
        }
        Ok(Self { plan, adapters })
    }

    /// Retrieve the consumer adapter for physical layer `phys_layer` (fails closed if not consumer).
    pub fn adapter_for_layer(&self, phys_layer: usize) -> Result<&DualSubspaceAdapter> {
        self.adapters
            .get(phys_layer)
            .and_then(|opt| opt.as_ref())
            .ok_or_else(|| {
                hanzo_ml::Error::Msg(format!(
                    "ERR_KOKU_MISSING_ADAPTER: layer {phys_layer} has no consumer DualSubspaceAdapter"
                ))
            })
    }

    /// Replace the consumer adapter for `phys_layer` (e.g., after loading fine-tuned Koku weights).
    pub fn set_adapter_for_layer(
        &mut self,
        phys_layer: usize,
        adapter: DualSubspaceAdapter,
    ) -> Result<()> {
        if !self.plan.is_consumer(phys_layer) {
            hanzo_ml::bail!(
                "ERR_KOKU_NOT_CONSUMER: layer {phys_layer} is not a Koku consumer layer"
            );
        }
        self.adapters[phys_layer] = Some(adapter);
        Ok(())
    }

    /// Total adapter parameters across all consumer full-attention layers.
    pub fn total_adapter_params(&self) -> usize {
        self.adapters
            .iter()
            .flatten()
            .map(DualSubspaceAdapter::param_count)
            .sum()
    }
}

/// Output and per-query log-sum-exp of one attention branch prior to online-softmax merge.
#[derive(Debug, Clone)]
pub struct AttentionBranchStats {
    /// Normalized weighted value sum `softmax(logits) @ V`: `[B, H_q, S, D]` in `F32`.
    pub output: Tensor,
    /// Per-query log-sum-exp `m + ln(sum exp(logits - m))`: `[B, H_q, S, 1]` in `F32`.
    /// Entries with zero visible keys hold `-inf` and zero `output`.
    pub lse: Tensor,
}

fn expand_kv_heads_f32(t: &Tensor, hq: usize) -> Result<Tensor> {
    let (b, hkv, l, d) = t.dims4()?;
    if hkv == 0 || !hq.is_multiple_of(hkv) {
        hanzo_ml::bail!("ERR_KOKU_GQA_HEADS: query heads {hq} not divisible by kv heads {hkv}");
    }
    let f32_t = t.to_dtype(DType::F32)?;
    let group = hq / hkv;
    if group == 1 {
        return f32_t.contiguous();
    }
    f32_t
        .unsqueeze(2)?
        .broadcast_as((b, hkv, group, l, d))?
        .reshape((b, hq, l, d))?
        .contiguous()
}

/// Compute scaled dot-product attention for one branch returning both the normalized output
/// `[B, H_q, S, D]` and exact per-query log-sum-exp `[B, H_q, S, 1]` in `F32`.
///
/// Handles empty key sequences (`L == 0`) cleanly by returning zeros with `-inf` LSE so
/// [`online_softmax_merge`] seamlessly falls back to the non-empty branch.
pub fn attend_branch_with_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    additive_mask: Option<&Tensor>,
) -> Result<AttentionBranchStats> {
    let (b, hq, s, d) = q.dims4()?;
    let l = k.dim(2)?;
    if l == 0 {
        let output = Tensor::zeros((b, hq, s, d), DType::F32, q.device())?;
        let lse = Tensor::full(f32::NEG_INFINITY, (b, hq, s, 1), q.device())?;
        return Ok(AttentionBranchStats { output, lse });
    }

    let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
    let k_f32 = expand_kv_heads_f32(k, hq)?;
    let v_f32 = expand_kv_heads_f32(v, hq)?;

    let scale = 1.0f64 / (d as f64).sqrt();
    let mut scores = (q_f32.matmul(&k_f32.t()?.contiguous()?)? * scale)?;
    if let Some(mask) = additive_mask {
        scores = scores.broadcast_add(&mask.to_dtype(DType::F32)?)?;
    }

    let row_max = scores.max_keepdim(D::Minus1)?;
    let neg_huge = Tensor::full(-1.0e30f32, row_max.shape(), q.device())?;
    let is_finite = row_max.gt(&neg_huge)?;
    let zeros_max = row_max.zeros_like()?;
    let ones_max = Tensor::ones_like(&row_max)?;
    let safe_max = is_finite.where_cond(&row_max, &zeros_max)?;

    let shifted = scores.broadcast_sub(&safe_max)?;
    let exp_scores = shifted.exp()?;
    let exp_sum = exp_scores.sum_keepdim(D::Minus1)?;
    let safe_sum = is_finite.where_cond(&exp_sum, &ones_max)?;

    let probs = exp_scores.broadcast_div(&safe_sum)?;
    let raw_out = probs.matmul(&v_f32)?;
    let is_finite_out = is_finite.broadcast_as((b, hq, s, d))?;
    let output = is_finite_out.where_cond(&raw_out, &raw_out.zeros_like()?)?;

    let finite_lse = safe_max.add(&safe_sum.log()?)?;
    let neg_inf = Tensor::full(f32::NEG_INFINITY, row_max.shape(), q.device())?;
    let lse = is_finite.where_cond(&finite_lse, &neg_inf)?;

    Ok(AttentionBranchStats { output, lse })
}

/// Exact numerically stable online-softmax merge of two attention branches `(global, local)`.
///
/// For each query row:
/// ```text
/// m      = max(lse_g, lse_l)
/// w_g    = exp(lse_g - m)
/// w_l    = exp(lse_l - m)
/// denom  = w_g + w_l
/// output = (w_g / denom) * o_g + (w_l / denom) * o_l
/// lse    = m + ln(denom)
/// ```
///
/// Mathematically identical to running one softmax over the concatenated keys `[K_g, K_l]` and
/// values `[V_g; V_l]`, with safe handling when either branch has `-inf` LSE (0 visible keys).
pub fn online_softmax_merge(
    global: &AttentionBranchStats,
    local: &AttentionBranchStats,
) -> Result<AttentionBranchStats> {
    let lse_g = global.lse.to_dtype(DType::F32)?;
    let lse_l = local.lse.to_dtype(DType::F32)?;
    let o_g = global.output.to_dtype(DType::F32)?;
    let o_l = local.output.to_dtype(DType::F32)?;

    let m = lse_g.maximum(&lse_l)?;
    let neg_huge = Tensor::full(-1.0e30f32, m.shape(), m.device())?;
    let is_finite = m.gt(&neg_huge)?;
    let zeros_m = m.zeros_like()?;
    let ones_m = Tensor::ones_like(&m)?;
    let safe_m = is_finite.where_cond(&m, &zeros_m)?;

    let w_g = lse_g.sub(&safe_m)?.exp()?;
    let w_l = lse_l.sub(&safe_m)?.exp()?;
    let denom = w_g.add(&w_l)?;
    let safe_denom = is_finite.where_cond(&denom, &ones_m)?;

    let alpha_g = w_g.div(&safe_denom)?;
    let alpha_l = w_l.div(&safe_denom)?;

    let merged_raw = o_g
        .broadcast_mul(&alpha_g)?
        .add(&o_l.broadcast_mul(&alpha_l)?)?;
    let is_finite_out = is_finite.broadcast_as(merged_raw.shape())?;
    let output = is_finite_out.where_cond(&merged_raw, &merged_raw.zeros_like()?)?;

    let finite_lse = safe_m.add(&safe_denom.log()?)?;
    let neg_inf = Tensor::full(f32::NEG_INFINITY, m.shape(), m.device())?;
    let lse = is_finite.where_cond(&finite_lse, &neg_inf)?;

    Ok(AttentionBranchStats { output, lse })
}

fn build_causal_donor_mask(
    seq_len: usize,
    donor_len: usize,
    pos_start: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    if donor_len == 0 {
        return Ok(None);
    }
    // Single-token decode where every donor position `0..donor_len` is `<= pos_start`: unmasked!
    if seq_len == 1 && donor_len <= pos_start + 1 {
        return Ok(None);
    }
    let mut vals = Vec::with_capacity(seq_len * donor_len);
    for i in 0..seq_len {
        let t = pos_start + i;
        for j in 0..donor_len {
            vals.push(if j <= t { 0.0f32 } else { f32::NEG_INFINITY });
        }
    }
    Ok(Some(Tensor::from_vec(
        vals,
        (1, 1, seq_len, donor_len),
        device,
    )?))
}

fn build_causal_local_window_mask(
    seq_len: usize,
    local_len: usize,
    pos_start: usize,
    local_start: usize,
    local_window: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    if local_len == 0 {
        return Ok(None);
    }
    if seq_len == 1 {
        let t = pos_start;
        let win_start = (t + 1).saturating_sub(local_window);
        let first_pos = local_start;
        let last_pos = local_start + local_len - 1;
        if first_pos >= win_start && last_pos <= t {
            return Ok(None);
        }
    }
    let mut vals = Vec::with_capacity(seq_len * local_len);
    for i in 0..seq_len {
        let t = pos_start + i;
        let win_start = (t + 1).saturating_sub(local_window);
        for j in 0..local_len {
            let p = local_start + j;
            vals.push(if p >= win_start && p <= t {
                0.0f32
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    Ok(Some(Tensor::from_vec(
        vals,
        (1, 1, seq_len, local_len),
        device,
    )?))
}

/// Core pure-tensor Koku dual-subspace attention with unified online softmax merge.
///
/// - Reads donor `(donor_k, donor_v)` strictly read-only (never mutating donor storage).
/// - Absorbs `P_K^T` into `q` (`q_global = q @ P_K^T`) and applies `P_V` to the global branch
///   output (`O_d_raw @ P_V`), preserving exact equivalence to attending over `(K_d P_K, V_d P_V)`.
/// - Merges the global donor branch and local rotating scratchpad `(local_k, local_v)` under one
///   unified online softmax (`online_softmax_merge`).
#[allow(clippy::too_many_arguments)]
pub fn attend_dual_subspace_online(
    q: &Tensor,
    donor_k: &Tensor,
    donor_v: &Tensor,
    local_k: &Tensor,
    local_v: &Tensor,
    adapter: &DualSubspaceAdapter,
    pos_start: usize,
    local_start: usize,
    local_window: usize,
) -> Result<Tensor> {
    let seq_len = q.dim(2)?;
    let donor_len = donor_k.dim(2)?;
    let local_len = local_k.dim(2)?;

    let q_global = adapter.project_query_for_donor(q)?;
    let donor_mask = build_causal_donor_mask(seq_len, donor_len, pos_start, q.device())?;
    let mut global_branch =
        attend_branch_with_lse(&q_global, donor_k, donor_v, donor_mask.as_ref())?;
    if donor_len > 0 {
        global_branch.output = adapter.project_donor_value_output(&global_branch.output)?;
    }

    let local_mask = build_causal_local_window_mask(
        seq_len,
        local_len,
        pos_start,
        local_start,
        local_window,
        q.device(),
    )?;
    let local_branch = attend_branch_with_lse(q, local_k, local_v, local_mask.as_ref())?;

    let merged = online_softmax_merge(&global_branch, &local_branch)?;
    merged.output.to_dtype(q.dtype())
}

/// Read-only view of the donor layer's global KV cache for consumer execution.
pub enum DonorKvSource<'a> {
    /// Eager `HybridCache` donor KV (`&KvCache::Normal`), strictly read-only.
    Eager(&'a KvCache),
    /// Paged donor KV blocks + calibrated **donor** FP8 scales + metadata, strictly read-only.
    Paged {
        kv_cache: &'a (Tensor, Tensor),
        /// Calibrated `(k_scale, v_scale)` owned by the **donor** full-attention layer (never the
        /// consumer layer's uncalibrated scales).
        donor_kv_scales: (Option<&'a Tensor>, Option<&'a Tensor>),
        metadata: &'a PagedAttentionInputMetadata,
        mask: &'a AttentionMask,
    },
}

/// Normalize the raw output tensor of [`PagedAttention::forward_donor_cache`] into canonical
/// 4D `[B, H_q, S, D]` layout without corrupting `CausalFlash` / `Custom` 4D tensors.
///
/// - `AttentionMask::Custom(_) | AttentionMask::CausalFlash`: already `[B, H_q, S, D]` (kept in
///   head-major order; never transposed/reshaped as `[B, S, H_q, D]`).
/// - `AttentionMask::None`: valid ONLY for single-token decode (`seq_len == 1`); rejects
///   `seq_len > 1` fail-closed with `ERR_KOKU_PAGED_DECODE_SEQ_GT_1`.
pub fn normalize_paged_donor_output_4d(
    donor_out_raw: &Tensor,
    mask: &AttentionMask,
    b_sz: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Result<Tensor> {
    if matches!(mask, AttentionMask::None) && seq_len > 1 {
        hanzo_ml::bail!(
            "ERR_KOKU_PAGED_DECODE_SEQ_GT_1: paged donor attention cannot run seq_len={seq_len} > 1 with AttentionMask::None"
        );
    }
    match mask {
        AttentionMask::Custom(_) | AttentionMask::CausalFlash => {
            if donor_out_raw.dims() == [b_sz, heads, seq_len, head_dim] {
                return Ok(donor_out_raw.clone());
            }
            donor_out_raw.reshape((b_sz, heads, seq_len, head_dim))
        }
        AttentionMask::None => {
            if donor_out_raw.dims() == [b_sz, heads, seq_len, head_dim] {
                return Ok(donor_out_raw.clone());
            }
            donor_out_raw
                .reshape((b_sz, seq_len, heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        }
    }
}

/// Extract per-sequence `(block_tables, block_size, donor_context_lens)` from
/// [`PagedAttentionInputMetadata`] for read-only paged donor KV gathering.
fn extract_paged_donor_tables(
    metadata: &PagedAttentionInputMetadata,
    b_sz: usize,
    seq_len: usize,
    pos_starts: &[usize],
    dev: &Device,
) -> Result<(Vec<Vec<u32>>, usize, Vec<usize>)> {
    let block_size = metadata.block_size.ok_or_else(|| {
        hanzo_ml::Error::Msg(
            "ERR_KOKU_PAGED_MISSING_BLOCK_SIZE: paged donor read requires metadata.block_size"
                .to_string(),
        )
    })?;
    fn pick_device_tensor<'a>(
        map: &'a std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>,
        dev: &Device,
    ) -> Option<&'a Tensor> {
        map.get(&dev.location()).or_else(|| map.values().next())
    }
    let tables: Vec<Vec<u32>> = if let Some(ts) = metadata
        .full_block_tables_cpu
        .as_ref()
        .or(metadata.block_tables_cpu.as_ref())
        .filter(|ts| ts.len() == b_sz && ts.iter().all(|r| !r.is_empty()))
    {
        ts.as_ref().clone()
    } else if b_sz == 1
        && metadata
            .full_block_tables_row0_cpu
            .as_ref()
            .or(metadata.block_tables_row0_cpu.as_ref())
            .is_some_and(|r| !r.is_empty())
    {
        let row0 = metadata
            .full_block_tables_row0_cpu
            .as_ref()
            .or(metadata.block_tables_row0_cpu.as_ref())
            .expect("checked");
        vec![row0.iter().map(|&x| x as u32).collect()]
    } else if let Some(t) = metadata
        .full_block_tables
        .as_ref()
        .or(metadata.block_tables.as_ref())
        .and_then(|m| pick_device_tensor(m, dev))
    {
        let rows = t.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let step = (rows.len() / b_sz.max(1)).max(1);
        rows.into_iter().step_by(step).take(b_sz).collect()
    } else {
        hanzo_ml::bail!(
            "ERR_KOKU_PAGED_MISSING_BLOCK_TABLES: paged Koku consumer requires block_tables for exact online-softmax donor read"
        );
    };
    if tables.len() != b_sz {
        hanzo_ml::bail!(
            "ERR_KOKU_PAGED_BLOCK_TABLE_LEN: got {} block table rows for batch size {b_sz}",
            tables.len()
        );
    }

    let ctx_lens: Vec<usize> = if let Some(lens) = metadata
        .full_paged_context_lens_cpu
        .as_ref()
        .or(metadata.paged_context_lens_cpu.as_ref())
        .filter(|l| l.len() == b_sz)
    {
        lens.clone()
    } else if let Some(t) = metadata
        .full_context_lens
        .as_ref()
        .or(metadata.context_lens.as_ref())
        .and_then(|m| pick_device_tensor(m, dev))
    {
        let raw = t.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
        let step = (raw.len() / b_sz.max(1)).max(1);
        raw.into_iter()
            .step_by(step)
            .take(b_sz)
            .map(|v| v as usize)
            .collect()
    } else {
        pos_starts.iter().map(|&p| p + seq_len).collect()
    };
    if ctx_lens.len() != b_sz {
        hanzo_ml::bail!(
            "ERR_KOKU_PAGED_CONTEXT_LEN_MISMATCH: got {} context_lens for batch size {b_sz}",
            ctx_lens.len()
        );
    }
    Ok((tables, block_size, ctx_lens))
}

/// Execute the paged Koku consumer attention core over a batch of `B >= 1` sequences using
/// **slot-pooled per-sequence rotating local scratchpads** (`HybridCache::shared_local_scratchpad_slots`,
/// keyed by `state_indices_host`) and the **donor layer's calibrated `donor_kv_scales`**.
///
/// - Each batch row `b` appends `(k_loc[b], v_loc[b])` exclusively into its own `slot_b` rotating
///   scratchpad (`HybridCache::shared_local_scratchpad_for_slot_mut`), giving exact per-sequence
///   isolation across sequential requests, interleaved `B = 1` streams, and heterogeneous `B > 1`
///   continuous batches even though the PagedAttention serving path never invokes `HybridCacheManager`.
/// - Donor KV rows are gathered strictly read-only from `donor_paged_kv` using `donor_kv_scales`
///   (the donor layer's calibrated FP8 scales, never consumer scales) and merged with each row's
///   local scratchpad under exact LSE-based `online_softmax_merge` ([`attend_dual_subspace_online`]).
#[allow(clippy::too_many_arguments)]
pub fn attend_paged_consumer_batch(
    q: &Tensor,
    k_loc: &Tensor,
    v_loc: &Tensor,
    adapter: &DualSubspaceAdapter,
    donor_paged_kv: &(Tensor, Tensor),
    donor_kv_scales: (Option<&Tensor>, Option<&Tensor>),
    metadata: &PagedAttentionInputMetadata,
    mask: &AttentionMask,
    cache: &mut HybridCache,
    cache_layer_idx: usize,
    local_window: usize,
    pos_starts: &[usize],
) -> Result<Tensor> {
    if local_window == 0 {
        hanzo_ml::bail!("ERR_KOKU_INVALID_LOCAL_WINDOW: local_window must be >= 1");
    }
    let (b_sz, _heads, seq_len, _head_dim) = q.dims4()?;
    if pos_starts.len() != b_sz {
        hanzo_ml::bail!(
            "ERR_KOKU_POS_STARTS_LEN: got {} pos_starts for batch size {b_sz}",
            pos_starts.len()
        );
    }
    if seq_len > 1 && matches!(mask, AttentionMask::None) {
        hanzo_ml::bail!(
            "ERR_KOKU_PAGED_DECODE_SEQ_GT_1: paged Koku consumer cannot run seq_len={seq_len} > 1 with AttentionMask::None"
        );
    }
    let slot_ids: Vec<u32> = cache
        .state_indices_host()
        .map(|s| s.to_vec())
        .ok_or_else(|| {
            hanzo_ml::Error::Msg(
                "ERR_KOKU_PAGED_MISSING_SLOTS: paged Koku consumer requires bound recurrent slot indices (`state_indices_host`)"
                    .to_string(),
            )
        })?;
    if slot_ids.len() != b_sz {
        hanzo_ml::bail!(
            "ERR_KOKU_PAGED_SLOT_COUNT_MISMATCH: got {} bound recurrent slots for batch size {b_sz}",
            slot_ids.len()
        );
    }
    let (tables, block_size, ctx_lens) =
        extract_paged_donor_tables(metadata, b_sz, seq_len, pos_starts, q.device())?;

    let mut row_outs = Vec::with_capacity(b_sz);
    for b in 0..b_sz {
        let slot_b = slot_ids[b] as usize;
        let q_b = q.narrow(0, b, 1)?;
        let k_loc_b = k_loc.narrow(0, b, 1)?;
        let v_loc_b = v_loc.narrow(0, b, 1)?;
        let scratch_b = cache.shared_local_scratchpad_for_slot_mut(cache_layer_idx, slot_b)?;
        let (local_k_b, local_v_b) = scratch_b.append(&k_loc_b, &v_loc_b)?;
        let local_len_b = local_k_b.dim(2)?;
        let pos_b = pos_starts[b];
        let local_start_b = (pos_b + seq_len).saturating_sub(local_len_b);
        let ctx_b = ctx_lens[b];
        if ctx_b == 0 {
            hanzo_ml::bail!(
                "ERR_KOKU_EMPTY_DONOR_KV: paged donor context_len is 0 for batch row {b} (slot {slot_b})"
            );
        }
        let (donor_k_b, donor_v_b) = crate::models::qsa::gather_paged_kv_for_seq(
            donor_paged_kv,
            donor_kv_scales,
            Some(q.dtype()),
            &tables[b],
            None,
            block_size,
            ctx_b,
        )?;
        let y_b = attend_dual_subspace_online(
            &q_b,
            &donor_k_b,
            &donor_v_b,
            &local_k_b,
            &local_v_b,
            adapter,
            pos_b,
            local_start_b,
            local_window,
        )?;
        row_outs.push(y_b);
    }
    if row_outs.len() == 1 {
        Ok(row_outs.into_iter().next().expect("b_sz == 1"))
    } else {
        Tensor::cat(&row_outs, 0)
    }
}

/// Execute one Koku (HIP-1657) consumer full-attention layer in **eager** `HybridCache` mode.
///
/// 1. Projects consumer `q_l`, local `(k_loc, v_loc)`, and output `gate`.
/// 2. Appends `(k_loc, v_loc)` to the consumer's bounded `local_window` rotating scratchpad.
/// 3. Reads donor `(K_d, V_d)` strictly read-only.
/// 4. Applies dual-subspace projections `(P_K, P_V)` and merges global donor + local scratchpad
///    under ONE exact LSE-based unified online softmax ([`online_softmax_merge`]).
/// 5. Projects through `attn.output_with_deltas` and adds the rank-`adapter_rank` gated residual
///    `g(u) ⊙ (u A B)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_consumer(
    attn: &GatedFullAttention,
    u: &Tensor,
    cos_sin: &(Tensor, Tensor),
    adapter: &DualSubspaceAdapter,
    donor: DonorKvSource<'_>,
    local_scratchpad: &mut KvCache,
    local_window: usize,
    pos_starts: &[usize],
    layer_idx: usize,
    deltas: &[RowDeltaStack],
) -> Result<Tensor> {
    if local_window == 0 {
        hanzo_ml::bail!("ERR_KOKU_INVALID_LOCAL_WINDOW: local_window must be >= 1");
    }
    if !matches!(local_scratchpad, KvCache::Rotating { .. }) {
        hanzo_ml::bail!(
            "ERR_KOKU_SCRATCHPAD_KIND: consumer layer {layer_idx} local_scratchpad must be KvCache::Rotating"
        );
    }

    let (b_sz, seq_len, _) = u.dims3()?;
    if pos_starts.len() != b_sz {
        hanzo_ml::bail!(
            "ERR_KOKU_POS_STARTS_LEN: got {} pos_starts for batch size {b_sz}",
            pos_starts.len()
        );
    }
    let (heads, _kv_heads, head_dim) = attn.heads();
    let (q, k_loc, v_loc, gate) = attn.project_with_deltas(u, cos_sin, layer_idx, deltas)?;

    // Append current chunk's K/V into the consumer's bounded rotating local scratchpad.
    let (local_k, local_v) = local_scratchpad.append(&k_loc, &v_loc)?;
    let local_len = local_k.dim(2)?;

    let y_4d = match donor {
        DonorKvSource::Eager(donor_kv) => {
            if b_sz > 1 && pos_starts.windows(2).any(|w| w[0] != w[1]) {
                hanzo_ml::bail!(
                    "ERR_KOKU_EAGER_HETEROGENEOUS_BATCH: eager Koku requires aligned per-row offsets in a multi-seq batch, got {pos_starts:?}"
                );
            }
            let pos_start = pos_starts[0];
            let local_start = (pos_start + seq_len).saturating_sub(local_len);
            let (donor_k_opt, donor_v_opt) = (donor_kv.k()?, donor_kv.v()?);
            match (donor_k_opt, donor_v_opt) {
                (Some(donor_k), Some(donor_v)) => attend_dual_subspace_online(
                    &q,
                    &donor_k,
                    &donor_v,
                    &local_k,
                    &local_v,
                    adapter,
                    pos_start,
                    local_start,
                    local_window,
                )?,
                _ => {
                    hanzo_ml::bail!(
                        "ERR_KOKU_EMPTY_DONOR_KV: donor KV cache is empty when consumer layer {layer_idx} executed"
                    );
                }
            }
        }
        DonorKvSource::Paged {
            kv_cache,
            donor_kv_scales,
            metadata,
            mask,
        } => {
            if seq_len > 1 && matches!(mask, AttentionMask::None) {
                hanzo_ml::bail!(
                    "ERR_KOKU_PAGED_DECODE_SEQ_GT_1: paged Koku consumer cannot run seq_len={seq_len} > 1 with AttentionMask::None"
                );
            }
            let (tables, block_size, ctx_lens) =
                extract_paged_donor_tables(metadata, b_sz, seq_len, pos_starts, q.device())?;
            let mut row_outs = Vec::with_capacity(b_sz);
            for b in 0..b_sz {
                let q_b = q.narrow(0, b, 1)?;
                let lk_b = local_k.narrow(0, b, 1)?;
                let lv_b = local_v.narrow(0, b, 1)?;
                let pos_b = pos_starts[b];
                let local_start_b = (pos_b + seq_len).saturating_sub(local_len);
                let ctx_b = ctx_lens[b];
                if ctx_b == 0 {
                    hanzo_ml::bail!(
                        "ERR_KOKU_EMPTY_DONOR_KV: paged donor context_len is 0 for batch row {b} at consumer layer {layer_idx}"
                    );
                }
                let (donor_k_b, donor_v_b) = crate::models::qsa::gather_paged_kv_for_seq(
                    kv_cache,
                    donor_kv_scales,
                    Some(q.dtype()),
                    &tables[b],
                    None,
                    block_size,
                    ctx_b,
                )?;
                let y_b = attend_dual_subspace_online(
                    &q_b,
                    &donor_k_b,
                    &donor_v_b,
                    &lk_b,
                    &lv_b,
                    adapter,
                    pos_b,
                    local_start_b,
                    local_window,
                )?;
                row_outs.push(y_b);
            }
            if row_outs.len() == 1 {
                row_outs.into_iter().next().expect("b_sz == 1")
            } else {
                Tensor::cat(&row_outs, 0)?
            }
        }
    };

    let y_flat = y_4d
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b_sz, seq_len, heads * head_dim))?;
    let attn_out = attn.output_with_deltas(&y_flat, &gate, u.dtype(), layer_idx, deltas)?;
    let residual = adapter.gated_residual(u)?;
    attn_out.add(&residual)
}

/// Execute one Koku (HIP-1657) consumer full-attention layer on the **PagedAttention** serving
/// path, using per-slot pooled rotating local scratchpads keyed by `state_indices_host` and the
/// **donor layer's** calibrated `donor_kv_scales`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_consumer_paged(
    attn: &GatedFullAttention,
    u: &Tensor,
    cos_sin: &(Tensor, Tensor),
    adapter: &DualSubspaceAdapter,
    donor_paged_kv: &(Tensor, Tensor),
    donor_kv_scales: (Option<&Tensor>, Option<&Tensor>),
    metadata: &PagedAttentionInputMetadata,
    mask: &AttentionMask,
    cache: &mut HybridCache,
    cache_layer_idx: usize,
    local_window: usize,
    pos_starts: &[usize],
    layer_idx: usize,
    deltas: &[RowDeltaStack],
) -> Result<Tensor> {
    let (b_sz, seq_len, _) = u.dims3()?;
    let (heads, _kv_heads, head_dim) = attn.heads();
    let (q, k_loc, v_loc, gate) = attn.project_with_deltas(u, cos_sin, layer_idx, deltas)?;
    let y_4d = attend_paged_consumer_batch(
        &q,
        &k_loc,
        &v_loc,
        adapter,
        donor_paged_kv,
        donor_kv_scales,
        metadata,
        mask,
        cache,
        cache_layer_idx,
        local_window,
        pos_starts,
    )?;
    let y_flat = y_4d
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b_sz, seq_len, heads * head_dim))?;
    let attn_out = attn.output_with_deltas(&y_flat, &gate, u.dtype(), layer_idx, deltas)?;
    let residual = adapter.gated_residual(u)?;
    attn_out.add(&residual)
}

/// Global KV storage format for pure-math HIP-1657 memory accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvStorageFormat {
    /// Uncompressed 16-bit BF16 (`2 B / elem`).
    Bf16,
    /// FP8 E4M3 (`1 B / elem`).
    Fp8,
    /// Q4 group-64 (`4.5 bpw`: 32 B packed 4-bit codes + 4 B F16 scale/zero per 64 elems = 36 B / 64 elems).
    Q4Group64,
}

impl KvStorageFormat {
    /// Exact storage bytes for `elems` KV scalar elements.
    pub const fn bytes_for_elems(self, elems: u64) -> u64 {
        match self {
            Self::Bf16 => elems.saturating_mul(2),
            Self::Fp8 => elems,
            Self::Q4Group64 => elems.div_ceil(64).saturating_mul(36),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Fp8 => "FP8",
            Self::Q4Group64 => "Q4_G64",
        }
    }
}

/// Exact pure-math memory accounting for Zen 8 Koku (HIP-1657).
///
/// Matches the HIP-1657 `35B-A3B @ 1M (1,048,576) tokens` specification:
/// - `10` full-attention layers (`n_kv = 2`, `head_dim = 256`), `30` GDN layers
/// - Baseline 10 global layers: `20.00 GiB` (BF16) | `10.00 GiB` (FP8) | `5.625 GiB` (Q4 group-64)
/// - Koku 1 donor + 9 consumers (`W = 256` local BF16 scratchpads = `4.5 MiB`):
///   `2.00 GiB` (BF16) | `1.00 GiB` (FP8) | `0.5625 GiB` (Q4) -> exact **10.0×** global KV reduction
/// - PLE GPU VRAM = `0 B` ALWAYS (NVMe SSD mmap).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SharedGlobalKvMemoryBreakdown {
    pub context_len: u64,
    pub full_attn_layers: usize,
    pub consumer_layers: usize,
    pub gdn_layers: usize,
    pub local_window: usize,
    pub format: KvStorageFormat,
    /// Baseline global KV bytes across all `full_attn_layers` independent banks.
    pub baseline_global_kv_bytes: u64,
    /// Koku single-donor global KV bytes (`1` global bank).
    pub koku_donor_global_kv_bytes: u64,
    /// Koku bounded BF16 rotating local scratchpad bytes across all `consumer_layers`.
    pub koku_local_scratchpad_bytes: u64,
    /// Total Koku KV bytes (`koku_donor_global_kv_bytes + koku_local_scratchpad_bytes`).
    pub koku_total_kv_bytes: u64,
    /// Constant `O(1)` GDN recurrent (F32) + Conv1D (BF16) state bytes across all `gdn_layers`.
    pub gdn_state_bytes: u64,
    /// PLE table + `.plebank` GPU VRAM bytes — ALWAYS `0 B` (NVMe SSD mmap).
    pub ple_vram_bytes: u64,
    /// Exact global KV reduction ratio (`baseline_global_kv_bytes / koku_donor_global_kv_bytes`).
    pub global_kv_reduction_factor: f64,
}

impl SharedGlobalKvMemoryBreakdown {
    /// Compute exact HIP-1657 memory accounting from a [`Zen8ArchSpec`].
    pub fn compute(
        spec: &Zen8ArchSpec,
        context_len: u64,
        local_window: usize,
        format: KvStorageFormat,
    ) -> Self {
        let full_attn_layers = spec.full_attn_layers;
        let consumer_layers = full_attn_layers.saturating_sub(1);
        let elems_per_tok_per_layer = 2u64
            .saturating_mul(spec.num_key_value_heads as u64)
            .saturating_mul(spec.head_dim as u64);

        let per_layer_global_bytes = format.bytes_for_elems(
            context_len.saturating_mul(elems_per_tok_per_layer),
        );
        let baseline_global_kv_bytes =
            (full_attn_layers as u64).saturating_mul(per_layer_global_bytes);
        let koku_donor_global_kv_bytes = if full_attn_layers > 0 {
            per_layer_global_bytes
        } else {
            0
        };

        let local_tokens = context_len.min(local_window as u64);
        let koku_local_scratchpad_bytes = (consumer_layers as u64)
            .saturating_mul(local_tokens)
            .saturating_mul(elems_per_tok_per_layer)
            .saturating_mul(2); // BF16 bounded rotating scratchpads

        let koku_total_kv_bytes =
            koku_donor_global_kv_bytes.saturating_add(koku_local_scratchpad_bytes);

        let gdn_rec = (spec.gdn_layers as u64)
            .saturating_mul(spec.linear_num_value_heads as u64)
            .saturating_mul(spec.linear_key_head_dim as u64)
            .saturating_mul(spec.linear_value_head_dim as u64)
            .saturating_mul(4);
        let k_dim = (spec.linear_num_key_heads as u64)
            .saturating_mul(spec.linear_key_head_dim as u64);
        let v_dim = (spec.linear_num_value_heads as u64)
            .saturating_mul(spec.linear_value_head_dim as u64);
        let qkv_dim = k_dim.saturating_mul(2).saturating_add(v_dim);
        let gdn_conv = (spec.gdn_layers as u64)
            .saturating_mul(qkv_dim)
            .saturating_mul(spec.linear_conv_kernel_dim as u64)
            .saturating_mul(2);
        let gdn_state_bytes = gdn_rec.saturating_add(gdn_conv);

        let global_kv_reduction_factor = if koku_donor_global_kv_bytes == 0 {
            1.0
        } else {
            baseline_global_kv_bytes as f64 / koku_donor_global_kv_bytes as f64
        };

        Self {
            context_len,
            full_attn_layers,
            consumer_layers,
            gdn_layers: spec.gdn_layers,
            local_window,
            format,
            baseline_global_kv_bytes,
            koku_donor_global_kv_bytes,
            koku_local_scratchpad_bytes,
            koku_total_kv_bytes,
            gdn_state_bytes,
            ple_vram_bytes: 0,
            global_kv_reduction_factor,
        }
    }

    /// Convenience helper for canonical Zen 8 `35B-A3B` (`40` layers = `10` full-attn + `30` GDN).
    pub fn zen8_35b_a3b(context_len: u64, local_window: usize, format: KvStorageFormat) -> Self {
        let spec = Zen8ArchSpec::zen8_256_ptq1(16 * crate::models::zen8_vram_budget::GIB);
        Self::compute(&spec, context_len, local_window, format)
    }

    /// Fail-closed check of HIP-1657 structural invariants (including `ple_vram_bytes == 0`).
    pub fn validate_invariants(&self) -> Result<()> {
        if self.ple_vram_bytes != 0 {
            hanzo_ml::bail!(
                "ERR_KOKU_PLE_VRAM_NONZERO: PLE must stay 0 B GPU VRAM, got {} B",
                self.ple_vram_bytes
            );
        }
        if self.full_attn_layers > 0
            && self
                .koku_donor_global_kv_bytes
                .saturating_mul(self.full_attn_layers as u64)
                != self.baseline_global_kv_bytes
        {
            hanzo_ml::bail!(
                "ERR_KOKU_GLOBAL_KV_RATIO: donor {} B * {} != baseline {} B",
                self.koku_donor_global_kv_bytes,
                self.full_attn_layers,
                self.baseline_global_kv_bytes
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::{
        HybridBudgetDims, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType,
        HybridResidencyPolicy, KvPhasePolicy, PleResidencyTier, RecurrentLayerConfig,
        RecurrentPrecisionFloor,
    };
    use crate::models::zen8_vram_budget::{plan_zen8_vram_budget, GIB, MIB};
    use crate::paged_attention::{
        IndexEntries, KvCacheLayout, KvLayers, ModelConfigLike, ModelConfigMetadata,
    };

    fn seeded_f32(shape: &[usize], seed: u64) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let mut vals = Vec::with_capacity(n);
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..n {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let u = ((z ^ (z >> 31)) & 0x00ff_ffff) as f32 / (0x0100_0000 as f32);
            vals.push(u * 2.0 - 1.0);
        }
        Tensor::from_vec(vals, shape, &Device::Cpu)
    }

    fn zen8_40_layer_schedule() -> Vec<bool> {
        // 40 layers: 30 GDN + 10 full attention at indices 3, 7, 11, ..., 39
        (0..40).map(|i| (i + 1) % 4 == 0).collect()
    }

    /// Reference concatenated attention `softmax([q·(K_d P_K), q·K_loc] / sqrt(d) + mask) · [V_d P_V; V_loc]`.
    #[allow(clippy::too_many_arguments)]
    fn reference_concat_attention(
        q: &Tensor,
        donor_k: &Tensor,
        donor_v: &Tensor,
        local_k: &Tensor,
        local_v: &Tensor,
        p_k: &Tensor,
        p_v: &Tensor,
        pos_start: usize,
        local_start: usize,
        local_window: usize,
    ) -> Result<Tensor> {
        let (b, hq, s, d) = q.dims4()?;
        let donor_len = donor_k.dim(2)?;
        let local_len = local_k.dim(2)?;

        let dk_exp = expand_kv_heads_f32(donor_k, hq)?;
        let dv_exp = expand_kv_heads_f32(donor_v, hq)?;
        let lk_exp = expand_kv_heads_f32(local_k, hq)?;
        let lv_exp = expand_kv_heads_f32(local_v, hq)?;

        // Explicitly project donor K and V by P_K and P_V in the reference.
        let dk_proj = dk_exp
            .reshape((b * hq * donor_len, d))?
            .matmul(&p_k.to_dtype(DType::F32)?)?
            .reshape((b, hq, donor_len, d))?;
        let dv_proj = dv_exp
            .reshape((b * hq * donor_len, d))?
            .matmul(&p_v.to_dtype(DType::F32)?)?
            .reshape((b, hq, donor_len, d))?;

        let k_cat = Tensor::cat(&[&dk_proj, &lk_exp], 2)?;
        let v_cat = Tensor::cat(&[&dv_proj, &lv_exp], 2)?;

        let total_k = donor_len + local_len;
        let mut mask_vals = Vec::with_capacity(s * total_k);
        for i in 0..s {
            let t = pos_start + i;
            let win_start = (t + 1).saturating_sub(local_window);
            for j in 0..donor_len {
                mask_vals.push(if j <= t { 0.0f32 } else { f32::NEG_INFINITY });
            }
            for j in 0..local_len {
                let p = local_start + j;
                mask_vals.push(if p >= win_start && p <= t {
                    0.0f32
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        let mask = Tensor::from_vec(mask_vals, (1, 1, s, total_k), q.device())?;
        let scale = 1.0f64 / (d as f64).sqrt();
        let scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k_cat.t()?.contiguous()?)?
            * scale)?
            .broadcast_add(&mask)?;
        let probs = hanzo_nn::ops::softmax_last_dim(&scores)?;
        probs.matmul(&v_cat)
    }

    #[test]
    fn online_softmax_merge_matches_full_concatenated_attention_under_1e_5() -> Result<()> {
        let dev = Device::Cpu;
        let (b, hq, hkv, d, hidden, rank) = (2, 8, 2, 16, 32, 8);

        // Test both non-identity (P_K, P_V) and identity warm-start across prefill (S=6) & decode (S=1).
        for (case_idx, (seq_len, donor_len, local_len, pos_start, local_window, custom_proj)) in [
            (1usize, 19usize, 6usize, 18usize, 6usize, false),
            (1, 24, 8, 23, 8, true),
            (6, 16, 8, 10, 4, false),
            (6, 16, 8, 10, 4, true),
        ]
        .into_iter()
        .enumerate()
        {
            let local_start = (pos_start + seq_len) - local_len;
            let q = seeded_f32(&[b, hq, seq_len, d], 100 + case_idx as u64)?;
            let donor_k = seeded_f32(&[b, hkv, donor_len, d], 200 + case_idx as u64)?;
            let donor_v = seeded_f32(&[b, hkv, donor_len, d], 300 + case_idx as u64)?;
            let local_k = seeded_f32(&[b, hkv, local_len, d], 400 + case_idx as u64)?;
            let local_v = seeded_f32(&[b, hkv, local_len, d], 500 + case_idx as u64)?;

            let adapter = if custom_proj {
                let pk = seeded_f32(&[d, d], 600 + case_idx as u64)?;
                let pv = seeded_f32(&[d, d], 700 + case_idx as u64)?;
                let a = seeded_f32(&[hidden, rank], 800)?;
                let b_mat = Tensor::zeros((rank, hidden), DType::F32, &dev)?;
                let gw = Tensor::zeros((hidden, 1), DType::F32, &dev)?;
                let gb = Tensor::zeros((1,), DType::F32, &dev)?;
                DualSubspaceAdapter::from_tensors(pk, pv, a, b_mat, gw, gb)?
            } else {
                DualSubspaceAdapter::new_identity(d, hidden, rank, DType::F32, &dev)?
            };

            let got = attend_dual_subspace_online(
                &q,
                &donor_k,
                &donor_v,
                &local_k,
                &local_v,
                &adapter,
                pos_start,
                local_start,
                local_window,
            )?;
            let expected = reference_concat_attention(
                &q,
                &donor_k,
                &donor_v,
                &local_k,
                &local_v,
                adapter.p_k(),
                adapter.p_v(),
                pos_start,
                local_start,
                local_window,
            )?;

            let max_diff = got
                .sub(&expected)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "case {case_idx} (S={seq_len}, custom_proj={custom_proj}): max_diff={max_diff:.3e} >= 1e-5"
            );
        }
        Ok(())
    }

    #[test]
    fn identity_warm_start_preserves_exact_output_and_keeps_donor_kv_readonly() -> Result<()> {
        let dev = Device::Cpu;
        let (b, hq, hkv, s, l_d, l_loc, d, hidden, rank) = (1, 4, 2, 3, 12, 4, 16, 64, 16);

        let adapter = DualSubspaceAdapter::new_identity(d, hidden, rank, DType::F32, &dev)?;
        let u = seeded_f32(&[b, s, hidden], 11)?;
        let q = seeded_f32(&[b, hq, s, d], 22)?;
        let donor_k = seeded_f32(&[b, hkv, l_d, d], 33)?;
        let donor_v = seeded_f32(&[b, hkv, l_d, d], 44)?;
        let local_k = seeded_f32(&[b, hkv, l_loc, d], 55)?;
        let local_v = seeded_f32(&[b, hkv, l_loc, d], 66)?;

        // Snapshot donor KV before consumer read to prove bit-for-bit read-only immutability.
        let donor_k_before = donor_k.flatten_all()?.to_vec1::<f32>()?;
        let donor_v_before = donor_v.flatten_all()?.to_vec1::<f32>()?;

        // 1. Identity P_K preserves q bit-for-bit; identity P_V preserves donor output bit-for-bit.
        let q_proj = adapter.project_query_for_donor(&q)?;
        assert_eq!(
            q_proj.flatten_all()?.to_vec1::<f32>()?,
            q.flatten_all()?.to_vec1::<f32>()?
        );

        // 2. Zero-init B guarantees gated residual is exact zero (identity warm-start).
        let res = adapter.gated_residual(&u)?;
        assert!(
            res.flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|&v| v == 0.0),
            "identity warm-start gated residual must be exact 0.0"
        );

        // 3. Consumer online attention matches identity reference & leaves donor K/V untouched.
        let out = attend_dual_subspace_online(
            &q,
            &donor_k,
            &donor_v,
            &local_k,
            &local_v,
            &adapter,
            9,
            8,
            4,
        )?;
        let ref_out = reference_concat_attention(
            &q,
            &donor_k,
            &donor_v,
            &local_k,
            &local_v,
            &Tensor::eye(d, DType::F32, &dev)?,
            &Tensor::eye(d, DType::F32, &dev)?,
            9,
            8,
            4,
        )?;
        let max_diff = out
            .sub(&ref_out)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "identity warm-start diff={max_diff:.3e}");

        assert_eq!(donor_k.flatten_all()?.to_vec1::<f32>()?, donor_k_before);
        assert_eq!(donor_v.flatten_all()?.to_vec1::<f32>()?, donor_v_before);
        Ok(())
    }

    #[test]
    fn hip_1657_memory_reduction_1m_tokens_exact_10x_and_zero_ple_vram() -> Result<()> {
        const ONE_M: u64 = 1_048_576; // 1 << 20 tokens
        const WINDOW: usize = 256;

        let bf16 = SharedGlobalKvMemoryBreakdown::zen8_35b_a3b(ONE_M, WINDOW, KvStorageFormat::Bf16);
        let fp8 = SharedGlobalKvMemoryBreakdown::zen8_35b_a3b(ONE_M, WINDOW, KvStorageFormat::Fp8);
        let q4 =
            SharedGlobalKvMemoryBreakdown::zen8_35b_a3b(ONE_M, WINDOW, KvStorageFormat::Q4Group64);

        for report in [bf16, fp8, q4] {
            report.validate_invariants()?;
            assert_eq!(report.full_attn_layers, 10);
            assert_eq!(report.consumer_layers, 9);
            assert_eq!(report.gdn_layers, 30);
            assert_eq!(report.ple_vram_bytes, 0, "PLE must stay 0 B GPU VRAM");
            assert!(
                (report.global_kv_reduction_factor - 10.0).abs() < 1e-12,
                "expected exact 10.0x global KV reduction, got {}",
                report.global_kv_reduction_factor
            );
            // 9 consumers * 256 tokens * 2(K/V) * 2(kv_heads) * 256(head_dim) * 2 B = 4.5 MiB exact!
            assert_eq!(
                report.koku_local_scratchpad_bytes,
                4 * MIB + 512 * 1024,
                "9 consumers x W=256 BF16 local scratchpad must equal exact 4.5 MiB"
            );
            // 30 GDN layers: 61.875 MiB constant O(1) state.
            assert_eq!(report.gdn_state_bytes, 64_880_640);
        }

        // Exact HIP-1657 global KV byte totals @ 1M tokens:
        // BF16: 20.00 GiB -> 2.00 GiB
        assert_eq!(bf16.baseline_global_kv_bytes, 20 * GIB);
        assert_eq!(bf16.koku_donor_global_kv_bytes, 2 * GIB);

        // FP8: 10.00 GiB -> 1.00 GiB
        assert_eq!(fp8.baseline_global_kv_bytes, 10 * GIB);
        assert_eq!(fp8.koku_donor_global_kv_bytes, GIB);

        // Q4 group-64: 5.625 GiB -> 0.5625 GiB
        assert_eq!(q4.baseline_global_kv_bytes, 5 * GIB + 640 * MIB);
        assert_eq!(q4.koku_donor_global_kv_bytes, 576 * MIB);

        // Fail-closed invariant check rejects non-zero PLE GPU VRAM.
        let mut bad = bf16;
        bad.ple_vram_bytes = 1;
        assert!(bad.validate_invariants().is_err());

        // Verify Separated Residency Policy (`HybridResidencyPolicy`) & `Zen8ArchSpec` agree!
        let dims = HybridBudgetDims {
            context_len: ONE_M as usize,
            kv_layers: 10,
            kv_heads: 2,
            kv_head_dim: 256,
            gdn_layers: 30,
            gdn_v_heads: 32,
            gdn_k_dim: 128,
            gdn_v_dim: 128,
            gdn_conv_channels: 8192,
            gdn_conv_width: 4,
            ple_base_table_bytes: 16 * (GIB as usize),
            ple_overlay_bytes: 0,
        };
        let koku_policy = HybridResidencyPolicy {
            kv: KvPhasePolicy::Fp8Always,
            recurrent_floor: RecurrentPrecisionFloor::Fp32,
            ple: PleResidencyTier::HostPinnedOverlay,
            shared_global_kv_donor: Some(3),
            shared_global_kv_local_window: WINDOW,
        };
        let budget = koku_policy.estimate_budget(DType::BF16, &dims);
        assert_eq!(budget.ple_vram_bytes, 0);
        assert_eq!(
            budget.kv_vram_bytes as u64,
            fp8.koku_donor_global_kv_bytes + fp8.koku_local_scratchpad_bytes
        );

        let baseline_spec = Zen8ArchSpec::zen8_256_ptq1(16 * GIB);
        let koku_spec = baseline_spec.with_shared_global_kv(3, WINDOW);
        let base_plan = plan_zen8_vram_budget(&baseline_spec, 8 * GIB, None);
        let koku_plan = plan_zen8_vram_budget(&koku_spec, 8 * GIB, None);
        assert_eq!(koku_plan.ple_vram_bytes, 0);
        assert!(koku_plan.fits_within_cap);
        assert!(
            koku_plan.kv_and_gdn_vram_bytes < base_plan.kv_and_gdn_vram_bytes,
            "Koku must strictly reduce KV+GDN VRAM footprint"
        );
        Ok(())
    }

    #[test]
    fn fail_closed_validation_rejects_invalid_donor_and_zero_params() {
        let sched = zen8_40_layer_schedule();

        // Linear/GDN layer (0, 1, 2, 4, ...) rejected fail-closed!
        for linear_layer in [0usize, 1, 2, 4, 38] {
            let cfg = SharedGlobalKvConfig::new(linear_layer);
            assert!(
                SharedGlobalKvPlan::build(cfg, &sched).is_err(),
                "linear/GDN layer {linear_layer} must be rejected as donor"
            );
        }

        // Out-of-range donor layer rejected fail-closed!
        assert!(SharedGlobalKvPlan::build(SharedGlobalKvConfig::new(40), &sched).is_err());
        assert!(SharedGlobalKvPlan::build(SharedGlobalKvConfig::new(999), &sched).is_err());

        // Later full-attention layers (7, 19, 39) MUST be rejected fail-closed because causal
        // layer ordering requires `donor_layer == first_full_attention_layer` (3)!
        for later_attn in [7usize, 19, 39] {
            let err = SharedGlobalKvPlan::build(SharedGlobalKvConfig::new(later_attn), &sched)
                .expect_err("non-first full-attention donor must fail closed");
            assert!(
                err.to_string().contains("ERR_KOKU_DONOR_NOT_FIRST_FULL_ATTN"),
                "expected ERR_KOKU_DONOR_NOT_FIRST_FULL_ATTN, got: {err}"
            );
        }

        // Mismatched dual_subspace_dim != head_dim rejected fail-closed!
        let mut bad_sub = SharedGlobalKvConfig::new(3);
        bad_sub.dual_subspace_dim = 128;
        let err = bad_sub
            .validate_head_dim(256)
            .expect_err("mismatched dual_subspace_dim must fail closed");
        assert!(err.to_string().contains("ERR_KOKU_SUBSPACE_DIM_MISMATCH"));
        let plan_bad = SharedGlobalKvPlan::build(bad_sub, &sched).unwrap();
        assert!(
            SharedGlobalKvRuntime::new_identity(plan_bad, 256, 2048, DType::F32, &Device::Cpu)
                .is_err()
        );

        // local_window == 0 rejected!
        let mut zero_win = SharedGlobalKvConfig::new(3);
        zero_win.local_window = 0;
        assert!(SharedGlobalKvPlan::build(zero_win, &sched).is_err());

        // adapter_rank == 0 rejected!
        let mut zero_rank = SharedGlobalKvConfig::new(3);
        zero_rank.adapter_rank = 0;
        assert!(SharedGlobalKvPlan::build(zero_rank, &sched).is_err());

        // dual_subspace_dim == 0 rejected!
        let mut zero_sub = SharedGlobalKvConfig::new(3);
        zero_sub.dual_subspace_dim = 0;
        assert!(SharedGlobalKvPlan::build(zero_sub, &sched).is_err());

        // Empty schedule rejected!
        assert!(SharedGlobalKvPlan::build(SharedGlobalKvConfig::new(0), &[]).is_err());

        // Valid full-attention donor layer (3) builds exact 1 donor + 9 consumers + 30 GDN!
        let plan = SharedGlobalKvPlan::build(SharedGlobalKvConfig::new(3), &sched)
            .expect("layer 3 is full_attention");
        assert_eq!(plan.donor_layer(), 3);
        assert_eq!(plan.num_global_kv_banks(), 1);
        assert_eq!(plan.global_kv_layers(), vec![3]);
        assert_eq!(plan.full_attn_layers().len(), 10);
        assert_eq!(plan.consumer_layers().len(), 9);
        assert_eq!(plan.recurrent_layers().len(), 30);
        assert!(plan.is_donor(3));
        assert!(!plan.is_consumer(3));
        for &c in &[7usize, 11, 15, 19, 23, 27, 31, 35, 39] {
            assert!(plan.is_consumer(c));
            assert!(!plan.is_donor(c));
        }
    }

    #[test]
    fn hybrid_cache_and_kv_layers_allocate_only_one_global_bank_and_30_gdn_pools() -> Result<()> {
        let sched = zen8_40_layer_schedule();
        let layer_types: Vec<HybridLayerType> = sched
            .iter()
            .map(|&is_attn| {
                if is_attn {
                    HybridLayerType::Attention
                } else {
                    HybridLayerType::Recurrent
                }
            })
            .collect();
        let gdn_pool = RecurrentLayerConfig {
            conv_dim: 8,
            conv_width: 4,
            state_dims: vec![2, 4, 4],
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let donor = 3usize;
        let window = 256usize;
        let mut cfg = HybridCacheConfig::uniform(layer_types, 4096, gdn_pool);
        cfg.shared_global_kv = Some((donor, window));

        let mut cache = HybridCache::new(cfg, &Device::Cpu)?;
        assert_eq!(cache.num_layers(), 40);
        assert_eq!(cache.shared_global_kv_donor(), Some(donor));
        assert_eq!(
            cache.allocated_global_kv_banks(),
            1,
            "exactly 1 global KV bank across 10 full-attention layers"
        );

        let mut normal_attn = 0usize;
        let mut shared_attn = 0usize;
        let mut recurrent = 0usize;
        for l in 0..40 {
            match cache.get(l).expect("layer exists") {
                HybridLayerCache::Attention(KvCache::Normal { .. }) => {
                    assert_eq!(l, donor);
                    assert!(cache.shared_local_scratchpad(l).is_none());
                    normal_attn += 1;
                }
                HybridLayerCache::Attention(KvCache::Shared { owner }) => {
                    assert_eq!(*owner, donor);
                    assert!(matches!(
                        cache.shared_local_scratchpad(l),
                        Some(KvCache::Rotating { .. })
                    ));
                    shared_attn += 1;
                }
                HybridLayerCache::Recurrent(_) => {
                    assert!(cache.shared_local_scratchpad(l).is_none());
                    recurrent += 1;
                }
                other => panic!("unexpected cache variant at layer {l}: {other:?}"),
            }
        }
        assert_eq!(normal_attn, 1);
        assert_eq!(shared_attn, 9);
        assert_eq!(recurrent, 30);

        // Verify split borrow gives read-only donor + mutable rotating scratchpad on consumers.
        let k_step = seeded_f32(&[1, 2, 4, 8], 1)?;
        let v_step = seeded_f32(&[1, 2, 4, 8], 2)?;
        if let Some(HybridLayerCache::Attention(donor_kv)) = cache.get_mut(donor) {
            donor_kv.append(&k_step, &v_step)?;
        }
        let (donor_ro, scratch) = cache.donor_and_consumer_scratchpad_mut(donor, 7)?;
        assert_eq!(donor_ro.current_seq_len(), 4);
        scratch.append(&k_step, &v_step)?;
        assert_eq!(scratch.current_seq_len(), 4);

        // Verify paged KvLayers allocates ONLY 1 global bank (+ 1 shared QSA index if enabled).
        let meta = ModelConfigMetadata {
            max_seq_len: 1_048_576,
            num_layers: 40,
            hidden_size: 2048,
            num_kv_heads: 2,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 256,
            v_head_dim: 256,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let attn_layers: Vec<usize> = (0..40).filter(|i| (i + 1) % 4 == 0).collect();
        let baseline_kv = KvLayers::new(meta.clone(), attn_layers.clone());
        let koku_kv = KvLayers::new(meta.clone(), attn_layers.clone())
            .with_shared_global_donor(donor, false);
        assert_eq!(baseline_kv.kv_layers().len(), 10);
        assert_eq!(koku_kv.kv_layers(), vec![donor]);
        assert_eq!(
            baseline_kv.kv_cache_elements_per_token(),
            10 * koku_kv.kv_cache_elements_per_token()
        );
        for l in 0..40 {
            assert_eq!(koku_kv.uses_own_kv_cache_for_layer(l), l == donor);
        }

        // Indexed QSA variant: ONLY 1 global bank + 1 donor index entry (never 9 unused consumer
        // index banks), regardless of `share_qsa_index` flag.
        let index = IndexEntries {
            num_layers: 40,
            width: 128,
        };
        let koku_indexed = KvLayers::indexed(meta.clone(), &attn_layers, index)
            .with_shared_global_donor(donor, true);
        assert_eq!(koku_indexed.kv_layers(), vec![donor, 40 + donor]);
        assert_eq!(koku_indexed.uses_own_kv_cache_for_layer(donor), true);
        assert_eq!(koku_indexed.uses_own_kv_cache_for_layer(7), false);

        let koku_indexed_no_share = KvLayers::indexed(meta, &attn_layers, index)
            .with_shared_global_donor(donor, false);
        assert_eq!(koku_indexed_no_share.kv_layers(), vec![donor, 40 + donor]);

        // HybridCache::new also rejects non-first full-attention donor fail-closed!
        let mut bad_cache_cfg = HybridCacheConfig::uniform(
            sched
                .iter()
                .map(|&a| {
                    if a {
                        HybridLayerType::Attention
                    } else {
                        HybridLayerType::Recurrent
                    }
                })
                .collect(),
            4096,
            RecurrentLayerConfig {
                conv_dim: 8,
                conv_width: 4,
                state_dims: vec![2, 4, 4],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            },
        );
        bad_cache_cfg.shared_global_kv = Some((39, 256));
        assert!(
            HybridCache::new(bad_cache_cfg, &Device::Cpu).is_err(),
            "HybridCache must reject non-first full-attention donor layer 39"
        );

        Ok(())
    }

    #[test]
    fn causal_flash_4d_layout_and_paged_exact_online_softmax_parity() -> Result<()> {
        let dev = Device::Cpu;
        let (b, hq, hkv, s, d, hidden, rank) = (2, 4, 2, 3, 16, 32, 8);

        // 1. CausalFlash returns 4D [B, H, S, D]: normalize_paged_donor_output_4d must preserve
        //    it bit-for-bit without corrupting via reshape((b,s,h,d)).transpose(1,2)!
        let raw_4d = seeded_f32(&[b, hq, s, d], 901)?;
        let out_cf =
            normalize_paged_donor_output_4d(&raw_4d, &AttentionMask::CausalFlash, b, hq, s, d)?;
        assert_eq!(out_cf.dims(), &[b, hq, s, d]);
        assert_eq!(
            out_cf.flatten_all()?.to_vec1::<f32>()?,
            raw_4d.flatten_all()?.to_vec1::<f32>()?
        );

        // Custom mask 4D also preserved bit-for-bit.
        let dummy_mask = Tensor::zeros((1, 1, s, s), DType::F32, &dev)?;
        let out_custom = normalize_paged_donor_output_4d(
            &raw_4d,
            &AttentionMask::Custom(dummy_mask),
            b,
            hq,
            s,
            d,
        )?;
        assert_eq!(
            out_custom.flatten_all()?.to_vec1::<f32>()?,
            raw_4d.flatten_all()?.to_vec1::<f32>()?
        );

        // AttentionMask::None with seq_len > 1 MUST fail closed!
        let err = normalize_paged_donor_output_4d(&raw_4d, &AttentionMask::None, b, hq, s, d)
            .expect_err("seq_len > 1 with AttentionMask::None must fail closed");
        assert!(err.to_string().contains("ERR_KOKU_PAGED_DECODE_SEQ_GT_1"));

        // 2. Exact paged donor KV gather + unified online_softmax_merge parity vs eager/reference:
        //    Build a real Standard-layout paged KV cache `[blocks, hkv, d/x, block_size, x]` (K)
        //    and `[blocks, hkv, d, block_size]` (V), populate 10 tokens across 3 blocks (`size=4`),
        //    and verify gathered paged donor + local scratchpad matches full concatenated softmax
        //    to `< 1e-5` (and strictly disagrees with naive token-count linear averaging!).
        let block_size = 4usize;
        let x_vec = 4usize;
        let num_blocks = 4usize;
        let donor_len = 10usize;
        let local_len = 4usize;
        let pos_start = 7usize;
        let local_start = (pos_start + s) - local_len;
        let local_window = 4usize;

        let donor_k = seeded_f32(&[1, hkv, donor_len, d], 1001)?;
        let donor_v = seeded_f32(&[1, hkv, donor_len, d], 1002)?;
        let local_k = seeded_f32(&[1, hkv, local_len, d], 1003)?;
        let local_v = seeded_f32(&[1, hkv, local_len, d], 1004)?;
        let q = seeded_f32(&[1, hq, s, d], 1005)?;

        // Place logical blocks 0, 1, 2 into non-contiguous physical blocks [2, 0, 3].
        let block_table: Vec<u32> = vec![2, 0, 3];
        let mut k_buf = vec![0.0f32; num_blocks * hkv * (d / x_vec) * block_size * x_vec];
        let mut v_buf = vec![0.0f32; num_blocks * hkv * d * block_size];
        let dk_vec = donor_k.flatten_all()?.to_vec1::<f32>()?;
        let dv_vec = donor_v.flatten_all()?.to_vec1::<f32>()?;
        for h in 0..hkv {
            for t in 0..donor_len {
                let pb = block_table[t / block_size] as usize;
                let off = t % block_size;
                for c in 0..d {
                    let src_idx = (h * donor_len + t) * d + c;
                    let k_idx = (((pb * hkv + h) * (d / x_vec) + (c / x_vec)) * block_size + off)
                        * x_vec
                        + (c % x_vec);
                    k_buf[k_idx] = dk_vec[src_idx];
                    let v_idx = ((pb * hkv + h) * d + c) * block_size + off;
                    v_buf[v_idx] = dv_vec[src_idx];
                }
            }
        }
        let k_paged = Tensor::from_vec(k_buf, (num_blocks, hkv, d / x_vec, block_size, x_vec), &dev)?;
        let v_paged = Tensor::from_vec(v_buf, (num_blocks, hkv, d, block_size), &dev)?;

        let (g_k, g_v) = crate::models::qsa::gather_paged_kv_for_seq(
            &(k_paged, v_paged),
            (None, None),
            Some(DType::F32),
            &block_table,
            None,
            block_size,
            donor_len,
        )?;
        let pk = seeded_f32(&[d, d], 1006)?;
        let pv = seeded_f32(&[d, d], 1007)?;
        let adapter = DualSubspaceAdapter::from_tensors(
            pk,
            pv,
            seeded_f32(&[hidden, rank], 1008)?,
            Tensor::zeros((rank, hidden), DType::F32, &dev)?,
            Tensor::zeros((hidden, 1), DType::F32, &dev)?,
            Tensor::zeros((1,), DType::F32, &dev)?,
        )?;

        let paged_out = attend_dual_subspace_online(
            &q,
            &g_k,
            &g_v,
            &local_k,
            &local_v,
            &adapter,
            pos_start,
            local_start,
            local_window,
        )?;
        let ref_out = reference_concat_attention(
            &q,
            &donor_k,
            &donor_v,
            &local_k,
            &local_v,
            adapter.p_k(),
            adapter.p_v(),
            pos_start,
            local_start,
            local_window,
        )?;
        let max_diff = paged_out
            .sub(&ref_out)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "paged Koku online softmax must match reference concatenated attention (<1e-5), got {max_diff:.3e}"
        );
        Ok(())
    }

    #[test]
    fn scratchpad_reset_prevents_cross_request_leak_and_truncate_survives_past_window() -> Result<()> {
        let dev = Device::Cpu;
        let window = 4usize;
        let donor = 1usize;
        let consumer = 3usize;
        let layer_types = vec![
            HybridLayerType::Recurrent,
            HybridLayerType::Attention,
            HybridLayerType::Recurrent,
            HybridLayerType::Attention,
        ];
        let mut cfg = HybridCacheConfig::uniform(
            layer_types,
            64,
            RecurrentLayerConfig {
                conv_dim: 4,
                conv_width: 2,
                state_dims: vec![1, 2, 2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            },
        );
        cfg.shared_global_kv = Some((donor, window));
        let mut cache = HybridCache::new(cfg, &dev)?;

        // Append 7 tokens (> local_window = 4) into both donor and consumer rotating scratchpad.
        let k7 = seeded_f32(&[1, 2, 7, 8], 2001)?;
        let v7 = seeded_f32(&[1, 2, 7, 8], 2002)?;
        if let Some(HybridLayerCache::Attention(donor_kv)) = cache.get_mut(donor) {
            donor_kv.append(&k7, &v7)?;
        }
        cache
            .shared_local_scratchpad_mut(consumer)
            .expect("consumer scratchpad")
            .append(&k7, &v7)?;
        assert_eq!(
            cache.shared_local_scratchpad(consumer).unwrap().current_seq_len(),
            7
        );

        // Speculative rollback via truncate_attention_to(5) after > local_window tokens MUST
        // succeed cleanly (never failing with RotatingCache rollback error), while donor retains
        // exact length 5!
        cache.truncate_attention_to(5)?;
        assert_eq!(
            cache.get(donor).unwrap().as_kv_cache().unwrap().current_seq_len(),
            5
        );
        assert_eq!(
            cache.shared_local_scratchpad(consumer).unwrap().current_seq_len(),
            0
        );

        // Cross-request reset via reset_shared_local_scratchpads clears consumer local KV cleanly
        // without clobbering recurrent pool state (mirrors HybridCacheManager::set_none_cache).
        let slot = cache.allocate_seq().expect("recurrent slot");
        let k3 = seeded_f32(&[1, 2, 3, 8], 2003)?;
        let v3 = seeded_f32(&[1, 2, 3, 8], 2004)?;
        cache
            .shared_local_scratchpad_mut(consumer)
            .unwrap()
            .append(&k3, &v3)?;
        assert_eq!(
            cache.shared_local_scratchpad(consumer).unwrap().current_seq_len(),
            3
        );
        cache.reset_shared_local_scratchpads();
        assert_eq!(
            cache.shared_local_scratchpad(consumer).unwrap().current_seq_len(),
            0
        );
        assert!(cache.shared_local_scratchpad(consumer).unwrap().k()?.is_none());
        // Recurrent slot remained allocated and untouched!
        assert_eq!(
            cache.get(0).unwrap().as_recurrent_pool().unwrap().in_use_slots(),
            1
        );
        cache.free_seq(slot);
        Ok(())
    }

    #[test]
    fn paged_fp8_donor_uses_donor_calibrated_scales_not_consumer_unit_scales() -> Result<()> {
        use float8::F8E4M3;

        let dev = Device::Cpu;
        let (hq, hkv, d, hidden, rank) = (4, 2, 16, 32, 8);
        let block_size = 4usize;
        let x_vec = 16usize; // Standard F8E4M3 layout: 16B / 1B = 16 elements per vector
        let num_blocks = 2usize;
        let donor_len = 6usize;
        let window = 4usize;
        let donor = 1usize;
        let consumer = 3usize;

        // Donor calibrated non-unit FP8 scales; consumer stays uncalibrated at (1.0, 1.0).
        let donor_k_scale_val = 2.5f32;
        let donor_v_scale_val = 0.4f32;
        let donor_k_scale = Tensor::from_vec(vec![donor_k_scale_val], (1,), &dev)?;
        let donor_v_scale = Tensor::from_vec(vec![donor_v_scale_val], (1,), &dev)?;
        let consumer_unit_scale = Tensor::from_vec(vec![1.0f32], (1,), &dev)?;

        // Build quantized F8E4M3 donor K/V blocks (`raw_fp8 * scale == true_f32`).
        let raw_k_f32 = seeded_f32(&[1, hkv, donor_len, d], 3101)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let raw_v_f32 = seeded_f32(&[1, hkv, donor_len, d], 3102)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let qk_fp8: Vec<F8E4M3> = raw_k_f32
            .iter()
            .map(|&x| F8E4M3::from_f32(x / donor_k_scale_val))
            .collect();
        let qv_fp8: Vec<F8E4M3> = raw_v_f32
            .iter()
            .map(|&x| F8E4M3::from_f32(x / donor_v_scale_val))
            .collect();
        // Exact dequantized F32 ground-truth values stored in donor cache:
        let true_donor_k = Tensor::from_vec(
            qk_fp8
                .iter()
                .map(|&x| x.to_f32() * donor_k_scale_val)
                .collect::<Vec<_>>(),
            (1, hkv, donor_len, d),
            &dev,
        )?;
        let true_donor_v = Tensor::from_vec(
            qv_fp8
                .iter()
                .map(|&x| x.to_f32() * donor_v_scale_val)
                .collect::<Vec<_>>(),
            (1, hkv, donor_len, d),
            &dev,
        )?;

        let block_table: Vec<u32> = vec![1, 0];
        let mut k_buf = vec![F8E4M3::from_f32(0.0); num_blocks * hkv * (d / x_vec) * block_size * x_vec];
        let mut v_buf = vec![F8E4M3::from_f32(0.0); num_blocks * hkv * d * block_size];
        for h in 0..hkv {
            for t in 0..donor_len {
                let pb = block_table[t / block_size] as usize;
                let off = t % block_size;
                for c in 0..d {
                    let src_idx = (h * donor_len + t) * d + c;
                    let k_idx = (((pb * hkv + h) * (d / x_vec) + (c / x_vec)) * block_size + off)
                        * x_vec
                        + (c % x_vec);
                    k_buf[k_idx] = qk_fp8[src_idx];
                    let v_idx = ((pb * hkv + h) * d + c) * block_size + off;
                    v_buf[v_idx] = qv_fp8[src_idx];
                }
            }
        }
        let k_paged_fp8 =
            Tensor::from_vec(k_buf, (num_blocks, hkv, d / x_vec, block_size, x_vec), &dev)?;
        let v_paged_fp8 = Tensor::from_vec(v_buf, (num_blocks, hkv, d, block_size), &dev)?;
        let paged_kv = (k_paged_fp8, v_paged_fp8);

        let mut hc_cfg = HybridCacheConfig::uniform(
            vec![
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
            ],
            64,
            RecurrentLayerConfig {
                conv_dim: 4,
                conv_width: 2,
                state_dims: vec![1, 2, 2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            },
        );
        hc_cfg.shared_global_kv = Some((donor, window));
        let mut cache_donor = HybridCache::new(hc_cfg.clone(), &dev)?;
        let mut cache_wrong = HybridCache::new(hc_cfg, &dev)?;
        let slot = cache_donor.allocate_seq().expect("slot");
        let _ = cache_wrong.allocate_seq().expect("slot");
        cache_donor.set_state_indices_host(Some(vec![slot as u32]));
        cache_wrong.set_state_indices_host(Some(vec![slot as u32]));

        let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
        meta.block_size = Some(block_size);
        meta.block_tables_cpu = Some(std::sync::Arc::new(vec![block_table]));
        meta.paged_context_lens_cpu = Some(vec![donor_len]);

        let q = seeded_f32(&[1, hq, 1, d], 3103)?;
        let k_loc = seeded_f32(&[1, hkv, 1, d], 3104)?;
        let v_loc = seeded_f32(&[1, hkv, 1, d], 3105)?;
        let adapter = DualSubspaceAdapter::new_identity(d, hidden, rank, DType::F32, &dev)?;

        let out_with_donor_scales = attend_paged_consumer_batch(
            &q,
            &k_loc,
            &v_loc,
            &adapter,
            &paged_kv,
            (Some(&donor_k_scale), Some(&donor_v_scale)),
            &meta,
            &AttentionMask::None,
            &mut cache_donor,
            consumer,
            window,
            &[donor_len - 1],
        )?;
        let out_with_unit_consumer_scales = attend_paged_consumer_batch(
            &q,
            &k_loc,
            &v_loc,
            &adapter,
            &paged_kv,
            (Some(&consumer_unit_scale), Some(&consumer_unit_scale)),
            &meta,
            &AttentionMask::None,
            &mut cache_wrong,
            consumer,
            window,
            &[donor_len - 1],
        )?;
        let expected = reference_concat_attention(
            &q,
            &true_donor_k,
            &true_donor_v,
            &k_loc,
            &v_loc,
            adapter.p_k(),
            adapter.p_v(),
            donor_len - 1,
            donor_len - 1,
            window,
        )?;

        let diff_donor = out_with_donor_scales
            .sub(&expected)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        let diff_wrong = out_with_unit_consumer_scales
            .sub(&expected)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            diff_donor < 1e-5,
            "paged FP8 gather with donor scales must match reference (<1e-5), got {diff_donor:.3e}"
        );
        assert!(
            diff_wrong > 1e-2,
            "uncalibrated consumer unit scales (1.0, 1.0) must diverge from scaled donor truth, got {diff_wrong:.3e}"
        );
        Ok(())
    }

    #[test]
    fn paged_slot_pooled_scratchpads_isolate_sequential_and_heterogeneous_b2_batches() -> Result<()> {
        let dev = Device::Cpu;
        let (hq, hkv, d, hidden, rank) = (4, 2, 16, 32, 8);
        let block_size = 4usize;
        let x_vec = 4usize;
        let num_blocks = 6usize;
        let window = 4usize;
        let donor = 1usize;
        let consumer = 3usize;

        let mut hc_cfg = HybridCacheConfig::uniform(
            vec![
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
            ],
            64,
            RecurrentLayerConfig {
                conv_dim: 4,
                conv_width: 2,
                state_dims: vec![1, 2, 2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            },
        );
        hc_cfg.shared_global_kv = Some((donor, window));
        let mut cache = HybridCache::new(hc_cfg, &dev)?;
        let adapter = DualSubspaceAdapter::new_identity(d, hidden, rank, DType::F32, &dev)?;

        // Helper to pack [1, hkv, len, d] into physical blocks `table` of a Standard paged cache.
        let mut k_buf = vec![0.0f32; num_blocks * hkv * (d / x_vec) * block_size * x_vec];
        let mut v_buf = vec![0.0f32; num_blocks * hkv * d * block_size];
        let mut write_blocks = |dk: &Tensor, dv: &Tensor, table: &[u32]| -> Result<()> {
            let len = dk.dim(2)?;
            let dkv = dk.flatten_all()?.to_vec1::<f32>()?;
            let dvv = dv.flatten_all()?.to_vec1::<f32>()?;
            for h in 0..hkv {
                for t in 0..len {
                    let pb = table[t / block_size] as usize;
                    let off = t % block_size;
                    for c in 0..d {
                        let src_idx = (h * len + t) * d + c;
                        let k_idx = (((pb * hkv + h) * (d / x_vec) + (c / x_vec)) * block_size
                            + off)
                            * x_vec
                            + (c % x_vec);
                        k_buf[k_idx] = dkv[src_idx];
                        let v_idx = ((pb * hkv + h) * d + c) * block_size + off;
                        v_buf[v_idx] = dvv[src_idx];
                    }
                }
            }
            Ok(())
        };

        // --- Part A: Sequential request isolation on recycled slot 0 (no HybridCacheManager!) ---
        let slot_a = cache.allocate_seq().expect("slot_a");
        cache.set_state_indices_host(Some(vec![slot_a as u32]));
        let dk_a = Tensor::full(50.0f32, (1, hkv, 3, d), &dev)?;
        let dv_a = Tensor::full(-50.0f32, (1, hkv, 3, d), &dev)?;
        write_blocks(&dk_a, &dv_a, &[0])?;
        let paged_a = (
            Tensor::from_vec(k_buf.clone(), (num_blocks, hkv, d / x_vec, block_size, x_vec), &dev)?,
            Tensor::from_vec(v_buf.clone(), (num_blocks, hkv, d, block_size), &dev)?,
        );
        let mut meta_a = PagedAttentionInputMetadata::dummy(&dev)?;
        meta_a.block_size = Some(block_size);
        meta_a.block_tables_cpu = Some(std::sync::Arc::new(vec![vec![0]]));
        meta_a.paged_context_lens_cpu = Some(vec![3]);
        let q_a = seeded_f32(&[1, hq, 3, d], 4001)?;
        let _ = attend_paged_consumer_batch(
            &q_a,
            &dk_a,
            &dv_a,
            &adapter,
            &paged_a,
            (None, None),
            &meta_a,
            &AttentionMask::CausalFlash,
            &mut cache,
            consumer,
            window,
            &[0],
        )?;
        assert_eq!(
            cache
                .shared_local_scratchpad_for_slot(consumer, slot_a)
                .unwrap()
                .current_seq_len(),
            3
        );
        // Request A completes -> free_seq clears slot_a's consumer scratchpad!
        cache.free_seq(slot_a);
        assert!(cache.shared_local_scratchpad_for_slot(consumer, slot_a).is_none());

        // --- Part B: Heterogeneous B=2 continuous batching (seq0 @ pos 6, seq1 @ pos 0) ---
        let slot_0 = cache.allocate_seq().expect("slot_0");
        let slot_1 = cache.allocate_seq().expect("slot_1");
        assert_ne!(slot_0, slot_1);

        // Pre-populate slot_0 with 6 prior local tokens (rotated down to last 4 in window=4).
        let loc0_prior_k = seeded_f32(&[1, hkv, 6, d], 4101)?;
        let loc0_prior_v = seeded_f32(&[1, hkv, 6, d], 4102)?;
        cache
            .shared_local_scratchpad_for_slot_mut(consumer, slot_0)?
            .append(&loc0_prior_k, &loc0_prior_v)?;
        assert_eq!(
            cache
                .shared_local_scratchpad_for_slot(consumer, slot_0)
                .unwrap()
                .current_seq_len(),
            6
        );
        // slot_1 has 0 prior tokens (brand new request in the same batch!).
        assert!(cache.shared_local_scratchpad_for_slot(consumer, slot_1).is_none());

        // Donor paged KV: seq0 uses blocks [0, 1] (ctx_len=7), seq1 uses block [2] (ctx_len=1).
        let dk_0 = seeded_f32(&[1, hkv, 7, d], 4201)?;
        let dv_0 = seeded_f32(&[1, hkv, 7, d], 4202)?;
        let dk_1 = seeded_f32(&[1, hkv, 1, d], 4203)?;
        let dv_1 = seeded_f32(&[1, hkv, 1, d], 4204)?;
        k_buf.fill(0.0);
        v_buf.fill(0.0);
        write_blocks(&dk_0, &dv_0, &[0, 1])?;
        write_blocks(&dk_1, &dv_1, &[2])?;
        let paged_b2 = (
            Tensor::from_vec(k_buf, (num_blocks, hkv, d / x_vec, block_size, x_vec), &dev)?,
            Tensor::from_vec(v_buf, (num_blocks, hkv, d, block_size), &dev)?,
        );

        // Bind both slots via state_indices_host (exact mirror of pipeline::bind_recurrent_slots).
        cache.set_state_indices_host(Some(vec![slot_0 as u32, slot_1 as u32]));
        let mut meta_b2 = PagedAttentionInputMetadata::dummy(&dev)?;
        meta_b2.block_size = Some(block_size);
        meta_b2.block_tables_cpu = Some(std::sync::Arc::new(vec![vec![0, 1], vec![2]]));
        meta_b2.paged_context_lens_cpu = Some(vec![7, 1]);

        let q0 = seeded_f32(&[1, hq, 1, d], 4301)?;
        let q1 = seeded_f32(&[1, hq, 1, d], 4302)?;
        let k0_step = seeded_f32(&[1, hkv, 1, d], 4303)?;
        let v0_step = seeded_f32(&[1, hkv, 1, d], 4304)?;
        let k1_step = seeded_f32(&[1, hkv, 1, d], 4305)?;
        let v1_step = seeded_f32(&[1, hkv, 1, d], 4306)?;

        let q_batch = Tensor::cat(&[&q0, &q1], 0)?;
        let k_batch = Tensor::cat(&[&k0_step, &k1_step], 0)?;
        let v_batch = Tensor::cat(&[&v0_step, &v1_step], 0)?;

        let out_b2 = attend_paged_consumer_batch(
            &q_batch,
            &k_batch,
            &v_batch,
            &adapter,
            &paged_b2,
            (None, None),
            &meta_b2,
            &AttentionMask::None,
            &mut cache,
            consumer,
            window,
            &[6, 0],
        )?;

        // Verify per-slot lengths updated independently (slot_0 -> 7, slot_1 -> 1).
        assert_eq!(
            cache
                .shared_local_scratchpad_for_slot(consumer, slot_0)
                .unwrap()
                .current_seq_len(),
            7
        );
        assert_eq!(
            cache
                .shared_local_scratchpad_for_slot(consumer, slot_1)
                .unwrap()
                .current_seq_len(),
            1
        );

        // Verify exact mathematical parity for BOTH heterogeneous rows!
        let loc0_retained_k = Tensor::cat(&[&loc0_prior_k.narrow(2, 3, 3)?, &k0_step], 2)?;
        let loc0_retained_v = Tensor::cat(&[&loc0_prior_v.narrow(2, 3, 3)?, &v0_step], 2)?;
        let ref_0 = reference_concat_attention(
            &q0,
            &dk_0,
            &dv_0,
            &loc0_retained_k,
            &loc0_retained_v,
            adapter.p_k(),
            adapter.p_v(),
            6,
            3,
            window,
        )?;
        let ref_1 = reference_concat_attention(
            &q1,
            &dk_1,
            &dv_1,
            &k1_step,
            &v1_step,
            adapter.p_k(),
            adapter.p_v(),
            0,
            0,
            window,
        )?;
        let ref_b2 = Tensor::cat(&[&ref_0, &ref_1], 0)?;
        let max_diff = out_b2
            .sub(&ref_b2)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "heterogeneous B=2 paged consumer must match exact reference (<1e-5), got {max_diff:.3e}"
        );

        // reset_seq(slot_0) clears ONLY slot_0 while preserving slot_1 intact!
        cache.reset_seq(slot_0)?;
        assert!(cache.shared_local_scratchpad_for_slot(consumer, slot_0).is_none());
        assert_eq!(
            cache
                .shared_local_scratchpad_for_slot(consumer, slot_1)
                .unwrap()
                .current_seq_len(),
            1
        );
        cache.free_seq(slot_0);
        cache.free_seq(slot_1);
        Ok(())
    }
}
