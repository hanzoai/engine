// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hybrid GPU-Hot / CPU-Cold Split MoE Execution & DFlash Batched Cold-Expert Deduplication.
//!
//! Designed for sparse MoE models (`Zen 7 Mini`, `Zen 8` with `256`–`512+` experts) on
//! memory-constrained consumer GPUs (`4 GB` / `8 GB` VRAM):
//!
//! 1. **Split Hot/Cold Dispatch (`--hybrid-cold-cpu`):** Each token's active top-K experts are
//!    partitioned into `hot_gpu_experts` (already resident in VRAM) and `cold_cpu_experts`
//!    (resident in host RAM / SSD `mmap`). Cold experts execute directly on CPU in parallel via
//!    `rayon` with **zero PCIe weight upload**, transferring only the tiny `[m, hidden_dim]`
//!    activations/outputs (`~4 KB` per token in BF16/F16 vs `~220 KB` of weights per expert —
//!    **~55× less PCIe bandwidth**).
//! 2. **DFlash Multi-Token Batched Cold-Expert Deduplication:** During speculative verification
//!    (`seq_len = K`, e.g., `K = 4..8` with `zen7-dflash2`), all `(token_idx, weight)` pairs across
//!    the entire batch are grouped by `expert_id` (sorted ascending for sequential `mmap`/SSD read
//!    locality) so every cold expert is fetched and evaluated **at most once per batch** as a
//!    compact `[m, H]` matrix multiply rather than `m` separate weight reads (`2.5–4.5×` fewer
//!    cold-expert fetches).

#![deny(warnings)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use hanzo_ml::quantized::{QMatMul, QTensor};
use hanzo_ml::{DType, Device, IndexOp, Result, Tensor};
use hanzo_quant::QuantMethod;
use rayon::prelude::*;

use crate::layers::Activation;

static TELEM_BATCHES: AtomicU64 = AtomicU64::new(0);
static TELEM_TOTAL_TOKENS: AtomicU64 = AtomicU64::new(0);
static TELEM_HOT_ASSIGNMENTS: AtomicU64 = AtomicU64::new(0);
static TELEM_RAW_COLD_ASSIGNMENTS: AtomicU64 = AtomicU64::new(0);
static TELEM_UNIQUE_COLD_FETCHES: AtomicU64 = AtomicU64::new(0);
static TELEM_PCIE_WEIGHT_BYTES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static TELEM_PCIE_ACT_BYTES_TRANSFERRED: AtomicU64 = AtomicU64::new(0);

/// Cumulative telemetry for Hybrid GPU-Hot / CPU-Cold MoE execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridColdTelemetry {
    pub batches: u64,
    pub total_tokens: u64,
    pub hot_assignments: u64,
    pub raw_cold_assignments: u64,
    pub unique_cold_fetches: u64,
    pub pcie_weight_bytes_avoided: u64,
    pub pcie_act_bytes_transferred: u64,
}

impl HybridColdTelemetry {
    /// Ratio of raw cold `(token, expert)` pairs to deduplicated unique cold expert fetches.
    pub fn cold_fetch_reduction_ratio(self) -> f64 {
        if self.unique_cold_fetches == 0 {
            1.0
        } else {
            self.raw_cold_assignments as f64 / self.unique_cold_fetches as f64
        }
    }

    /// Ratio of avoided PCIe weight-upload bytes to activation/output bytes transferred.
    pub fn pcie_bandwidth_reduction_ratio(self) -> f64 {
        if self.pcie_act_bytes_transferred == 0 {
            1.0
        } else {
            self.pcie_weight_bytes_avoided as f64 / self.pcie_act_bytes_transferred as f64
        }
    }
}

/// Snapshot current hybrid GPU-hot / CPU-cold dispatch telemetry.
pub fn hybrid_cold_telemetry() -> HybridColdTelemetry {
    HybridColdTelemetry {
        batches: TELEM_BATCHES.load(Ordering::Relaxed),
        total_tokens: TELEM_TOTAL_TOKENS.load(Ordering::Relaxed),
        hot_assignments: TELEM_HOT_ASSIGNMENTS.load(Ordering::Relaxed),
        raw_cold_assignments: TELEM_RAW_COLD_ASSIGNMENTS.load(Ordering::Relaxed),
        unique_cold_fetches: TELEM_UNIQUE_COLD_FETCHES.load(Ordering::Relaxed),
        pcie_weight_bytes_avoided: TELEM_PCIE_WEIGHT_BYTES_AVOIDED.load(Ordering::Relaxed),
        pcie_act_bytes_transferred: TELEM_PCIE_ACT_BYTES_TRANSFERRED.load(Ordering::Relaxed),
    }
}

/// Reset cumulative hybrid GPU-hot / CPU-cold telemetry counters.
pub fn reset_hybrid_cold_telemetry() {
    TELEM_BATCHES.store(0, Ordering::Relaxed);
    TELEM_TOTAL_TOKENS.store(0, Ordering::Relaxed);
    TELEM_HOT_ASSIGNMENTS.store(0, Ordering::Relaxed);
    TELEM_RAW_COLD_ASSIGNMENTS.store(0, Ordering::Relaxed);
    TELEM_UNIQUE_COLD_FETCHES.store(0, Ordering::Relaxed);
    TELEM_PCIE_WEIGHT_BYTES_AVOIDED.store(0, Ordering::Relaxed);
    TELEM_PCIE_ACT_BYTES_TRANSFERRED.store(0, Ordering::Relaxed);
}

/// Compact `O(1)` bitset identifying VRAM-resident ("hot") experts for a single MoE layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotExpertSet {
    num_experts: usize,
    words: Vec<u64>,
    hot_count: usize,
}

impl HotExpertSet {
    /// Empty hot set covering `num_experts` experts (all experts start cold on CPU/mmap).
    pub fn new(num_experts: usize) -> Self {
        let word_count = num_experts.div_ceil(64);
        Self {
            num_experts,
            words: vec![0u64; word_count],
            hot_count: 0,
        }
    }

    /// Build a hot set from an iterator of VRAM-resident expert IDs.
    pub fn from_resident_ids<I: IntoIterator<Item = usize>>(num_experts: usize, ids: I) -> Self {
        let mut set = Self::new(num_experts);
        for id in ids {
            set.insert(id);
        }
        set
    }

    /// Mark `expert_id` as hot (resident in GPU VRAM). Out-of-range IDs are ignored.
    pub fn insert(&mut self, expert_id: usize) {
        if expert_id >= self.num_experts {
            return;
        }
        let word = &mut self.words[expert_id / 64];
        let mask = 1u64 << (expert_id % 64);
        if (*word & mask) == 0 {
            *word |= mask;
            self.hot_count += 1;
        }
    }

    /// Mark `expert_id` as cold (evicted from GPU VRAM, served from CPU/mmap).
    pub fn remove(&mut self, expert_id: usize) {
        if expert_id >= self.num_experts {
            return;
        }
        let word = &mut self.words[expert_id / 64];
        let mask = 1u64 << (expert_id % 64);
        if (*word & mask) != 0 {
            *word &= !mask;
            self.hot_count -= 1;
        }
    }

    /// `O(1)` test whether `expert_id` is currently resident in GPU VRAM.
    #[inline]
    pub fn is_hot(&self, expert_id: usize) -> bool {
        if expert_id >= self.num_experts {
            return false;
        }
        (self.words[expert_id / 64] & (1u64 << (expert_id % 64))) != 0
    }

    /// First hot expert ID (if any), useful as a zero-weight dummy index for masked GPU gather.
    pub fn first_hot_id(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate() {
            if w != 0 {
                let id = wi * 64 + (w.trailing_zeros() as usize);
                if id < self.num_experts {
                    return Some(id);
                }
            }
        }
        None
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn hot_count(&self) -> usize {
        self.hot_count
    }
}

/// One token routing assignment to an expert within a batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenAssignment {
    pub token_idx: usize,
    pub weight: f32,
}

/// All tokens in a batch (e.g. `K = 4..8` DFlash draft tokens) routed to a single cold expert.
#[derive(Clone, Debug, PartialEq)]
pub struct ColdExpertGroup {
    pub expert_id: usize,
    pub assignments: Vec<TokenAssignment>,
}

/// One VRAM-resident hot expert assignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HotExpertAssignment {
    pub token_idx: usize,
    pub slot_idx: usize,
    pub expert_id: usize,
    pub weight: f32,
}

/// Partitioned & deduplicated hybrid execution plan for a `[num_tokens, topk]` routing matrix.
#[derive(Clone, Debug)]
pub struct HybridDispatchPlan {
    pub num_tokens: usize,
    pub topk: usize,
    pub hot_gpu_assignments: Vec<HotExpertAssignment>,
    /// Deduplicated cold experts sorted ascending by `expert_id` for sequential SSD/mmap access.
    pub cold_cpu_groups: Vec<ColdExpertGroup>,
    /// Unique sorted token indices that require at least one cold CPU expert.
    pub cold_token_indices: Vec<usize>,
    /// Total `(token, cold_expert)` pairs before cross-token deduplication.
    pub raw_cold_assignments: usize,
    /// Number of unique cold experts fetched/evaluated (`== cold_cpu_groups.len()`).
    pub unique_cold_experts: usize,
}

impl HybridDispatchPlan {
    /// Cross-token deduplication factor (`raw_cold_assignments / unique_cold_experts`).
    /// For DFlash `K = 4..8` draft batches with overlapping experts, typically `2.5–4.5×`.
    pub fn cold_fetch_reduction_ratio(&self) -> f64 {
        if self.unique_cold_experts == 0 {
            1.0
        } else {
            self.raw_cold_assignments as f64 / self.unique_cold_experts as f64
        }
    }

    /// Bytes transferred over PCIe by hybrid CPU-cold execution: D2H of compact cold input rows
    /// (`cold_token_indices.len() * hidden_dim * elem_bytes`) + H2D of compact cold output rows.
    pub fn pcie_transfer_bytes_hybrid(&self, hidden_dim: usize, elem_bytes: usize) -> usize {
        if self.cold_cpu_groups.is_empty() {
            return 0;
        }
        // D2H input activations + H2D combined cold outputs for only the cold-touching tokens.
        2 * self.cold_token_indices.len() * hidden_dim * elem_bytes
    }

    /// Bytes transferred over PCIe if cold expert weights were uploaded to GPU instead of run on CPU.
    pub fn pcie_transfer_bytes_weight_upload(&self, expert_weight_bytes: usize) -> usize {
        self.unique_cold_experts * expert_weight_bytes
    }

    /// Exact PCIe bandwidth reduction ratio vs uploading cold expert weights to GPU.
    pub fn pcie_bandwidth_reduction_ratio(
        &self,
        hidden_dim: usize,
        elem_bytes: usize,
        expert_weight_bytes: usize,
    ) -> f64 {
        let hybrid = self.pcie_transfer_bytes_hybrid(hidden_dim, elem_bytes);
        if hybrid == 0 {
            return 1.0;
        }
        self.pcie_transfer_bytes_weight_upload(expert_weight_bytes) as f64 / hybrid as f64
    }
}

/// Host/mmap CPU cold-expert bank evaluated in parallel via `rayon` with zero PCIe weight upload.
pub trait ColdExpertBank: Send + Sync {
    /// Evaluate `expert_id` on `x_cpu` (`[m, hidden_dim]` on `Device::Cpu`), returning
    /// `[m, hidden_dim]` on `Device::Cpu`. Called **at most once per unique cold expert per batch**.
    fn forward_expert_batch(
        &self,
        expert_id: usize,
        x_cpu: &Tensor,
        act: Activation,
        swiglu_limit: Option<f32>,
    ) -> Result<Tensor>;

    /// Footprint in bytes of one expert's `(gate + up + down)` weights, for telemetry.
    fn expert_weight_bytes(&self) -> usize;
}

/// GPU-resident hot-expert evaluator invoked ONLY for `plan.hot_gpu_assignments`.
pub trait HotExpertEvaluator: Sync {
    /// Evaluate only the VRAM-resident hot assignments in `plan`, returning `[num_tokens, hidden]`
    /// on `xs_flat.device()`. Cold slots must never trigger GPU weight loads.
    fn forward_hot(&self, xs_flat: &Tensor, plan: &HybridDispatchPlan) -> Result<Tensor>;
}

/// Host/CPU stacked-tensor expert bank (`gate: [E, I, H]`, `up: [E, I, H]`, `down: [E, H, I]`).
pub struct CpuTensorExpertBank {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    weight_bytes_per_expert: usize,
}

impl CpuTensorExpertBank {
    /// Construct from CPU-resident or host-`mmap`-backed stacked expert tensors.
    pub fn new(gate: Tensor, up: Tensor, down: Tensor) -> Result<Self> {
        let (e, inter, hidden) = gate.dims3()?;
        let (eu, iu, hu) = up.dims3()?;
        let (ed, hd, id) = down.dims3()?;
        if e != eu || e != ed || inter != iu || inter != id || hidden != hu || hidden != hd {
            hanzo_ml::bail!(
                "CpuTensorExpertBank shape mismatch: gate={:?}, up={:?}, down={:?}",
                gate.shape(),
                up.shape(),
                down.shape()
            );
        }
        let elem_bytes = gate.dtype().size_in_bytes();
        let weight_bytes_per_expert = 3 * inter * hidden * elem_bytes;
        Ok(Self {
            gate: gate.to_device(&Device::Cpu)?,
            up: up.to_device(&Device::Cpu)?,
            down: down.to_device(&Device::Cpu)?,
            weight_bytes_per_expert,
        })
    }
}

impl ColdExpertBank for CpuTensorExpertBank {
    fn forward_expert_batch(
        &self,
        expert_id: usize,
        x_cpu: &Tensor,
        act: Activation,
        swiglu_limit: Option<f32>,
    ) -> Result<Tensor> {
        let x_f32 = x_cpu.to_dtype(DType::F32)?;
        let w_gate = self.gate.i(expert_id)?.to_dtype(DType::F32)?;
        let w_up = self.up.i(expert_id)?.to_dtype(DType::F32)?;
        let w_down = self.down.i(expert_id)?.to_dtype(DType::F32)?;

        let g = x_f32.matmul(&w_gate.t()?)?;
        let u = x_f32.matmul(&w_up.t()?)?;
        let (g, u) = crate::ops::swiglu_clamp(&g, &u, swiglu_limit)?;
        let hidden = (g.apply(&act)? * u)?;
        hidden.matmul(&w_down.t()?)
    }

    fn expert_weight_bytes(&self) -> usize {
        self.weight_bytes_per_expert
    }
}

/// Host/mmap quantized GGUF expert bank (`PTQ1_0`, `PQ2_0`, `Q4_0`, `Q4_K`, `Q8_0`, ...).
///
/// Runs `QMatMul::indexed_moe_forward` directly on CPU for the single deduplicated `expert_id`
/// across all `m` tokens sharing it (`[m, 1, H]`), avoiding any PCIe weight transfer.
pub struct GgufCpuExpertBank {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
    weight_bytes_per_expert: usize,
}

impl GgufCpuExpertBank {
    /// Wrap three CPU-resident / host-`mmap` GGUF stacked expert `QTensor` banks.
    pub fn from_qtensors(
        gate: Arc<QTensor>,
        up: Arc<QTensor>,
        down: Arc<QTensor>,
    ) -> Result<Self> {
        let (e, inter, hidden) = gate.shape().dims3()?;
        let (eu, iu, hu) = up.shape().dims3()?;
        let (ed, hd, id) = down.shape().dims3()?;
        if e == 0 || e != eu || e != ed || inter != iu || inter != id || hidden != hu || hidden != hd
        {
            hanzo_ml::bail!(
                "GgufCpuExpertBank shape mismatch: gate={:?}, up={:?}, down={:?}",
                gate.shape(),
                up.shape(),
                down.shape()
            );
        }
        let bytes_of = |qt: &QTensor| -> usize {
            let elems = qt.shape().elem_count();
            let bs = qt.dtype().block_size();
            let ts = qt.dtype().type_size();
            let per_exp = elems / e.max(1);
            per_exp.div_ceil(bs.max(1)) * ts
        };
        let weight_bytes_per_expert = bytes_of(&gate) + bytes_of(&up) + bytes_of(&down);
        Ok(Self {
            gate: QMatMul::QTensor(gate),
            up: QMatMul::QTensor(up),
            down: QMatMul::QTensor(down),
            weight_bytes_per_expert,
        })
    }
}

impl ColdExpertBank for GgufCpuExpertBank {
    fn forward_expert_batch(
        &self,
        expert_id: usize,
        x_cpu: &Tensor,
        act: Activation,
        swiglu_limit: Option<f32>,
    ) -> Result<Tensor> {
        let (m, h) = x_cpu.dims2()?;
        let x_f32 = x_cpu.to_dtype(DType::F32)?.reshape((m, 1, h))?;
        #[allow(clippy::cast_possible_truncation)]
        let ids_vec = vec![expert_id as u32; m];
        let ids = Tensor::from_vec(ids_vec, (m, 1), &Device::Cpu)?;

        let g = self.gate.indexed_moe_forward(&x_f32, &ids)?;
        let u = self.up.indexed_moe_forward(&x_f32, &ids)?;
        let (g, u) = crate::ops::swiglu_clamp(&g, &u, swiglu_limit)?;
        let act_out = (g.apply(&act)? * u)?;
        let out = self.down.indexed_moe_forward(&act_out, &ids)?;
        out.squeeze(1)
    }

    fn expert_weight_bytes(&self) -> usize {
        self.weight_bytes_per_expert
    }
}

/// Per-expert `QuantMethod` CPU bank (composes cleanly with `PackedExperts` / `SlowExpertsWeights`).
pub struct QuantMethodExpertBank {
    gate: Vec<Arc<dyn QuantMethod>>,
    up: Vec<Arc<dyn QuantMethod>>,
    down: Vec<Arc<dyn QuantMethod>>,
    weight_bytes_per_expert: usize,
}

impl QuantMethodExpertBank {
    pub fn new(
        gate: Vec<Arc<dyn QuantMethod>>,
        up: Vec<Arc<dyn QuantMethod>>,
        down: Vec<Arc<dyn QuantMethod>>,
        weight_bytes_per_expert: usize,
    ) -> Result<Self> {
        if gate.len() != up.len() || gate.len() != down.len() {
            hanzo_ml::bail!(
                "QuantMethodExpertBank length mismatch: gate={}, up={}, down={}",
                gate.len(),
                up.len(),
                down.len()
            );
        }
        Ok(Self {
            gate,
            up,
            down,
            weight_bytes_per_expert,
        })
    }
}

impl ColdExpertBank for QuantMethodExpertBank {
    fn forward_expert_batch(
        &self,
        expert_id: usize,
        x_cpu: &Tensor,
        act: Activation,
        swiglu_limit: Option<f32>,
    ) -> Result<Tensor> {
        if expert_id >= self.gate.len() {
            hanzo_ml::bail!(
                "QuantMethodExpertBank: expert_id {expert_id} out of bounds for num_experts={}",
                self.gate.len()
            );
        }
        let g = self.gate[expert_id].forward(x_cpu)?;
        let u = self.up[expert_id].forward(x_cpu)?;
        let (g, u) = crate::ops::swiglu_clamp(&g, &u, swiglu_limit)?;
        let hidden = (g.apply(&act)? * u)?;
        self.down[expert_id].forward(&hidden)
    }

    fn expert_weight_bytes(&self) -> usize {
        self.weight_bytes_per_expert
    }
}

/// Resident hot-expert evaluator over stacked tensors on the target device (`gate`, `up`, `down`).
pub struct TensorHotExpertEvaluator {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    act: Activation,
    swiglu_limit: Option<f32>,
}

impl TensorHotExpertEvaluator {
    pub fn new(
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        act: Activation,
        swiglu_limit: Option<f32>,
    ) -> Self {
        Self {
            gate,
            up,
            down,
            act,
            swiglu_limit,
        }
    }
}

impl HotExpertEvaluator for TensorHotExpertEvaluator {
    fn forward_hot(&self, xs_flat: &Tensor, plan: &HybridDispatchPlan) -> Result<Tensor> {
        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let dev = xs_flat.device();
        let out_dtype = xs_flat.dtype();
        let mut acc = Tensor::zeros((num_tokens, hidden_dim), DType::F32, dev)?;
        if plan.hot_gpu_assignments.is_empty() {
            return acc.to_dtype(out_dtype);
        }

        // Group hot assignments by expert_id for batched GEMM on the target device.
        let mut by_expert: std::collections::BTreeMap<usize, Vec<TokenAssignment>> =
            std::collections::BTreeMap::new();
        for a in &plan.hot_gpu_assignments {
            by_expert.entry(a.expert_id).or_default().push(TokenAssignment {
                token_idx: a.token_idx,
                weight: a.weight,
            });
        }

        let xs_f32 = xs_flat.to_dtype(DType::F32)?;
        for (expert_id, group) in by_expert {
            #[allow(clippy::cast_possible_truncation)]
            let tok_u32: Vec<u32> = group.iter().map(|a| a.token_idx as u32).collect();
            let weights_f32: Vec<f32> = group.iter().map(|a| a.weight).collect();
            let tok_idx = Tensor::from_vec(tok_u32, (group.len(),), dev)?;
            let w_col = Tensor::from_vec(weights_f32, (group.len(), 1), dev)?;

            let x_e = xs_f32.index_select(&tok_idx, 0)?;
            let w_gate = self.gate.i(expert_id)?.to_dtype(DType::F32)?;
            let w_up = self.up.i(expert_id)?.to_dtype(DType::F32)?;
            let w_down = self.down.i(expert_id)?.to_dtype(DType::F32)?;

            let g = x_e.matmul(&w_gate.t()?)?;
            let u = x_e.matmul(&w_up.t()?)?;
            let (g, u) = crate::ops::swiglu_clamp(&g, &u, self.swiglu_limit)?;
            let y = (g.apply(&self.act)? * u)?.matmul(&w_down.t()?)?;
            let y_weighted = y.broadcast_mul(&w_col)?;
            acc = acc.index_add(&tok_idx, &y_weighted, 0)?;
        }

        if acc.dtype() == out_dtype {
            Ok(acc)
        } else {
            acc.to_dtype(out_dtype)
        }
    }
}

/// Resident GGUF hot-expert evaluator over VRAM-resident `QMatMul` banks.
///
/// Compacts only the `plan.hot_gpu_assignments` into a `[n_hot, 1, H]` batch so the GPU kernel
/// **never** indexes a cold expert ID (preventing any accidental VRAM miss or PCIe upload).
pub struct GgufHotExpertEvaluator<'a> {
    gate: &'a QMatMul,
    up: &'a QMatMul,
    down: &'a QMatMul,
    act: Activation,
    swiglu_limit: Option<f32>,
}

impl<'a> GgufHotExpertEvaluator<'a> {
    pub fn new(
        gate: &'a QMatMul,
        up: &'a QMatMul,
        down: &'a QMatMul,
        act: Activation,
        swiglu_limit: Option<f32>,
    ) -> Self {
        Self {
            gate,
            up,
            down,
            act,
            swiglu_limit,
        }
    }
}

impl HotExpertEvaluator for GgufHotExpertEvaluator<'_> {
    fn forward_hot(&self, xs_flat: &Tensor, plan: &HybridDispatchPlan) -> Result<Tensor> {
        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let dev = xs_flat.device();
        let out_dtype = xs_flat.dtype();
        let n_hot = plan.hot_gpu_assignments.len();
        if n_hot == 0 {
            return Tensor::zeros((num_tokens, hidden_dim), out_dtype, dev);
        }

        #[allow(clippy::cast_possible_truncation)]
        let tok_u32: Vec<u32> = plan
            .hot_gpu_assignments
            .iter()
            .map(|a| a.token_idx as u32)
            .collect();
        #[allow(clippy::cast_possible_truncation)]
        let exp_u32: Vec<u32> = plan
            .hot_gpu_assignments
            .iter()
            .map(|a| a.expert_id as u32)
            .collect();
        let weights_f32: Vec<f32> = plan.hot_gpu_assignments.iter().map(|a| a.weight).collect();

        let tok_idx = Tensor::from_vec(tok_u32, (n_hot,), dev)?;
        let exp_ids = Tensor::from_vec(exp_u32, (n_hot, 1), dev)?;
        let w_col = Tensor::from_vec(weights_f32, (n_hot, 1), dev)?;

        let x_hot = xs_flat.index_select(&tok_idx, 0)?.reshape((n_hot, 1, hidden_dim))?;
        let act_out = if self.swiglu_limit.is_none() && matches!(self.act, Activation::Silu) {
            hanzo_ml::quantized::moe_gate_up_silu(&x_hot, &exp_ids, self.gate, self.up)?
        } else {
            let g = self.gate.indexed_moe_forward(&x_hot, &exp_ids)?;
            let u = self.up.indexed_moe_forward(&x_hot, &exp_ids)?;
            let (g, u) = crate::ops::swiglu_clamp(&g, &u, self.swiglu_limit)?;
            (g.apply(&self.act)? * u)?
        };
        let y_hot = self
            .down
            .indexed_moe_forward(&act_out, &exp_ids)?
            .squeeze(1)?
            .to_dtype(DType::F32)?;
        let y_weighted = y_hot.broadcast_mul(&w_col)?;

        let acc = Tensor::zeros((num_tokens, hidden_dim), DType::F32, dev)?;
        let acc = acc.index_add(&tok_idx, &y_weighted, 0)?;
        if acc.dtype() == out_dtype {
            Ok(acc)
        } else {
            acc.to_dtype(out_dtype)
        }
    }
}

/// Hybrid GPU-Hot / CPU-Cold Split MoE planner & executor with DFlash batched deduplication.
#[derive(Clone, Debug)]
pub struct HybridExpertDispatch {
    hot_set: HotExpertSet,
    act: Activation,
    swiglu_limit: Option<f32>,
}

impl HybridExpertDispatch {
    pub fn new(hot_set: HotExpertSet, act: Activation, swiglu_limit: Option<f32>) -> Self {
        Self {
            hot_set,
            act,
            swiglu_limit,
        }
    }

    pub fn hot_set(&self) -> &HotExpertSet {
        &self.hot_set
    }

    pub fn hot_set_mut(&mut self) -> &mut HotExpertSet {
        &mut self.hot_set
    }

    /// Partition `[num_tokens, topk]` routing indices into VRAM-hot assignments and
    /// cross-token deduplicated CPU-cold expert groups (sorted by `expert_id`).
    ///
    /// Fails closed if `topk_ids` / `topk_weights` lengths do not equal `num_tokens * topk`
    /// or if any `expert_id >= self.hot_set.num_experts()`.
    pub fn plan(
        &self,
        topk_ids: &[u32],
        topk_weights: &[f32],
        num_tokens: usize,
        topk: usize,
    ) -> Result<HybridDispatchPlan> {
        let total = num_tokens.checked_mul(topk).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "HybridExpertDispatch: num_tokens={num_tokens} * topk={topk} overflow"
            ))
        })?;
        if topk_ids.len() != total || topk_weights.len() != total {
            hanzo_ml::bail!(
                "HybridExpertDispatch: routing length mismatch: expected {total} ({num_tokens}x{topk}), got topk_ids={} topk_weights={}",
                topk_ids.len(),
                topk_weights.len()
            );
        }

        let num_experts = self.hot_set.num_experts();
        let mut hot_gpu_assignments = Vec::with_capacity(total);
        // Direct O(1) slot table indexed by expert_id (zero hashing, exact ascending order).
        let mut cold_buckets: Vec<Vec<TokenAssignment>> = vec![Vec::new(); num_experts];
        let mut cold_token_mask = vec![false; num_tokens];
        let mut raw_cold_assignments = 0usize;

        for token_idx in 0..num_tokens {
            let base = token_idx * topk;
            for slot_idx in 0..topk {
                let expert_id = topk_ids[base + slot_idx] as usize;
                if expert_id >= num_experts {
                    hanzo_ml::bail!(
                        "HybridExpertDispatch: expert_id {expert_id} out of bounds for num_experts={num_experts} (token={token_idx}, slot={slot_idx})"
                    );
                }
                let weight = topk_weights[base + slot_idx];
                if self.hot_set.is_hot(expert_id) {
                    hot_gpu_assignments.push(HotExpertAssignment {
                        token_idx,
                        slot_idx,
                        expert_id,
                        weight,
                    });
                } else {
                    raw_cold_assignments += 1;
                    cold_token_mask[token_idx] = true;
                    cold_buckets[expert_id].push(TokenAssignment { token_idx, weight });
                }
            }
        }

        let mut cold_cpu_groups = Vec::new();
        for (expert_id, assignments) in cold_buckets.into_iter().enumerate() {
            if !assignments.is_empty() {
                cold_cpu_groups.push(ColdExpertGroup {
                    expert_id,
                    assignments,
                });
            }
        }

        let cold_token_indices: Vec<usize> = cold_token_mask
            .into_iter()
            .enumerate()
            .filter_map(|(i, touched)| touched.then_some(i))
            .collect();
        let unique_cold_experts = cold_cpu_groups.len();

        Ok(HybridDispatchPlan {
            num_tokens,
            topk,
            hot_gpu_assignments,
            cold_cpu_groups,
            cold_token_indices,
            raw_cold_assignments,
            unique_cold_experts,
        })
    }

    /// Execute hybrid GPU-hot / CPU-cold split MoE over `xs_flat: [num_tokens, hidden_dim]`,
    /// `topk_ids: [num_tokens, topk]`, and `topk_weights: [num_tokens, topk]`.
    ///
    /// - Hot experts run on `xs_flat.device()` via `hot_eval`.
    /// - Cold experts are deduplicated across the entire batch (`seq_len = K` for DFlash),
    ///   evaluated in parallel on CPU via `rayon` using `cold_bank` (zero PCIe weight upload),
    ///   deterministically reduced in `F32`, and only the compact `[num_tokens, hidden_dim]`
    ///   output delta is transferred back to `xs_flat.device()` and added to `hot_out`.
    pub fn forward<H, C>(
        &self,
        xs_flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        hot_eval: &H,
        cold_bank: &C,
    ) -> Result<(Tensor, HybridDispatchPlan)>
    where
        H: HotExpertEvaluator + Sync,
        C: ColdExpertBank,
    {
        let (num_tokens, hidden_dim) = xs_flat.dims2()?;
        let (id_tokens, topk) = topk_ids.dims2()?;
        if id_tokens != num_tokens {
            hanzo_ml::bail!(
                "HybridExpertDispatch token mismatch: xs has {num_tokens}, topk_ids has {id_tokens}"
            );
        }
        let (w_tokens, w_topk) = topk_weights.dims2()?;
        if w_tokens != num_tokens || w_topk != topk {
            hanzo_ml::bail!(
                "HybridExpertDispatch topk_weights shape mismatch: expected ({num_tokens}, {topk}), got ({w_tokens}, {w_topk})"
            );
        }

        let ids_host = topk_ids
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let weights_host = topk_weights
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let plan = self.plan(&ids_host, &weights_host, num_tokens, topk)?;
        let out = self.execute_plan(xs_flat, &plan, hot_eval, cold_bank, hidden_dim)?;
        Ok((out, plan))
    }

    fn execute_plan<H, C>(
        &self,
        xs_flat: &Tensor,
        plan: &HybridDispatchPlan,
        hot_eval: &H,
        cold_bank: &C,
        hidden_dim: usize,
    ) -> Result<Tensor>
    where
        H: HotExpertEvaluator + Sync,
        C: ColdExpertBank,
    {
        let out_dtype = xs_flat.dtype();
        let dev = xs_flat.device();
        let elem_bytes = out_dtype.size_in_bytes();

        // Fast path: 100% VRAM hit — zero CPU work and zero PCIe activation transfers.
        if plan.cold_cpu_groups.is_empty() {
            record_telemetry(plan, hidden_dim, elem_bytes, cold_bank.expert_weight_bytes());
            return hot_eval.forward_hot(xs_flat, plan);
        }

        // Compact D2H copy of ONLY the token rows that touch at least one cold expert.
        #[allow(clippy::cast_possible_truncation)]
        let cold_tok_u32: Vec<u32> = plan.cold_token_indices.iter().map(|&t| t as u32).collect();
        let xs_cold_cpu = if plan.cold_token_indices.len() == plan.num_tokens {
            xs_flat.to_device(&Device::Cpu)?.to_dtype(DType::F32)?
        } else {
            let idx_dev = Tensor::from_vec(cold_tok_u32.clone(), (cold_tok_u32.len(),), dev)?;
            xs_flat
                .index_select(&idx_dev, 0)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
        };

        // Map global token_idx -> row index inside `xs_cold_cpu`.
        let mut tok_to_compact = vec![usize::MAX; plan.num_tokens];
        for (compact_row, &tok_idx) in plan.cold_token_indices.iter().enumerate() {
            tok_to_compact[tok_idx] = compact_row;
        }

        let act = self.act;
        let swiglu_limit = self.swiglu_limit;

        // Overlap GPU hot-expert execution with parallel CPU cold-expert execution via rayon::join.
        let (hot_res, cold_res): (Result<Option<Tensor>>, Result<Vec<(&[TokenAssignment], Vec<f32>)>>) =
            rayon::join(
                || {
                    if plan.hot_gpu_assignments.is_empty() {
                        Ok(None)
                    } else {
                        hot_eval.forward_hot(xs_flat, plan).map(Some)
                    }
                },
                || {
                    plan.cold_cpu_groups
                        .par_iter()
                        .map(|group| {
                            let m = group.assignments.len();
                            #[allow(clippy::cast_possible_truncation)]
                            let rows: Vec<u32> = group
                                .assignments
                                .iter()
                                .map(|a| tok_to_compact[a.token_idx] as u32)
                                .collect();
                            let row_idx = Tensor::from_vec(rows, (m,), &Device::Cpu)?;
                            let x_batch = xs_cold_cpu.index_select(&row_idx, 0)?;
                            // Single batched [m, H] forward for this deduplicated cold expert!
                            let y_batch = cold_bank
                                .forward_expert_batch(group.expert_id, &x_batch, act, swiglu_limit)?
                                .to_dtype(DType::F32)?
                                .contiguous()?;
                            let y_flat = y_batch.flatten_all()?.to_vec1::<f32>()?;
                            Ok((group.assignments.as_slice(), y_flat))
                        })
                        .collect()
                },
            );

        let hot_opt = hot_res?;
        let cold_outputs = cold_res?;

        // Deterministic F32 scatter-add in ascending expert_id order over compact cold rows.
        let num_cold_tokens = plan.cold_token_indices.len();
        let mut cold_acc = vec![0.0f32; num_cold_tokens * hidden_dim];
        for (assignments, y_flat) in cold_outputs {
            for (local_row, assign) in assignments.iter().enumerate() {
                let compact_tok = tok_to_compact[assign.token_idx];
                let dst = &mut cold_acc[compact_tok * hidden_dim..(compact_tok + 1) * hidden_dim];
                let src = &y_flat[local_row * hidden_dim..(local_row + 1) * hidden_dim];
                let w = assign.weight;
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += w * s;
                }
            }
        }

        // H2D upload of ONLY the compact `[num_cold_tokens, hidden_dim]` output vector (e.g. 4 KB/tok).
        let cold_compact_dev = Tensor::from_vec(cold_acc, (num_cold_tokens, hidden_dim), &Device::Cpu)?
            .to_dtype(out_dtype)?
            .to_device(dev)?;

        let cold_full_dev = if num_cold_tokens == plan.num_tokens {
            cold_compact_dev
        } else {
            let idx_dev = Tensor::from_vec(cold_tok_u32, (num_cold_tokens,), dev)?;
            Tensor::zeros((plan.num_tokens, hidden_dim), out_dtype, dev)?
                .index_add(&idx_dev, &cold_compact_dev, 0)?
        };

        record_telemetry(plan, hidden_dim, elem_bytes, cold_bank.expert_weight_bytes());

        match hot_opt {
            Some(hot_out) => hot_out.broadcast_add(&cold_full_dev),
            None => Ok(cold_full_dev),
        }
    }
}

/// Optional per-layer attachment wired into `FusedMoe` (`quantized_qwen3_5_moe.rs`) so GGUF MoE
/// layers automatically split hot-VRAM / cold-CPU experts when `--hybrid-cold-cpu` is enabled.
pub struct HybridColdGgufAttachment {
    pub dispatch: HybridExpertDispatch,
    pub cold_bank: Arc<GgufCpuExpertBank>,
}

impl HybridColdGgufAttachment {
    pub fn new(dispatch: HybridExpertDispatch, cold_bank: Arc<GgufCpuExpertBank>) -> Self {
        Self {
            dispatch,
            cold_bank,
        }
    }

    /// Run split GPU-hot / CPU-cold execution against the layer's GGUF `QMatMul` banks.
    pub fn forward_gguf(
        &self,
        xs_flat: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        gate: &QMatMul,
        up: &QMatMul,
        down: &QMatMul,
    ) -> Result<(Tensor, HybridDispatchPlan)> {
        let hot_eval = GgufHotExpertEvaluator::new(
            gate,
            up,
            down,
            self.dispatch.act,
            self.dispatch.swiglu_limit,
        );
        self.dispatch
            .forward(xs_flat, ids, weights, &hot_eval, self.cold_bank.as_ref())
    }
}

fn record_telemetry(
    plan: &HybridDispatchPlan,
    hidden_dim: usize,
    elem_bytes: usize,
    expert_weight_bytes: usize,
) {
    TELEM_BATCHES.fetch_add(1, Ordering::Relaxed);
    TELEM_TOTAL_TOKENS.fetch_add(plan.num_tokens as u64, Ordering::Relaxed);
    TELEM_HOT_ASSIGNMENTS.fetch_add(plan.hot_gpu_assignments.len() as u64, Ordering::Relaxed);
    TELEM_RAW_COLD_ASSIGNMENTS.fetch_add(plan.raw_cold_assignments as u64, Ordering::Relaxed);
    TELEM_UNIQUE_COLD_FETCHES.fetch_add(plan.unique_cold_experts as u64, Ordering::Relaxed);
    TELEM_PCIE_WEIGHT_BYTES_AVOIDED.fetch_add(
        plan.pcie_transfer_bytes_weight_upload(expert_weight_bytes) as u64,
        Ordering::Relaxed,
    );
    TELEM_PCIE_ACT_BYTES_TRANSFERRED.fetch_add(
        plan.pcie_transfer_bytes_hybrid(hidden_dim, elem_bytes) as u64,
        Ordering::Relaxed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::quantized::GgmlDType;
    use hanzo_ml::D;
    use std::sync::atomic::AtomicUsize;

    /// Deterministic pseudo-random f32 generator (xorshift64*) so tests need zero RNG crates.
    fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed | 1;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let unit = ((bits >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((unit * 2.0 - 1.0) * scale);
        }
        out
    }

    /// Reference all-resident token-by-token MoE computation (ground truth).
    fn reference_all_resident_moe(
        xs_flat: &Tensor,
        topk_ids: &[u32],
        topk_weights: &[f32],
        num_tokens: usize,
        topk: usize,
        gate: &Tensor,
        up: &Tensor,
        down: &Tensor,
        act: Activation,
    ) -> Result<Tensor> {
        let (_, hidden_dim) = xs_flat.dims2()?;
        let xs_f32 = xs_flat.to_dtype(DType::F32)?;
        let mut out_rows = Vec::with_capacity(num_tokens);
        for t in 0..num_tokens {
            let x_t = xs_f32.i(t)?.unsqueeze(0)?;
            let mut acc = Tensor::zeros((1, hidden_dim), DType::F32, &Device::Cpu)?;
            for s in 0..topk {
                let e = topk_ids[t * topk + s] as usize;
                let w = topk_weights[t * topk + s];
                let wg = gate.i(e)?.to_dtype(DType::F32)?;
                let wu = up.i(e)?.to_dtype(DType::F32)?;
                let wd = down.i(e)?.to_dtype(DType::F32)?;
                let g = x_t.matmul(&wg.t()?)?;
                let u = x_t.matmul(&wu.t()?)?;
                let y = (g.apply(&act)? * u)?.matmul(&wd.t()?)?;
                acc = (acc + (y * f64::from(w))?)?;
            }
            out_rows.push(acc);
        }
        Tensor::cat(&out_rows, 0)
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let diff = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        Ok(diff)
    }

    struct CountingColdBank<B> {
        inner: B,
        fetch_calls: AtomicUsize,
        total_rows_processed: AtomicUsize,
    }

    impl<B: ColdExpertBank> CountingColdBank<B> {
        fn new(inner: B) -> Self {
            Self {
                inner,
                fetch_calls: AtomicUsize::new(0),
                total_rows_processed: AtomicUsize::new(0),
            }
        }

        fn fetches(&self) -> usize {
            self.fetch_calls.load(Ordering::Relaxed)
        }

        fn rows(&self) -> usize {
            self.total_rows_processed.load(Ordering::Relaxed)
        }
    }

    impl<B: ColdExpertBank> ColdExpertBank for CountingColdBank<B> {
        fn forward_expert_batch(
            &self,
            expert_id: usize,
            x_cpu: &Tensor,
            act: Activation,
            swiglu_limit: Option<f32>,
        ) -> Result<Tensor> {
            self.fetch_calls.fetch_add(1, Ordering::Relaxed);
            self.total_rows_processed
                .fetch_add(x_cpu.dim(0)?, Ordering::Relaxed);
            self.inner
                .forward_expert_batch(expert_id, x_cpu, act, swiglu_limit)
        }

        fn expert_weight_bytes(&self) -> usize {
            self.inner.expert_weight_bytes()
        }
    }

    /// Guarding hot evaluator that panics if any cold expert ID ever reaches the GPU hot path.
    struct GuardedHotEvaluator {
        inner: TensorHotExpertEvaluator,
        hot_set: HotExpertSet,
        hot_calls: AtomicUsize,
    }

    impl HotExpertEvaluator for GuardedHotEvaluator {
        fn forward_hot(&self, xs_flat: &Tensor, plan: &HybridDispatchPlan) -> Result<Tensor> {
            self.hot_calls.fetch_add(1, Ordering::Relaxed);
            for a in &plan.hot_gpu_assignments {
                assert!(
                    self.hot_set.is_hot(a.expert_id),
                    "cold expert {} leaked into GPU hot evaluator!",
                    a.expert_id
                );
            }
            self.inner.forward_hot(xs_flat, plan)
        }
    }

    #[test]
    fn hybrid_split_parity_256_and_512_experts() -> Result<()> {
        for &(num_experts, hot_count, num_tokens) in &[(256usize, 64usize, 4usize), (512, 64, 6)] {
            let hidden = 32usize;
            let inter = 16usize;
            let topk = 8usize;

            let gate = Tensor::from_vec(
                det_f32_vec(num_experts * inter * hidden, 11 + num_experts as u64, 0.25),
                (num_experts, inter, hidden),
                &Device::Cpu,
            )?;
            let up = Tensor::from_vec(
                det_f32_vec(num_experts * inter * hidden, 23 + num_experts as u64, 0.25),
                (num_experts, inter, hidden),
                &Device::Cpu,
            )?;
            let down = Tensor::from_vec(
                det_f32_vec(num_experts * hidden * inter, 37 + num_experts as u64, 0.25),
                (num_experts, hidden, inter),
                &Device::Cpu,
            )?;
            let xs_flat = Tensor::from_vec(
                det_f32_vec(num_tokens * hidden, 53 + num_experts as u64, 0.8),
                (num_tokens, hidden),
                &Device::Cpu,
            )?;

            // Deterministic routing hitting BOTH hot (< hot_count) and cold (>= hot_count) experts.
            let mut ids_vec = Vec::with_capacity(num_tokens * topk);
            let mut w_vec = Vec::with_capacity(num_tokens * topk);
            for t in 0..num_tokens {
                let mut sum = 0.0f32;
                let mut row_w = Vec::with_capacity(topk);
                for s in 0..topk {
                    let e = if s < 3 {
                        (t * 7 + s * 11) % hot_count
                    } else {
                        hot_count + ((t * 13 + s * 19) % (num_experts - hot_count))
                    };
                    #[allow(clippy::cast_possible_truncation)]
                    ids_vec.push(e as u32);
                    let w = 0.1 + 0.05 * ((s + t) % 5) as f32;
                    row_w.push(w);
                    sum += w;
                }
                for w in row_w {
                    w_vec.push(w / sum);
                }
            }

            let topk_ids = Tensor::from_vec(ids_vec.clone(), (num_tokens, topk), &Device::Cpu)?;
            let topk_weights =
                Tensor::from_vec(w_vec.clone(), (num_tokens, topk), &Device::Cpu)?;

            let hot_set = HotExpertSet::from_resident_ids(num_experts, 0..hot_count);
            let dispatch = HybridExpertDispatch::new(hot_set.clone(), Activation::Silu, None);
            let hot_eval = GuardedHotEvaluator {
                inner: TensorHotExpertEvaluator::new(
                    gate.clone(),
                    up.clone(),
                    down.clone(),
                    Activation::Silu,
                    None,
                ),
                hot_set,
                hot_calls: AtomicUsize::new(0),
            };
            let cold_bank = CountingColdBank::new(CpuTensorExpertBank::new(
                gate.clone(),
                up.clone(),
                down.clone(),
            )?);

            let (hybrid_out, plan) =
                dispatch.forward(&xs_flat, &topk_ids, &topk_weights, &hot_eval, &cold_bank)?;
            let ref_out = reference_all_resident_moe(
                &xs_flat,
                &ids_vec,
                &w_vec,
                num_tokens,
                topk,
                &gate,
                &up,
                &down,
                Activation::Silu,
            )?;

            let err = max_abs_diff(&hybrid_out, &ref_out)?;
            assert!(
                err < 1e-4,
                "E={num_experts} hybrid vs all-resident parity failed: max_abs_diff={err}"
            );
            assert!(
                !plan.hot_gpu_assignments.is_empty() && !plan.cold_cpu_groups.is_empty(),
                "expected non-trivial hot/cold split for E={num_experts}"
            );
            assert_eq!(cold_bank.fetches(), plan.unique_cold_experts);
            assert_eq!(cold_bank.rows(), plan.raw_cold_assignments);
        }
        Ok(())
    }

    #[test]
    fn dflash_batched_cold_dedup_fetch_reduction_and_parity() -> Result<()> {
        // DFlash speculative verification batch: K=6 draft tokens, 256 experts, top-8 routing,
        // realistic temporal locality where consecutive draft tokens share overlapping cold experts.
        let num_experts = 256usize;
        let hot_count = 32usize;
        let k_draft = 6usize;
        let topk = 8usize;
        let hidden = 32usize;
        let inter = 16usize;

        let gate = Tensor::from_vec(
            det_f32_vec(num_experts * inter * hidden, 101, 0.25),
            (num_experts, inter, hidden),
            &Device::Cpu,
        )?;
        let up = Tensor::from_vec(
            det_f32_vec(num_experts * inter * hidden, 202, 0.25),
            (num_experts, inter, hidden),
            &Device::Cpu,
        )?;
        let down = Tensor::from_vec(
            det_f32_vec(num_experts * hidden * inter, 303, 0.25),
            (num_experts, hidden, inter),
            &Device::Cpu,
        )?;
        let xs_batch = Tensor::from_vec(
            det_f32_vec(k_draft * hidden, 404, 0.9),
            (k_draft, hidden),
            &Device::Cpu,
        )?;

        // Each draft token selects 2 distinct hot experts (<32) + 6 distinct cold experts from a
        // locally clustered pool of 10 cold experts -> 36 raw cold fetches unbatched, 10 unique
        // cold fetches batched (exact 3.60x DFlash fetch reduction).
        let cold_pool: [u32; 10] = [40, 57, 73, 98, 112, 145, 177, 199, 221, 248];
        let mut ids_vec = Vec::with_capacity(k_draft * topk);
        let mut w_vec = Vec::with_capacity(k_draft * topk);
        for t in 0..k_draft {
            // Sliding window of 6 distinct cold experts over the 10-expert local cluster.
            let row_ids = [
                (t % 8) as u32,
                (16 + (t % 8)) as u32,
                cold_pool[0],
                cold_pool[1],
                cold_pool[2 + (t % 8)],
                cold_pool[2 + ((t + 1) % 8)],
                cold_pool[2 + ((t + 2) % 8)],
                cold_pool[2 + ((t + 3) % 8)],
            ];
            let mut sum = 0.0f32;
            let mut rw = [0.0f32; 8];
            for (s, &id) in row_ids.iter().enumerate() {
                ids_vec.push(id);
                rw[s] = 0.15 + 0.03 * ((t + s) % 4) as f32;
                sum += rw[s];
            }
            for w in rw {
                w_vec.push(w / sum);
            }
        }

        let topk_ids = Tensor::from_vec(ids_vec.clone(), (k_draft, topk), &Device::Cpu)?;
        let topk_weights = Tensor::from_vec(w_vec.clone(), (k_draft, topk), &Device::Cpu)?;

        let hot_set = HotExpertSet::from_resident_ids(num_experts, 0..hot_count);
        let dispatch = HybridExpertDispatch::new(hot_set.clone(), Activation::Silu, None);
        let hot_eval = TensorHotExpertEvaluator::new(
            gate.clone(),
            up.clone(),
            down.clone(),
            Activation::Silu,
            None,
        );
        let batched_cold = CountingColdBank::new(CpuTensorExpertBank::new(
            gate.clone(),
            up.clone(),
            down.clone(),
        )?);

        // 1. Batched DFlash K=6 forward
        let (batched_out, plan) =
            dispatch.forward(&xs_batch, &topk_ids, &topk_weights, &hot_eval, &batched_cold)?;

        // Verify strict deduplication: fetches == unique_cold_experts <= 10 << 36 raw assignments.
        assert_eq!(plan.raw_cold_assignments, 36);
        assert!(
            plan.unique_cold_experts <= 10,
            "expected <= 10 unique cold experts, got {}",
            plan.unique_cold_experts
        );
        assert_eq!(
            batched_cold.fetches(),
            plan.unique_cold_experts,
            "each unique cold expert must be fetched AT MOST ONCE per DFlash batch"
        );
        let fetch_reduction = plan.cold_fetch_reduction_ratio();
        assert!(
            fetch_reduction >= 3.5,
            "expected >= 3.5x DFlash cold-expert fetch reduction, got {fetch_reduction:.2}x"
        );

        // 2. Compare against unbatched token-by-token (seq_len = 1 x 6 calls)
        let unbatched_cold = CountingColdBank::new(CpuTensorExpertBank::new(
            gate.clone(),
            up.clone(),
            down.clone(),
        )?);
        let mut unbatched_rows = Vec::with_capacity(k_draft);
        for t in 0..k_draft {
            let x_t = xs_batch.i(t)?.unsqueeze(0)?;
            let ids_t = topk_ids.i(t)?.unsqueeze(0)?;
            let w_t = topk_weights.i(t)?.unsqueeze(0)?;
            let (y_t, _) = dispatch.forward(&x_t, &ids_t, &w_t, &hot_eval, &unbatched_cold)?;
            unbatched_rows.push(y_t);
        }
        let unbatched_out = Tensor::cat(&unbatched_rows, 0)?;

        assert_eq!(
            unbatched_cold.fetches(),
            36,
            "unbatched token-by-token execution performs all 36 cold fetches"
        );
        let err = max_abs_diff(&batched_out, &unbatched_out)?;
        assert!(
            err < 1e-4,
            "DFlash batched vs unbatched parity failed: max_abs_diff={err}"
        );

        // 3. Verify Zen 7/8 PCIe bandwidth savings math (H=2048 BF16: 4 KB/tok vs 220 KB/expert):
        let single_tok_plan = dispatch.plan(&ids_vec[0..topk], &w_vec[0..topk], 1, topk)?;
        // 1 token with 6 cold experts: D2H+H2D = 8 KB vs 6 * 220 KB = 1320 KB -> 165x PCIe savings!
        let pcie_ratio_1tok = single_tok_plan.pcie_bandwidth_reduction_ratio(2048, 2, 220 * 1024);
        assert!(
            pcie_ratio_1tok >= 55.0,
            "expected >= 55x PCIe bandwidth reduction, got {pcie_ratio_1tok:.1}x"
        );
        // Single-expert baseline: 1 cold expert (220 KB) vs 4 KB output (8 KB round-trip) = 27.5x–55x.
        let one_cold_plan = dispatch.plan(&[40], &[1.0], 1, 1)?;
        assert_eq!(one_cold_plan.pcie_transfer_bytes_hybrid(2048, 2), 8 * 1024);
        assert_eq!(
            one_cold_plan.pcie_transfer_bytes_weight_upload(220 * 1024),
            220 * 1024
        );
        Ok(())
    }

    #[test]
    fn gguf_cpu_cold_bank_parity_and_dedup() -> Result<()> {
        // Real quantized Q8_0 GGUF stacked expert banks ([E=16, I=32, H=32]).
        let num_experts = 16usize;
        let hot_count = 6usize;
        let hidden = 32usize;
        let inter = 32usize;
        let k_draft = 6usize;
        let topk = 4usize;

        let gate_f32 = Tensor::from_vec(
            det_f32_vec(num_experts * inter * hidden, 701, 0.2),
            (num_experts, inter, hidden),
            &Device::Cpu,
        )?;
        let up_f32 = Tensor::from_vec(
            det_f32_vec(num_experts * inter * hidden, 702, 0.2),
            (num_experts, inter, hidden),
            &Device::Cpu,
        )?;
        let down_f32 = Tensor::from_vec(
            det_f32_vec(num_experts * hidden * inter, 703, 0.2),
            (num_experts, hidden, inter),
            &Device::Cpu,
        )?;

        let gate_qt = Arc::new(QTensor::quantize(&gate_f32, GgmlDType::Q8_0)?);
        let up_qt = Arc::new(QTensor::quantize(&up_f32, GgmlDType::Q8_0)?);
        let down_qt = Arc::new(QTensor::quantize(&down_f32, GgmlDType::Q8_0)?);

        let gate_qm = QMatMul::QTensor(Arc::clone(&gate_qt));
        let up_qm = QMatMul::QTensor(Arc::clone(&up_qt));
        let down_qm = QMatMul::QTensor(Arc::clone(&down_qt));

        let xs_flat = Tensor::from_vec(
            det_f32_vec(k_draft * hidden, 704, 0.7),
            (k_draft, hidden),
            &Device::Cpu,
        )?;
        let ids_vec: Vec<u32> = vec![
            0, 2, 8, 10, // tok 0
            1, 3, 8, 11, // tok 1
            2, 4, 8, 10, // tok 2
            0, 5, 9, 11, // tok 3
            1, 2, 8, 9, // tok 4
            3, 4, 10, 11, // tok 5
        ];
        let w_vec = vec![0.25f32; k_draft * topk];
        let topk_ids = Tensor::from_vec(ids_vec, (k_draft, topk), &Device::Cpu)?;
        let topk_weights = Tensor::from_vec(w_vec, (k_draft, topk), &Device::Cpu)?;

        // Ground truth: all-resident GGUF indexed_moe_forward
        let xs_e = xs_flat.reshape((k_draft, 1, hidden))?;
        let g_ref = gate_qm.indexed_moe_forward(&xs_e, &topk_ids)?;
        let u_ref = up_qm.indexed_moe_forward(&xs_e, &topk_ids)?;
        let act_ref = (g_ref.apply(&Activation::Silu)? * u_ref)?;
        let y_ref = down_qm
            .indexed_moe_forward(&act_ref, &topk_ids)?
            .broadcast_mul(&topk_weights.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?;

        // Hybrid split: 6 hot experts + 10 cold experts (only 4 unique cold experts hit: 8, 9, 10, 11)
        let hot_set = HotExpertSet::from_resident_ids(num_experts, 0..hot_count);
        let dispatch = HybridExpertDispatch::new(hot_set, Activation::Silu, None);
        let cold_bank = Arc::new(GgufCpuExpertBank::from_qtensors(gate_qt, up_qt, down_qt)?);
        let attachment = HybridColdGgufAttachment::new(dispatch, cold_bank);

        let (hybrid_out, plan) = attachment.forward_gguf(
            &xs_flat,
            &topk_ids,
            &topk_weights,
            &gate_qm,
            &up_qm,
            &down_qm,
        )?;

        assert_eq!(plan.raw_cold_assignments, 12);
        assert_eq!(plan.unique_cold_experts, 4);
        assert!((plan.cold_fetch_reduction_ratio() - 3.0).abs() < 1e-6);

        let err = max_abs_diff(&hybrid_out, &y_ref)?;
        assert!(
            err < 1e-4,
            "GGUF Q8_0 hybrid split parity failed: max_abs_diff={err}"
        );
        Ok(())
    }

    #[test]
    fn all_hot_fast_path_and_all_cold_edge_cases() -> Result<()> {
        let num_experts = 16usize;
        let hidden = 16usize;
        let inter = 8usize;
        let num_tokens = 3usize;
        let topk = 4usize;

        let gate = Tensor::from_vec(
            det_f32_vec(num_experts * inter * hidden, 901, 0.2),
            (num_experts, inter, hidden),
            &Device::Cpu,
        )?;
        let up = Tensor::from_vec(
            det_f32_vec(num_experts * inter * hidden, 902, 0.2),
            (num_experts, inter, hidden),
            &Device::Cpu,
        )?;
        let down = Tensor::from_vec(
            det_f32_vec(num_experts * hidden * inter, 903, 0.2),
            (num_experts, hidden, inter),
            &Device::Cpu,
        )?;
        let xs_flat = Tensor::from_vec(
            det_f32_vec(num_tokens * hidden, 904, 0.6),
            (num_tokens, hidden),
            &Device::Cpu,
        )?;
        let ids_vec: Vec<u32> = vec![0, 1, 2, 3, 1, 2, 4, 5, 0, 2, 4, 6];
        let w_vec = vec![0.25f32; num_tokens * topk];
        let topk_ids = Tensor::from_vec(ids_vec.clone(), (num_tokens, topk), &Device::Cpu)?;
        let topk_weights = Tensor::from_vec(w_vec.clone(), (num_tokens, topk), &Device::Cpu)?;

        let ref_out = reference_all_resident_moe(
            &xs_flat,
            &ids_vec,
            &w_vec,
            num_tokens,
            topk,
            &gate,
            &up,
            &down,
            Activation::Silu,
        )?;

        // Case 1: 100% VRAM hit -> cold bank must NEVER be invoked.
        let all_hot = HotExpertSet::from_resident_ids(num_experts, 0..num_experts);
        let d_hot = HybridExpertDispatch::new(all_hot, Activation::Silu, None);
        let hot_eval = TensorHotExpertEvaluator::new(
            gate.clone(),
            up.clone(),
            down.clone(),
            Activation::Silu,
            None,
        );
        let cold_counting = CountingColdBank::new(CpuTensorExpertBank::new(
            gate.clone(),
            up.clone(),
            down.clone(),
        )?);
        let (out_hot, plan_hot) =
            d_hot.forward(&xs_flat, &topk_ids, &topk_weights, &hot_eval, &cold_counting)?;
        assert_eq!(plan_hot.unique_cold_experts, 0);
        assert_eq!(cold_counting.fetches(), 0);
        assert!(max_abs_diff(&out_hot, &ref_out)? < 1e-4);

        // Case 2: 0% VRAM hit (extreme 4GB GPU cold start) -> hot_eval must NEVER be invoked.
        let all_cold = HotExpertSet::new(num_experts);
        let d_cold = HybridExpertDispatch::new(all_cold.clone(), Activation::Silu, None);
        let guarded_hot = GuardedHotEvaluator {
            inner: hot_eval,
            hot_set: all_cold,
            hot_calls: AtomicUsize::new(0),
        };
        let cold_counting_2 = CountingColdBank::new(CpuTensorExpertBank::new(gate, up, down)?);
        let (out_cold, plan_cold) = d_cold.forward(
            &xs_flat,
            &topk_ids,
            &topk_weights,
            &guarded_hot,
            &cold_counting_2,
        )?;
        assert_eq!(guarded_hot.hot_calls.load(Ordering::Relaxed), 0);
        assert_eq!(plan_cold.unique_cold_experts, 7); // {0,1,2,3,4,5,6}
        assert_eq!(cold_counting_2.fetches(), 7);
        assert!(max_abs_diff(&out_cold, &ref_out)? < 1e-4);
        Ok(())
    }

    #[test]
    fn fail_closed_on_oob_expert_id_and_shape_mismatches() -> Result<()> {
        let num_experts = 16usize;
        let hidden = 32usize;
        let inter = 32usize;
        let hot_set = HotExpertSet::from_resident_ids(num_experts, 0..4);
        let dispatch = HybridExpertDispatch::new(hot_set, Activation::Silu, None);

        // 1. OOB expert_id in plan() returns Err instead of panicking.
        let oob_plan = dispatch.plan(&[0, 16], &[0.5, 0.5], 1, 2);
        assert!(
            oob_plan.is_err(),
            "OOB expert_id=16 for num_experts=16 must return Err"
        );

        // 2. Routing length mismatch in plan() returns Err.
        let bad_len = dispatch.plan(&[0, 1], &[0.5], 1, 2);
        assert!(bad_len.is_err(), "mismatched topk_weights len must return Err");

        let gate = Tensor::zeros((num_experts, inter, hidden), DType::F32, &Device::Cpu)?;
        let up = Tensor::zeros((num_experts, inter, hidden), DType::F32, &Device::Cpu)?;
        let down = Tensor::zeros((num_experts, hidden, inter), DType::F32, &Device::Cpu)?;
        let hot_eval = TensorHotExpertEvaluator::new(
            gate.clone(),
            up.clone(),
            down.clone(),
            Activation::Silu,
            None,
        );
        let cold_bank = CpuTensorExpertBank::new(gate.clone(), up.clone(), down.clone())?;
        let xs = Tensor::zeros((2, hidden), DType::F32, &Device::Cpu)?;

        // 3. OOB expert_id in forward() returns Err cleanly.
        let oob_ids = Tensor::from_vec(vec![0u32, 99u32, 1u32, 2u32], (2, 2), &Device::Cpu)?;
        let ok_w = Tensor::from_vec(vec![0.5f32; 4], (2, 2), &Device::Cpu)?;
        assert!(
            dispatch
                .forward(&xs, &oob_ids, &ok_w, &hot_eval, &cold_bank)
                .is_err(),
            "forward() must return Err on OOB expert_id"
        );

        // 4. topk_weights shape mismatch in forward() returns Err cleanly.
        let ok_ids = Tensor::from_vec(vec![0u32, 5u32, 1u32, 6u32], (2, 2), &Device::Cpu)?;
        let bad_w_rows = Tensor::from_vec(vec![0.5f32; 2], (1, 2), &Device::Cpu)?;
        let bad_w_cols = Tensor::from_vec(vec![0.25f32; 6], (2, 3), &Device::Cpu)?;
        assert!(
            dispatch
                .forward(&xs, &ok_ids, &bad_w_rows, &hot_eval, &cold_bank)
                .is_err(),
            "forward() must reject mismatched topk_weights rows"
        );
        assert!(
            dispatch
                .forward(&xs, &ok_ids, &bad_w_cols, &hot_eval, &cold_bank)
                .is_err(),
            "forward() must reject mismatched topk_weights topk width"
        );

        // 5. GgufCpuExpertBank::from_qtensors rejects mismatched up/down shapes.
        let gate_qt = Arc::new(QTensor::quantize(&gate, GgmlDType::Q8_0)?);
        let bad_up = Tensor::zeros((num_experts - 1, inter, hidden), DType::F32, &Device::Cpu)?;
        let bad_up_qt = Arc::new(QTensor::quantize(&bad_up, GgmlDType::Q8_0)?);
        let down_qt = Arc::new(QTensor::quantize(&down, GgmlDType::Q8_0)?);
        assert!(
            GgufCpuExpertBank::from_qtensors(gate_qt.clone(), bad_up_qt, down_qt.clone()).is_err(),
            "GgufCpuExpertBank must reject mismatched expert counts"
        );

        // 6. QuantMethodExpertBank::forward_expert_batch rejects OOB expert_id.
        let empty_qbank = QuantMethodExpertBank::new(vec![], vec![], vec![], 0)?;
        let x1 = Tensor::zeros((1, hidden), DType::F32, &Device::Cpu)?;
        assert!(
            empty_qbank
                .forward_expert_batch(0, &x1, Activation::Silu, None)
                .is_err(),
            "QuantMethodExpertBank must return Err on OOB expert_id"
        );
        Ok(())
    }
}
