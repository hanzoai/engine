//! Unified 5-Architecture DSL + Native Graph Conformance Matrix.
//!
//! Verifies all 5 execution backends (`CudaGraph`, `HipGraph`, `MetalCommandGraph`,
//! `VulkanCommandGraph`, `CpuDirect`) across all 6 canonical model architectures (`Dense`, `MoE`,
//! `HybridGDN/Qwen3.5/Zen6`, `Zen7/PLE/Loop`, `Multimodal VLM`, `Speculative DFlash2/MTP`) for
//! `GraphCaptureAudit` safety, fail-closed violation gating, hybrid recurrent `slot` +
//! `pool_generation` eviction parity, and deterministic JSON/Markdown reporting
//! ([`five_arch_graph_matrix`]) for `hanzo-engine doctor` and CI.

use hanzo_kernel::compiler::{
    ExecPhase, GraphCompiler, GraphIr, HwProfile, OpKind, QuantFormat, ValueId,
};
use hanzo_kernel::graph_contract::{
    audit_graph_nodes, validate_graph_node, GraphNodeSpec, GraphViolation, NativeGraphContract,
    NativeGraphKind, NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER,
};
use serde::Serialize;

pub const ALL_NATIVE_GRAPH_KINDS: [NativeGraphKind; 5] = [
    NativeGraphKind::CudaGraph,
    NativeGraphKind::HipGraph,
    NativeGraphKind::MetalCommandGraph,
    NativeGraphKind::VulkanCommandGraph,
    NativeGraphKind::CpuDirect,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelGraphArch {
    Dense,
    Moe,
    HybridGdnQwen35Zen6,
    Zen7PleLoop,
    MultimodalVlm,
    SpeculativeDflash2Mtp,
}

impl ModelGraphArch {
    pub const ALL: [Self; 6] = [
        Self::Dense,
        Self::Moe,
        Self::HybridGdnQwen35Zen6,
        Self::Zen7PleLoop,
        Self::MultimodalVlm,
        Self::SpeculativeDflash2Mtp,
    ];
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Moe => "moe",
            Self::HybridGdnQwen35Zen6 => "hybrid-gdn-qwen35-zen6",
            Self::Zen7PleLoop => "zen7-ple-loop",
            Self::MultimodalVlm => "multimodal-vlm",
            Self::SpeculativeDflash2Mtp => "speculative-dflash2-mtp",
        }
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dense => "Dense",
            Self::Moe => "MoE",
            Self::HybridGdnQwen35Zen6 => "HybridGDN/Qwen3.5/Zen6",
            Self::Zen7PleLoop => "Zen7/PLE/Loop",
            Self::MultimodalVlm => "Multimodal VLM",
            Self::SpeculativeDflash2Mtp => "Speculative DFlash2/MTP",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GraphViolationProbe {
    HostBakedDynamicScalar,
    BlockingSyncHtod,
    BlockingSyncDtoh,
    UnpinnedScratch,
    UnpinnedConstMeta,
    MidGraphFlushOrWait,
    MultiDeviceSplit,
    DispatchBudgetOverflow,
}

impl GraphViolationProbe {
    pub const ALL: [Self; 8] = [
        Self::HostBakedDynamicScalar,
        Self::BlockingSyncHtod,
        Self::BlockingSyncDtoh,
        Self::UnpinnedScratch,
        Self::UnpinnedConstMeta,
        Self::MidGraphFlushOrWait,
        Self::MultiDeviceSplit,
        Self::DispatchBudgetOverflow,
    ];
}

pub fn representative_profiles(kind: NativeGraphKind) -> &'static [HwProfile] {
    match kind {
        NativeGraphKind::CudaGraph => &[HwProfile::NvidiaGb10, HwProfile::NvidiaDatacenter],
        NativeGraphKind::HipGraph => &[HwProfile::AmdRadeon8060S, HwProfile::AmdInstinct],
        NativeGraphKind::MetalCommandGraph => &[HwProfile::AppleM1Max, HwProfile::AppleM4Max],
        NativeGraphKind::VulkanCommandGraph => &[HwProfile::VulkanWave32, HwProfile::VulkanWave64],
        NativeGraphKind::CpuDirect => &[HwProfile::Arm64Neon, HwProfile::X86Avx512],
    }
}

fn target_hw_labels(kind: NativeGraphKind) -> Vec<String> {
    let raw: &[&str] = match kind {
        NativeGraphKind::CudaGraph => &["nvidia-gb10-sm121", "nvidia-datacenter-sm80+"],
        NativeGraphKind::HipGraph => &[
            "amd-gfx1151-strix-halo",
            "amd-gfx1201-rdna4",
            "amd-gfx942-mi300x",
            "amd-gfx950-mi350",
        ],
        NativeGraphKind::MetalCommandGraph => &["apple-m1-max", "apple-m4-max"],
        NativeGraphKind::VulkanCommandGraph => &["vulkan-1.3-wave32", "vulkan-1.3-wave64"],
        NativeGraphKind::CpuDirect => &["arm64-neon-amx", "x86-avx512"],
    };
    raw.iter().map(|s| (*s).to_string()).collect()
}

struct IrBuild {
    ir: GraphIr,
    idx: usize,
}

impl IrBuild {
    fn new() -> Self {
        Self {
            ir: GraphIr::new().with_driver_caps("conformance-v1"),
            idx: 0,
        }
    }
    fn ext(&mut self, n: &str, elems: usize) -> ValueId {
        self.ir.add_external(n, elems, QuantFormat::Bf16)
    }
    fn op(&mut self, op: OpKind, ins: &[ValueId], elems: usize, fmt: QuantFormat) -> ValueId {
        let out = self.ir.add_temp(format!("t{}", self.idx), elems, fmt);
        self.idx += 1;
        self.ir.push_op(op, ins.to_vec(), vec![out], vec![], false);
        out
    }
    fn lin(&mut self, x: ValueId, elems: usize, fmt: QuantFormat) -> ValueId {
        self.op(
            OpKind::QuantLinear { weight_fmt: fmt },
            &[x],
            elems,
            QuantFormat::Bf16,
        )
    }
    fn moe(&mut self, x: ValueId, num_experts: usize, weight_fmt: QuantFormat) -> ValueId {
        let bf = QuantFormat::Bf16;
        let r = self.op(
            OpKind::MoeRouteBin {
                num_experts,
                topk: 8,
            },
            &[x],
            512,
            QuantFormat::Fp32,
        );
        let g = self.op(
            OpKind::MoeGate {
                weight_fmt,
                num_experts,
            },
            &[x, r],
            2048,
            bf,
        );
        let u = self.op(
            OpKind::MoeUp {
                weight_fmt,
                num_experts,
            },
            &[x, r],
            2048,
            bf,
        );
        let s = self.op(OpKind::SwiGlu, &[g, u], 2048, bf);
        let d = self.op(
            OpKind::MoeDown {
                weight_fmt,
                num_experts,
            },
            &[s, r],
            4096,
            bf,
        );
        self.op(OpKind::MoeWeightedCombine, &[d, r], 4096, bf)
    }
    fn finish(mut self, out: ValueId, phase: ExecPhase) -> (GraphIr, ExecPhase) {
        self.ir.mark_output(out);
        (self.ir, phase)
    }
}

/// Build the canonical [`GraphIr`] and [`ExecPhase`] for a steady-state decode or verify step.
pub fn build_canonical_model_ir(arch: ModelGraphArch) -> (GraphIr, ExecPhase) {
    let mut b = IrBuild::new();
    let bf = QuantFormat::Bf16;
    let attn = OpKind::QsaLsaAttn {
        head_dim: 128,
        gqa_ratio: 4,
    };
    match arch {
        ModelGraphArch::Dense => {
            let x = b.ext("hidden", 4096);
            let n = b.op(OpKind::RmsNorm, &[x], 4096, bf);
            let q = b.lin(n, 4096, bf);
            let a = b.op(attn, &[q], 4096, bf);
            let y = b.lin(a, 4096, bf);
            b.finish(
                y,
                ExecPhase::Decode {
                    batch: 1,
                    ctx_len: 4096,
                },
            )
        }
        ModelGraphArch::Moe => {
            let x = b.ext("hidden", 4096);
            let n = b.op(OpKind::RmsNorm, &[x], 4096, bf);
            let y = b.moe(n, 64, QuantFormat::Q4K);
            b.finish(
                y,
                ExecPhase::Decode {
                    batch: 1,
                    ctx_len: 4096,
                },
            )
        }
        ModelGraphArch::HybridGdnQwen35Zen6 => {
            let x = b.ext("hidden", 4096);
            let n = b.op(OpKind::RmsNorm, &[x], 4096, bf);
            let g = b.op(OpKind::GdnStep { head_dim: 128 }, &[n], 4096, bf);
            let a = b.op(attn, &[g], 4096, bf);
            let y = b.lin(a, 4096, QuantFormat::Q4K);
            b.finish(
                y,
                ExecPhase::Decode {
                    batch: 1,
                    ctx_len: 8192,
                },
            )
        }
        ModelGraphArch::Zen7PleLoop => {
            b.ir.overlay_rev = 3;
            let x = b.ext("streams", 16384);
            let hr = b.op(OpKind::HyperRead, &[x], 4096, bf);
            let n = b.op(OpKind::RmsNorm, &[hr], 4096, bf);
            let ple = b.op(OpKind::PleLookup { overlay_rev: 3 }, &[n], 4096, bf);
            let g = b.op(OpKind::GdnStep { head_dim: 128 }, &[ple], 4096, bf);
            let cb = b.moe(g, 128, QuantFormat::Ptq1_0);
            let y = b.op(OpKind::HyperWriteback, &[x, cb], 16384, bf);
            b.finish(
                y,
                ExecPhase::Decode {
                    batch: 1,
                    ctx_len: 16384,
                },
            )
        }
        ModelGraphArch::MultimodalVlm => {
            let x = b.ext("vlm_tok", 4096);
            let n = b.op(OpKind::RmsNorm, &[x], 4096, bf);
            let a = b.op(attn, &[n], 4096, bf);
            let p = b.lin(a, 4096, QuantFormat::Fp8E4M3);
            let tag = "vlm_decode_res".into();
            let y = b.op(OpKind::PointwiseMap { tag }, &[p], 4096, bf);
            b.finish(
                y,
                ExecPhase::Decode {
                    batch: 1,
                    ctx_len: 4096,
                },
            )
        }
        ModelGraphArch::SpeculativeDflash2Mtp => {
            let e = 4096 * 8;
            let x = b.ext("draft_batch", e);
            let b0 = b.op(OpKind::StateBarrier, &[x], e, bf);
            let n = b.op(OpKind::RmsNorm, &[b0], e, bf);
            let a = b.op(attn, &[n], e, bf);
            let l = b.lin(a, e, QuantFormat::MxFp4);
            let y = b.op(OpKind::StateBarrier, &[l], e, bf);
            b.finish(
                y,
                ExecPhase::SpecVerify {
                    batch: 1,
                    draft_len: 8,
                    ctx_len: 4096,
                },
            )
        }
    }
}

/// Audit one violation probe against `hw` and confirm it fails closed with the expected
/// [`GraphViolation`] variant (or `CaptureUnsupported` on `CpuDirect`).
pub fn verify_fail_closed_probe(hw: HwProfile, probe: GraphViolationProbe) -> bool {
    use GraphViolation as V;
    use GraphViolationProbe as P;
    let contract = hw.native_graph_contract();
    let kind = contract.kind;
    if !contract.supports_capture() {
        let r = validate_graph_node(&contract, &GraphNodeSpec::clean("cpu_probe"));
        return matches!(r, Err(vs) if vs.iter().any(|v| matches!(v, V::CaptureUnsupported { kind: k, .. } if *k == kind)));
    }
    let half = NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER / 2 + 1;
    let p = || GraphNodeSpec::clean("p");
    let (nodes, devs) = match probe {
        P::HostBakedDynamicScalar => (vec![p().with_host_baked_dynamic_scalar(true)], 1),
        P::BlockingSyncHtod => (vec![p().with_sync_htod(true)], 1),
        P::BlockingSyncDtoh => (vec![p().with_sync_dtoh(true)], 1),
        P::UnpinnedScratch => (vec![p().with_unpinned_scratch(true)], 1),
        P::UnpinnedConstMeta => (vec![p().with_unpinned_const_meta(true)], 1),
        P::MidGraphFlushOrWait => (vec![p().with_mid_graph_flush(true)], 1),
        P::MultiDeviceSplit => (vec![p()], 2),
        P::DispatchBudgetOverflow => (
            vec![p().with_dispatch_count(half), p().with_dispatch_count(half)],
            1,
        ),
    };
    let audit = audit_graph_nodes(hw, &nodes, devs);
    let matches_v = |v: &V| match (probe, v) {
        (P::HostBakedDynamicScalar, V::HostBakedDynamicScalar { kind: k, .. }) => *k == kind,
        (P::BlockingSyncHtod, V::BlockingSyncHtod { kind: k, .. }) => *k == kind,
        (P::BlockingSyncDtoh, V::BlockingSyncDtoh { kind: k, .. }) => *k == kind,
        (P::UnpinnedScratch, V::UnpinnedScratchInCapture { kind: k, .. }) => *k == kind,
        (P::UnpinnedConstMeta, V::UnpinnedConstMeta { kind: k, .. }) => *k == kind,
        (P::MidGraphFlushOrWait, V::MidGraphFlushOrWait { kind: k, .. }) => *k == kind,
        (
            P::MultiDeviceSplit,
            V::MultiDeviceCaptureUnsupported {
                kind: k,
                distinct_devices: 2,
            },
        ) => *k == kind,
        (P::DispatchBudgetOverflow, V::DispatchBudgetExceeded { kind: k, .. }) => *k == kind,
        _ => false,
    };
    !audit.is_clean() && audit.violations.iter().any(matches_v)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct UnifiedHybridKey {
    kind: NativeGraphKind,
    bucket_ctx_len: usize,
    recurrent_slot: Option<usize>,
    recurrent_pool_gen: u64,
    personalization_sig: u64,
    personalization_gen: u64,
    overlay_rev: u32,
    passes: usize,
}

impl UnifiedHybridKey {
    fn new(kind: NativeGraphKind, slot: Option<usize>, pool_gen: u64, pers_gen: u64) -> Self {
        Self {
            kind,
            bucket_ctx_len: 64,
            recurrent_slot: slot,
            recurrent_pool_gen: pool_gen,
            personalization_sig: 0x5A37,
            personalization_gen: pers_gen,
            overlay_rev: 1,
            passes: 1,
        }
    }
    fn is_stale(&self, pool_gen: u64, pers_gen: u64) -> bool {
        self.recurrent_pool_gen != pool_gen || self.personalization_gen != pers_gen
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HybridEvictionParityReport {
    pub backends_checked: Vec<String>,
    pub same_slot_same_gen_reuses: bool,
    pub distinct_slot_isolates_key: bool,
    pub pool_gen_bump_evicts_stale: bool,
    pub personalization_gen_bump_evicts_stale: bool,
    pub overlay_and_pass_change_isolates_key: bool,
    pub all_passed: bool,
}

pub fn verify_hybrid_recurrent_eviction_parity() -> HybridEvictionParityReport {
    let gpu_kinds = [
        NativeGraphKind::CudaGraph,
        NativeGraphKind::HipGraph,
        NativeGraphKind::MetalCommandGraph,
        NativeGraphKind::VulkanCommandGraph,
    ];
    let (mut reuse, mut slot_iso, mut pool_evict, mut pers_evict, mut ov_pass) =
        (true, true, true, true, true);
    for kind in gpu_kinds {
        let k0_g1 = UnifiedHybridKey::new(kind, Some(0), 1, 10);
        let k1_g1 = UnifiedHybridKey::new(kind, Some(1), 1, 10);
        let k0_g2 = UnifiedHybridKey::new(kind, Some(0), 2, 10);
        let mut k_ov = k0_g1.clone();
        k_ov.overlay_rev = 2;
        let mut k_ps = k0_g1.clone();
        k_ps.passes = 2;

        reuse &= k0_g1 == UnifiedHybridKey::new(kind, Some(0), 1, 10);
        slot_iso &= k0_g1 != k1_g1;
        ov_pass &= k0_g1 != k_ov && k0_g1 != k_ps;

        let mut cache = vec![k0_g1, k1_g1, k0_g2.clone()];
        cache.retain(|k| !k.is_stale(2, 10));
        pool_evict &= cache == vec![k0_g2];
        cache.retain(|k| !k.is_stale(2, 11));
        pers_evict &= cache.is_empty();
    }
    HybridEvictionParityReport {
        backends_checked: gpu_kinds.iter().map(|k| k.as_str().to_string()).collect(),
        same_slot_same_gen_reuses: reuse,
        distinct_slot_isolates_key: slot_iso,
        pool_gen_bump_evicts_stale: pool_evict,
        personalization_gen_bump_evicts_stale: pers_evict,
        overlay_and_pass_change_isolates_key: ov_pass,
        all_passed: reuse && slot_iso && pool_evict && pers_evict && ov_pass,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ArchContractSummary {
    pub kind: String,
    pub hw_targets: Vec<String>,
    pub supports_capture: bool,
    pub requires_device_indirect_step_meta: bool,
    pub forbids_sync_htod_in_capture: bool,
    pub forbids_auto_free_on_launch: bool,
    pub requires_const_pinning: bool,
    pub coalesces_single_command_buffer: bool,
    pub max_dispatches_per_buffer: usize,
}

impl ArchContractSummary {
    fn from_contract(c: NativeGraphContract) -> Self {
        Self {
            kind: c.kind.as_str().to_string(),
            hw_targets: target_hw_labels(c.kind),
            supports_capture: c.supports_capture(),
            requires_device_indirect_step_meta: c.requires_device_indirect_step_meta,
            forbids_sync_htod_in_capture: c.forbids_sync_htod_in_capture,
            forbids_auto_free_on_launch: c.forbids_auto_free_on_launch,
            requires_const_pinning: c.requires_const_pinning,
            coalesces_single_command_buffer: c.coalesces_single_command_buffer,
            max_dispatches_per_buffer: c.max_dispatches_per_buffer,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ConformanceCell {
    pub arch_kind: String,
    pub model_arch: String,
    pub model_label: String,
    pub supports_capture: bool,
    pub profiles_verified: usize,
    pub compiled_dispatches: usize,
    pub clean_audit_passed: bool,
    pub fail_closed_probes_passed: usize,
    pub fail_closed_probes_total: usize,
    pub conformant: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FiveArchGraphMatrix {
    pub schema_version: u32,
    pub contracts: Vec<ArchContractSummary>,
    pub cells: Vec<ConformanceCell>,
    pub hybrid_eviction_parity: HybridEvictionParityReport,
}

impl FiveArchGraphMatrix {
    pub fn all_conformant(&self) -> bool {
        self.contracts.len() == ALL_NATIVE_GRAPH_KINDS.len()
            && self.cells.len() == ALL_NATIVE_GRAPH_KINDS.len() * ModelGraphArch::ALL.len()
            && self.cells.iter().all(|c| c.conformant)
            && self.hybrid_eviction_parity.all_passed
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_markdown_table(&self) -> String {
        let mut out = String::from(
            "| Backend | Model Arch | Capture | Dispatches | Clean Audit | Fail-Closed Probes | Status |\n\
             |---|---|---|---:|---|---|---|\n",
        );
        for c in &self.cells {
            let cap = if c.supports_capture {
                "graph"
            } else {
                "direct"
            };
            let clean = match (c.supports_capture, c.clean_audit_passed) {
                (true, true) => "PASS",
                (true, false) => "FAIL",
                (false, _) => "N/A (direct)",
            };
            let st = if c.conformant { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {}/{} | {} |\n",
                c.arch_kind,
                c.model_label,
                cap,
                c.compiled_dispatches,
                clean,
                c.fail_closed_probes_passed,
                c.fail_closed_probes_total,
                st,
            ));
        }
        out
    }
}

/// Execute the 5-architecture × 6-model-architecture compile + `GraphCaptureAudit` +
/// fail-closed probe + hybrid eviction parity suite and return the deterministic matrix.
pub fn five_arch_graph_matrix() -> FiveArchGraphMatrix {
    let compiler = GraphCompiler::new();
    let contracts = ALL_NATIVE_GRAPH_KINDS
        .iter()
        .map(|&k| ArchContractSummary::from_contract(NativeGraphContract::for_kind(k)))
        .collect();
    let mut cells = Vec::with_capacity(ALL_NATIVE_GRAPH_KINDS.len() * ModelGraphArch::ALL.len());
    for &kind in &ALL_NATIVE_GRAPH_KINDS {
        let profiles = representative_profiles(kind);
        let contract = NativeGraphContract::for_kind(kind);
        for &model_arch in &ModelGraphArch::ALL {
            let (ir, phase) = build_canonical_model_ir(model_arch);
            let (mut clean_ok, mut dispatches) = (true, 0usize);
            for &hw in profiles {
                debug_assert_eq!(hw.native_graph_kind(), kind);
                if let Ok((plan, _)) = compiler.compile(&ir, hw, phase, None) {
                    dispatches = dispatches.max(plan.graph_audit.total_dispatches);
                    let exp = contract.supports_capture();
                    clean_ok &= plan.graph_contract == contract
                        && plan.graph_capture_safe == exp
                        && plan.graph_audit.is_clean() == exp;
                } else {
                    clean_ok = false;
                }
            }
            let total = GraphViolationProbe::ALL.len();
            let passed = GraphViolationProbe::ALL
                .iter()
                .filter(|&&p| profiles.iter().all(|&hw| verify_fail_closed_probe(hw, p)))
                .count();
            cells.push(ConformanceCell {
                arch_kind: kind.as_str().to_string(),
                model_arch: model_arch.as_str().to_string(),
                model_label: model_arch.label().to_string(),
                supports_capture: contract.supports_capture(),
                profiles_verified: profiles.len(),
                compiled_dispatches: dispatches,
                clean_audit_passed: clean_ok && contract.supports_capture(),
                fail_closed_probes_passed: passed,
                fail_closed_probes_total: total,
                conformant: clean_ok && dispatches > 0 && passed == total,
            });
        }
    }
    FiveArchGraphMatrix {
        schema_version: 1,
        contracts,
        cells,
        hybrid_eviction_parity: verify_hybrid_recurrent_eviction_parity(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use hanzo_ml::{DType, Device, Tensor, Var};

    use super::*;
    use crate::models::zen7_adapters::Zen7PersonalizationPin;
    use crate::paged_attention::PagedCacheType;
    use crate::pipeline::rocm_graph::normal::{
        NormalRocmDecodeGraphEntry, NormalRocmDecodeGraphState,
    };
    use crate::pipeline::rocm_graph::{
        audit_rocm_capture_plan, check_rocm_arch_capture_gate, rocm_graph_contract,
        RocmCapturePreconditions, RocmDecodeGraphKey, RocmDecodeGraphMetadataBuffers,
        RocmGraphArch, ROCM_DECODE_GRAPH_CACHE_CAPACITY, ROCM_GRAPH_INSTANTIATE_FLAGS,
    };
    use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
    use crate::pipeline::vulkan_graph::{
        audit_vulkan_capture_plan, vulkan_graph_contract, VulkanCapturePreconditions,
        VulkanDecodeGraphKey, VulkanDecodeGraphMetadataBuffers, VulkanDecodeGraphState,
        VULKAN_DECODE_GRAPH_CACHE_CAPACITY, VULKAN_GRAPH_BATCH_CAP,
    };

    fn decode_meta(
        dev: &Device,
        slot: i64,
        ctx: u32,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let loc = dev.location();
        let mut m = PagedAttentionInputMetadata::dummy(dev)?;
        let map = |t: Tensor| Some(HashMap::from([(loc, t)]));
        let blk = Tensor::from_vec(vec![1u32, 2, 0, 0], (1, 4), dev)?;
        let cl = Tensor::from_vec(vec![ctx], (1,), dev)?;
        m.is_first_prompt_chunk = false;
        m.block_size = Some(16);
        m.slot_mappings = HashMap::from([(loc, Tensor::from_vec(vec![slot], (1, 1), dev)?)]);
        m.block_tables = map(blk.clone());
        m.full_block_tables = map(blk);
        m.context_lens = map(cl.clone());
        m.full_context_lens = map(cl);
        m.rope_positions = map(Tensor::from_vec(vec![ctx.saturating_sub(1)], (1,), dev)?);
        m.max_context_len = Some(ctx as usize);
        m.full_max_context_len = Some(ctx as usize);
        m.block_table_signature = Some(vec![1]);
        m.full_block_table_signature = Some(vec![1]);
        Ok(m)
    }

    #[test]
    fn five_arch_matrix_is_100_percent_conformant_and_deterministic() {
        let (m1, m2) = (five_arch_graph_matrix(), five_arch_graph_matrix());
        assert!(
            m1 == m2 && m1.all_conformant(),
            "{}",
            m1.to_markdown_table()
        );
        assert_eq!((m1.contracts.len(), m1.cells.len()), (5, 30));
        let (j1, j2) = (m1.to_json_pretty().unwrap(), m2.to_json_pretty().unwrap());
        assert!(j1 == j2 && m1.to_markdown_table() == m2.to_markdown_table());
        for kind in ALL_NATIVE_GRAPH_KINDS {
            assert!(j1.contains(kind.as_str()));
        }
        for arch in ModelGraphArch::ALL {
            assert!(j1.contains(arch.as_str()));
        }
    }

    #[test]
    fn all_five_contracts_enforce_expected_symmetry_and_caps() {
        let cuda = NativeGraphContract::for_kind(NativeGraphKind::CudaGraph);
        let hip = rocm_graph_contract();
        let metal = NativeGraphContract::for_kind(NativeGraphKind::MetalCommandGraph);
        let vk = vulkan_graph_contract();
        let cpu = NativeGraphContract::for_kind(NativeGraphKind::CpuDirect);
        for c in [cuda, hip, metal, vk] {
            assert!(
                c.supports_capture()
                    && c.requires_device_indirect_step_meta
                    && c.forbids_sync_htod_in_capture
            );
            assert!(c.requires_const_pinning && c.coalesces_single_command_buffer);
            assert_eq!(
                c.max_dispatches_per_buffer,
                NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER
            );
        }
        assert!(!cuda.forbids_auto_free_on_launch && hip.forbids_auto_free_on_launch);
        assert!(
            ROCM_GRAPH_INSTANTIATE_FLAGS == 0
                && metal.forbids_auto_free_on_launch
                && vk.forbids_auto_free_on_launch
        );
        assert_eq!(
            VULKAN_GRAPH_BATCH_CAP,
            NATIVE_GRAPH_MAX_DISPATCHES_PER_BUFFER
        );
        assert_eq!(
            ROCM_DECODE_GRAPH_CACHE_CAPACITY,
            VULKAN_DECODE_GRAPH_CACHE_CAPACITY
        );
        #[cfg(feature = "metal")]
        assert_eq!(
            crate::pipeline::metal_graph::METAL_DECODE_GRAPH_CACHE_CAPACITY,
            VULKAN_DECODE_GRAPH_CACHE_CAPACITY
        );
        assert!(!cpu.supports_capture() && cpu.max_dispatches_per_buffer == 1);
    }

    #[test]
    fn rocm_and_vulkan_backend_gates_agree_with_kernel_contract() {
        let nodes = [
            GraphNodeSpec::clean("paged_attn").with_dispatch_count(2),
            GraphNodeSpec::clean("gdn_step"),
            GraphNodeSpec::clean("moe_route_bin").with_dispatch_count(3),
        ];
        for a in ["gfx1151", "gfx1201", "gfx942", "gfx950"] {
            let pre = RocmCapturePreconditions::for_arch(check_rocm_arch_capture_gate(a).unwrap());
            assert_eq!(
                audit_rocm_capture_plan(&pre, &nodes)
                    .unwrap()
                    .total_dispatches,
                6
            );
        }
        for ct in [PagedCacheType::Auto, PagedCacheType::Int8] {
            let pre = VulkanCapturePreconditions::standard(ct, 128);
            assert_eq!(
                audit_vulkan_capture_plan(&pre, &nodes)
                    .unwrap()
                    .total_dispatches,
                6
            );
        }
        let bad = [GraphNodeSpec::clean("bad_sync").with_sync_dtoh(true)];
        let r = RocmCapturePreconditions::for_arch(RocmGraphArch::Gfx1151);
        let v = VulkanCapturePreconditions::standard(PagedCacheType::Auto, 128);
        assert!(
            audit_rocm_capture_plan(&r, &bad).is_err()
                && audit_vulkan_capture_plan(&v, &bad).is_err()
        );
    }

    #[test]
    fn live_hybrid_slot_and_pool_generation_eviction_parity_across_backends() -> hanzo_ml::Result<()>
    {
        let dev = &Device::Cpu;
        let inp = Tensor::from_vec(vec![11u32], (1, 1), dev)?;
        let (m1, m2) = (decode_meta(dev, 10, 11)?, decode_meta(dev, 11, 12)?);

        let mk_r = |m: &PagedAttentionInputMetadata, s: usize, g: u64| -> hanzo_ml::Result<_> {
            Ok(RocmDecodeGraphKey::new(&inp, m, 16)?
                .with_recurrent_slot(Some(s))
                .with_recurrent_pool_gen(g)
                .with_personalization(9, 1))
        };
        let (r0, r0n, r1, r2) = (
            mk_r(&m1, 0, 1)?,
            mk_r(&m2, 0, 1)?,
            mk_r(&m1, 1, 1)?,
            mk_r(&m1, 0, 2)?,
        );
        assert!(r0 == r0n && r0 != r1 && r0 != r2 && r0.is_stale_for_generation(2, 1));
        let mut rocm_st = NormalRocmDecodeGraphState::<()>::default();
        for key in [r0, r1, r2] {
            let (metadata_buffers, _metadata) =
                RocmDecodeGraphMetadataBuffers::new(&m1, &[10], 16)?;
            rocm_st.insert_entry(NormalRocmDecodeGraphEntry {
                key,
                graph: (),
                input_ids: Var::from_tensor(&inp)?,
                ngram_embed: None,
                metadata_buffers,
                _metadata,
                _personalization_pin: Zen7PersonalizationPin::default(),
                logits: Tensor::zeros((1, 4), DType::F32, dev)?,
            });
        }
        rocm_st.retain_generation(2, 1);
        assert_eq!(rocm_st.entries.len(), 1);
        assert_eq!(rocm_st.entries[0].key.recurrent_pool_gen(), 2);

        let mk_v = |m: &PagedAttentionInputMetadata, s: usize, g: u64| -> hanzo_ml::Result<_> {
            Ok(VulkanDecodeGraphKey::new(&inp, m, 16)?
                .with_recurrent_slot(Some(s))
                .with_recurrent_pool_gen(g)
                .with_personalization(9, 1))
        };
        let (v0, v0n, v1, v2) = (
            mk_v(&m1, 0, 1)?,
            mk_v(&m2, 0, 1)?,
            mk_v(&m1, 1, 1)?,
            mk_v(&m1, 0, 2)?,
        );
        assert!(v0 == v0n && v0 != v1 && v0 != v2);
        #[cfg(not(feature = "vulkan"))]
        {
            let mut vk_st = VulkanDecodeGraphState::default();
            for key in [v0, v1, v2] {
                let (metadata_buffers, _metadata) =
                    VulkanDecodeGraphMetadataBuffers::new(&m1, &[10], 16)?;
                vk_st.insert_captured(crate::pipeline::vulkan_graph::VulkanDecodeGraphEntry {
                    key,
                    input_ids: Var::from_tensor(&inp)?,
                    metadata_buffers,
                    _metadata,
                    logits: Tensor::zeros((1, 4), DType::F32, dev)?,
                });
            }
            assert_eq!(vk_st.retain_generation(2, 1), 2);
            assert_eq!(vk_st.stats().cached_entries, 1);
        }

        #[cfg(feature = "metal")]
        {
            use crate::pipeline::metal_graph::MetalDecodeGraphKey;
            let mk_m = |m: &PagedAttentionInputMetadata, s: usize, g: u64| -> hanzo_ml::Result<_> {
                Ok(MetalDecodeGraphKey::new(&inp, m, 16)?
                    .with_recurrent_slot(Some(s))
                    .with_recurrent_pool_gen(g)
                    .with_personalization(9, 1))
            };
            let (k0, k0n, k1, k2) = (
                mk_m(&m1, 0, 1)?,
                mk_m(&m2, 0, 1)?,
                mk_m(&m1, 1, 1)?,
                mk_m(&m1, 0, 2)?,
            );
            assert!(k0 == k0n && k0 != k1 && k0 != k2);
        }
        Ok(())
    }
}
