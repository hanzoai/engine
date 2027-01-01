//! Host accelerator topology detection and concurrent workload placement.
//!
//! Routes workloads across AMD Strix Halo (50 TOPS XDNA 2 NPU + 40-CU RDNA 3.5
//! `gfx1151`), NVIDIA DGX Spark (`GB10` Grace Blackwell `sm_121`, 128 GB unified
//! LPDDR5X), Intel Core Ultra OpenVINO NPU, CIX Zhouyi NPU, Apple Silicon
//! Metal/ANE, Vulkan, and CPU SIMD.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Explicit topology override (`strix-halo`, `dgx-spark`, `gb10`, `intel-openvino`,
/// `cix`, `apple-silicon`, `cuda`, `vulkan`, `cpu`).
pub const ACCELERATOR_OVERRIDE_ENV: &str = "HANZO_ACCELERATOR_OVERRIDE";
/// NVIDIA GPU architecture hint (e.g. `sm_121` for DGX Spark GB10).
pub const NVIDIA_GPU_ARCH_ENV: &str = "NVIDIA_GPU_ARCH";

/// Physical or logical accelerator device targeted by a workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AcceleratorDevice {
    AmdXdna2Npu,
    AmdRocmGfx1151,
    NvidiaBlackwellGb10,
    NvidiaCuda,
    IntelOpenVinoNpu,
    CixZhouyiNpu,
    AppleMetalAne,
    VulkanGpu,
    CpuSimd,
}

impl AcceleratorDevice {
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::AmdXdna2Npu => "AMD XDNA 2 NPU (50 TOPS)",
            Self::AmdRocmGfx1151 => "AMD RDNA 3.5 gfx1151 iGPU (ROCm/Vulkan GTT)",
            Self::NvidiaBlackwellGb10 => "NVIDIA DGX Spark GB10 (Grace Blackwell sm_121)",
            Self::NvidiaCuda => "NVIDIA CUDA GPU",
            Self::IntelOpenVinoNpu => "Intel Core Ultra OpenVINO NPU",
            Self::CixZhouyiNpu => "CIX Zhouyi NPU",
            Self::AppleMetalAne => "Apple Silicon Metal / ANE",
            Self::VulkanGpu => "Vulkan Compute GPU",
            Self::CpuSimd => "CPU SIMD",
        }
    }

    pub const fn is_npu(self) -> bool {
        matches!(self, Self::AmdXdna2Npu | Self::IntelOpenVinoNpu | Self::CixZhouyiNpu)
    }
}

/// Engine workload class scheduled across host accelerators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WorkloadKind {
    LlmDecode,
    VisionEncoder,
    AsrEncoder,
    TtsSynthesizer,
    VadWakeWord,
    KaiUiDecision,
    Embeddings,
}

impl WorkloadKind {
    pub const ALL: [Self; 7] = [
        Self::LlmDecode, Self::VisionEncoder, Self::AsrEncoder, Self::TtsSynthesizer,
        Self::VadWakeWord, Self::KaiUiDecision, Self::Embeddings,
    ];
    const GEN_3: [Self; 3] = [Self::LlmDecode, Self::VisionEncoder, Self::TtsSynthesizer];
    /// Workloads isolated onto dedicated NPUs (XDNA 2 / OpenVINO / CIX) when present.
    pub const NPU_OFFLOADABLE: [Self; 4] = [Self::VadWakeWord, Self::AsrEncoder, Self::KaiUiDecision, Self::Embeddings];
}

/// Placement directive for a single [`WorkloadKind`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementPlan {
    pub device: AcceleratorDevice,
    pub precision: String,
    pub concurrent_stream: String,
    pub rationale: String,
}

#[derive(Clone, Copy)]
struct Tier(AcceleratorDevice, &'static str, &'static str, &'static str);

impl Tier {
    fn into_plan(self) -> PlacementPlan {
        PlacementPlan { device: self.0, precision: self.1.into(), concurrent_stream: self.2.into(), rationale: self.3.into() }
    }
}

/// Probed or synthetic hardware capabilities fed into [`plan_host_placement`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HostHardwareCaps {
    pub os: String,
    pub arch: String,
    pub has_amd_xdna2_npu: bool,
    pub xdna_device_name: Option<String>,
    pub has_amd_gfx1151_igpu: bool,
    pub has_nvidia_gb10_sm121: bool,
    pub has_nvidia_cuda: bool,
    pub nvidia_gpu_arch: Option<String>,
    pub has_intel_openvino_npu: bool,
    pub has_cix_zhouyi_npu: bool,
    pub has_apple_silicon: bool,
    pub has_vulkan_gpu: bool,
    pub unified_memory_gib: Option<u32>,
    pub accelerator_override: Option<String>,
}

/// Complete placement topology for a host machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostAcceleratorTopology {
    pub profile_name: String,
    pub caps: HostHardwareCaps,
    pub primary_device: AcceleratorDevice,
    pub npu_device: Option<AcceleratorDevice>,
    pub placements: BTreeMap<WorkloadKind, PlacementPlan>,
    pub notes: Vec<String>,
}

impl HostAcceleratorTopology {
    pub fn placement(&self, workload: WorkloadKind) -> Option<&PlacementPlan> { self.placements.get(&workload) }
    pub fn workloads_on(&self, device: AcceleratorDevice) -> Vec<WorkloadKind> {
        self.placements.iter().filter_map(|(&k, p)| (p.device == device).then_some(k)).collect()
    }
}

fn build_topology(
    profile: &str, caps: HostHardwareCaps, primary_set: &[WorkloadKind],
    primary: Tier, aux: Tier, npu_device: Option<AcceleratorDevice>, notes: Vec<String>,
) -> HostAcceleratorTopology {
    let placements = WorkloadKind::ALL
        .into_iter()
        .map(|k| (k, if primary_set.contains(&k) { primary } else { aux }.into_plan()))
        .collect();
    HostAcceleratorTopology { profile_name: profile.into(), caps, primary_device: primary.0, npu_device, placements, notes }
}

fn apply_override(caps: &HostHardwareCaps) -> HostHardwareCaps {
    let Some(raw) = caps.accelerator_override.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return caps.clone();
    };
    let mut out = HostHardwareCaps { os: caps.os.clone(), arch: caps.arch.clone(), accelerator_override: Some(raw.into()), ..Default::default() };
    match raw.to_ascii_lowercase().as_str() {
        "strix-halo" | "strix_halo" | "xdna2" | "gfx1151" => {
            out.has_amd_xdna2_npu = true; out.xdna_device_name = Some("RyzenAI-npu5 (Strix Halo)".into());
            out.has_amd_gfx1151_igpu = true; out.has_vulkan_gpu = true; out.unified_memory_gib = caps.unified_memory_gib.or(Some(128));
        }
        "dgx-spark" | "dgx_spark" | "gb10" | "sm_121" | "sm121" => {
            out.has_nvidia_gb10_sm121 = true; out.has_nvidia_cuda = true;
            out.nvidia_gpu_arch = Some("sm_121".into()); out.unified_memory_gib = caps.unified_memory_gib.or(Some(128));
        }
        "cuda" | "nvidia" => { out.has_nvidia_cuda = true; out.nvidia_gpu_arch = caps.nvidia_gpu_arch.clone(); }
        "intel-openvino" | "intel_openvino" | "openvino" | "openvino-npu" => { out.has_intel_openvino_npu = true; out.has_vulkan_gpu = true; }
        "cix" | "cix-zhouyi" | "zhouyi" => { out.has_cix_zhouyi_npu = true; out.has_vulkan_gpu = caps.has_vulkan_gpu; }
        "apple" | "apple-silicon" | "metal" | "ane" => out.has_apple_silicon = true,
        "vulkan" => out.has_vulkan_gpu = true,
        "cpu" | "cpu-simd" => {}
        _ => return caps.clone(),
    }
    out
}

/// Pure, deterministic workload placement planner for a host's hardware caps.
pub fn plan_host_placement(caps: &HostHardwareCaps) -> HostAcceleratorTopology {
    let eff = apply_override(caps);
    let fallback_gpu = |c: &HostHardwareCaps| {
        if c.has_nvidia_cuda {
            AcceleratorDevice::NvidiaCuda
        } else if c.has_vulkan_gpu {
            AcceleratorDevice::VulkanGpu
        } else {
            AcceleratorDevice::CpuSimd
        }
    };

    if eff.has_amd_xdna2_npu && eff.has_amd_gfx1151_igpu {
        return build_topology(
            "amd-strix-halo-xdna2-gfx1151", eff, &WorkloadKind::GEN_3,
            Tier(AcceleratorDevice::AmdRocmGfx1151, "BF16/Q4_0", "rocm-gfx1151-gtt-primary",
                "Zen 7 / Zen 6 Nano LLM, Vision, and Qwen3-TTS use 40-CU gfx1151 ROCm/Vulkan unified GTT."),
            Tier(AcceleratorDevice::AmdXdna2Npu, "BF16/INT8", "xdna2-npu-concurrent",
                "50 TOPS XDNA 2 NPU isolates VAD, Whisper/TinyASR, Kai-2 20 Hz, and embeddings at 0% iGPU cycles."),
            Some(AcceleratorDevice::AmdXdna2Npu),
            vec!["AMD Strix Halo split: XDNA 2 NPU consumes 0% iGPU cycles for VAD/ASR/Kai-2/Embeddings while gfx1151 serves LLM/Vision/TTS over unified GTT.".into()],
        );
    }

    if eff.has_nvidia_gb10_sm121 {
        return build_topology(
            "nvidia-dgx-spark-gb10-sm121", eff, &[WorkloadKind::LlmDecode, WorkloadKind::VisionEncoder],
            Tier(AcceleratorDevice::NvidiaBlackwellGb10, "NVFP4/BF16", "gb10-cuda-graph-primary",
                "Primary CUDA Graph stream on GB10 sm_121 over 128 GB unified LPDDR5X."),
            Tier(AcceleratorDevice::NvidiaBlackwellGb10, "FP8/BF16", "gb10-cuda-concurrent-lowlat",
                "Dedicated concurrent low-latency CUDA stream; GB10 has no separate NPU because Blackwell sm_121 Tensor Cores outpace 50 TOPS NPUs by 5-10x."),
            None,
            vec!["NVIDIA DGX Spark GB10 (sm_121, 128 GB unified LPDDR5X) has no separate NPU because its Blackwell Tensor Cores outpace 50 TOPS NPUs by 5-10x.".into()],
        );
    }

    if eff.has_intel_openvino_npu {
        let heavy = fallback_gpu(&eff);
        let prec = if heavy == AcceleratorDevice::CpuSimd { "F32/BF16" } else { "FP16/Q4_0" };
        let stream = if heavy == AcceleratorDevice::VulkanGpu { "vulkan-igpu-primary" } else { "host-primary" };
        return build_topology(
            "intel-core-ultra-openvino-npu",
            eff,
            &WorkloadKind::GEN_3,
            Tier(heavy, prec, stream, "LLM, Vision, and TTS run on iGPU/GPU while OpenVINO NPU serves auxiliary encoders."),
            Tier(AcceleratorDevice::IntelOpenVinoNpu, "FP16/INT8", "openvino-npu-async", "Intel Core Ultra OpenVINO NPU runs VAD, ASR, Kai-2, and embeddings at low power."),
            Some(AcceleratorDevice::IntelOpenVinoNpu),
            Vec::new(),
        );
    }

    if eff.has_amd_xdna2_npu {
        let heavy = fallback_gpu(&eff);
        return build_topology(
            "amd-xdna2-hybrid",
            eff,
            &WorkloadKind::GEN_3,
            Tier(heavy, "BF16/Q4_0", "primary-compute-stream", "Primary generative workloads paired with XDNA 2 NPU."),
            Tier(AcceleratorDevice::AmdXdna2Npu, "BF16/INT8", "xdna2-npu-concurrent", "AMD XDNA 2 NPU offloads VAD, ASR, Kai-2, and embeddings at 0% GPU cycles."),
            Some(AcceleratorDevice::AmdXdna2Npu),
            Vec::new(),
        );
    }

    if eff.has_cix_zhouyi_npu {
        let heavy = if eff.has_vulkan_gpu { AcceleratorDevice::VulkanGpu } else { AcceleratorDevice::CpuSimd };
        return build_topology(
            "cix-zhouyi-npu",
            eff,
            &WorkloadKind::GEN_3,
            Tier(heavy, "FP16/Q4_0", "host-primary", "Primary generative workloads paired with CIX Zhouyi NPU."),
            Tier(AcceleratorDevice::CixZhouyiNpu, "INT8/FP16", "cix-zhouyi-queue", "CIX Zhouyi NPU runs fixed-bucket speech/VAD/Kai-2/embedding graphs."),
            Some(AcceleratorDevice::CixZhouyiNpu),
            Vec::new(),
        );
    }

    if eff.has_nvidia_cuda {
        return build_topology(
            "nvidia-cuda",
            eff,
            &[WorkloadKind::LlmDecode, WorkloadKind::VisionEncoder],
            Tier(AcceleratorDevice::NvidiaCuda, "BF16/FP8", "cuda-primary", "NVIDIA CUDA primary stream."),
            Tier(AcceleratorDevice::NvidiaCuda, "FP8/BF16", "cuda-concurrent", "NVIDIA CUDA concurrent stream."),
            None,
            Vec::new(),
        );
    }

    if eff.has_apple_silicon {
        return build_topology(
            "apple-silicon-metal-ane",
            eff,
            &WorkloadKind::GEN_3,
            Tier(AcceleratorDevice::AppleMetalAne, "BF16/AFQ4", "metal-command-queue-primary", "Apple Silicon unified memory Metal/ANE execution."),
            Tier(AcceleratorDevice::AppleMetalAne, "FP16/BF16", "metal-ane-concurrent", "Apple Silicon concurrent Metal/ANE execution."),
            None,
            Vec::new(),
        );
    }

    if eff.has_vulkan_gpu {
        let t = Tier(AcceleratorDevice::VulkanGpu, "FP16/Q4_0", "vulkan-compute", "Vulkan compute GPU placement.");
        return build_topology("vulkan-gpu", eff, &WorkloadKind::ALL, t, t, None, Vec::new());
    }

    let cpu = Tier(AcceleratorDevice::CpuSimd, "F32/BF16", "cpu-rayon-pool", "CPU SIMD fallback placement.");
    build_topology("cpu-simd", eff, &WorkloadKind::ALL, cpu, cpu, None, Vec::new())
}

fn is_gb10_arch(arch: &str) -> bool {
    let l = arch.to_ascii_lowercase();
    l.contains("sm_121") || l.contains("sm121") || l.contains("gb10")
}

fn probe_accel_sysfs(caps: &mut HostHardwareCaps) {
    let Ok(entries) = std::fs::read_dir("/sys/class/accel") else { return };
    for entry in entries.flatten() {
        let dev_dir = entry.path().join("device");
        if let Ok(info) = crate::npu::xdna::parse_xdna_sysfs_dir(&dev_dir) {
            if info.is_amd_xdna {
                caps.has_amd_xdna2_npu = true;
                caps.xdna_device_name
                    .get_or_insert_with(|| info.vbnv.unwrap_or_else(|| "amdxdna".into()));
                continue;
            }
        }
        let name = std::fs::read_to_string(dev_dir.join("name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let uevent = std::fs::read_to_string(dev_dir.join("uevent")).unwrap_or_default();
        let combined = format!("{} {uevent}", name.as_deref().unwrap_or("")).to_ascii_lowercase();
        if ["amdxdna", "xdna", "strix", "krackan", "npu4", "npu5", "npu6"].iter().any(|k| combined.contains(k)) {
            caps.has_amd_xdna2_npu = true;
            caps.xdna_device_name.get_or_insert_with(|| name.unwrap_or_else(|| "amdxdna".into()));
        } else if ["intel_vpu", "ivpu", "intel"].iter().any(|k| combined.contains(k)) {
            caps.has_intel_openvino_npu = true;
        } else if ["zhouyi", "cix", "aipu"].iter().any(|k| combined.contains(k)) {
            caps.has_cix_zhouyi_npu = true;
        }
    }
}

fn probe_kfd_gfx1151() -> bool {
    let Ok(entries) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return false };
    entries.flatten().any(|e| {
        std::fs::read_to_string(e.path().join("properties"))
            .map(|p| p.contains("gfx_target_version 110501") || p.contains("gfx1151"))
            .unwrap_or(false)
    })
}

/// Fast, non-blocking probe of the current host's accelerator topology.
pub fn probe_host_topology() -> HostAcceleratorTopology {
    let mut caps = HostHardwareCaps {
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        accelerator_override: std::env::var(ACCELERATOR_OVERRIDE_ENV).ok().filter(|v| !v.trim().is_empty()),
        nvidia_gpu_arch: std::env::var(NVIDIA_GPU_ARCH_ENV).ok().filter(|v| !v.trim().is_empty()),
        ..HostHardwareCaps::default()
    };
    caps.has_apple_silicon = caps.os == "macos" && caps.arch == "aarch64";
    if let Some(ref arch) = caps.nvidia_gpu_arch {
        caps.has_nvidia_cuda = true;
        if is_gb10_arch(arch) {
            caps.has_nvidia_gb10_sm121 = true;
            caps.unified_memory_gib = Some(128);
        }
    }
    if caps.os == "linux" {
        if Path::new("/dev/accel/accel0").exists() || Path::new("/sys/class/accel").exists() {
            probe_accel_sysfs(&mut caps);
        }
        if Path::new("/dev/kfd").exists() {
            caps.has_vulkan_gpu = true;
            caps.has_amd_gfx1151_igpu = probe_kfd_gfx1151() || caps.has_amd_xdna2_npu;
        }
        if Path::new("/dev/nvidia0").exists() {
            caps.has_nvidia_cuda = true;
            if caps.arch == "aarch64" {
                let dt = std::fs::read_to_string("/proc/device-tree/model").unwrap_or_default().to_ascii_lowercase();
                if dt.contains("gb10") || dt.contains("spark") {
                    caps.has_nvidia_gb10_sm121 = true;
                    caps.nvidia_gpu_arch = Some("sm_121".into());
                    caps.unified_memory_gib = Some(128);
                }
            }
        }
        if Path::new("/dev/dri/renderD128").exists() {
            caps.has_vulkan_gpu = true;
        }
    }
    plan_host_placement(&caps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strix_halo_isolates_speech_kai_embeddings_on_xdna2() {
        let topo = plan_host_placement(&HostHardwareCaps {
            os: "linux".into(), arch: "x86_64".into(), has_amd_xdna2_npu: true,
            xdna_device_name: Some("RyzenAI-npu5".into()), has_amd_gfx1151_igpu: true,
            has_vulkan_gpu: true, unified_memory_gib: Some(128), ..Default::default()
        });
        assert_eq!(topo.profile_name, "amd-strix-halo-xdna2-gfx1151");
        assert_eq!(topo.primary_device, AcceleratorDevice::AmdRocmGfx1151);
        assert_eq!(topo.npu_device, Some(AcceleratorDevice::AmdXdna2Npu));
        for kind in WorkloadKind::NPU_OFFLOADABLE {
            let p = topo.placement(kind).unwrap();
            assert_eq!((p.device, p.precision.as_str()), (AcceleratorDevice::AmdXdna2Npu, "BF16/INT8"));
            assert!(p.rationale.contains("0% iGPU"));
        }
        for kind in WorkloadKind::GEN_3 {
            assert_eq!(topo.placement(kind).unwrap().device, AcceleratorDevice::AmdRocmGfx1151);
        }
    }

    #[test]
    fn dgx_spark_gb10_uses_concurrent_cuda_streams_without_npu() {
        let topo = plan_host_placement(&HostHardwareCaps {
            os: "linux".into(), arch: "aarch64".into(), has_nvidia_gb10_sm121: true,
            has_nvidia_cuda: true, nvidia_gpu_arch: Some("sm_121".into()),
            unified_memory_gib: Some(128), ..Default::default()
        });
        assert_eq!((topo.profile_name.as_str(), topo.npu_device), ("nvidia-dgx-spark-gb10-sm121", None));
        assert!(topo.notes.iter().any(|n| n.contains("5-10x")));
        for kind in [WorkloadKind::LlmDecode, WorkloadKind::VisionEncoder] {
            let p = topo.placement(kind).unwrap();
            assert_eq!((p.device, p.precision.as_str(), p.concurrent_stream.as_str()),
                (AcceleratorDevice::NvidiaBlackwellGb10, "NVFP4/BF16", "gb10-cuda-graph-primary"));
        }
        for kind in [WorkloadKind::AsrEncoder, WorkloadKind::TtsSynthesizer, WorkloadKind::VadWakeWord, WorkloadKind::KaiUiDecision, WorkloadKind::Embeddings] {
            let p = topo.placement(kind).unwrap();
            assert_eq!((p.device, p.precision.as_str(), p.concurrent_stream.as_str()),
                (AcceleratorDevice::NvidiaBlackwellGb10, "FP8/BF16", "gb10-cuda-concurrent-lowlat"));
        }
    }

    #[test]
    fn intel_openvino_apple_override_and_cpu_cover_all_workloads() {
        let intel = plan_host_placement(&HostHardwareCaps { has_intel_openvino_npu: true, has_vulkan_gpu: true, ..Default::default() });
        assert_eq!(intel.placement(WorkloadKind::AsrEncoder).unwrap().device, AcceleratorDevice::IntelOpenVinoNpu);
        assert_eq!(intel.placement(WorkloadKind::LlmDecode).unwrap().device, AcceleratorDevice::VulkanGpu);

        let apple = plan_host_placement(&HostHardwareCaps { os: "macos".into(), arch: "aarch64".into(), has_apple_silicon: true, ..Default::default() });
        assert_eq!(apple.workloads_on(AcceleratorDevice::AppleMetalAne).len(), WorkloadKind::ALL.len());

        let cpu = plan_host_placement(&HostHardwareCaps::default());
        assert_eq!(cpu.workloads_on(AcceleratorDevice::CpuSimd).len(), WorkloadKind::ALL.len());

        let spark = plan_host_placement(&HostHardwareCaps { accelerator_override: Some("dgx-spark".into()), ..Default::default() });
        assert_eq!(spark.primary_device, AcceleratorDevice::NvidiaBlackwellGb10);
        assert_eq!(probe_host_topology().placements.len(), WorkloadKind::ALL.len());
    }
}
