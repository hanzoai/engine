//! Hardware profile & driver capability classification for [`crate::models::compiled_graph`].
//!
//! Maps live runtime devices and probed backend descriptors (`CUDA` SM compute caps, `ROCm`
//! CDNA/RDNA arches, `Vulkan` RDNA2/RDNA3.5/RDNA4/Intel XMX/Wave32/Wave64, `Metal` Apple M1–M5,
//! `CPU` ARM64 AMX/NEON & x86-64 AVX-512-BF16/AVX-512/AVX2, and `NPU` XDNA2/OpenVINO/CIX) to
//! compiler [`HwProfile`]s and collision-free plan-cache driver tags.

use hanzo_kernel::compiler::HwProfile;
use hanzo_ml::Device;

/// Map a probed [`crate::VulkanDeviceInfo`] to its compiler [`HwProfile`] and plan-cache tag.
pub fn detect_hw_profile_for_vulkan_info(
    info: &crate::VulkanDeviceInfo,
) -> (HwProfile, &'static str) {
    let lower = info.name.to_ascii_lowercase();
    let is_amd = matches!(info.vendor, crate::VulkanVendor::Amd);
    if is_amd
        && (matches!(info.device_id, 0x7550..=0x755f)
            || lower.contains("rx 9070")
            || lower.contains("rx 9060")
            || lower.contains("rdna4")
            || lower.contains("gfx120"))
    {
        let tag = if info.subgroup_size == 64 {
            "vulkan-amd-rdna4-w64"
        } else {
            "vulkan-amd-rdna4-w32"
        };
        return (HwProfile::AmdRadeon8060S, tag);
    }
    let is_strix_halo = is_amd
        && (info.device_id == 0x1586
            || lower.contains("8060s")
            || lower.contains("strix halo")
            || lower.contains("gfx1151"));
    let profile = if info.is_amd_gfx1013() {
        HwProfile::AmdRdna2Console
    } else if is_strix_halo || info.is_amd_strix_halo() {
        HwProfile::AmdRadeon8060S
    } else if info.is_amd_rdna35_handheld() {
        HwProfile::AmdRdna35Handheld
    } else if info.subgroup_size == 64 {
        HwProfile::VulkanWave64
    } else {
        HwProfile::VulkanWave32
    };
    (profile, info.compiled_graph_driver_tag())
}

/// Map a probed [`crate::RocmDeviceInfo`] to its compiler [`HwProfile`] and plan-cache tag.
pub fn detect_hw_profile_for_rocm_info(info: &crate::RocmDeviceInfo) -> (HwProfile, &'static str) {
    const HANDHELD_UMA_LIMIT: u64 = 24 * 1024 * 1024 * 1024;
    let profile = if info.is_instinct() {
        HwProfile::AmdInstinct
    } else if info.is_unified_apu
        && matches!(info.arch, hanzo_quant::rocm_dispatch::RocmArch::Rdna35)
        && (info.short_gcn_arch() == "gfx1150" || info.vram_bytes <= HANDHELD_UMA_LIMIT)
    {
        HwProfile::AmdRdna35Handheld
    } else {
        HwProfile::AmdRadeon8060S
    };
    (profile, info.compiled_graph_driver_tag())
}

/// Map an Apple Silicon Metal architecture string or GPU name (e.g. `"applegpu_g16s"`,
/// `"applegpu_g15s"`, `"Apple M4 Max"`) to its compiler [`HwProfile`] and distinct plan-cache tag.
pub fn metal_hw_profile_for_arch(arch_or_name: &str) -> (HwProfile, &'static str) {
    let lower = arch_or_name.to_ascii_lowercase();
    if let Some(rest) = lower.split_once("applegpu_g").map(|(_, r)| r) {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(gen) = digits.parse::<u32>() {
            return match (gen, rest.chars().nth(digits.len())) {
                (g, _) if g >= 17 => (HwProfile::AppleM4Max, "metal-apple-m5-plus"),
                (16, Some('s' | 'd')) => (HwProfile::AppleM4Max, "metal-apple-m4-max"),
                (16, _) => (HwProfile::AppleM1Max, "metal-apple-m4"),
                (15, Some('s' | 'd')) => (HwProfile::AppleM1Max, "metal-apple-m3-max"),
                (15, _) => (HwProfile::AppleM1Max, "metal-apple-m3"),
                (14, _) => (HwProfile::AppleM1Max, "metal-apple-m2"),
                (13, _) => (HwProfile::AppleM1Max, "metal-apple-m1"),
                _ => (HwProfile::AppleM1Max, "metal-apple-silicon"),
            };
        }
    }
    if lower.contains("m5") {
        (HwProfile::AppleM4Max, "metal-apple-m5-plus")
    } else if lower.contains("m4 max") || lower.contains("m4 ultra") {
        (HwProfile::AppleM4Max, "metal-apple-m4-max")
    } else if lower.contains("m4") {
        (HwProfile::AppleM1Max, "metal-apple-m4")
    } else if lower.contains("m3 max") || lower.contains("m3 ultra") {
        (HwProfile::AppleM1Max, "metal-apple-m3-max")
    } else if lower.contains("m3") {
        (HwProfile::AppleM1Max, "metal-apple-m3")
    } else if lower.contains("m2") {
        (HwProfile::AppleM1Max, "metal-apple-m2")
    } else if lower.contains("m1") {
        (HwProfile::AppleM1Max, "metal-apple-m1")
    } else {
        (HwProfile::AppleM1Max, "metal-apple-silicon")
    }
}

/// Map host CPU SIMD/matrix capabilities to [`HwProfile`] and distinct plan-cache tag.
pub const fn detect_hw_profile_for_cpu_caps(
    is_aarch64: bool,
    has_apple_amx: bool,
    has_avx512_bf16: bool,
    has_avx512: bool,
    has_avx2: bool,
) -> (HwProfile, &'static str) {
    match (
        is_aarch64,
        has_apple_amx,
        has_avx512_bf16,
        has_avx512,
        has_avx2,
    ) {
        (true, true, _, _, _) => (HwProfile::Arm64Neon, "cpu-arm64-amx"),
        (true, false, _, _, _) => (HwProfile::Arm64Neon, "cpu-arm64-neon"),
        (false, _, true, _, _) => (HwProfile::X86Avx512, "cpu-x86_64-avx512-bf16"),
        (false, _, false, true, _) => (HwProfile::X86Avx512, "cpu-x86_64-avx512"),
        (false, _, false, false, true) => (HwProfile::X86Avx512, "cpu-x86_64-avx2"),
        (false, _, false, false, false) => (HwProfile::X86Avx512, "cpu-x86_64-scalar"),
    }
}

/// Map an NPU backend identifier (`"xdna2"`, `"openvino"`, `"cix"`) to [`HwProfile`].
pub fn detect_hw_profile_for_npu(backend: &str) -> (HwProfile, &'static str) {
    let lower = backend.to_ascii_lowercase();
    let tag = if lower.contains("xdna") || lower.contains("ryzen") {
        "npu-amd-xdna2"
    } else if lower.contains("openvino") || lower.contains("intel") {
        "npu-intel-openvino"
    } else if lower.contains("cix") {
        "npu-cix-sky1"
    } else {
        "npu-generic"
    };
    (HwProfile::AmdXdna2Npu, tag)
}

/// Map a runtime CUDA compute capability (`major * 10 + minor`, e.g. `80`..`121`) to its
/// compiler [`HwProfile`] and distinct SM driver capability tag so compiled plans never collide
/// or hardcode a single SM across Ampere (`sm_80`/`sm_86`/`sm_87`), Ada (`sm_89`), Hopper
/// (`sm_90`), and Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121a`).
pub fn cuda_hw_profile_for_sm(sm: Option<u32>) -> (HwProfile, &'static str) {
    match sm {
        Some(121) => (HwProfile::NvidiaGb10, "cuda-sm121"),
        Some(120) => (HwProfile::NvidiaDatacenter, "cuda-sm120"),
        Some(103) => (HwProfile::NvidiaDatacenter, "cuda-sm103"),
        Some(100) => (HwProfile::NvidiaDatacenter, "cuda-sm100"),
        Some(90) => (HwProfile::NvidiaDatacenter, "cuda-sm90"),
        Some(89) => (HwProfile::NvidiaDatacenter, "cuda-sm89"),
        Some(87) => (HwProfile::NvidiaDatacenter, "cuda-sm87"),
        Some(86) => (HwProfile::NvidiaDatacenter, "cuda-sm86"),
        Some(80) => (HwProfile::NvidiaDatacenter, "cuda-sm80"),
        Some(cap) if cap >= 121 => (HwProfile::NvidiaGb10, "cuda-sm12x-plus"),
        Some(cap) if cap >= 100 => (HwProfile::NvidiaDatacenter, "cuda-sm10x-plus"),
        Some(cap) if cap >= 90 => (HwProfile::NvidiaDatacenter, "cuda-sm9x"),
        Some(_) => (HwProfile::NvidiaDatacenter, "cuda-sm8x-or-older"),
        None => (HwProfile::NvidiaDatacenter, "cuda-generic"),
    }
}

/// Detect the compiler [`HwProfile`] and static driver capability tag for a live runtime [`Device`].
pub fn detect_hw_profile(device: &Device) -> (HwProfile, &'static str) {
    if device.is_cuda() {
        cuda_hw_profile_for_sm(crate::utils::normal::cuda_device_compute_cap(device))
    } else if device.is_metal() {
        #[cfg(feature = "metal")]
        if let Device::Metal(m) = device {
            return metal_hw_profile_for_arch(&m.metal_device().architecture_name());
        }
        (HwProfile::AppleM1Max, "metal-apple-silicon")
    } else if device.is_rocm() {
        if let Some(info) = crate::rocm_device_info(device) {
            detect_hw_profile_for_rocm_info(&info)
        } else {
            (HwProfile::AmdRadeon8060S, "rocm-hip-w64")
        }
    } else if device.is_vulkan() {
        if let Some(info) = crate::vulkan_device_info(device) {
            detect_hw_profile_for_vulkan_info(&info)
        } else {
            #[cfg(feature = "vulkan")]
            if let Device::Vulkan(vk) = device {
                if vk.subgroup_size() == 64 {
                    return (HwProfile::VulkanWave64, "vulkan-spirv-w64");
                }
            }
            (HwProfile::VulkanWave32, "vulkan-spirv-w32")
        }
    } else if device.is_cpu() {
        #[cfg(target_arch = "aarch64")]
        {
            let has_apple_amx = cfg!(all(target_os = "macos", feature = "accelerate"));
            detect_hw_profile_for_cpu_caps(true, has_apple_amx, false, false, false)
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let has_avx512_bf16 = std::arch::is_x86_feature_detected!("avx512bf16");
            let has_avx512 = std::arch::is_x86_feature_detected!("avx512f");
            let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
            detect_hw_profile_for_cpu_caps(false, false, has_avx512_bf16, has_avx512, has_avx2)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
        {
            detect_hw_profile_for_cpu_caps(false, false, false, false, false)
        }
    } else {
        (HwProfile::VulkanWave32, "generic-gpu")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_hw_profile_for_rocm_distinguishes_instinct_and_rdna_generations() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cases = [
            (
                "AMD Instinct MI355X",
                "gfx950",
                288 * GIB,
                HwProfile::AmdInstinct,
                "rocm-cdna4-w64",
            ),
            (
                "AMD Instinct MI300X",
                "gfx942:sramecc+:xnack-",
                192 * GIB,
                HwProfile::AmdInstinct,
                "rocm-cdna3-w64",
            ),
            (
                "AMD Instinct MI250X",
                "gfx90a",
                64 * GIB,
                HwProfile::AmdInstinct,
                "rocm-cdna2-w64",
            ),
            (
                "AMD Radeon RX 9070 XT",
                "gfx1201",
                16 * GIB,
                HwProfile::AmdRadeon8060S,
                "rocm-rdna4-w32",
            ),
            (
                "AMD Radeon 8060S Graphics",
                "gfx1151",
                128 * GIB,
                HwProfile::AmdRadeon8060S,
                "rocm-rdna35-w32",
            ),
            (
                "AMD Radeon 890M Graphics",
                "gfx1150",
                16 * GIB,
                HwProfile::AmdRdna35Handheld,
                "rocm-rdna35-w32",
            ),
            (
                "AMD Radeon RX 7900 XTX",
                "gfx1100",
                24 * GIB,
                HwProfile::AmdRadeon8060S,
                "rocm-rdna3-w32",
            ),
        ];
        for (name, arch, vram, expected_hw, expected_tag) in cases {
            let info = crate::classify_rocm_device(
                0, name, arch, vram, None, None, None, None, None, None,
            );
            let (hw, tag) = detect_hw_profile_for_rocm_info(&info);
            assert_eq!(hw, expected_hw, "hw profile mismatch for {name}");
            assert_eq!(tag, expected_tag, "driver tag mismatch for {name}");
        }
    }

    #[test]
    fn cuda_hw_profile_distinguishes_all_supported_sms() {
        let cases = [
            (Some(80), HwProfile::NvidiaDatacenter, "cuda-sm80"),
            (Some(86), HwProfile::NvidiaDatacenter, "cuda-sm86"),
            (Some(87), HwProfile::NvidiaDatacenter, "cuda-sm87"),
            (Some(89), HwProfile::NvidiaDatacenter, "cuda-sm89"),
            (Some(90), HwProfile::NvidiaDatacenter, "cuda-sm90"),
            (Some(100), HwProfile::NvidiaDatacenter, "cuda-sm100"),
            (Some(103), HwProfile::NvidiaDatacenter, "cuda-sm103"),
            (Some(120), HwProfile::NvidiaDatacenter, "cuda-sm120"),
            (Some(121), HwProfile::NvidiaGb10, "cuda-sm121"),
            (None, HwProfile::NvidiaDatacenter, "cuda-generic"),
        ];
        let mut seen_tags = std::collections::HashSet::new();
        for (sm, expected_hw, expected_tag) in cases {
            let (hw, tag) = cuda_hw_profile_for_sm(sm);
            assert_eq!(hw, expected_hw, "SM {sm:?} HwProfile mismatch");
            assert_eq!(tag, expected_tag, "SM {sm:?} driver tag mismatch");
            assert!(
                seen_tags.insert(tag),
                "duplicate driver tag {tag} for SM {sm:?}"
            );
        }
    }

    #[test]
    fn detect_hw_profile_covers_apple_vulkan_cpu_and_npu() {
        assert_eq!(
            metal_hw_profile_for_arch("applegpu_g16s"),
            (HwProfile::AppleM4Max, "metal-apple-m4-max")
        );
        assert_eq!(
            metal_hw_profile_for_arch("Apple M4 Max"),
            (HwProfile::AppleM4Max, "metal-apple-m4-max")
        );
        assert_eq!(
            metal_hw_profile_for_arch("applegpu_g16d"),
            (HwProfile::AppleM4Max, "metal-apple-m4-max")
        );
        assert_eq!(
            metal_hw_profile_for_arch("applegpu_g15s"),
            (HwProfile::AppleM1Max, "metal-apple-m3-max")
        );
        assert_eq!(
            metal_hw_profile_for_arch("applegpu_g13s"),
            (HwProfile::AppleM1Max, "metal-apple-m1")
        );
        assert_eq!(
            detect_hw_profile_for_cpu_caps(true, true, false, false, false),
            (HwProfile::Arm64Neon, "cpu-arm64-amx")
        );
        assert_eq!(
            detect_hw_profile_for_cpu_caps(true, false, false, false, false),
            (HwProfile::Arm64Neon, "cpu-arm64-neon")
        );
        assert_eq!(
            detect_hw_profile_for_cpu_caps(false, false, true, true, true),
            (HwProfile::X86Avx512, "cpu-x86_64-avx512-bf16")
        );
        assert_eq!(
            detect_hw_profile_for_cpu_caps(false, false, false, true, true),
            (HwProfile::X86Avx512, "cpu-x86_64-avx512")
        );
        assert_eq!(
            detect_hw_profile_for_cpu_caps(false, false, false, false, true),
            (HwProfile::X86Avx512, "cpu-x86_64-avx2")
        );
        assert_eq!(
            detect_hw_profile_for_npu("xdna2"),
            (HwProfile::AmdXdna2Npu, "npu-amd-xdna2")
        );
        assert_eq!(
            detect_hw_profile_for_npu("openvino"),
            (HwProfile::AmdXdna2Npu, "npu-intel-openvino")
        );
        assert_eq!(
            detect_hw_profile_for_npu("cix"),
            (HwProfile::AmdXdna2Npu, "npu-cix-sky1")
        );

        let mk_vk = |name: &str, device_id: u32, dtype, bytes, sg| crate::VulkanDeviceInfo {
            ordinal: 0,
            name: name.to_string(),
            vendor_id: crate::VENDOR_ID_AMD,
            device_id,
            vendor: crate::VulkanVendor::Amd,
            device_type: dtype,
            intel_arch: None,
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 0,
            device_local_bytes: bytes,
            available_memory_bytes: None,
            has_memory_budget: false,
            subgroup_size: sg,
            native_subgroup_size: sg,
            required_subgroup_size: None,
            coopmat: Default::default(),
            supports_mmq_q4k_wave64: false,
        };
        let rdna4 = mk_vk(
            "AMD Radeon RX 9070 XT (RADV GFX1201)",
            0x7550,
            crate::VulkanDeviceType::DiscreteGpu,
            16 << 30,
            32,
        );
        assert_eq!(
            detect_hw_profile_for_vulkan_info(&rdna4),
            (HwProfile::AmdRadeon8060S, "vulkan-amd-rdna4-w32")
        );
        let halo_clamped = mk_vk(
            "AMD Radeon 8060S Graphics (RADV GFX1151)",
            0x1586,
            crate::VulkanDeviceType::IntegratedGpu,
            16 << 30,
            64,
        );
        assert_eq!(
            detect_hw_profile_for_vulkan_info(&halo_clamped),
            (HwProfile::AmdRadeon8060S, "vulkan-spirv-w64")
        );
    }
}
