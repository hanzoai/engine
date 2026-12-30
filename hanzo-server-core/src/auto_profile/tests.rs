use super::*;

#[test]
fn auto_profile_covers_all_hardware_classes() {
    let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
    assert_eq!(blackwell.profile_name, "nvidia-blackwell-cuda");
    assert_eq!(blackwell.kv_cache_dtype, "F8E4M3");
    assert!(blackwell.paged_attn_default);
    assert!(blackwell.decode_graphs);
    assert!(blackwell.chunked_wy_gdn);
    assert!(blackwell.qsa_sparse_prefill);

    let ampere = AutoHardwareProfile::for_backend("cuda", Some(80), false);
    assert_eq!(ampere.profile_name, "nvidia-ampere-cuda");
    assert_eq!(ampere.kv_cache_dtype, "Auto");

    let metal = AutoHardwareProfile::for_backend("metal", None, false);
    assert_eq!(metal.profile_name, "apple-silicon-metal");
    assert_eq!(metal.decode_graphs, !metal_graphs_env_disabled());
    assert!(metal.chunked_wy_gdn);
    assert!(metal.qsa_sparse_prefill);

    let ios = AutoHardwareProfile::for_backend("metal", None, true);
    assert_eq!(ios.profile_name, "ios-mobile-metal");
    assert_eq!(ios.recommended_max_seqs, 2);

    let rocm = AutoHardwareProfile::for_backend("rocm", None, false);
    assert_eq!(rocm.profile_name, "amd-strix-halo-rocm");
    assert!(rocm.decode_graphs);

    let vulkan = AutoHardwareProfile::for_backend("vulkan", None, false);
    assert_eq!(vulkan.profile_name, "vulkan-generic");
    assert!(vulkan.vulkan.is_none());
    assert!(vulkan.qsa_sparse_prefill);

    let cpu = AutoHardwareProfile::for_backend("cpu", None, false);
    assert_eq!(cpu.profile_name, "cpu-portable");
    assert!(!cpu.paged_attn_default);
}

#[test]
fn zero_flag_max_seqs_and_kv_cache_adapt_to_unified_headroom() {
    let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
    let cpu = AutoHardwareProfile::for_backend("cpu", None, false);

    // Ample headroom keeps hardware-recommended max_seqs and full-precision Auto KV cache.
    assert_eq!(blackwell.resolve_max_seqs(None, Some(32 * GIB)), 16);
    assert_eq!(cpu.resolve_max_seqs(None, Some(32 * GIB)), 4);
    assert_eq!(
        blackwell.resolve_kv_cache_type_with_headroom(
            PagedCacheType::Auto,
            None,
            Some(32_768),
            16,
            Some(32 * GIB),
        ),
        PagedCacheType::Q4 // 32768 * 16 = 524288 >= 262144
    );
    assert_eq!(
        blackwell.resolve_kv_cache_type_with_headroom(
            PagedCacheType::Auto,
            None,
            Some(8_192),
            4,
            Some(32 * GIB),
        ),
        PagedCacheType::Auto
    );

    // Moderate headroom (< 16 GiB) clamps max_seqs to <= 8; tight (< 8 GiB) clamps to <= 4
    // and promotes KV cache to compact Q4 with zero flags and zero env vars.
    assert_eq!(blackwell.resolve_max_seqs(None, Some(12 * GIB)), 8);
    assert_eq!(blackwell.resolve_max_seqs(None, Some(4 * GIB)), 4);
    assert_eq!(
        blackwell.resolve_kv_cache_type_with_headroom(
            PagedCacheType::Auto,
            None,
            Some(8_192),
            4,
            Some(4 * GIB),
        ),
        PagedCacheType::Q4
    );

    // Explicit --max-seqs and --pa-cache-type always win.
    assert_eq!(blackwell.resolve_max_seqs(Some(24), Some(4 * GIB)), 24);
    assert_eq!(
        blackwell.resolve_kv_cache_type_with_headroom(
            PagedCacheType::F8E4M3,
            None,
            Some(8_192),
            4,
            Some(4 * GIB),
        ),
        PagedCacheType::F8E4M3
    );
}

#[test]
fn speculative_encoding_reports_active_prefill_acceleration_and_hit_rate() {
    let profile = AutoHardwareProfile::for_backend("cuda", Some(121), false);
    let prefix = PrefixStats {
        mode: PrefixMode::Blocks(16),
        hits: 19,
        misses: 1,
        tokens_saved: 0,
        entries: 0,
        stores: 0,
        evicted: 0,
    };
    let enc = speculative_encoding_summary(&prefix, &profile);
    assert!(enc.qsa_sparse_prefill);
    assert!(enc.chunked_wy_gdn);
    assert!(enc.prefix_cache_enabled);
    assert_eq!(enc.prefix_cache_mode, "blocks(16)");
    assert_eq!(enc.prefix_cache_hit_rate, Some(0.95));
    assert!(enc.sparse_kv_tier.enabled);
    assert_eq!(enc.sparse_kv_tier.page_size, 64);
    assert_eq!(enc.sparse_kv_tier.hot_pages_per_session, 128);
    assert!(enc.sparse_kv_tier.radix_prefix_sharing);
}

#[test]
fn sparse_kv_tier_zero_config_defaults_cover_all_backends() {
    for (backend, sm, is_ios, expected_hot) in [
        ("cuda", Some(121), false, 128usize),
        ("cuda", Some(89), false, 128),
        ("cuda", Some(80), false, 64),
        ("metal", None, false, 128),
        ("metal", None, true, 32),
        ("rocm", None, false, 128),
        ("vulkan", None, false, 96),
        ("wgpu", None, false, 64),
        ("cpu", None, false, 64),
    ] {
        let profile = AutoHardwareProfile::for_backend(backend, sm, is_ios);
        assert!(profile.sparse_kv_tier.enabled);
        assert_eq!(profile.sparse_kv_tier.page_size, 64);
        assert_eq!(profile.sparse_kv_tier.hot_pages_per_session, expected_hot);
        assert!(profile.sparse_kv_tier.idle_flex_threshold_ms > 0);
        assert!(profile.sparse_kv_tier.radix_prefix_sharing);
    }

    let cpu_profile = AutoHardwareProfile::for_backend("cpu", None, false);
    cpu_profile.apply_runtime_defaults(&Device::Cpu);
    assert_eq!(AutoHardwareProfile::for_health(&Device::Cpu), cpu_profile);
    let global = SparseKvTierConfig::global().expect("global sparse kv tier config set");
    assert!(global.enabled);
    assert_eq!(global.page_size, 64);
}

#[test]
fn reported_kv_cache_dtype_follows_the_resolved_type() {
    // Blackwell recommends F8E4M3, but a short-context, low-concurrency workload
    // resolves to Auto (full precision); the profile must then report Auto.
    let mut blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
    assert_eq!(blackwell.kv_cache_dtype, "F8E4M3");
    let effective =
        blackwell.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(40_960), 4);
    assert_eq!(effective, PagedCacheType::Auto);
    blackwell.set_effective_kv_cache_type(effective);
    assert_eq!(blackwell.kv_cache_dtype, "Auto");

    // Long context resolves to Q4 and is reported as such.
    let mut long_ctx = AutoHardwareProfile::for_backend("cuda", Some(121), false);
    let effective =
        long_ctx.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(131_072), 1);
    long_ctx.set_effective_kv_cache_type(effective);
    assert_eq!(long_ctx.kv_cache_dtype, "Q4");
}

#[test]
fn auto_profile_selects_q4_and_q3_for_long_context_and_respects_overrides() {
    let metal = AutoHardwareProfile::for_backend("metal", None, false);
    let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
    let rocm = AutoHardwareProfile::for_backend("rocm", None, false);
    let vulkan = AutoHardwareProfile::for_backend("vulkan", None, false);

    for profile in [&metal, &blackwell, &rocm, &vulkan] {
        // Short context / default -> Auto
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(32_768), 4),
            PagedCacheType::Auto
        );
        // High-concurrency / >=128K context -> Q4
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(131_072), 1),
            PagedCacheType::Q4
        );
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(65_536), 4),
            PagedCacheType::Q4
        );
        // Ultra-long / 1M+ aggregate token demand -> Q3 Polar/TurboQuant
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(1_048_576), 1),
            PagedCacheType::Q3
        );
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(524_288), 2),
            PagedCacheType::Q3
        );
        // Explicit CLI override always wins over env and auto heuristics
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(
                PagedCacheType::F8E4M3,
                Some(PagedCacheType::Q3),
                Some(1_048_576),
                4
            ),
            PagedCacheType::F8E4M3
        );
        // Env override wins when CLI is Auto
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(
                PagedCacheType::Auto,
                Some(PagedCacheType::Q4),
                Some(4_096),
                1
            ),
            PagedCacheType::Q4
        );
        assert_eq!(
            profile.resolve_kv_cache_type_with_env(
                PagedCacheType::Auto,
                Some(PagedCacheType::Auto),
                Some(1_048_576),
                4
            ),
            PagedCacheType::Auto
        );
    }
}

#[test]
fn vulkan_auto_profile_distinguishes_intel_battlemage_core_ultra_and_amd() {
    use hanzo_engine::{
        classify_intel_arch, VulkanCoopMatCaps, VulkanDeviceType, VulkanVendor, VENDOR_ID_AMD,
        VENDOR_ID_APPLE, VENDOR_ID_ARM, VENDOR_ID_INTEL, VENDOR_ID_NVIDIA, VENDOR_ID_QUALCOMM,
    };
    const GIB: u64 = 1024 * 1024 * 1024;

    let xmx = VulkanCoopMatCaps {
        f16_16x16x16: true,
        f16_8x16x16: true,
        bf16_16x16x16: true,
        i8_16x16x16: false,
        active_f16_tile: Some((16, 16, 16)),
        shader_float16: true,
        shader_bfloat16: true,
        int_dot8: true,
    };

    let mk_info = |name: &str,
                   vendor_id: u32,
                   device_id: u32,
                   device_type: VulkanDeviceType,
                   vram_gib: u64,
                   sg: u32,
                   native_sg: u32,
                   pin: Option<u32>,
                   cm: VulkanCoopMatCaps| VulkanDeviceInfo {
        ordinal: 0,
        name: name.to_string(),
        vendor_id,
        device_id,
        vendor: VulkanVendor::from_vendor_id_and_name(vendor_id, name),
        device_type,
        intel_arch: classify_intel_arch(vendor_id, device_id, name, device_type),
        api_version_major: 1,
        api_version_minor: 3,
        api_version_patch: 281,
        device_local_bytes: vram_gib * GIB,
        available_memory_bytes: Some(vram_gib * GIB),
        has_memory_budget: true,
        subgroup_size: sg,
        native_subgroup_size: native_sg,
        required_subgroup_size: pin,
        coopmat: cm,
        supports_mmq_q4k_wave64: sg == 64 && cm.i8_16x16x16,
    };

    let b60 = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "Intel(R) Arc(TM) Pro B60 Graphics",
        VENDOR_ID_INTEL,
        0xe211,
        VulkanDeviceType::DiscreteGpu,
        24,
        32,
        16,
        Some(32),
        xmx,
    ));
    assert_eq!(b60.profile_name, "intel-arc-pro-b60-vulkan");
    assert!(b60.paged_attn_default);
    assert_eq!(b60.recommended_max_seqs, 16);
    assert!(b60.decode_graphs);
    assert!(b60.chunked_wy_gdn);
    let b60_vk = b60.vulkan.as_ref().expect("vulkan summary");
    assert!(!b60_vk.unified_memory);
    assert_eq!(b60_vk.vram_mib, 24 * 1024);
    assert_eq!(b60_vk.coopmat_f16_tile, Some((16, 16, 16)));
    assert!(b60_vk.coopmat_bf16_ready);

    let b50 = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "Intel(R) Arc(TM) Pro B50 Graphics",
        VENDOR_ID_INTEL,
        0xe210,
        VulkanDeviceType::DiscreteGpu,
        16,
        32,
        16,
        Some(32),
        xmx,
    ));
    assert_eq!(b50.profile_name, "intel-arc-pro-b50-vulkan");
    assert!(b50.paged_attn_default);
    assert_eq!(b50.recommended_max_seqs, 12);

    let b580 = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "Intel(R) Arc(TM) B580 Graphics",
        VENDOR_ID_INTEL,
        0xe20b,
        VulkanDeviceType::DiscreteGpu,
        12,
        32,
        16,
        Some(32),
        xmx,
    ));
    assert_eq!(b580.profile_name, "intel-arc-b580-vulkan");
    assert!(b580.paged_attn_default);
    assert_eq!(b580.recommended_max_seqs, 8);

    let xe2_igpu = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "Intel(R) Arc(TM) 140V GPU (LNL)",
        VENDOR_ID_INTEL,
        0x64a0,
        VulkanDeviceType::IntegratedGpu,
        32,
        32,
        16,
        Some(32),
        xmx,
    ));
    assert_eq!(xe2_igpu.profile_name, "intel-core-ultra-xe2-vulkan");
    assert!(!xe2_igpu.paged_attn_default);
    assert_eq!(xe2_igpu.recommended_max_seqs, 8);
    assert!(xe2_igpu.vulkan.as_ref().unwrap().unified_memory);

    let xe3_igpu = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "Intel(R) Arc(TM) B390 Graphics (PTL Xe3)",
        VENDOR_ID_INTEL,
        0xb080,
        VulkanDeviceType::IntegratedGpu,
        16,
        32,
        16,
        Some(32),
        xmx,
    ));
    assert_eq!(xe3_igpu.profile_name, "intel-core-ultra-xe3-vulkan");
    assert!(!xe3_igpu.paged_attn_default);
    assert_eq!(xe3_igpu.recommended_max_seqs, 4);

    let amd_apu = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "AMD Radeon 8060S Graphics (RADV GFX1151)",
        VENDOR_ID_AMD,
        0x1586,
        VulkanDeviceType::IntegratedGpu,
        96,
        64,
        64,
        None,
        VulkanCoopMatCaps {
            f16_16x16x16: true,
            i8_16x16x16: true,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            int_dot8: true,
            ..Default::default()
        },
    ));
    assert_eq!(amd_apu.profile_name, "amd-radeon-apu-vulkan");
    assert!(!amd_apu.paged_attn_default);
    assert_eq!(amd_apu.recommended_max_seqs, 8);

    // AMD Radeon 780M (RDNA3 APU)
    let radeon_780m = AutoHardwareProfile::for_vulkan_device(&mk_info(
        "AMD Radeon 780M (RADV PHOENIX)",
        VENDOR_ID_AMD,
        0x15bf,
        VulkanDeviceType::IntegratedGpu,
        16,
        64,
        64,
        None,
        VulkanCoopMatCaps {
            f16_16x16x16: true,
            i8_16x16x16: true,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            int_dot8: true,
            ..Default::default()
        },
    ));
    assert_eq!(radeon_780m.profile_name, "amd-radeon-apu-vulkan");
    assert!(!radeon_780m.paged_attn_default);
    assert_eq!(radeon_780m.recommended_max_seqs, 4);
    let r780m_vk = radeon_780m.vulkan.as_ref().expect("radeon 780m summary");
    assert_eq!(r780m_vk.vendor, "amd");
    assert_eq!(r780m_vk.architecture, "amd-rdna-w64");
    assert!(r780m_vk.unified_memory);

    // ARM Mali-G720 (0x13B5), Qualcomm Adreno (0x5143), Apple (0x106B), NVIDIA (0x10DE),
    // and unknown vendor fallback (0xFFFF) must NEVER fall through to intel-arc-xe2-vulkan.
    for (name, vendor_id, dev_type, sg, expected_profile, expected_vendor, expected_arch) in [
        (
            "Mali-G720 (PanVK)",
            VENDOR_ID_ARM,
            VulkanDeviceType::IntegratedGpu,
            16,
            "arm-mali-vulkan",
            "arm",
            "arm-mali",
        ),
        (
            "Mali-G720-Immortalis MC12",
            VENDOR_ID_ARM,
            VulkanDeviceType::IntegratedGpu,
            16,
            "arm-mali-vulkan",
            "arm",
            "arm-mali",
        ),
        (
            "Immortalis-G925",
            VENDOR_ID_ARM,
            VulkanDeviceType::IntegratedGpu,
            16,
            "arm-mali-vulkan",
            "arm",
            "arm-mali",
        ),
        (
            "Panfrost G720",
            0,
            VulkanDeviceType::IntegratedGpu,
            16,
            "arm-mali-vulkan",
            "arm",
            "arm-mali",
        ),
        (
            "ARM Generic GPU",
            VENDOR_ID_ARM,
            VulkanDeviceType::IntegratedGpu,
            16,
            "arm-vulkan",
            "arm",
            "arm-vulkan",
        ),
        (
            "Turnip Adreno (TM) 740",
            VENDOR_ID_QUALCOMM,
            VulkanDeviceType::IntegratedGpu,
            64,
            "qualcomm-adreno-vulkan",
            "qualcomm",
            "qualcomm-adreno",
        ),
        (
            "Adreno (TM) 750",
            VENDOR_ID_QUALCOMM,
            VulkanDeviceType::IntegratedGpu,
            64,
            "qualcomm-adreno-vulkan",
            "qualcomm",
            "qualcomm-adreno",
        ),
        (
            "Freedreno Turnip A750",
            0,
            VulkanDeviceType::IntegratedGpu,
            64,
            "qualcomm-adreno-vulkan",
            "qualcomm",
            "qualcomm-adreno",
        ),
        (
            "Qualcomm Generic GPU",
            VENDOR_ID_QUALCOMM,
            VulkanDeviceType::IntegratedGpu,
            64,
            "qualcomm-vulkan",
            "qualcomm",
            "qualcomm-vulkan",
        ),
        (
            "Apple M4 Max",
            VENDOR_ID_APPLE,
            VulkanDeviceType::IntegratedGpu,
            32,
            "apple-silicon-vulkan",
            "apple",
            "apple-w32",
        ),
        (
            "NVIDIA GeForce RTX 4090",
            VENDOR_ID_NVIDIA,
            VulkanDeviceType::DiscreteGpu,
            32,
            "nvidia-vulkan",
            "nvidia",
            "nvidia-w32",
        ),
        (
            "Unknown Vendor GPU",
            0xffff,
            VulkanDeviceType::IntegratedGpu,
            32,
            "vulkan-generic",
            "other",
            "vulkan-generic",
        ),
    ] {
        let detected = AutoHardwareProfile::for_vulkan_device(&mk_info(
            name,
            vendor_id,
            0,
            dev_type,
            12,
            sg,
            sg,
            None,
            VulkanCoopMatCaps::default(),
        ));
        assert_eq!(detected.profile_name, expected_profile, "adapter={name}");
        assert_ne!(
            detected.profile_name, "intel-arc-xe2-vulkan",
            "non-Intel adapter {name} must never be labeled intel-arc-xe2-vulkan"
        );
        let vk = detected.vulkan.as_ref().expect("vulkan summary");
        assert_eq!(vk.vendor, expected_vendor, "adapter={name}");
        assert_eq!(vk.architecture, expected_arch, "adapter={name}");
        assert_eq!(vk.device_name, name);
    }
}

#[test]
fn rocm_auto_profile_covers_instinct_cdna2_3_4_and_rdna_generations() {
    use hanzo_engine::classify_rocm_device;
    const GIB: u64 = 1024 * 1024 * 1024;

    let mi355x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Instinct MI355X",
        "gfx950",
        288 * GIB,
        None,
        Some(64),
        Some(false),
        Some(0x75a0),
        Some(256),
        None,
    ));
    assert_eq!(mi355x.profile_name, "amd-instinct-mi355x-rocm");
    assert_eq!(mi355x.backend, "rocm");
    assert_eq!(mi355x.kv_cache_dtype, "F8E4M3");
    assert!(mi355x.paged_attn_default);
    assert_eq!(mi355x.recommended_max_seqs, 128);
    assert!(mi355x.decode_graphs);
    let mi355x_r = mi355x.rocm.as_ref().expect("rocm summary");
    assert_eq!(mi355x_r.gcn_arch, "gfx950");
    assert_eq!(mi355x_r.arch_family, "CDNA4");
    assert!(!mi355x_r.unified_memory);
    assert_eq!(mi355x_r.wavefront_size, 64);
    assert_eq!(mi355x_r.recommended_max_context_len, 262_144);
    assert!(mi355x_r.fp8_mfma_ready);
    assert!(mi355x_r.mxfp4_mfma_ready);
    assert!(mi355x_r.bf16_mfma_ready);
    assert!(!mi355x_r.fp8_kernel_compiled);
    assert!(!mi355x_r.mxfp4_kernel_compiled);

    let mi325x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Instinct MI325X",
        "gfx942:sramecc+:xnack-",
        256 * GIB,
        None,
        Some(64),
        Some(false),
        Some(0x74a5),
        Some(304),
        None,
    ));
    assert_eq!(mi325x.profile_name, "amd-instinct-mi325x-rocm");
    assert_eq!(mi325x.kv_cache_dtype, "F8E4M3");
    assert_eq!(mi325x.recommended_max_seqs, 96);
    assert_eq!(
        mi325x.rocm.as_ref().unwrap().recommended_max_context_len,
        262_144
    );
    assert!(!mi325x.rocm.as_ref().unwrap().unified_memory);

    let mi300x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Instinct MI300X",
        "gfx942:sramecc+:xnack-",
        192 * GIB,
        None,
        Some(64),
        Some(false),
        Some(0x74a1),
        Some(304),
        None,
    ));
    assert_eq!(mi300x.profile_name, "amd-instinct-mi300x-rocm");
    assert_eq!(mi300x.kv_cache_dtype, "F8E4M3");
    assert_eq!(mi300x.recommended_max_seqs, 64);
    assert_eq!(
        mi300x.rocm.as_ref().unwrap().recommended_max_context_len,
        262_144
    );
    assert!(!mi300x.rocm.as_ref().unwrap().unified_memory);

    let mi300a = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Instinct MI300A",
        "gfx942",
        128 * GIB,
        None,
        Some(64),
        Some(true),
        Some(0x74a0),
        Some(228),
        None,
    ));
    assert_eq!(mi300a.profile_name, "amd-instinct-mi300a-rocm");
    assert_eq!(mi300a.recommended_max_seqs, 32);
    assert!(mi300a.rocm.as_ref().unwrap().unified_memory);

    let mi250x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Instinct MI250X",
        "gfx90a",
        64 * GIB,
        None,
        Some(64),
        Some(false),
        Some(0x7408),
        Some(110),
        None,
    ));
    assert_eq!(mi250x.profile_name, "amd-instinct-cdna2-rocm");
    assert_eq!(mi250x.kv_cache_dtype, "Auto");
    assert_eq!(mi250x.recommended_max_seqs, 32);
    assert!(!mi250x.rocm.as_ref().unwrap().unified_memory);
    assert!(mi250x.rocm.as_ref().unwrap().bf16_mfma_ready);
    assert!(!mi250x.rocm.as_ref().unwrap().fp8_mfma_ready);

    let rdna4 = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Radeon RX 9070 XT",
        "gfx1201",
        16 * GIB,
        None,
        Some(32),
        Some(false),
        Some(0x7550),
        Some(64),
        None,
    ));
    assert_eq!(rdna4.profile_name, "amd-radeon-rdna4-rocm");
    assert!(!rdna4.rocm.as_ref().unwrap().unified_memory);
    assert_eq!(rdna4.rocm.as_ref().unwrap().wavefront_size, 32);
    assert!(rdna4.rocm.as_ref().unwrap().fp8_mfma_ready);

    let halo = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Radeon 8060S Graphics",
        "gfx1151",
        128 * GIB,
        None,
        Some(32),
        Some(true),
        Some(0x1586),
        Some(40),
        None,
    ));
    assert_eq!(halo.profile_name, "amd-strix-halo-rocm");
    assert!(halo.rocm.as_ref().unwrap().unified_memory);
    assert_eq!(halo.rocm.as_ref().unwrap().wavefront_size, 32);

    let rdna3 = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
        0,
        "AMD Radeon RX 7900 XTX",
        "gfx1100",
        24 * GIB,
        None,
        Some(32),
        Some(false),
        Some(0x744c),
        Some(96),
        None,
    ));
    assert_eq!(rdna3.profile_name, "amd-radeon-rdna3-rocm");
    assert!(!rdna3.rocm.as_ref().unwrap().unified_memory);
    assert_eq!(rdna3.rocm.as_ref().unwrap().wavefront_size, 32);
}

#[test]
fn wgpu_auto_profile_covers_xbox_consoles_bc250_handhelds_and_desktop_gpus() {
    // 1. Xbox Series S (DX12, 8 GiB Dev Mode unified) -> Zen Nano tier, eager attention.
    let series_s = classify_wgpu_profile(
        "AMD Radeon Graphics (Xbox Series S)",
        "Dx12",
        8 * GIB,
        true,
        true,
    );
    assert_eq!(series_s.profile_name, "xbox-series-s-wgpu-dx12");
    assert_eq!(series_s.backend, "wgpu");
    assert_eq!(series_s.kv_cache_dtype, "Q4");
    assert!(!series_s.paged_attn_default);
    assert!(!series_s.decode_graphs);
    assert!(!series_s.qsa_sparse_prefill);
    assert!(!series_s.dflash_auto_discover);
    assert_eq!(series_s.recommended_max_seqs, 2);
    assert_eq!(series_s.sparse_kv_tier.gpu_hot_budget_mib, 512);
    assert_eq!(series_s.sparse_kv_tier.hot_pages_per_session, 32);
    let s_meta = series_s.wgpu.as_ref().expect("wgpu summary");
    assert_eq!(s_meta.graphics_backend, "dx12");
    assert_eq!(s_meta.memory_tier, WgpuMemoryTier::ZenNano);
    assert!(s_meta.unified_memory);
    assert!(s_meta.shader_f16);
    assert_eq!(s_meta.compute_dtype, "F16");
    assert_eq!(s_meta.recommended_prefill_chunk, 1024);

    // 2. Xbox Series X (DX12, 16 GiB & 13.5 GiB Dev Mode unified) -> Zen 7 Mini tier.
    for mem in [13_500_000_000usize, 16 * GIB] {
        let series_x = classify_wgpu_profile(
            "AMD Radeon Graphics (Xbox Series X)",
            "Dx12",
            mem,
            true,
            true,
        );
        assert_eq!(series_x.profile_name, "xbox-series-x-wgpu-dx12");
        assert_eq!(series_x.backend, "wgpu");
        assert_eq!(series_x.kv_cache_dtype, "Int8");
        assert!(!series_x.paged_attn_default);
        assert!(!series_x.decode_graphs);
        assert!(series_x.qsa_sparse_prefill);
        assert_eq!(series_x.recommended_max_seqs, 4);
        assert_eq!(series_x.sparse_kv_tier.gpu_hot_budget_mib, 1024);
        assert_eq!(series_x.sparse_kv_tier.hot_pages_per_session, 64);
        let x_meta = series_x.wgpu.as_ref().expect("wgpu summary");
        assert_eq!(x_meta.graphics_backend, "dx12");
        assert_eq!(x_meta.memory_tier, WgpuMemoryTier::Zen7Mini);
        assert!(x_meta.unified_memory);
        assert_eq!(x_meta.recommended_prefill_chunk, 1024);
    }

    // 3. AMD BC-250 / Oberon (Vulkan, 16 GiB unified) -> Zen 7 Mini tier.
    let bc250 = classify_wgpu_profile("AMD BC-250 (Oberon)", "Vulkan", 16 * GIB, true, true);
    assert_eq!(bc250.profile_name, "amd-bc250-oberon-wgpu-vulkan");
    assert_eq!(bc250.backend, "wgpu");
    assert_eq!(bc250.kv_cache_dtype, "Int8");
    assert!(!bc250.paged_attn_default);
    assert!(!bc250.decode_graphs);
    assert!(bc250.qsa_sparse_prefill);
    assert_eq!(bc250.recommended_max_seqs, 4);
    assert_eq!(bc250.sparse_kv_tier.gpu_hot_budget_mib, 1024);
    assert_eq!(bc250.sparse_kv_tier.hot_pages_per_session, 64);
    let bc_meta = bc250.wgpu.as_ref().expect("wgpu summary");
    assert_eq!(bc_meta.graphics_backend, "vulkan");
    assert_eq!(bc_meta.memory_tier, WgpuMemoryTier::Zen7Mini);
    assert!(bc_meta.unified_memory);
    assert_eq!(bc_meta.recommended_prefill_chunk, 1024);

    // 4. ROG Ally X (DX12, 24 GiB unified) & Strix Halo (Vulkan, 96 GiB unified) -> Full tier.
    let ally_x = classify_wgpu_profile(
        "AMD Radeon 780M Graphics (ROG Ally X)",
        "Dx12",
        24 * GIB,
        true,
        true,
    );
    assert_eq!(ally_x.profile_name, "amd-rog-ally-x-wgpu-dx12");
    assert_eq!(ally_x.kv_cache_dtype, "Auto");
    assert!(!ally_x.paged_attn_default);
    assert!(!ally_x.decode_graphs);
    assert!(ally_x.qsa_sparse_prefill);
    assert_eq!(ally_x.recommended_max_seqs, 8);
    assert_eq!(ally_x.sparse_kv_tier.gpu_hot_budget_mib, 2048);
    assert_eq!(ally_x.sparse_kv_tier.hot_pages_per_session, 96);
    assert_eq!(
        ally_x.wgpu.as_ref().unwrap().memory_tier,
        WgpuMemoryTier::Full
    );

    let strix_halo = classify_wgpu_profile(
        "AMD Radeon 8060S Graphics (RADV GFX1151)",
        "Vulkan",
        96 * GIB,
        true,
        true,
    );
    assert_eq!(strix_halo.profile_name, "amd-strix-halo-wgpu-vulkan");
    assert_eq!(strix_halo.kv_cache_dtype, "Auto");
    assert!(!strix_halo.paged_attn_default);
    assert!(!strix_halo.decode_graphs);
    assert_eq!(strix_halo.recommended_max_seqs, 12);
    assert_eq!(strix_halo.sparse_kv_tier.gpu_hot_budget_mib, 4096);
    assert_eq!(strix_halo.sparse_kv_tier.hot_pages_per_session, 128);
    assert_eq!(
        strix_halo.wgpu.as_ref().unwrap().memory_tier,
        WgpuMemoryTier::Full
    );

    // 5. Discrete desktop DX12 / Vulkan adapters (RTX 4090, RX 7900 XTX, Arc Pro B60).
    let rtx4090_dx12 =
        classify_wgpu_profile("NVIDIA GeForce RTX 4090", "Dx12", 24 * GIB, false, true);
    assert_eq!(rtx4090_dx12.profile_name, "nvidia-desktop-wgpu-dx12");
    assert_eq!(rtx4090_dx12.kv_cache_dtype, "Auto");
    assert!(!rtx4090_dx12.paged_attn_default);
    assert!(!rtx4090_dx12.decode_graphs);
    assert_eq!(rtx4090_dx12.recommended_max_seqs, 16);
    assert_eq!(rtx4090_dx12.sparse_kv_tier.gpu_hot_budget_mib, 4096);
    assert_eq!(rtx4090_dx12.sparse_kv_tier.hot_pages_per_session, 128);
    assert!(!rtx4090_dx12.wgpu.as_ref().unwrap().unified_memory);

    let rx7900xtx_vk =
        classify_wgpu_profile("AMD Radeon RX 7900 XTX", "Vulkan", 24 * GIB, false, true);
    assert_eq!(rx7900xtx_vk.profile_name, "amd-desktop-wgpu-vulkan");
    assert!(!rx7900xtx_vk.paged_attn_default);
    assert!(!rx7900xtx_vk.decode_graphs);
    assert_eq!(rx7900xtx_vk.recommended_max_seqs, 16);

    // No SHADER_F16 falls back to F32 compute dtype and halves concurrency cap.
    let rtx_no_f16 =
        classify_wgpu_profile("NVIDIA GeForce RTX 4090", "Vulkan", 24 * GIB, false, false);
    assert_eq!(rtx_no_f16.recommended_max_seqs, 8);
    assert_eq!(rtx_no_f16.wgpu.as_ref().unwrap().compute_dtype, "F32");
    assert!(!rtx_no_f16.wgpu.as_ref().unwrap().shader_f16);

    // Generic `for_backend("wgpu", ...)` fallback never forces graphs or paged-attn.
    let generic_wgpu = AutoHardwareProfile::for_backend("wgpu", None, false);
    assert_eq!(generic_wgpu.profile_name, "wgpu-generic");
    assert_eq!(generic_wgpu.backend, "wgpu");
    assert!(!generic_wgpu.paged_attn_default);
    assert!(!generic_wgpu.decode_graphs);
    assert_eq!(generic_wgpu.recommended_max_seqs, 4);
    assert!(generic_wgpu.wgpu.is_none());
}

#[test]
fn metal_auto_profile_graphs_default_true_and_respects_env_overrides() {
    // Unset -> enabled (matches perf_flags::metal_graphs_enabled() default true).
    assert!(!graphs_env_disabled_from(METAL_GRAPHS_ENV_KEYS, |_| None));
    // Explicit disable via HANZO_METAL_GRAPHS=0 / METAL_GRAPHS=0 / ENGINE_METAL_GRAPHS=0 / GRAPHS=0 / PERF=0.
    for key in [
        "HANZO_METAL_GRAPHS",
        "METAL_GRAPHS",
        "ENGINE_METAL_GRAPHS",
        "GRAPHS",
        "ENGINE_GRAPHS",
        "HANZO_GRAPHS",
        "PERF",
    ] {
        for off in ["0", "false", "FALSE", "no", "off"] {
            assert!(
                graphs_env_disabled_from(METAL_GRAPHS_ENV_KEYS, |k| {
                    (k == key).then(|| off.to_string())
                }),
                "expected {key}={off} to disable metal graphs"
            );
        }
    }
    // Primary ENGINE_METAL_GRAPHS=1 overrides generic GRAPHS=0 / HANZO_METAL_GRAPHS=0.
    assert!(!graphs_env_disabled_from(METAL_GRAPHS_ENV_KEYS, |k| {
        match k {
            "ENGINE_METAL_GRAPHS" => Some("1".to_string()),
            "HANZO_METAL_GRAPHS" | "GRAPHS" => Some("0".to_string()),
            _ => None,
        }
    }));
}

#[test]
fn discrete_8gb_and_4gb_gpus_auto_select_zen8_low_vram_tiers_zero_flags() {
    const GIB_U64: u64 = 1024 * 1024 * 1024;

    // 1. 8 GB consumer discrete GPU (e.g. RTX 4060 / 5060 8GB CUDA, RX 7600 8GB ROCm)
    let rtx4060 = AutoHardwareProfile::for_discrete_gpu("cuda", Some(89), 8 * GIB_U64);
    assert_eq!(rtx4060.kv_cache_dtype, "Q4");
    assert_eq!(rtx4060.recommended_max_seqs, 2);
    assert!(!rtx4060.dflash_auto_discover);
    assert_eq!(
        rtx4060.resolve_kv_cache_type_with_headroom(PagedCacheType::Auto, None, None, 2, None),
        PagedCacheType::Q4
    );
    let low8 = rtx4060
        .low_vram_gpu
        .as_ref()
        .expect("8 GB discrete GPU must attach gpu8g summary");
    assert_eq!(low8.tier, "gpu8g");
    assert!(low8.vram_cap_mib <= 7_424, "cap must stay <= 7.25 GiB");
    assert!(low8.embed_on_host);
    assert_eq!(low8.ple_vram_bytes, 0);
    assert!(low8.hot_expert_cache_mib >= 4_096);
    assert!(low8.recommended_pa_memory_mb <= 320);

    // 2. 4 GB discrete GPU (e.g. RTX 3050 4GB CUDA / RX 6500 XT 4GB)
    let rtx3050_4g = AutoHardwareProfile::for_discrete_gpu("cuda", Some(86), 4 * GIB_U64);
    assert_eq!(rtx3050_4g.kv_cache_dtype, "Q4");
    assert_eq!(rtx3050_4g.recommended_max_seqs, 1);
    assert!(!rtx3050_4g.dflash_auto_discover);
    let low4 = rtx3050_4g
        .low_vram_gpu
        .as_ref()
        .expect("4 GB discrete GPU must attach gpu4g summary");
    assert_eq!(low4.tier, "gpu4g");
    assert!(low4.vram_cap_mib <= 3_584, "cap must stay <= 3.50 GiB");
    assert!(low4.embed_on_host);
    assert_eq!(low4.ple_vram_bytes, 0);
    assert!(low4.hot_expert_cache_mib >= 1_600);
    assert!(low4.recommended_pa_memory_mb <= 128);

    // 3. ROCm discrete 8 GB RDNA3 card auto-triggers gpu8g via `for_rocm_device`.
    let rx7600 = AutoHardwareProfile::for_rocm_device(&hanzo_engine::classify_rocm_device(
        0,
        "AMD Radeon RX 7600",
        "gfx1102",
        8 * GIB_U64,
        Some(7 * GIB_U64),
        Some(32),
        Some(false),
        None,
        Some(32),
        None,
    ));
    let rx_low = rx7600
        .low_vram_gpu
        .as_ref()
        .expect("RX 7600 8GB must auto-select gpu8g");
    assert_eq!(rx_low.tier, "gpu8g");
    assert_eq!(rx7600.kv_cache_dtype, "Q4");
    assert_eq!(rx7600.recommended_max_seqs, 2);

    // 4. 12 GB, 16 GB, 24 GB, 128 GB discrete GPUs keep 100% full-VRAM fast path (ZERO regression).
    for vram_gb in [12u64, 16, 24, 128] {
        let fast = AutoHardwareProfile::for_discrete_gpu("cuda", Some(89), vram_gb * GIB_U64);
        assert!(
            fast.low_vram_gpu.is_none(),
            "vram_gb={vram_gb} must NOT trigger low-VRAM offload"
        );
        assert_eq!(fast.kv_cache_dtype, "F8E4M3");
        assert_eq!(fast.recommended_max_seqs, 16);
    }

    // 5. Explicit VRAM budget override works cleanly even on a 24 GB GPU, and 4.2 / 8.2 GiB
    //    caps are preserved without silently clamping down to nominal 4.0 / 8.0 GiB card sizes.
    let mut overridden = AutoHardwareProfile::for_discrete_gpu("cuda", Some(89), 24 * GIB_U64);
    assert!(overridden.low_vram_gpu.is_none());
    overridden.apply_explicit_vram_budget(7 * GIB_U64);
    let ov = overridden
        .low_vram_gpu
        .as_ref()
        .expect("explicit 7 GiB budget must activate gpu8g");
    assert_eq!(ov.tier, "gpu8g");
    assert!(ov.vram_cap_mib <= 7 * 1024);
    assert_eq!(ov.ple_vram_bytes, 0);

    let cap_4_2 = (4.2 * (GIB_U64 as f64)) as u64;
    let mut ov_4_2 = AutoHardwareProfile::for_discrete_gpu("cuda", Some(89), 24 * GIB_U64);
    ov_4_2.apply_explicit_vram_budget(cap_4_2);
    let s_4_2 = ov_4_2.low_vram_gpu.as_ref().expect("4.2 GiB -> gpu4g");
    assert_eq!(s_4_2.tier, "gpu4g");
    assert_eq!(s_4_2.vram_cap_mib, cap_4_2 / (1024 * 1024));

    let cap_8_2 = (8.2 * (GIB_U64 as f64)) as u64;
    let mut ov_8_2 = AutoHardwareProfile::for_discrete_gpu("cuda", Some(89), 24 * GIB_U64);
    ov_8_2.apply_explicit_vram_budget(cap_8_2);
    let s_8_2 = ov_8_2.low_vram_gpu.as_ref().expect("8.2 GiB -> gpu8g");
    assert_eq!(s_8_2.tier, "gpu8g");
    assert_eq!(s_8_2.vram_cap_mib, cap_8_2 / (1024 * 1024));
}
