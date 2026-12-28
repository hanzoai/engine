//! Live silicon autodiscovery, deterministic hardware fingerprinting (`hw_fp`),
//! `<250 ms` micro-probing, unified-memory OOM guards, and SKU-free search bracket seeding.

use std::fmt;
use std::time::Instant;

use hanzo_ml::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

use super::profile::{GraphMode, KvCacheDtype};
use crate::cluster::{DisaggBreakEvenPolicy, DisaggWorkloadProfile};

const GIB: u64 = 1024 * 1024 * 1024;
const PROBE_BUDGET_MS: f64 = 180.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Cpu,
}

impl BackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }

    pub const fn native_graph_mode(self) -> GraphMode {
        match self {
            Self::Cuda => GraphMode::CudaGraph,
            Self::Rocm => GraphMode::HipGraph,
            Self::Metal => GraphMode::MetalCommandGraph,
            Self::Vulkan => GraphMode::VkGraph,
            Self::Cpu => GraphMode::Eager,
        }
    }

    pub const fn supports_fp8_kv(self) -> bool {
        matches!(self, Self::Cuda | Self::Rocm)
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HwIdentity {
    pub backend: BackendKind,
    pub device_name: String,
    pub arch: String,
    pub driver: String,
    pub vram_bytes: u64,
    pub engine_rev: String,
    pub unified_memory: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HwMicroProbe {
    pub mem_bandwidth_gbps: f64,
    pub cb_submit_overhead_us: f64,
    pub available_working_set_bytes: u64,
    pub available_ram_bytes: u64,
    pub total_ram_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nic_link_gbps: Option<f64>,
    pub probe_elapsed_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchBrackets {
    pub graph_modes: Vec<GraphMode>,
    pub graph_max_compute_per_buffer: Vec<usize>,
    pub kv_cache_dtypes: Vec<KvCacheDtype>,
    pub paged_block_sizes: Vec<usize>,
    pub prefill_chunk_sizes: Vec<usize>,
    pub moe_stacked_thresholds: Vec<usize>,
    pub speculative_draft_k: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safe_pa_context_len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_disagg_threshold_tokens: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HwDiscovery {
    pub hw_fp: String,
    pub identity: HwIdentity,
    pub probe: HwMicroProbe,
    pub brackets: SearchBrackets,
}

pub fn engine_revision_tag() -> String {
    let git_rev = crate::GIT_REVISION.trim();
    let pkg_ver = env!("CARGO_PKG_VERSION");
    if git_rev.is_empty() || git_rev == "unknown" {
        format!("v{pkg_ver}")
    } else {
        format!("v{pkg_ver}+{git_rev}")
    }
}

/// Deterministic `hw_fp = sha256(backend, device_name, arch, driver, vram_bytes, engine_rev)`.
pub fn compute_hw_fingerprint(identity: &HwIdentity) -> String {
    let mut h = Sha256::new();
    h.update(b"hanzo-engine-hwfp-v1\0");
    for s in [
        identity.backend.as_str(),
        identity.device_name.trim(),
        identity.arch.trim(),
        identity.driver.trim(),
    ] {
        h.update(u64::try_from(s.len()).unwrap_or(u64::MAX).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.update(identity.vram_bytes.to_le_bytes());
    let rev = identity.engine_rev.trim();
    h.update(u64::try_from(rev.len()).unwrap_or(u64::MAX).to_le_bytes());
    h.update(rev.as_bytes());
    hex::encode(h.finalize())
}

/// Live `(total_ram_bytes, available_ram_bytes)` via `/proc/meminfo` (Linux) or `sysinfo`.
pub fn query_host_ram_bytes() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    if let Ok(raw) = std::fs::read_to_string("/proc/meminfo") {
        let (mut tot, mut avl) = (None, None);
        for line in raw.lines() {
            let kb = |r: &str| r.split_whitespace().next()?.parse::<u64>().ok();
            if let Some(r) = line.strip_prefix("MemTotal:") {
                tot = kb(r);
            } else if let Some(r) = line.strip_prefix("MemAvailable:") {
                avl = kb(r);
            }
        }
        if let (Some(t), Some(a)) = (tot, avl) {
            let tb = t.saturating_mul(1024);
            return (tb, a.saturating_mul(1024).min(tb));
        }
    }
    let sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    let total = sys.total_memory();
    let reclaimable = total.saturating_sub(sys.used_memory());
    let avail = sys
        .available_memory()
        .max(reclaimable)
        .max(sys.free_memory())
        .min(total);
    (total, if avail > 0 { avail } else { total / 4 })
}

/// Unified-memory OOM guard computing a safe `--pa-context-len` ceiling so default 90%-VRAM
/// KV reservation never triggers `earlyoom` on shared-RAM UMA hosts (e.g. DGX GB10 + K3s VM).
pub fn compute_safe_pa_context_len(
    unified_memory: bool,
    total_vram_bytes: u64,
    available_ram_bytes: u64,
    estimated_model_bytes: u64,
    kv_bytes_per_tok: u64,
) -> Option<usize> {
    if !unified_memory || total_vram_bytes == 0 || available_ram_bytes == 0 {
        return None;
    }
    let floor = ((available_ram_bytes * 35) / 100)
        .max(8 * GIB)
        .min((available_ram_bytes * 45) / 100);
    let usable = available_ram_bytes.saturating_sub(floor);
    if (total_vram_bytes * 9) / 10 <= usable && available_ram_bytes * 4 >= total_vram_bytes * 3 {
        return None;
    }
    let post_model = if estimated_model_bytes > 0 {
        usable.saturating_sub(estimated_model_bytes)
    } else {
        usable / 2
    };
    let raw = (post_model / 2) / kv_bytes_per_tok.max(64 * 1024);
    let mut cap = match raw {
        t if t >= 32_768 => 32_768,
        t if t >= 16_384 => 16_384,
        t if t >= 8_192 => 8_192,
        t if t >= 4_096 => 4_096,
        _ => 2_048,
    };
    if available_ram_bytes * 100 < total_vram_bytes * 55 {
        cap = cap.min(if post_model < 8 * GIB { 2_048 } else { 4_096 });
    }
    Some(cap)
}

pub fn unified_memory_safe_pa_context_len(
    identity: &HwIdentity,
    estimated_model_bytes: u64,
) -> Option<usize> {
    if !identity.unified_memory {
        return None;
    }
    let (_, avail) = query_host_ram_bytes();
    compute_safe_pa_context_len(
        true,
        identity.vram_bytes,
        avail,
        estimated_model_bytes,
        262_144,
    )
}

/// Fast `<0.5 ms` silicon identity query with zero micro-probing or GPU allocation.
pub fn discover_hardware_identity(force_cpu: bool) -> HwIdentity {
    let rev = engine_revision_tag();
    let (ram, _) = query_host_ram_bytes();
    if !force_cpu {
        if let Some(id) = probe_gpu_identity(&rev, ram) {
            return id;
        }
    }
    let mut sys = System::new();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::everything());
    let name = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{} CPU", std::env::consts::ARCH));
    let (_, tag) = crate::detect_hw_profile(&Device::Cpu);
    HwIdentity {
        backend: BackendKind::Cpu,
        device_name: name,
        arch: tag.into(),
        driver: os_driver_string(),
        vram_bytes: ram,
        engine_rev: rev,
        unified_memory: true,
    }
}

pub fn discover_hardware(force_cpu: bool) -> HwDiscovery {
    let dev = select_live_device(force_cpu);
    discover_hardware_with_device(Some(&dev))
}

pub fn discover_hardware_with_device(device: Option<&Device>) -> HwDiscovery {
    let force_cpu = device.is_some_and(Device::is_cpu);
    let identity = discover_hardware_identity(force_cpu);
    let hw_fp = compute_hw_fingerprint(&identity);
    let live_dev = device
        .cloned()
        .unwrap_or_else(|| select_live_device(force_cpu));
    let probe = run_micro_probe(&live_dev, &identity);
    let brackets = build_search_brackets(&identity, &probe);
    HwDiscovery {
        hw_fp,
        identity,
        probe,
        brackets,
    }
}

fn select_live_device(force_cpu: bool) -> Device {
    if !force_cpu {
        #[cfg(feature = "cuda")]
        if let Ok(d) = Device::new_cuda(0) {
            return d;
        }
        #[cfg(feature = "rocm")]
        if let Ok(d) = Device::new_rocm(0) {
            return d;
        }
        #[cfg(feature = "metal")]
        if let Ok(d) = Device::new_metal(0) {
            return d;
        }
        #[cfg(feature = "vulkan")]
        if let Ok(d) = Device::new_vulkan(0) {
            return d;
        }
    }
    Device::Cpu
}

fn os_driver_string() -> String {
    format!(
        "{}-{}-k{}",
        System::name().unwrap_or_else(|| std::env::consts::OS.into()),
        System::os_version().unwrap_or_else(|| "unknown".into()),
        System::kernel_version().unwrap_or_else(|| "unknown".into()),
    )
}

fn probe_gpu_identity(rev: &str, ram: u64) -> Option<HwIdentity> {
    let _ = (rev, ram);
    #[cfg(feature = "cuda")]
    if let Ok(dev) = Device::new_cuda(0) {
        let unified = crate::utils::normal::is_integrated_gpu(&dev);
        let arch = crate::utils::normal::cuda_device_compute_cap(&dev)
            .map_or_else(|| "sm_unknown".into(), |c| format!("sm_{c}"));
        let mem = crate::MemoryUsage
            .query(&dev)
            .ok()
            .map_or(ram, |m| m.total() as u64);
        let (device_name, drv) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
                "-i=0",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                let s = String::from_utf8_lossy(&o.stdout);
                let (n, d) = s.lines().next()?.split_once(',')?;
                Some((n.trim().into(), d.trim().into()))
            })
            .unwrap_or_else(|| ("NVIDIA CUDA GPU".into(), os_driver_string()));
        return Some(HwIdentity {
            backend: BackendKind::Cuda,
            device_name,
            arch,
            driver: format!("cuda-{drv}"),
            vram_bytes: if unified { ram.max(mem) } else { mem },
            engine_rev: rev.into(),
            unified_memory: unified,
        });
    }
    #[cfg(feature = "rocm")]
    if let Ok(dev) = Device::new_rocm(0) {
        let info = crate::rocm_device_info(&dev);
        let unified = info.as_ref().map_or_else(
            || crate::utils::normal::is_integrated_gpu(&dev),
            |i| i.is_unified_memory(),
        );
        let mem = crate::MemoryUsage
            .query(&dev)
            .ok()
            .map(|m| m.total() as u64)
            .or_else(|| info.as_ref().map(|i| i.vram_bytes))
            .unwrap_or(ram);
        let (device_name, arch) = info.map_or_else(
            || ("AMD ROCm GPU".into(), "rocm-unknown".into()),
            |i| (i.name, i.short_gcn_arch().into()),
        );
        return Some(HwIdentity {
            backend: BackendKind::Rocm,
            device_name,
            arch,
            driver: format!("rocm-{}", os_driver_string()),
            vram_bytes: if unified { ram.max(mem) } else { mem },
            engine_rev: rev.into(),
            unified_memory: unified,
        });
    }
    #[cfg(feature = "metal")]
    if let Some(m) = hanzo_metal_kernels::metal::Device::system_default() {
        use objc2_metal::MTLDevice;
        return Some(HwIdentity {
            backend: BackendKind::Metal,
            device_name: m.as_ref().name().to_string(),
            arch: m.architecture_name(),
            driver: format!("metal-{}", os_driver_string()),
            vram_bytes: ram.max(m.recommended_max_working_set_size() as u64),
            engine_rev: rev.into(),
            unified_memory: true,
        });
    }
    #[cfg(feature = "vulkan")]
    if let Ok(dev) = Device::new_vulkan(0) {
        let info = crate::vulkan_device_info(&dev);
        let unified = info.as_ref().map_or_else(
            || crate::utils::normal::is_integrated_gpu(&dev),
            |i| i.is_unified_memory(),
        );
        let mem = crate::MemoryUsage
            .query(&dev)
            .ok()
            .map(|m| m.total() as u64)
            .or_else(|| info.as_ref().map(|i| i.device_local_bytes))
            .unwrap_or(ram);
        let (device_name, arch) = info.map_or_else(
            || ("Vulkan GPU".into(), "vulkan-generic".into()),
            |i| (i.name.clone(), i.compiled_graph_driver_tag().into()),
        );
        return Some(HwIdentity {
            backend: BackendKind::Vulkan,
            device_name,
            arch,
            driver: format!("vulkan-{}", os_driver_string()),
            vram_bytes: if unified { ram.max(mem) } else { mem },
            engine_rev: rev.into(),
            unified_memory: unified,
        });
    }
    None
}

#[allow(clippy::cast_precision_loss)]
fn run_micro_probe(device: &Device, identity: &HwIdentity) -> HwMicroProbe {
    let (total_ram_bytes, available_ram_bytes) = query_host_ram_bytes();
    let dev_avail = if device.is_cpu() {
        available_ram_bytes
    } else {
        crate::MemoryUsage
            .query(device)
            .ok()
            .map_or(available_ram_bytes, |m| m.available() as u64)
    };
    let available_working_set_bytes = if identity.unified_memory {
        dev_avail.min(available_ram_bytes)
    } else {
        dev_avail
    };
    let elems = if device.is_cpu() {
        1024 * 1024
    } else {
        2 * 1024 * 1024
    };
    let bytes = (elems * std::mem::size_of::<f32>() * 3) as f64;
    let t0 = Instant::now();
    let bw = time_stream_add(device, elems, 1, 6, PROBE_BUDGET_MS * 0.6)
        .and_then(|dts| {
            dts.into_iter()
                .filter(|&dt| dt > 0.0)
                .map(|dt| (bytes / dt) / 1e9)
                .filter(|g| g.is_finite() && *g > 0.0)
                .reduce(f64::max)
        })
        .unwrap_or(25.0);
    let cb = time_stream_add(device, 1, 2, 10, PROBE_BUDGET_MS * 0.4)
        .and_then(|dts| {
            let mut s: Vec<f64> = dts.into_iter().map(|d| d * 1_000_000.0).collect();
            s.sort_by(f64::total_cmp);
            s.get(s.len() / 2).copied()
        })
        .unwrap_or(50.0);
    let probe_elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    HwMicroProbe {
        mem_bandwidth_gbps: (bw * 10.0).round() / 10.0,
        cb_submit_overhead_us: (cb * 10.0).round() / 10.0,
        available_working_set_bytes,
        available_ram_bytes,
        total_ram_bytes,
        nic_link_gbps: probe_nic_link_gbps(),
        probe_elapsed_ms,
    }
}

fn time_stream_add(
    device: &Device,
    elems: usize,
    warmups: usize,
    iters: usize,
    cap_ms: f64,
) -> Option<Vec<f64>> {
    let a = Tensor::ones((elems,), DType::F32, device).ok()?;
    let b = Tensor::ones((elems,), DType::F32, device).ok()?;
    for _ in 0..warmups {
        let _ = (&a + &b).ok()?;
        let _ = device.synchronize();
    }
    let loop_t0 = Instant::now();
    let mut dts = Vec::with_capacity(iters);
    for idx in 0..iters {
        if idx > 0 && loop_t0.elapsed().as_secs_f64() * 1000.0 > cap_ms {
            break;
        }
        let s = Instant::now();
        let out = (&a + &b).ok()?;
        let _ = device.synchronize();
        std::hint::black_box(&out);
        dts.push(s.elapsed().as_secs_f64());
    }
    (!dts.is_empty()).then_some(dts)
}

pub fn probe_nic_link_gbps() -> Option<f64> {
    if let Some(v) = std::env::var("HANZO_NIC_LINK_GBPS")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        return Some(v);
    }
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir("/sys/class/net") {
        let best = entries
            .flatten()
            .filter(|e| {
                e.file_name() != "lo"
                    && std::fs::read_to_string(e.path().join("operstate"))
                        .is_ok_and(|s| s.trim() == "up")
            })
            .filter_map(|e| {
                std::fs::read_to_string(e.path().join("speed"))
                    .ok()?
                    .trim()
                    .parse::<i64>()
                    .ok()
                    .filter(|&m| m > 0)
            })
            .max();
        if let Some(m) = best {
            #[allow(clippy::cast_precision_loss)]
            return Some(m as f64 / 1000.0);
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(out) = std::process::Command::new("/sbin/ifconfig").output() {
        if out.status.success() {
            return parse_macos_ifconfig_max_gbps(&String::from_utf8_lossy(&out.stdout));
        }
    }
    None
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn parse_macos_ifconfig_max_gbps(text: &str) -> Option<f64> {
    const SPEEDS: [(&str, f64); 8] = [
        ("100gbase", 100.0),
        ("40gbase", 40.0),
        ("25gbase", 25.0),
        ("10gbase", 10.0),
        ("5000base", 5.0),
        ("2500base", 2.5),
        ("1000base", 1.0),
        ("100base", 0.1),
    ];
    let (mut best, mut active, mut spd) = (0.0f64, false, 0.0f64);
    for line in text.lines() {
        if !line.starts_with(['\t', ' ']) {
            if active {
                best = best.max(spd);
            }
            (active, spd) = (false, 0.0);
        } else if line.trim() == "status: active" {
            active = true;
        } else if let Some(rest) = line.trim().strip_prefix("media:") {
            let l = rest.to_ascii_lowercase();
            if let Some((_, g)) = SPEEDS.into_iter().find(|(p, _)| l.contains(p)) {
                spd = spd.max(g);
            }
        }
    }
    if active {
        best = best.max(spd);
    }
    (best > 0.0).then_some(best)
}

#[allow(clippy::cast_precision_loss)]
pub fn build_search_brackets(identity: &HwIdentity, probe: &HwMicroProbe) -> SearchBrackets {
    let native = identity.backend.native_graph_mode();
    let avail_gib = probe.available_working_set_bytes as f64 / (GIB as f64);
    let mut kv = if avail_gib < 16.0 {
        vec![KvCacheDtype::Q8_0, KvCacheDtype::Fp8, KvCacheDtype::Bf16]
    } else {
        vec![KvCacheDtype::Bf16, KvCacheDtype::Fp8, KvCacheDtype::Q8_0]
    };
    if !identity.backend.supports_fp8_kv() {
        kv.retain(|d| *d != KvCacheDtype::Fp8);
    }
    let wl = DisaggWorkloadProfile::default();
    let disagg = probe.nic_link_gbps.and_then(|g| {
        DisaggBreakEvenPolicy::default()
            .break_even_prompt_tokens(
                g,
                wl.fixed_recurrent_bytes,
                wl.kv_bytes_per_tok,
                wl.prefill_speedup_ratio,
            )
            .and_then(|t| usize::try_from(t).ok())
            .filter(|&t| t <= 262_144)
    });
    SearchBrackets {
        graph_modes: if native == GraphMode::Eager {
            vec![GraphMode::Eager]
        } else {
            vec![native, GraphMode::Eager]
        },
        graph_max_compute_per_buffer: match identity.backend {
            BackendKind::Metal if probe.cb_submit_overhead_us < 60.0 => {
                vec![32, 64, 100, 200, 4096]
            }
            BackendKind::Metal if probe.cb_submit_overhead_us < 200.0 => vec![64, 100, 200, 4096],
            BackendKind::Metal => vec![100, 200, 4096],
            BackendKind::Cpu => vec![64],
            _ => vec![64, 200, 4096],
        },
        kv_cache_dtypes: kv,
        paged_block_sizes: if probe.mem_bandwidth_gbps >= 200.0 && avail_gib >= 16.0 {
            vec![32, 16]
        } else {
            vec![16, 32]
        },
        prefill_chunk_sizes: if avail_gib < 12.0 {
            vec![256, 512, 1024]
        } else if probe.mem_bandwidth_gbps >= 250.0 {
            vec![512, 1024, 2048]
        } else {
            vec![256, 512, 1024, 2048]
        },
        moe_stacked_thresholds: if probe.cb_submit_overhead_us < 80.0 {
            vec![1, 2, 4, 8]
        } else {
            vec![2, 4, 8, 16]
        },
        speculative_draft_k: if probe.mem_bandwidth_gbps >= 150.0 && avail_gib >= 12.0 {
            vec![0, 2, 4, 6, 8]
        } else {
            vec![0, 2, 4]
        },
        safe_pa_context_len: compute_safe_pa_context_len(
            identity.unified_memory,
            identity.vram_bytes,
            probe.available_ram_bytes,
            0,
            262_144,
        ),
        recommended_disagg_threshold_tokens: disagg,
    }
}
