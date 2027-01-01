//! Direct Linux `/dev/accel/accel0` UAPI (`include/uapi/drm/amdxdna_accel.h`) and sysfs
//! detection for AMD XDNA 1 / XDNA 2 NPUs without requiring XRT or OpenVINO.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

use super::target_of;

/// Linux DRM ioctl type magic (`'d'`, `<drm/drm.h>`).
pub const DRM_IOCTL_BASE: u32 = b'd' as u32;
/// Driver-private DRM ioctl command base (`DRM_COMMAND_BASE` in `<drm/drm.h>`).
pub const DRM_COMMAND_BASE: u32 = 0x40;

/// `enum amdxdna_drm_ioctl_id` offsets from `include/uapi/drm/amdxdna_accel.h`.
pub const DRM_AMDXDNA_CREATE_HWCTX: u32 = 0;
pub const DRM_AMDXDNA_DESTROY_HWCTX: u32 = 1;
pub const DRM_AMDXDNA_CONFIG_HWCTX: u32 = 2;
pub const DRM_AMDXDNA_CREATE_BO: u32 = 3;
pub const DRM_AMDXDNA_GET_BO_INFO: u32 = 4;
pub const DRM_AMDXDNA_SYNC_BO: u32 = 5;
pub const DRM_AMDXDNA_EXEC_CMD: u32 = 6;
pub const DRM_AMDXDNA_GET_INFO: u32 = 7;
pub const DRM_AMDXDNA_SET_STATE: u32 = 8;

/// Linux generic `_IOWR('d', nr, size)` ioctl request code (`asm-generic/ioctl.h`).
pub const fn drm_iowr(nr: u32, size_bytes: u32) -> u32 {
    (3u32 << 30) | ((size_bytes & 0x3fff) << 16) | ((DRM_IOCTL_BASE & 0xff) << 8) | (nr & 0xff)
}

/// `DRM_IOCTL_AMDXDNA_GET_INFO = DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO, struct amdxdna_drm_get_info)`.
/// Exact Linux x86_64/aarch64 value: `0xC010_6447`.
pub const DRM_IOCTL_AMDXDNA_GET_INFO: u32 = drm_iowr(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO, 16);

/// `enum amdxdna_drm_get_param` selectors from `include/uapi/drm/amdxdna_accel.h`.
pub const AMDXDNA_INFO_AIE_STATUS: u32 = 0;
pub const AMDXDNA_INFO_AIE_METADATA: u32 = 1;
/// `DRM_AMDXDNA_QUERY_AIE_VERSION` (2) -> [`AmdxdnaAieVersion`].
pub const AMDXDNA_INFO_AIE_VERSION: u32 = 2;
pub const DRM_AMDXDNA_QUERY_AIE_VERSION: u32 = AMDXDNA_INFO_AIE_VERSION;
pub const AMDXDNA_INFO_CLOCK_METADATA: u32 = 3;
pub const AMDXDNA_INFO_SENSORS: u32 = 4;
pub const AMDXDNA_INFO_HW_CONTEXTS: u32 = 5;
/// `DRM_AMDXDNA_QUERY_FIRMWARE_VERSION` (8) -> [`AmdxdnaFirmwareVersion`].
pub const AMDXDNA_INFO_FIRMWARE_VERSION: u32 = 8;
pub const DRM_AMDXDNA_QUERY_FIRMWARE_VERSION: u32 = AMDXDNA_INFO_FIRMWARE_VERSION;
/// `DRM_AMDXDNA_GET_POWER_MODE` (9) -> [`AmdxdnaPowerModeInfo`].
pub const AMDXDNA_INFO_POWER_MODE: u32 = 9;
pub const DRM_AMDXDNA_GET_POWER_MODE: u32 = AMDXDNA_INFO_POWER_MODE;

pub const DEFAULT_XDNA_DEV_PATH: &str = "/dev/accel/accel0";
pub const DEFAULT_ACCEL_SYSFS_ROOT: &str = "/sys/class/accel";

/// AMD PCI vendor and known XDNA NPU device IDs.
pub const AMD_PCI_VENDOR_ID: u16 = 0x1022;
pub const AMD_XDNA1_PHOENIX_PCI_DEVICE_ID: u16 = 0x1502;
/// AMD Strix Point / Strix Halo (`evo`, `RyzenAI-npu5`) XDNA 2 NPU PCI device ID (`1022:17f0`).
pub const AMD_XDNA2_STRIX_PCI_DEVICE_ID: u16 = 0x17f0;
/// AMD Krackan Point XDNA 2 NPU PCI device ID (`1022:17f1`).
pub const AMD_XDNA2_KRACKAN_PCI_DEVICE_ID: u16 = 0x17f1;

/// `struct amdxdna_drm_get_info` (`include/uapi/drm/amdxdna_accel.h`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AmdxdnaDrmGetInfo {
    pub param: u32,
    pub buffer_size: u32,
    pub buffer: u64,
}

/// `struct amdxdna_drm_query_aie_version` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmdxdnaAieVersion {
    pub major: u32,
    pub minor: u32,
}

impl fmt::Display for AmdxdnaAieVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// `struct amdxdna_drm_query_firmware_version` (16 bytes, e.g. `1.1.2.65` on `evo`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmdxdnaFirmwareVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build: u32,
}

impl fmt::Display for AmdxdnaFirmwareVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}.{}", self.major, self.minor, self.patch, self.build)
    }
}

impl FromStr for AmdxdnaFirmwareVersion {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let parts: Vec<u32> = s
            .trim()
            .split('.')
            .map(|p| p.parse::<u32>().with_context(|| format!("invalid fw_version segment `{p}`")))
            .collect::<Result<Vec<_>>>()?;
        match parts.as_slice() {
            [major, minor, patch, build] => Ok(Self { major: *major, minor: *minor, patch: *patch, build: *build }),
            [major, minor, patch] => Ok(Self { major: *major, minor: *minor, patch: *patch, build: 0 }),
            _ => anyhow::bail!("expected `major.minor.patch[.build]` firmware version, got `{s}`"),
        }
    }
}

/// `struct amdxdna_drm_get_power_mode` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AmdxdnaPowerModeInfo {
    pub power_mode: u8,
    pub pad: [u8; 7],
}

// Compile-time UAPI ABI layout guards matching Linux `include/uapi/drm/amdxdna_accel.h`.
const _: () = {
    assert!(std::mem::size_of::<AmdxdnaDrmGetInfo>() == 16);
    assert!(std::mem::align_of::<AmdxdnaDrmGetInfo>() == 8);
    assert!(std::mem::size_of::<AmdxdnaAieVersion>() == 8);
    assert!(std::mem::size_of::<AmdxdnaFirmwareVersion>() == 16);
    assert!(std::mem::size_of::<AmdxdnaPowerModeInfo>() == 8);
    assert!(DRM_IOCTL_AMDXDNA_GET_INFO == 0xC010_6447);
};

/// `enum amdxdna_power_mode_type` from `amdxdna_accel.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum XdnaPowerMode {
    Default,
    Low,
    Medium,
    High,
    Turbo,
    Unknown(u8),
}

impl XdnaPowerMode {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Default,
            1 => Self::Low,
            2 => Self::Medium,
            3 => Self::High,
            4 => Self::Turbo,
            other => Self::Unknown(other),
        }
    }

    pub fn from_sysfs_str(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        if let Ok(n) = s.parse::<u8>() { return Some(Self::from_u8(n)); }
        match s.as_str() {
            "default" => Some(Self::Default),
            "low" => Some(Self::Low),
            "medium" | "balanced" => Some(Self::Medium),
            "high" | "performance" => Some(Self::High),
            "turbo" => Some(Self::Turbo),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Turbo => "turbo",
            Self::Unknown(_) => "unknown",
        }
    }
}

/// Map a PCI `(vendor, device)` ID pair to an XDNA kernel target (`"npu"` or `"npu2"`).
pub const fn xdna_target_for_pci(vendor: u16, device: u16) -> Option<&'static str> {
    if vendor != AMD_PCI_VENDOR_ID { return None; }
    match device {
        AMD_XDNA1_PHOENIX_PCI_DEVICE_ID => Some("npu"),
        AMD_XDNA2_STRIX_PCI_DEVICE_ID | AMD_XDNA2_KRACKAN_PCI_DEVICE_ID => Some("npu2"),
        _ => None,
    }
}

/// Parse a hex PCI identifier such as `"0x1022\n"`, `"1022"`, `"0x17f0"`, or `"17F0"`.
pub fn parse_pci_hex_u16(raw: &str) -> Option<u16> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")).unwrap_or(trimmed);
    u16::from_str_radix(hex, 16).ok()
}

/// Parsed sysfs metadata from `/sys/class/accel/accelN/device`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct XdnaSysfsInfo {
    pub vbnv: Option<String>,
    pub fw_version_raw: Option<String>,
    pub firmware_version: Option<AmdxdnaFirmwareVersion>,
    pub pci_vendor: Option<u16>,
    pub pci_device: Option<u16>,
    pub driver: Option<String>,
    pub pci_slot: Option<String>,
    pub power_mode: Option<XdnaPowerMode>,
    pub aie_version: Option<AmdxdnaAieVersion>,
    pub target: Option<String>,
    pub is_amd_xdna: bool,
}

impl XdnaSysfsInfo {
    pub fn pci_id_string(&self) -> Option<String> {
        Some(format!("{:04x}:{:04x}", self.pci_vendor?, self.pci_device?))
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn parse_aie_version_str(raw: &str) -> Option<AmdxdnaAieVersion> {
    let (maj, min) = raw.trim().split_once('.')?;
    Some(AmdxdnaAieVersion { major: maj.parse().ok()?, minor: min.parse().ok()? })
}

/// Parse AMD XDNA sysfs attributes (`vbnv`, `fw_version`, `vendor`, `device`, `uevent`, `power_mode`).
pub fn parse_xdna_sysfs_dir(device_dir: &Path) -> Result<XdnaSysfsInfo> {
    if !device_dir.exists() {
        anyhow::bail!("XDNA sysfs device directory `{}` does not exist", device_dir.display());
    }
    let vbnv = read_trimmed(&device_dir.join("vbnv")).or_else(|| read_trimmed(&device_dir.join("name")));
    let fw_version_raw = read_trimmed(&device_dir.join("fw_version"))
        .or_else(|| read_trimmed(&device_dir.join("firmware_version")));
    let firmware_version = fw_version_raw.as_deref().and_then(|s| s.parse::<AmdxdnaFirmwareVersion>().ok());
    let mut pci_vendor = read_trimmed(&device_dir.join("vendor")).and_then(|s| parse_pci_hex_u16(&s));
    let mut pci_device = read_trimmed(&device_dir.join("device")).and_then(|s| parse_pci_hex_u16(&s));
    let mut driver = None;
    let mut pci_slot = None;
    if let Some(uevent) = read_trimmed(&device_dir.join("uevent")) {
        for line in uevent.lines() {
            if let Some(val) = line.strip_prefix("DRIVER=") {
                driver = Some(val.trim().to_string());
            } else if let Some(val) = line.strip_prefix("PCI_SLOT_NAME=") {
                pci_slot = Some(val.trim().to_string());
            } else if let Some(val) = line.strip_prefix("PCI_ID=") {
                if let Some((v, d)) = val.trim().split_once(':') {
                    pci_vendor = pci_vendor.or_else(|| parse_pci_hex_u16(v));
                    pci_device = pci_device.or_else(|| parse_pci_hex_u16(d));
                }
            }
        }
    }
    let power_mode = read_trimmed(&device_dir.join("power_mode")).and_then(|s| XdnaPowerMode::from_sysfs_str(&s));
    let aie_version = read_trimmed(&device_dir.join("aie_version")).and_then(|s| parse_aie_version_str(&s));
    let pci_target = pci_vendor.zip(pci_device).and_then(|(v, d)| xdna_target_for_pci(v, d));
    let name_target = vbnv.as_deref().and_then(target_of);
    let target = name_target.or(pci_target).map(str::to_string);
    let is_amd_xdna = driver.as_deref().is_some_and(|d| d.eq_ignore_ascii_case("amdxdna"))
        || pci_target.is_some()
        || name_target.is_some();
    Ok(XdnaSysfsInfo {
        vbnv, fw_version_raw, firmware_version, pci_vendor, pci_device, driver, pci_slot,
        power_mode, aie_version, target, is_amd_xdna,
    })
}

/// Deterministic scan of an accel sysfs root (e.g. `/sys/class/accel`), returning the first AMD XDNA node.
pub fn discover_xdna_in_sysfs_root(accel_root: &Path) -> Option<(String, PathBuf, XdnaSysfsInfo)> {
    let mut entries: Vec<_> = std::fs::read_dir(accel_root).ok()?.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let node = entry.file_name().to_string_lossy().into_owned();
        let dev_dir = entry.path().join("device");
        if let Ok(info) = parse_xdna_sysfs_dir(&dev_dir) {
            if info.is_amd_xdna {
                return Some((node, dev_dir, info));
            }
        }
    }
    None
}

/// Raw results retrieved via `DRM_IOCTL_AMDXDNA_GET_INFO` on `/dev/accel/accelN`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XdnaUapiQueryResult {
    pub aie_version: Option<AmdxdnaAieVersion>,
    pub firmware_version: Option<AmdxdnaFirmwareVersion>,
    pub power_mode: Option<XdnaPowerMode>,
    pub queries_succeeded: u8,
}

fn query_one<T: Copy + Default, F>(param: u32, ioctl_fn: &mut F) -> Option<T>
where
    F: FnMut(u32, &mut AmdxdnaDrmGetInfo) -> std::io::Result<()>,
{
    let mut out = T::default();
    let mut req = AmdxdnaDrmGetInfo {
        param,
        buffer_size: u32::try_from(std::mem::size_of::<T>()).ok()?,
        buffer: std::ptr::addr_of_mut!(out) as u64,
    };
    ioctl_fn(DRM_IOCTL_AMDXDNA_GET_INFO, &mut req).ok()?;
    Some(out)
}

/// Query AIE version, firmware version, and power mode over any `DRM_IOCTL_AMDXDNA_GET_INFO` transport.
pub fn query_xdna_uapi_with<F>(mut ioctl_fn: F) -> XdnaUapiQueryResult
where
    F: FnMut(u32, &mut AmdxdnaDrmGetInfo) -> std::io::Result<()>,
{
    let mut res = XdnaUapiQueryResult::default();
    if let Some(aie) = query_one::<AmdxdnaAieVersion, _>(AMDXDNA_INFO_AIE_VERSION, &mut ioctl_fn) {
        res.aie_version = Some(aie);
        res.queries_succeeded += 1;
    }
    if let Some(fw) = query_one::<AmdxdnaFirmwareVersion, _>(AMDXDNA_INFO_FIRMWARE_VERSION, &mut ioctl_fn) {
        res.firmware_version = Some(fw);
        res.queries_succeeded += 1;
    }
    if let Some(pm) = query_one::<AmdxdnaPowerModeInfo, _>(AMDXDNA_INFO_POWER_MODE, &mut ioctl_fn) {
        res.power_mode = Some(XdnaPowerMode::from_u8(pm.power_mode));
        res.queries_succeeded += 1;
    }
    res
}

/// Open a Linux `/dev/accel/accelN` node directly and issue `DRM_IOCTL_AMDXDNA_GET_INFO` queries.
#[cfg(target_os = "linux")]
pub fn query_xdna_dev_ioctl(dev_path: &Path) -> std::io::Result<XdnaUapiQueryResult> {
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(dev_path)
        .or_else(|_| OpenOptions::new().read(true).open(dev_path))?;
    let fd = file.as_raw_fd();
    Ok(query_xdna_uapi_with(|code, info| {
        // SAFETY: `fd` is an open `/dev/accel/accelN` descriptor, `code` is `DRM_IOCTL_AMDXDNA_GET_INFO`,
        // and `info` points to a valid `AmdxdnaDrmGetInfo` whose `buffer` points to a live stack struct.
        let rc = unsafe { libc::ioctl(fd, libc::c_ulong::from(code), info as *mut AmdxdnaDrmGetInfo) };
        if rc == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    }))
}

/// Merged direct AMD XDNA device descriptor requiring neither XRT nor OpenVINO.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XdnaDirectDeviceInfo {
    pub dev_path: PathBuf,
    pub device_node_present: bool,
    pub uapi_queried: bool,
    pub device_name: String,
    pub target: Option<String>,
    pub pci_vendor: Option<u16>,
    pub pci_device: Option<u16>,
    pub pci_slot: Option<String>,
    pub driver: Option<String>,
    pub aie_version: Option<AmdxdnaAieVersion>,
    pub firmware_version: Option<AmdxdnaFirmwareVersion>,
    pub fw_version_raw: Option<String>,
    pub power_mode: Option<XdnaPowerMode>,
}

impl XdnaDirectDeviceInfo {
    pub fn pci_id_string(&self) -> Option<String> {
        Some(format!("{:04x}:{:04x}", self.pci_vendor?, self.pci_device?))
    }
    pub fn is_xdna2(&self) -> bool {
        self.target.as_deref() == Some("npu2")
    }
}

/// Combine parsed sysfs metadata with direct UAPI IOCTL telemetry.
pub fn merge_sysfs_and_uapi(
    dev_path: PathBuf,
    device_node_present: bool,
    sysfs: XdnaSysfsInfo,
    uapi: Option<XdnaUapiQueryResult>,
) -> XdnaDirectDeviceInfo {
    let uapi_queried = uapi.as_ref().is_some_and(|u| u.queries_succeeded > 0);
    let aie_version = uapi.as_ref().and_then(|u| u.aie_version).or(sysfs.aie_version);
    let firmware_version = uapi.as_ref().and_then(|u| u.firmware_version).or(sysfs.firmware_version);
    let fw_version_raw = sysfs.fw_version_raw.or_else(|| firmware_version.map(|fw| fw.to_string()));
    let power_mode = uapi.as_ref().and_then(|u| u.power_mode).or(sysfs.power_mode);
    let device_name = sysfs.vbnv.unwrap_or_else(|| match (sysfs.pci_vendor, sysfs.pci_device) {
        (Some(AMD_PCI_VENDOR_ID), Some(AMD_XDNA2_STRIX_PCI_DEVICE_ID)) => "RyzenAI-npu5".into(),
        (Some(AMD_PCI_VENDOR_ID), Some(AMD_XDNA2_KRACKAN_PCI_DEVICE_ID)) => "RyzenAI-npu6".into(),
        (Some(AMD_PCI_VENDOR_ID), Some(AMD_XDNA1_PHOENIX_PCI_DEVICE_ID)) => "RyzenAI-npu1".into(),
        _ => "amdxdna".into(),
    });
    let target = sysfs.target.or_else(|| target_of(&device_name).map(str::to_string));
    XdnaDirectDeviceInfo {
        dev_path, device_node_present, uapi_queried, device_name, target,
        pci_vendor: sysfs.pci_vendor, pci_device: sysfs.pci_device, pci_slot: sysfs.pci_slot,
        driver: sysfs.driver, aie_version, firmware_version, fw_version_raw, power_mode,
    }
}

/// Probe the host's AMD XDNA NPU directly via `/sys/class/accel` + `/dev/accel/accel0` UAPI,
/// without requiring XRT (`libhanzo_xdna.so`) or OpenVINO installed.
pub fn probe_xdna_direct() -> Result<XdnaDirectDeviceInfo> {
    let accel_root = Path::new(DEFAULT_ACCEL_SYSFS_ROOT);
    let (node, _, sysfs) = discover_xdna_in_sysfs_root(accel_root)
        .ok_or_else(|| anyhow!("no AMD XDNA NPU found under {}", accel_root.display()))?;
    let dev_path = PathBuf::from("/dev/accel").join(&node);
    let present = dev_path.exists();
    #[cfg(target_os = "linux")]
    let uapi = if present { query_xdna_dev_ioctl(&dev_path).ok() } else { None };
    #[cfg(not(target_os = "linux"))]
    let uapi: Option<XdnaUapiQueryResult> = None;
    Ok(merge_sysfs_and_uapi(dev_path, present, sysfs, uapi))
}
