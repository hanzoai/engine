use super::*;
use crate::npu::test_utils::{env_test_lock, EnvVarGuard};

/// State of a fake XRT shim without hardware, isolated per test thread.
#[cfg(feature = "xdna-npu")]
#[derive(Default)]
struct Fake {
    /// Never unmapped, so any late write after close is observable instead of UB.
    buffers: Vec<Vec<u64>>,
    runs: usize,
    fail_run: Option<usize>,
    closed: usize,
}

#[cfg(feature = "xdna-npu")]
thread_local! {
    static FAKE: Mutex<Fake> = Mutex::default();
}

#[cfg(feature = "xdna-npu")]
fn fake<R>(f: impl FnOnce(&mut Fake) -> R) -> R {
    FAKE.with(|fake| f(&mut fake.lock().unwrap()))
}

#[cfg(feature = "xdna-npu")]
unsafe fn write_text(to: *mut c_char, len: usize, text: &str) {
    assert!(text.len() < len);
    std::ptr::copy_nonoverlapping(text.as_ptr().cast(), to, text.len());
    *to.add(text.len()) = 0;
}

#[cfg(feature = "xdna-npu")]
unsafe extern "C" fn fake_device(name: *mut c_char, len: usize, _: *mut c_char, _: usize) -> c_int {
    write_text(name, len, "RyzenAI-npu5");
    0
}

#[cfg(feature = "xdna-npu")]
unsafe extern "C" fn fake_open(
    _: *const c_char,
    out: *mut *mut c_void,
    _: *mut c_char,
    _: usize,
) -> c_int {
    *out = std::ptr::NonNull::<u64>::dangling().as_ptr().cast();
    0
}

#[cfg(feature = "xdna-npu")]
unsafe extern "C" fn fake_close(_: *mut c_void) {
    fake(|f| f.closed += 1);
}

#[cfg(feature = "xdna-npu")]
unsafe extern "C" fn fake_alloc(
    _: *mut c_void,
    _: c_int,
    size: usize,
    index: *mut u32,
    host: *mut *mut c_void,
    _: *mut c_char,
    _: usize,
) -> c_int {
    fake(|f| {
        f.buffers.push(vec![0; size.div_ceil(8)]);
        *index = u32::try_from(f.buffers.len() - 1).unwrap();
        *host = f.buffers.last_mut().unwrap().as_mut_ptr().cast();
    });
    0
}

#[cfg(feature = "xdna-npu")]
unsafe extern "C" fn fake_sync(
    _: *mut c_void,
    _: u32,
    _: c_int,
    _: usize,
    _: *mut c_char,
    _: usize,
) -> c_int {
    0
}

#[cfg(feature = "xdna-npu")]
unsafe extern "C" fn fake_run(
    _: *mut c_void,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    err: *mut c_char,
    len: usize,
) -> c_int {
    let fails = fake(|f| {
        f.runs += 1;
        f.fail_run == Some(f.runs)
    });
    if fails {
        write_text(err, len, "NPU command timed out");
    }
    c_int::from(fails)
}

#[cfg(feature = "xdna-npu")]
#[test]
fn a_failed_command_closes_the_session() {
    fake(|f| *f = Fake::default());
    let shim = Shim {
        device: fake_device,
        open: fake_open,
        close: fake_close,
        alloc: fake_alloc,
        sync: fake_sync,
        run: fake_run,
        _library: None,
    };
    let config = EncoderConfig {
        model_type: "xlm-roberta".to_string(),
        hidden_act: "gelu".to_string(),
        vocab_size: 1,
        hidden_size: 2,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: 4,
        max_position_embeddings: 1,
        layer_norm_eps: 1e-5,
        pad_token_id: 0,
    };
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("s.insts"), [0u8; 8]).unwrap();
    let index = KernelIndex {
        target: "npu2".to_string(),
        arithmetic: "bf16".to_string(),
        xclbin: "mm.xclbin".to_string(),
        streams: Projection::ALL
            .into_iter()
            .map(|which| {
                let (inner, cols) = which.dims(&config);
                Stream {
                    rows: 1,
                    inner,
                    cols,
                    file: "s.insts".to_string(),
                }
            })
            .collect(),
    };
    let mut npu =
        NpuProjector::new(shim, dir.path(), &index, config.clone(), Arc::default()).unwrap();
    for which in Projection::ALL {
        let (inner, cols) = which.dims(&config);
        npu.add_weight(which, vec![1.; inner * cols]).unwrap();
    }
    let which = Projection::ALL[0];
    let (inner, cols) = which.dims(&config);
    let mut out = vec![0.; cols * 2];
    let input = |npu: &NpuProjector| fake(|f| f.buffers[npu.a.index as usize].clone());

    npu.project(0, which, &vec![1.; inner], &mut out[..cols])
        .unwrap();
    assert_eq!(fake(|f| (f.runs, f.closed)), (1, 0));

    // Two rows need two commands: the second must not start after timeout.
    fake(|f| f.fail_run = Some(2));
    let err = npu
        .project(0, which, &vec![2.; inner * 2], &mut out)
        .unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    assert_eq!(fake(|f| (f.runs, f.closed)), (2, 1));

    // Subsequent calls fail closed and leave the buffers and device untouched.
    let before = input(&npu);
    let err = npu
        .project(0, which, &vec![3.; inner], &mut out[..cols])
        .unwrap_err();
    assert!(err.to_string().contains("load the model again"), "{err}");
    assert_eq!(input(&npu), before);
    assert!(npu.add_weight(which, vec![1.; inner * cols]).is_err());
    assert_eq!(fake(|f| (f.runs, f.closed)), (2, 1));

    drop(npu);
    assert_eq!(fake(|f| f.closed), 1);
}

#[test]
fn bf16_rounds_to_nearest_even() {
    let one = 0x3f80_0000u32;
    let bf = |bits: u32| to_bf16(f32::from_bits(bits));
    assert_eq!(bf(one), 0x3f80);
    assert_eq!(bf(one + 0x7fff), 0x3f80);
    assert_eq!(bf(one + 0x8000), 0x3f80);
    assert_eq!(bf(one + 0x8001), 0x3f81);
    assert_eq!(bf(one + 0x1_8000), 0x3f82);
    assert_eq!(to_bf16(-0.0), 0x8000);
}

#[test]
fn maps_device_names_to_kernel_targets() {
    assert_eq!(target_of("RyzenAI-npu1"), Some("npu"));
    assert_eq!(target_of("NPU Phoenix"), Some("npu"));
    assert_eq!(target_of("RyzenAI-npu4"), Some("npu2"));
    assert_eq!(target_of("RyzenAI-npu5"), Some("npu2"));
    assert_eq!(target_of("RyzenAI-npu6"), Some("npu2"));
    assert_eq!(target_of("NPU Strix Halo"), Some("npu2"));
    assert_eq!(target_of("RyzenAI-npu10"), None);
    assert_eq!(target_of("something else"), None);
}

#[test]
fn splits_rows_and_rejects_leading_padding() {
    let rows = sequences(&[5, 6, 0, 7, 0, 0], &[1, 1, 0, 1, 0, 0], 3).unwrap();
    assert_eq!(rows, vec![vec![5, 6], vec![7]]);
    assert!(sequences(&[0, 5], &[0, 1], 2).is_err());
}

#[test]
fn kernel_files_must_sit_beside_the_index() {
    let dir = Path::new("/kernels");
    assert!(sibling(dir, "mm.xclbin").is_ok());
    assert!(sibling(dir, "../mm.xclbin").is_err());
    assert!(sibling(dir, "/mm.xclbin").is_err());
    assert!(sibling(dir, "..").is_err());
}

#[test]
fn rejects_shapes_whose_size_overflows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kernels.json");
    let read = |rows: usize, inner: usize, cols: usize| {
        let index = serde_json::json!({
            "target": "npu", "arithmetic": "bf16", "xclbin": "mm.xclbin",
            "streams": [{ "rows": rows, "inner": inner, "cols": cols, "file": "s.insts" }],
        });
        std::fs::write(&path, index.to_string()).unwrap();
        KernelIndex::read(&path)
    };
    assert!(read(128, 1024, 4096).is_ok());
    assert!(read(0, 1024, 4096).is_err());
    assert!(read(usize::MAX / 1024, 1024, 4096).is_err());
    // Product fits usize, but `* 4` byte-size overflows.
    assert!(read(usize::MAX / 2, 1, 1).is_err());
}

#[cfg(feature = "xdna-npu")]
#[test]
fn rejects_wrong_input_length_before_loading() {
    let bucket = BucketSpec {
        batch: 1,
        seq: 8,
        dtype: "bf16".to_string(),
        hidden_dim: 4,
        file_name: "k/kernels.json".to_string(),
    };
    let err = XdnaExecutor::new().run(&[1], &[1], &bucket).unwrap_err();
    assert!(err.to_string().contains("must both equal 8"));
}

#[test]
fn engine_xdna_lib_override_wins_over_legacy() {
    let _lock = env_test_lock();
    let _legacy = EnvVarGuard::set(XDNA_LIB_ENV_LEGACY, "/legacy/libhanzo_xdna.so");
    let primary = EnvVarGuard::set(XDNA_LIB_ENV, "/engine/libhanzo_xdna.so");
    assert_eq!(shim_lib_path(), "/engine/libhanzo_xdna.so");
    drop(primary);
    let _unset_primary = EnvVarGuard::unset(XDNA_LIB_ENV);
    assert_eq!(shim_lib_path(), "/legacy/libhanzo_xdna.so");
    drop(_legacy);
    let _unset_legacy = EnvVarGuard::unset(XDNA_LIB_ENV_LEGACY);
    assert_eq!(shim_lib_path(), DEFAULT_LIB);
}

#[test]
fn engine_xdna_target_override_wins_over_legacy() {
    let _lock = env_test_lock();
    let _legacy = EnvVarGuard::set(XDNA_TARGET_ENV_LEGACY, "npu");
    let primary = EnvVarGuard::set(XDNA_TARGET_ENV, "npu2");
    assert_eq!(target_override().as_deref(), Some("npu2"));
    drop(primary);
    let _unset_primary = EnvVarGuard::unset(XDNA_TARGET_ENV);
    assert_eq!(target_override().as_deref(), Some("npu"));
    drop(_legacy);
    let _unset_legacy = EnvVarGuard::unset(XDNA_TARGET_ENV_LEGACY);
    assert_eq!(target_override(), None);
}

#[test]
fn amdxdna_uapi_ioctl_constants_and_struct_layout() {
    assert_eq!(DRM_IOCTL_BASE, 0x64);
    assert_eq!(DRM_COMMAND_BASE, 0x40);
    assert_eq!(DRM_AMDXDNA_GET_INFO, 7);
    assert_eq!(DRM_IOCTL_AMDXDNA_GET_INFO, 0xC010_6447);
    assert_eq!(AMDXDNA_INFO_AIE_VERSION, 2);
    assert_eq!(AMDXDNA_INFO_FIRMWARE_VERSION, 8);
    assert_eq!(AMDXDNA_INFO_POWER_MODE, 9);
    assert_eq!(std::mem::size_of::<AmdxdnaDrmGetInfo>(), 16);
    assert_eq!(std::mem::align_of::<AmdxdnaDrmGetInfo>(), 8);
    assert_eq!(std::mem::size_of::<AmdxdnaAieVersion>(), 8);
    assert_eq!(std::mem::size_of::<AmdxdnaFirmwareVersion>(), 16);
    assert_eq!(std::mem::size_of::<AmdxdnaPowerModeInfo>(), 8);

    // Exact field offsets match Linux include/uapi/drm/amdxdna_accel.h.
    let info = AmdxdnaDrmGetInfo { param: 8, buffer_size: 16, buffer: 0xdead_beef };
    let base = std::ptr::addr_of!(info) as usize;
    assert_eq!(std::ptr::addr_of!(info.param) as usize - base, 0);
    assert_eq!(std::ptr::addr_of!(info.buffer_size) as usize - base, 4);
    assert_eq!(std::ptr::addr_of!(info.buffer) as usize - base, 8);
}

#[test]
fn evo_strix_halo_sysfs_and_direct_uapi_probe_without_xrt_or_openvino() {
    let root = tempfile::tempdir().unwrap();
    let accel0_dev = root.path().join("accel0").join("device");
    std::fs::create_dir_all(&accel0_dev).unwrap();
    std::fs::write(accel0_dev.join("vbnv"), "RyzenAI-npu5\n").unwrap();
    std::fs::write(accel0_dev.join("fw_version"), "1.1.2.65\n").unwrap();
    std::fs::write(accel0_dev.join("vendor"), "0x1022\n").unwrap();
    std::fs::write(accel0_dev.join("device"), "0x17f0\n").unwrap();
    std::fs::write(
        accel0_dev.join("uevent"),
        "DRIVER=amdxdna\nPCI_CLASS=118000\nPCI_ID=1022:17F0\nPCI_SLOT_NAME=0000:c7:00.1\n",
    )
    .unwrap();
    std::fs::write(accel0_dev.join("power_mode"), "default\n").unwrap();

    // Unrelated Intel NPU node in same sysfs root must not confuse XDNA discovery.
    let intel_dev = root.path().join("accel1").join("device");
    std::fs::create_dir_all(&intel_dev).unwrap();
    std::fs::write(intel_dev.join("vendor"), "0x8086\n").unwrap();
    std::fs::write(intel_dev.join("device"), "0x7d1d\n").unwrap();
    std::fs::write(intel_dev.join("uevent"), "DRIVER=intel_vpu\nPCI_ID=8086:7D1D\n").unwrap();

    let (node, _, sysfs) = discover_xdna_in_sysfs_root(root.path()).expect("must find accel0");
    assert_eq!(node, "accel0");
    assert!(sysfs.is_amd_xdna);
    assert_eq!(sysfs.vbnv.as_deref(), Some("RyzenAI-npu5"));
    assert_eq!(sysfs.fw_version_raw.as_deref(), Some("1.1.2.65"));
    assert_eq!(
        sysfs.firmware_version,
        Some(AmdxdnaFirmwareVersion { major: 1, minor: 1, patch: 2, build: 65 })
    );
    assert_eq!(sysfs.pci_vendor, Some(AMD_PCI_VENDOR_ID));
    assert_eq!(sysfs.pci_device, Some(AMD_XDNA2_STRIX_PCI_DEVICE_ID));
    assert_eq!(sysfs.pci_id_string().as_deref(), Some("1022:17f0"));
    assert_eq!(sysfs.driver.as_deref(), Some("amdxdna"));
    assert_eq!(sysfs.pci_slot.as_deref(), Some("0000:c7:00.1"));
    assert_eq!(sysfs.target.as_deref(), Some("npu2"));
    assert_eq!(sysfs.power_mode, Some(XdnaPowerMode::Default));

    // Simulate Linux kernel amdxdna answering DRM_IOCTL_AMDXDNA_GET_INFO on /dev/accel/accel0.
    let mut seen_params = Vec::new();
    let uapi = query_xdna_uapi_with(|code, req| {
        assert_eq!(code, DRM_IOCTL_AMDXDNA_GET_INFO);
        assert_ne!(req.buffer, 0);
        seen_params.push(req.param);
        match req.param {
            AMDXDNA_INFO_AIE_VERSION => {
                assert_eq!(req.buffer_size, 8);
                // SAFETY: `req.buffer` points to the caller's live `AmdxdnaAieVersion` on stack.
                unsafe { *(req.buffer as *mut AmdxdnaAieVersion) = AmdxdnaAieVersion { major: 1, minor: 1 }; }
                Ok(())
            }
            AMDXDNA_INFO_FIRMWARE_VERSION => {
                assert_eq!(req.buffer_size, 16);
                // SAFETY: `req.buffer` points to the caller's live `AmdxdnaFirmwareVersion` on stack.
                unsafe {
                    *(req.buffer as *mut AmdxdnaFirmwareVersion) =
                        AmdxdnaFirmwareVersion { major: 1, minor: 1, patch: 2, build: 65 };
                }
                Ok(())
            }
            AMDXDNA_INFO_POWER_MODE => {
                assert_eq!(req.buffer_size, 8);
                // SAFETY: `req.buffer` points to the caller's live `AmdxdnaPowerModeInfo` on stack.
                unsafe { *(req.buffer as *mut AmdxdnaPowerModeInfo) = AmdxdnaPowerModeInfo { power_mode: 4, pad: [0; 7] }; }
                Ok(())
            }
            other => panic!("unexpected amdxdna GET_INFO param {other}"),
        }
    });
    assert_eq!(
        seen_params,
        vec![AMDXDNA_INFO_AIE_VERSION, AMDXDNA_INFO_FIRMWARE_VERSION, AMDXDNA_INFO_POWER_MODE]
    );
    assert_eq!(uapi.queries_succeeded, 3);
    assert_eq!(uapi.aie_version.unwrap().to_string(), "1.1");
    assert_eq!(uapi.firmware_version.unwrap().to_string(), "1.1.2.65");
    assert_eq!(uapi.power_mode, Some(XdnaPowerMode::Turbo));

    let merged = merge_sysfs_and_uapi(PathBuf::from(DEFAULT_XDNA_DEV_PATH), true, sysfs, Some(uapi));
    assert!(merged.device_node_present && merged.uapi_queried && merged.is_xdna2());
    assert_eq!(merged.device_name, "RyzenAI-npu5");
    assert_eq!(merged.pci_id_string().as_deref(), Some("1022:17f0"));
    assert_eq!(merged.power_mode, Some(XdnaPowerMode::Turbo));
    println!(
        "[npu::xdna::uapi] dev={} vbnv={} pci={} fw={} aie={} power_mode={} target={} ioctl={:#010x}",
        merged.dev_path.display(),
        merged.device_name,
        merged.pci_id_string().unwrap_or_default(),
        merged.firmware_version.unwrap(),
        merged.aie_version.unwrap(),
        merged.power_mode.unwrap().as_str(),
        merged.target.as_deref().unwrap_or("unknown"),
        DRM_IOCTL_AMDXDNA_GET_INFO,
    );
}

#[test]
fn uapi_partial_error_tolerance_and_non_amd_rejection() {
    // Power-mode ioctl unsupported on older kernel still preserves AIE + FW query results.
    let partial = query_xdna_uapi_with(|_, req| match req.param {
        AMDXDNA_INFO_AIE_VERSION => {
            unsafe { *(req.buffer as *mut AmdxdnaAieVersion) = AmdxdnaAieVersion { major: 1, minor: 0 }; }
            Ok(())
        }
        AMDXDNA_INFO_FIRMWARE_VERSION => {
            unsafe { *(req.buffer as *mut AmdxdnaFirmwareVersion) = AmdxdnaFirmwareVersion { major: 1, minor: 0, patch: 0, build: 12 }; }
            Ok(())
        }
        _ => Err(std::io::Error::from_raw_os_error(libc::EOPNOTSUPP)),
    });
    assert_eq!(partial.queries_succeeded, 2);
    assert!(partial.aie_version.is_some() && partial.firmware_version.is_some() && partial.power_mode.is_none());

    // Phoenix XDNA1 (1022:1502) -> "npu"; Intel VPU (8086:7d1d) -> not XDNA.
    assert_eq!(xdna_target_for_pci(0x1022, 0x1502), Some("npu"));
    assert_eq!(xdna_target_for_pci(0x1022, 0x17f0), Some("npu2"));
    assert_eq!(xdna_target_for_pci(0x1022, 0x17f1), Some("npu2"));
    assert_eq!(xdna_target_for_pci(0x8086, 0x7d1d), None);

    let intel_dir = tempfile::tempdir().unwrap();
    std::fs::write(intel_dir.path().join("vendor"), "0x8086\n").unwrap();
    std::fs::write(intel_dir.path().join("device"), "0x7d1d\n").unwrap();
    std::fs::write(intel_dir.path().join("uevent"), "DRIVER=intel_vpu\n").unwrap();
    let intel = parse_xdna_sysfs_dir(intel_dir.path()).unwrap();
    assert!(!intel.is_amd_xdna && intel.target.is_none());
}
