use super::*;
use crate::npu::test_utils::{env_test_lock, EnvVarGuard};

/// State of a fake XRT shim without hardware, isolated per test thread.
#[derive(Default)]
struct Fake {
    /// Never unmapped, so any late write after close is observable instead of UB.
    buffers: Vec<Vec<u64>>,
    runs: usize,
    fail_run: Option<usize>,
    closed: usize,
}

thread_local! {
    static FAKE: Mutex<Fake> = Mutex::default();
}

fn fake<R>(f: impl FnOnce(&mut Fake) -> R) -> R {
    FAKE.with(|fake| f(&mut fake.lock().unwrap()))
}

unsafe fn write_text(to: *mut c_char, len: usize, text: &str) {
    assert!(text.len() < len);
    std::ptr::copy_nonoverlapping(text.as_ptr().cast(), to, text.len());
    *to.add(text.len()) = 0;
}

unsafe extern "C" fn fake_device(name: *mut c_char, len: usize, _: *mut c_char, _: usize) -> c_int {
    write_text(name, len, "RyzenAI-npu5");
    0
}

unsafe extern "C" fn fake_open(
    _: *const c_char,
    out: *mut *mut c_void,
    _: *mut c_char,
    _: usize,
) -> c_int {
    *out = std::ptr::NonNull::<u64>::dangling().as_ptr().cast();
    0
}

unsafe extern "C" fn fake_close(_: *mut c_void) {
    fake(|f| f.closed += 1);
}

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
