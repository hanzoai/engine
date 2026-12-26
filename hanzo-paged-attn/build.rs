use anyhow::Result;

#[cfg(feature = "metal")]
mod build_metal;

#[cfg(all(feature = "cuda", target_family = "unix"))]
const CUDA_NVCC_FLAGS: Option<&'static str> = option_env!("CUDA_NVCC_FLAGS");

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn cuda_header_hash(dir: &str) -> Result<u64> {
    use std::path::Path;

    fn update(hash: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *hash ^= u64::from(*byte);
            *hash = hash.wrapping_mul(0x100000001b3);
        }
    }

    fn visit(path: &Path, hash: &mut u64) -> Result<()> {
        if path.is_dir() {
            let mut entries = std::fs::read_dir(path)?
                .map(|entry| entry.map(|entry| entry.path()))
                .collect::<std::io::Result<Vec<_>>>()?;
            entries.sort();
            for entry in entries {
                visit(&entry, hash)?;
            }
            return Ok(());
        }

        let Some(ext) = path.extension().and_then(|ext| ext.to_str()) else {
            return Ok(());
        };
        if ext != "cuh" && ext != "h" {
            return Ok(());
        }

        println!("cargo:rerun-if-changed={}", path.display());
        update(hash, path.to_string_lossy().as_bytes());
        update(hash, &std::fs::read(path)?);
        Ok(())
    }

    let mut hash = 0xcbf29ce484222325;
    visit(Path::new(dir), &mut hash)?;
    Ok(hash)
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn main() -> Result<()> {
    use std::path::PathBuf;

    // Declare expected cfg values for check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_fp8)");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_NVCC_FLAGS");
    println!("cargo:rerun-if-changed=src/cuda/pagedattention.cuh");
    println!("cargo:rerun-if-changed=src/cuda/copy_blocks_kernel.cu");
    println!("cargo:rerun-if-changed=src/cuda/reshape_and_cache_kernel.cu");
    println!("cargo:rerun-if-changed=src/cuda/concat_and_cache_mla_kernel.cu");
    println!("cargo:rerun-if-changed=src/cuda/gather_mla_cache_kernel.cu");
    println!("cargo:rerun-if-changed=src/cuda/gather_kv_cache_kernel.cu");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer_decode.cu");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer_fp8.cu");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer_mla_decode.cu");
    println!("cargo:rerun-if-changed=src/cuda/update_kvscales.cu");
    println!("cargo:rerun-if-changed=src/cuda/flash_attn_sinks.cu");
    println!("cargo:rerun-if-changed=src/cuda/kv_quant_kernels.cu");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/cp_async.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/exception.h");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/fastdiv.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/fp16.h");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/frag_layout_swizzle.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/layout.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/math.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/mma.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/page.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/permuted_smem.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/pos_enc.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/utils.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/vec_dtypes.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/cascade.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/decode.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/default_decode_params.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/default_prefill_params.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/mask.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/prefill.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/state.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/variant_helper.cuh");
    println!("cargo:rerun-if-changed=src/cuda/flashinfer/attention/variants.cuh");

    let header_hash_arg = format!("-DCUDA_HEADER_HASH={:016x}", cuda_header_hash("src/cuda")?);

    ensure_real_nvcc();
    let cuda_ver = cuda_version_from_build_system();

    let cuda_archs = resolve_cuda_archs(cuda_ver);
    if cuda_archs.len() > 1 {
        let list: Vec<&str> = cuda_archs.iter().map(|a| a.sm_arch.as_str()).collect();
        println!(
            "cargo:warning=hanzo-paged-attn: building multi-SM CUDA fat binary for {}",
            list.join(", ")
        );
    }

    let mut builder = apply_cuda_archs(
        cudaforge::KernelBuilder::new()
            .source_glob("src/cuda/*.cu")
            .arg("-std=c++17")
            .arg("-O3")
            .arg("-U__CUDA_NO_HALF_OPERATORS__")
            .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
            .arg("-U__CUDA_NO_HALF2_OPERATORS__")
            .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
            .arg("--expt-relaxed-constexpr")
            .arg("--expt-extended-lambda")
            .arg("--use_fast_math")
            .arg("--verbose")
            .arg("--compiler-options")
            .arg("-fPIC")
            .arg(&header_hash_arg),
        &cuda_archs,
    );

    let min_compute_cap = cuda_archs.first().map(|a| a.base).unwrap_or(80);
    // Enable FP8 if every target SM in the binary is >= 8.0 (Ampere and newer)
    let using_fp8 = if min_compute_cap >= 80 {
        builder = builder.arg("-DENABLE_FP8");
        true
    } else {
        false
    };

    // https://github.com/hanzoai/engine/issues/286
    if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
        builder = builder.arg("--compiler-options");
        builder = builder.arg(cuda_nvcc_flags_env);
    }
    println!("cargo:info={builder:?}");

    let target = std::env::var("TARGET").unwrap();
    let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // https://github.com/hanzoai/engine/issues/588
    let out_file = if target.contains("msvc") {
        // Windows case
        build_dir.join("hanzopagedattention.lib")
    } else {
        build_dir.join("libhanzopagedattention.a")
    };
    builder
        .build_lib(out_file)
        .expect("Build paged attention lib failed!");

    println!("cargo:rustc-link-search={}", build_dir.display());
    println!("cargo:rustc-link-lib=hanzopagedattention");
    println!("cargo:rustc-link-lib=dylib=cudart");

    if using_fp8 {
        println!("cargo:rustc-cfg=has_fp8");
    }
    Ok(())
}

#[cfg(feature = "metal")]
fn main() -> Result<(), String> {
    // Declare expected cfg values for check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_fp8)");
    build_metal::compile()
}

// ROCm/HIP backend: compile the v1 decode + reshape_and_cache HIP kernels with
// multi-arch Instinct + Radeon `--offload-arch` flags (honoring HANZO_ROCM_ARCHS,
// AMDGPU_TARGETS, or ROCM_GFX_ARCH, with dynamic hipcc probing) and archive them
// into a static lib that the Rust linker pulls in.
#[cfg(feature = "rocm")]
fn main() -> Result<()> {
    use std::path::PathBuf;
    use std::process::Command;

    println!("cargo::rustc-check-cfg=cfg(has_fp8)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/rocm/paged_attention.hip.cpp");
    println!("cargo:rerun-if-changed=src/rocm/reshape_and_cache.hip.cpp");
    println!("cargo:rerun-if-changed=src/rocm/kv_quant.hip.cpp");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=HANZO_ROCM_ARCHS");
    println!("cargo:rerun-if-env-changed=AMDGPU_TARGETS");
    println!("cargo:rerun-if-env-changed=ROCM_GFX_ARCH");

    let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let rocm_path = std::env::var("ROCM_PATH")
        .or_else(|_| std::env::var("HIP_PATH"))
        .unwrap_or_else(|_| "/opt/rocm".to_string());

    // The Windows ROCm SDK ships hipcc.exe / hipcc.bat (not an extensionless
    // `hipcc`), so probe the real filenames before falling back to PATH.
    let hipcc = {
        let bin = PathBuf::from(&rocm_path).join("bin");
        ["hipcc.exe", "hipcc.bat", "hipcc"]
            .iter()
            .map(|n| bin.join(n))
            .find(|p| p.exists())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "hipcc".to_string())
    };
    let rocm_archs = resolve_rocm_archs(&hipcc, &build_dir);
    if rocm_archs.len() > 1 {
        println!(
            "cargo:warning=hanzo-paged-attn: building multi-arch ROCm HIP fatbin for {}",
            rocm_archs.join(";")
        );
    }

    let is_windows = std::env::var("CARGO_CFG_TARGET_OS")
        .map(|s| s == "windows")
        .unwrap_or(cfg!(windows));

    let sources = ["paged_attention", "reshape_and_cache", "kv_quant"];
    let mut objs: Vec<PathBuf> = Vec::new();
    for src in sources {
        // `-fPIC` is rejected by the windows-msvc clang target ("unsupported
        // option '-fPIC'"); code there is position-independent by default.
        let obj = build_dir.join(format!("{src}.hip.o"));
        let mut cmd = Command::new(&hipcc);
        cmd.args(["-c", "-std=c++17", "-O3"]);
        if !is_windows {
            cmd.arg("-fPIC");
        }
        for arch in &rocm_archs {
            cmd.arg(format!("--offload-arch={arch}"));
        }
        let status = cmd
            .arg(format!("src/rocm/{src}.hip.cpp"))
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke hipcc for src/rocm/{src}.hip.cpp: {e}"));
        assert!(
            status.success(),
            "hipcc failed to compile src/rocm/{src}.hip.cpp"
        );
        objs.push(obj);
    }

    // Archive into a static library so the Rust linker pulls in the fatbin.
    // windows-msvc rustc resolves `static=hanzopagedattnrocm` to a `.lib`, GNU
    // targets want `lib*.a`. The Windows ROCm SDK ships `llvm-ar` (no Unix `ar`).
    let lib = build_dir.join(if is_windows {
        "hanzopagedattnrocm.lib"
    } else {
        "libhanzopagedattnrocm.a"
    });
    let _ = std::fs::remove_file(&lib);
    let ar = {
        let bin = PathBuf::from(&rocm_path).join("bin");
        let cands: &[&str] = if is_windows {
            &["llvm-ar.exe", "llvm-ar"]
        } else {
            &["ar"]
        };
        cands
            .iter()
            .map(|n| bin.join(n))
            .find(|p| p.exists())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| {
                if is_windows {
                    "llvm-ar".into()
                } else {
                    "ar".into()
                }
            })
    };
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("rcs").arg(&lib);
    for obj in &objs {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd
        .status()
        .expect("failed to invoke ar/llvm-ar to archive hip objects");
    assert!(status.success(), "ar/llvm-ar failed to archive hip objects");

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=hanzopagedattnrocm");
    println!("cargo:rustc-link-search=native={rocm_path}/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    // rocm-rs (pulled in transitively via hanzo-ml/rocm) only emits its
    // cargo:rustc-link-lib directives when bindgen runs; with SKIP_BINDGEN=1
    // (required to build on Windows ROCm 7.x) its build script returns early and
    // emits nothing, so the ROCm math libs it references go unresolved at the
    // final link. Emit them here from the leaf crate's build script. MIOpen is
    // intentionally omitted: it does not ship in the Windows ROCm 7.x SDK.
    for lib in ["rocblas", "rocfft", "rocsparse", "rocrand"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    if !is_windows {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    Ok(())
}

/// Default multi-arch AMD Instinct (CDNA2/3/4) + Radeon (RDNA3/3.5/4) HIP offload targets.
#[cfg(feature = "rocm")]
const DEFAULT_ROCM_ARCHS: &[&str] = &[
    "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1151", "gfx1201",
];

#[cfg(feature = "rocm")]
fn parse_rocm_arch_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c == ';' || c == ',' || c.is_whitespace()) {
        let t = tok.trim();
        if !t.is_empty() && !out.iter().any(|existing: &String| existing == t) {
            out.push(t.to_string());
        }
    }
    out
}

/// Probe `hipcc` to keep only `--offload-arch` targets recognized by the installed ROCm toolchain
/// (automatically dropping e.g. `gfx950` on older ROCm 6.x so builds never fail).
#[cfg(feature = "rocm")]
fn filter_supported_rocm_archs(
    hipcc: &str,
    build_dir: &std::path::Path,
    candidates: &[String],
) -> Vec<String> {
    use std::process::{Command, Stdio};

    if candidates.is_empty() {
        return Vec::new();
    }

    let probe_src = build_dir.join("_hanzo_pa_rocm_probe.hip.cpp");
    let probe_obj = build_dir.join("_hanzo_pa_rocm_probe.o");
    if std::fs::write(
        &probe_src,
        "#include <hip/hip_runtime.h>\n__global__ void _hanzo_probe() {}\n",
    )
    .is_err()
    {
        return candidates.to_vec();
    }

    let run_probe = |archs: &[String]| -> bool {
        let mut cmd = Command::new(hipcc);
        cmd.args(["--cuda-device-only", "-c"]);
        for a in archs {
            cmd.arg(format!("--offload-arch={a}"));
        }
        cmd.arg(&probe_src)
            .arg("-o")
            .arg(&probe_obj)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.status().map(|s| s.success()).unwrap_or(false)
    };

    let supported = if run_probe(candidates) {
        candidates.to_vec()
    } else {
        let mut kept = Vec::with_capacity(candidates.len());
        for arch in candidates {
            if run_probe(std::slice::from_ref(arch)) {
                kept.push(arch.clone());
            } else {
                println!(
                    "cargo:warning=hanzo-paged-attn: installed hipcc does not support --offload-arch={arch}; skipping"
                );
            }
        }
        kept
    };

    let _ = std::fs::remove_file(&probe_src);
    let _ = std::fs::remove_file(&probe_obj);
    supported
}

#[cfg(feature = "rocm")]
fn resolve_rocm_archs(hipcc: &str, build_dir: &std::path::Path) -> Vec<String> {
    for env_key in ["HANZO_ROCM_ARCHS", "AMDGPU_TARGETS"] {
        if let Ok(raw) = std::env::var(env_key) {
            let parsed = parse_rocm_arch_list(&raw);
            if !parsed.is_empty() {
                let probed = filter_supported_rocm_archs(hipcc, build_dir, &parsed);
                return if probed.is_empty() { parsed } else { probed };
            }
        }
    }
    if let Ok(raw) = std::env::var("ROCM_GFX_ARCH") {
        let parsed = parse_rocm_arch_list(&raw);
        if parsed.len() == 1 {
            return parsed;
        }
        if parsed.len() > 1 {
            let probed = filter_supported_rocm_archs(hipcc, build_dir, &parsed);
            return if probed.is_empty() { parsed } else { probed };
        }
    }

    let defaults: Vec<String> = DEFAULT_ROCM_ARCHS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let probed = filter_supported_rocm_archs(hipcc, build_dir, &defaults);
    if !probed.is_empty() {
        return probed;
    }
    vec!["gfx1151".to_string()]
}

#[cfg(not(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm"
)))]
fn main() -> Result<()> {
    // Declare expected cfg values for check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_fp8)");
    Ok(())
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CudaArchSpec {
    base: usize,
    sm_arch: &'static str,
    compute_arch: &'static str,
    cudaforge_arch: &'static str,
    min_cuda: (usize, usize),
    emit_ptx: bool,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
const UNIVERSAL_CUDA_ARCHS: &[CudaArchSpec] = &[
    CudaArchSpec {
        base: 80,
        sm_arch: "sm_80",
        compute_arch: "compute_80",
        cudaforge_arch: "80",
        min_cuda: (11, 4),
        emit_ptx: true,
    },
    CudaArchSpec {
        base: 86,
        sm_arch: "sm_86",
        compute_arch: "compute_86",
        cudaforge_arch: "86",
        min_cuda: (11, 4),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 89,
        sm_arch: "sm_89",
        compute_arch: "compute_89",
        cudaforge_arch: "89",
        min_cuda: (11, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 90,
        sm_arch: "sm_90a",
        compute_arch: "compute_90a",
        cudaforge_arch: "90a",
        min_cuda: (12, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 100,
        sm_arch: "sm_100a",
        compute_arch: "compute_100a",
        cudaforge_arch: "100a",
        min_cuda: (12, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 103,
        sm_arch: "sm_103a",
        compute_arch: "compute_103a",
        cudaforge_arch: "103a",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 110,
        sm_arch: "sm_110",
        compute_arch: "compute_110",
        cudaforge_arch: "110",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 120,
        sm_arch: "sm_120a",
        compute_arch: "compute_120a",
        cudaforge_arch: "120a",
        min_cuda: (12, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 121,
        sm_arch: "sm_121a",
        compute_arch: "compute_121a",
        cudaforge_arch: "121a",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
];

#[cfg(all(feature = "cuda", target_family = "unix"))]
#[derive(Clone, Debug)]
struct ResolvedCudaArch {
    base: usize,
    sm_arch: String,
    compute_arch: String,
    cudaforge_arch: String,
    emit_ptx: bool,
    spec: Option<&'static CudaArchSpec>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl ResolvedCudaArch {
    fn from_spec(spec: &'static CudaArchSpec) -> Self {
        Self {
            base: spec.base,
            sm_arch: spec.sm_arch.to_string(),
            compute_arch: spec.compute_arch.to_string(),
            cudaforge_arch: spec.cudaforge_arch.to_string(),
            emit_ptx: spec.emit_ptx,
            spec: Some(spec),
        }
    }

    fn gencode_cubin(&self) -> String {
        format!("-gencode=arch={},code={}", self.compute_arch, self.sm_arch)
    }

    fn gencode_ptx(&self) -> String {
        format!(
            "-gencode=arch={},code={}",
            self.compute_arch, self.compute_arch
        )
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn cuda_ver_ge(actual: (usize, usize), required: (usize, usize)) -> bool {
    actual.0 > required.0 || (actual.0 == required.0 && actual.1 >= required.1)
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn cuda_version_from_build_system() -> (usize, usize) {
    let nvcc = std::env::var_os("NVCC").unwrap_or_else(|| std::ffi::OsString::from("nvcc"));
    let output = match std::process::Command::new(&nvcc).arg("--version").output() {
        Ok(o) if o.status.success() => o,
        _ => return (12, 0),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        if let Some(idx) = line.find("release ") {
            let rest = &line[idx + "release ".len()..];
            if let Some(ver) = rest.split([',', ' ']).next() {
                let mut parts = ver.split('.');
                if let (Some(maj), Some(min)) = (
                    parts.next().and_then(|v| v.parse::<usize>().ok()),
                    parts.next().and_then(|v| v.parse::<usize>().ok()),
                ) {
                    return (maj, min);
                }
            }
        }
    }
    (12, 0)
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn parse_cuda_arch_token(raw: &str) -> Option<ResolvedCudaArch> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = if trimmed.contains('.') {
        trimmed.replace('.', "")
    } else {
        trimmed.to_string()
    };
    let parsed = cudaforge::GpuArch::parse(&normalized).ok()?;
    let base = parsed.base();
    if let Some(spec) = UNIVERSAL_CUDA_ARCHS.iter().find(|s| s.base == base) {
        return Some(ResolvedCudaArch::from_spec(spec));
    }
    let cudaforge_arch = parsed.to_string();
    Some(ResolvedCudaArch {
        base,
        sm_arch: format!("sm_{cudaforge_arch}"),
        compute_arch: format!("compute_{cudaforge_arch}"),
        cudaforge_arch,
        emit_ptx: false,
        spec: None,
    })
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn parse_cuda_arch_list(raw: &str, cuda_ver: (usize, usize)) -> Vec<ResolvedCudaArch> {
    let mut archs: Vec<ResolvedCudaArch> = raw
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter_map(parse_cuda_arch_token)
        .filter(|arch| {
            if let Some(spec) = arch.spec {
                if !cuda_ver_ge(cuda_ver, spec.min_cuda) {
                    println!(
                        "cargo:warning=hanzo-paged-attn: skipping {} (requires CUDA >= {}.{}, found {}.{})",
                        spec.sm_arch, spec.min_cuda.0, spec.min_cuda.1, cuda_ver.0, cuda_ver.1
                    );
                    return false;
                }
            }
            true
        })
        .collect();
    archs.sort_by_key(|a| a.base);
    archs.dedup_by_key(|a| a.base);
    archs
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn detect_all_nvidia_smi_archs(cuda_ver: (usize, usize)) -> Vec<ResolvedCudaArch> {
    let output = match std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    parse_cuda_arch_list(&String::from_utf8_lossy(&output.stdout), cuda_ver)
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn is_fatbin_enabled() -> bool {
    matches!(
        std::env::var("HANZO_CUDA_FATBIN").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn resolve_cuda_archs(cuda_ver: (usize, usize)) -> Vec<ResolvedCudaArch> {
    println!("cargo:rerun-if-env-changed=HANZO_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=HANZO_CUDA_FATBIN");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");

    if let Ok(raw) = std::env::var("HANZO_CUDA_ARCHS") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    if is_fatbin_enabled() {
        let archs: Vec<ResolvedCudaArch> = UNIVERSAL_CUDA_ARCHS
            .iter()
            .filter(|s| cuda_ver_ge(cuda_ver, s.min_cuda))
            .map(ResolvedCudaArch::from_spec)
            .collect();
        if !archs.is_empty() {
            return archs;
        }
    }
    if let Ok(raw) = std::env::var("CUDA_COMPUTE_CAP") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    let detected = detect_all_nvidia_smi_archs(cuda_ver);
    if !detected.is_empty() {
        return detected;
    }
    vec![ResolvedCudaArch::from_spec(&UNIVERSAL_CUDA_ARCHS[0])]
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn apply_cuda_archs(
    mut builder: cudaforge::KernelBuilder,
    archs: &[ResolvedCudaArch],
) -> cudaforge::KernelBuilder {
    if let Some((primary, extras)) = archs.split_last() {
        builder = builder.compute_cap_arch(&primary.cudaforge_arch);
        for arch in extras {
            builder = builder.arg(&arch.gencode_cubin());
        }
        for arch in archs {
            if arch.emit_ptx {
                builder = builder.arg(&arch.gencode_ptx());
            }
        }
    }
    builder
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn ensure_real_nvcc() {
    use std::path::PathBuf;
    if std::env::var_os("NVCC").is_some() {
        return;
    }
    let from_root = ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"]
        .iter()
        .filter_map(|k| std::env::var_os(k))
        .map(|r| PathBuf::from(r).join("bin").join("nvcc"))
        .find(|p| p.exists());
    let from_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join("nvcc"))
            .find(|p| p.exists())
    });
    if let Some(nvcc) = from_root.or(from_path) {
        if let Ok(real) = std::fs::canonicalize(&nvcc) {
            println!("cargo:warning=hanzo: pinning NVCC to {}", real.display());
            std::env::set_var("NVCC", real);
        }
    }
}
