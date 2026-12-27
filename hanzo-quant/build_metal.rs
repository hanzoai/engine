use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const METAL_SOURCES: &[&str] = &[
    "bitwise",
    "blockwise_fp8",
    "bnb_dequantize",
    "f8q8",
    "flash_attn",
    "fused_glu",
    "hqq_dequantize",
    "hqq_bitpack",
    "moe",
    "mxfp4",
    "quantized",
    "rotary",
    "rmsnorm_residual",
    "scalar_fp8",
    "scan",
    "sdpa_with_sinks",
    "softcap",
    "softmax_with_sinks",
    "sort",
    "copy",
    "topk_logits",
    "lowbit_residual",
    "ternary_gguf",
    "trellis",
];

const HEADER_SOURCES: &[&str] = &["utils", "bf16", "scan_impl", "sort_impl", "copy_impl"];
const INCLUDE_ONLY: &[&str] = &["float8", "float4"];

const ALL_LIB_NAMES: &[&str] = &[
    "hanzo_quant.metallib",
    "hanzo_quant_ios.metallib",
    "hanzo_quant_tvos.metallib",
];

#[derive(Clone, Copy, Debug)]
enum Platform {
    MacOS,
    Ios,
    TvOS,
}

fn ios_simulator() -> bool {
    env::var("TARGET").is_ok_and(|t| t.ends_with("-sim"))
}

impl Platform {
    fn from_target_os() -> Option<Self> {
        let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| env::consts::OS.to_string());
        match os.as_str() {
            "macos" => Some(Self::MacOS),
            "ios" => Some(Self::Ios),
            "tvos" => Some(Self::TvOS),
            _ => None,
        }
    }

    fn sdk(self) -> &'static str {
        match self {
            Self::MacOS => "macosx",
            Self::Ios if ios_simulator() => "iphonesimulator",
            Self::Ios => "iphoneos",
            Self::TvOS => "appletvos",
        }
    }

    /// Pin the oldest OS the library must load on so Xcode 27 does not stamp AIR v2.9
    /// for OS 27.x and break loading on older OS releases.
    fn min_os(self) -> &'static str {
        match self {
            Self::MacOS => "-mmacosx-version-min=14.0",
            Self::Ios if ios_simulator() => "-mios-simulator-version-min=18.0",
            Self::Ios => "-mios-version-min=18.0",
            Self::TvOS => "-mtvos-version-min=18.0",
        }
    }

    fn metal_std(self) -> &'static str {
        "metal3.1"
    }

    fn lib_name(self) -> &'static str {
        match self {
            Self::MacOS => "hanzo_quant.metallib",
            Self::Ios => "hanzo_quant_ios.metallib",
            Self::TvOS => "hanzo_quant_tvos.metallib",
        }
    }
}

enum MetalToolchain {
    Xcrun {
        sdk: &'static str,
    },
    Direct {
        metal_bin: PathBuf,
        sysroot: Option<PathBuf>,
    },
}

impl MetalToolchain {
    fn command(&self) -> Command {
        match self {
            Self::Xcrun { sdk } => {
                let mut cmd = Command::new("xcrun");
                cmd.arg("--sdk").arg(sdk).arg("metal");
                cmd
            }
            Self::Direct { metal_bin, sysroot } => {
                let mut cmd = Command::new(metal_bin);
                if let Some(root) = sysroot {
                    cmd.arg("-isysroot").arg(root);
                }
                cmd
            }
        }
    }
}

fn resolve_sdk_path(sdk: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun")
        .args(["--sdk", sdk, "--show-sdk-path"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let trimmed = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let path = PathBuf::from(trimmed);
    path.is_dir().then_some(path)
}

fn parse_version_key(name: &str) -> Vec<u32> {
    name.split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u32>().ok())
        .collect()
}

fn probe_direct_metal(bin: &Path) -> bool {
    bin.is_file()
        && Command::new(bin)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
}

fn find_mounted_metal_toolchain() -> Option<PathBuf> {
    let mut candidates: Vec<(Vec<u32>, PathBuf)> = Vec::new();

    // Xcode 26/27 installs Apple's Metal compiler in a MobileAsset cryptex mounted by cryptexd.
    // When Xcode updates (e.g. 27.2 -> 27.3), `xcrun metal` rejects the previous patch-version
    // cryptex even though its `Metal.xctoolchain/usr/bin/metal` binary is mounted and ready.
    let cryptex_dir = Path::new("/private/var/run/com.apple.security.cryptexd/mnt");
    if let Ok(entries) = std::fs::read_dir(cryptex_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("com.apple.MobileAsset.MetalToolchain-") {
                let bin = entry.path().join("Metal.xctoolchain/usr/bin/metal");
                if bin.is_file() {
                    candidates.push((parse_version_key(&name), bin));
                }
            }
        }
    }

    let local_toolchains = Path::new("/Library/Developer/Toolchains");
    if let Ok(entries) = std::fs::read_dir(local_toolchains) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let bin = entry.path().join("usr/bin/metal");
            if bin.is_file() {
                candidates.push((parse_version_key(&name), bin));
            }
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    candidates
        .into_iter()
        .map(|(_, bin)| bin)
        .find(|bin| probe_direct_metal(bin))
}

fn resolve_metal_toolchain(platform: Platform) -> Result<MetalToolchain, String> {
    let sdk = platform.sdk();

    if let Ok(custom) = env::var("METAL_COMPILER") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let bin = PathBuf::from(trimmed);
            if probe_direct_metal(&bin) {
                return Ok(MetalToolchain::Direct {
                    metal_bin: bin,
                    sysroot: resolve_sdk_path(sdk),
                });
            }
            return Err(format!(
                "METAL_COMPILER={trimmed} is not executable or failed `--version`"
            ));
        }
    }

    let xcrun_probe = Command::new("xcrun")
        .args(["--sdk", sdk, "metal", "--version"])
        .output();
    match xcrun_probe {
        Ok(out) if out.status.success() => return Ok(MetalToolchain::Xcrun { sdk }),
        Ok(out) => {
            if let Some(metal_bin) = find_mounted_metal_toolchain() {
                let sysroot = resolve_sdk_path(sdk);
                println!(
                    "cargo:warning=hanzo-quant: `xcrun --sdk {sdk} metal` unavailable; using mounted Apple MetalToolchain at {}",
                    metal_bin.display()
                );
                return Ok(MetalToolchain::Direct { metal_bin, sysroot });
            }
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(format!(
                "Metal compiler unavailable (`xcrun --sdk {sdk} metal` failed: {stderr}). \
                 Run `xcodebuild -downloadComponent MetalToolchain`, set METAL_COMPILER=/path/to/metal, \
                 or set METAL_PRECOMPILE=0 to compile Metal shaders at runtime."
            ));
        }
        Err(e) => {
            if let Some(metal_bin) = find_mounted_metal_toolchain() {
                let sysroot = resolve_sdk_path(sdk);
                println!(
                    "cargo:warning=hanzo-quant: `xcrun` failed ({e}); using mounted Apple MetalToolchain at {}",
                    metal_bin.display()
                );
                return Ok(MetalToolchain::Direct { metal_bin, sysroot });
            }
            return Err(format!(
                "Failed to execute `xcrun`: {e}. Set METAL_COMPILER=/path/to/metal or METAL_PRECOMPILE=0."
            ));
        }
    }
}

fn write_empty_stubs(out_dir: &Path) -> Result<(), String> {
    for name in ALL_LIB_NAMES {
        std::fs::write(out_dir.join(name), [])
            .map_err(|e| format!("Failed to write stub {name}: {e}"))?;
    }
    Ok(())
}

pub fn compile() -> Result<(), String> {
    for src in METAL_SOURCES
        .iter()
        .chain(HEADER_SOURCES.iter())
        .chain(INCLUDE_ONLY.iter())
    {
        println!("cargo::rerun-if-changed=src/metal_kernels/{src}.metal");
    }
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=build_metal.rs");
    println!("cargo:rerun-if-env-changed=METAL_PRECOMPILE");
    println!("cargo:rerun-if-env-changed=METAL_COMPILER");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");

    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|_| "OUT_DIR not set")?);

    let skip_precompile = env::var("METAL_PRECOMPILE")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    if skip_precompile {
        println!("cargo:warning=Skipping Metal kernel precompilation (METAL_PRECOMPILE=0)");
        return write_empty_stubs(&out_dir);
    }

    let Some(platform) = Platform::from_target_os() else {
        return write_empty_stubs(&out_dir);
    };

    // Write empty placeholders for non-active Apple platforms so any cfg-gated path exists.
    for name in ALL_LIB_NAMES {
        if *name != platform.lib_name() {
            std::fs::write(out_dir.join(name), [])
                .map_err(|e| format!("Failed to write stub {name}: {e}"))?;
        }
    }

    let toolchain = resolve_metal_toolchain(platform)?;
    let current_dir = env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    let sources_dir = current_dir.join("src").join("metal_kernels");

    let compile_units: Vec<&str> = METAL_SOURCES
        .iter()
        .chain(HEADER_SOURCES.iter())
        .copied()
        .collect();

    // Compile `.metal -> .air` in parallel across CPU cores so heavy shaders (quantized.metal)
    // overlap with all smaller translation units instead of serializing 28 invocations.
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(compile_units.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().unwrap().is_some() {
                    return;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                let Some(&metal_file) = compile_units.get(idx) else {
                    return;
                };
                let src_path = sources_dir.join(format!("{metal_file}.metal"));
                let air_path = out_dir.join(format!("{metal_file}.air"));
                let mut cmd = toolchain.command();
                cmd.arg(format!("-std={}", platform.metal_std()))
                    .arg(platform.min_os())
                    .arg("-I")
                    .arg(&sources_dir)
                    .arg("-Wall")
                    .arg("-Wextra")
                    .arg("-O3")
                    .arg("-c")
                    .arg("-w")
                    .arg(&src_path)
                    .arg("-o")
                    .arg(&air_path);
                match cmd.output() {
                    Ok(out) if out.status.success() => {}
                    Ok(out) => {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!(
                                "Compiling {metal_file}.metal -> .air failed ({}):\n{stderr}",
                                out.status
                            ));
                        }
                        return;
                    }
                    Err(e) => {
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!(
                                "Failed to invoke metal compiler for {metal_file}.metal: {e}"
                            ));
                        }
                        return;
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }

    let metallib = out_dir.join(platform.lib_name());
    let mut link_cmd = toolchain.command();
    link_cmd
        .arg(format!("-std={}", platform.metal_std()))
        .arg(platform.min_os())
        .arg("-o")
        .arg(&metallib);
    for metal_file in &compile_units {
        link_cmd.arg(out_dir.join(format!("{metal_file}.air")));
    }

    let link_out = link_cmd
        .output()
        .map_err(|e| format!("Failed to invoke metal linker (air -> metallib): {e}"))?;
    if !link_out.status.success() {
        let stderr = String::from_utf8_lossy(&link_out.stderr);
        return Err(format!(
            "Compiling air -> {} failed ({}):\n{stderr}",
            platform.lib_name(),
            link_out.status
        ));
    }

    let meta = std::fs::metadata(&metallib).map_err(|e| {
        format!(
            "Precompiled metallib missing at {}: {e}",
            metallib.display()
        )
    })?;
    if meta.len() == 0 {
        return Err(format!(
            "Precompiled metallib at {} is unexpectedly empty",
            metallib.display()
        ));
    }

    Ok(())
}
