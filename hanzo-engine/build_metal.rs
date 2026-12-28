use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

struct EngineMetalSource {
    rel_path: &'static str,
    stem: &'static str,
    /// Preserve IEEE NaN/Inf semantics (`-fno-fast-math`), matching `MTLMathMode::Safe`.
    safe_math: bool,
}

const ENGINE_METAL_SOURCES: &[EngineMetalSource] = &[
    EngineMetalSource {
        rel_path: "src/metal/kernels/gdn.metal",
        stem: "gdn",
        safe_math: false,
    },
    EngineMetalSource {
        rel_path: "src/metal/kernels/indexed_moe.metal",
        stem: "indexed_moe",
        safe_math: false,
    },
    EngineMetalSource {
        rel_path: "src/metal/kernels/qsa.metal",
        stem: "qsa",
        safe_math: false,
    },
    EngineMetalSource {
        rel_path: "src/metal/kernels/ssm.metal",
        stem: "ssm",
        safe_math: false,
    },
    EngineMetalSource {
        rel_path: "src/sampler_metal.metal",
        stem: "sampler_metal",
        safe_math: true,
    },
];

const ALL_LIB_NAMES: &[&str] = &[
    "hanzo_engine.metallib",
    "hanzo_engine_ios.metallib",
    "hanzo_engine_tvos.metallib",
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
            Self::MacOS => "hanzo_engine.metallib",
            Self::Ios => "hanzo_engine_ios.metallib",
            Self::TvOS => "hanzo_engine_tvos.metallib",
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
                    "cargo:warning=hanzo-engine: `xcrun --sdk {sdk} metal` unavailable; using mounted Apple MetalToolchain at {}",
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
                    "cargo:warning=hanzo-engine: `xcrun` failed ({e}); using mounted Apple MetalToolchain at {}",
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
    for src in ENGINE_METAL_SOURCES {
        println!("cargo::rerun-if-changed={}", src.rel_path);
    }
    println!("cargo::rerun-if-changed=build_metal.rs");
    println!("cargo:rerun-if-env-changed=METAL_PRECOMPILE");
    println!("cargo:rerun-if-env-changed=METAL_COMPILER");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");

    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|_| "OUT_DIR not set")?);

    let skip_precompile = env::var("METAL_PRECOMPILE")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    if skip_precompile {
        println!(
            "cargo:warning=Skipping hanzo-engine Metal kernel precompilation (METAL_PRECOMPILE=0)"
        );
        return write_empty_stubs(&out_dir);
    }

    let Some(platform) = Platform::from_target_os() else {
        return write_empty_stubs(&out_dir);
    };

    for name in ALL_LIB_NAMES {
        if *name != platform.lib_name() {
            std::fs::write(out_dir.join(name), [])
                .map_err(|e| format!("Failed to write stub {name}: {e}"))?;
        }
    }

    let toolchain = resolve_metal_toolchain(platform)?;
    let current_dir = env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(ENGINE_METAL_SOURCES.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().unwrap().is_some() {
                    return;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                let Some(src) = ENGINE_METAL_SOURCES.get(idx) else {
                    return;
                };
                let src_path = current_dir.join(src.rel_path);
                let air_path = out_dir.join(format!("{}.air", src.stem));
                let mut cmd = toolchain.command();
                cmd.arg(format!("-std={}", platform.metal_std()))
                    .arg(platform.min_os())
                    .arg("-Wall")
                    .arg("-Wextra")
                    .arg("-O3")
                    .arg("-c")
                    .arg("-w");
                if src.safe_math {
                    cmd.arg("-fno-fast-math");
                }
                cmd.arg(&src_path).arg("-o").arg(&air_path);
                match cmd.output() {
                    Ok(out) if out.status.success() => {}
                    Ok(out) => {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!(
                                "Compiling {} -> .air failed ({}):\n{stderr}",
                                src.rel_path, out.status
                            ));
                        }
                        return;
                    }
                    Err(e) => {
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!(
                                "Failed to invoke metal compiler for {}: {e}",
                                src.rel_path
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
    for src in ENGINE_METAL_SOURCES {
        link_cmd.arg(out_dir.join(format!("{}.air", src.stem)));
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
