use hanzo_ml::{Device, DeviceLocation};
use tracing_subscriber::EnvFilter;

use crate::DEBUG;

static LOGGER: std::sync::OnceLock<()> = std::sync::OnceLock::new();

pub const LOG_TARGET_PREFIX: &str = "hanzo";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogVerbosity {
    Info,
    Debug,
    Trace,
}

impl LogVerbosity {
    pub fn from_count(count: u8) -> Self {
        match count {
            0 => Self::Info,
            1 => Self::Debug,
            _ => Self::Trace,
        }
    }
}

/// This should be called to initialize the debug flag and logging.
/// This should not be called in hanzo-engine code due to Rust usage.
///
/// Installs a tracing subscriber honoring `RUST_LOG` (falling back to the
/// `Info` default filter) and sets the `DEBUG` atomic. Idempotent: if a
/// subscriber is already installed (e.g. the CLI installed one earlier) the
/// install is a no-op, but the `DEBUG` atomic is still set.
pub fn initialize_logging() {
    initialize_hanzo_logging(LogVerbosity::Info);
}

pub fn initialize_hanzo_logging(verbosity: LogVerbosity) {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| default_hanzo_filter(verbosity));
    initialize_logging_with_filter(filter);
}

pub fn initialize_logging_with_filter(filter: EnvFilter) {
    #[cfg(all(feature = "metal", not(test)))]
    crate::pipeline::metal_graph_multimodal::init_default_metal_graph_compute_budget();
    DEBUG.store(is_debug_env(), std::sync::atomic::Ordering::Relaxed);
    LOGGER.get_or_init(|| {
        let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
    });
}

pub fn default_hanzo_filter(verbosity: LogVerbosity) -> EnvFilter {
    let (base, level) = match verbosity {
        LogVerbosity::Info => ("warn", "info"),
        LogVerbosity::Debug => ("warn", "debug"),
        LogVerbosity::Trace => ("warn,hf_hub=info", "trace"),
    };
    EnvFilter::new(base).add_directive(
        format!("{LOG_TARGET_PREFIX}={level}")
            .parse()
            .expect("valid default log directive"),
    )
}

fn is_debug_env() -> bool {
    std::env::var("DEBUG").unwrap_or_default().contains('1')
}

pub(crate) trait DeviceRepr {
    fn device_pretty_repr(&self) -> String;
}

impl DeviceRepr for Device {
    fn device_pretty_repr(&self) -> String {
        match self.location() {
            DeviceLocation::Cpu => "cpu".to_string(),
            DeviceLocation::Cuda { gpu_id } => format!("cuda[{gpu_id}]"),
            DeviceLocation::Metal { gpu_id } => format!("metal[{gpu_id}]"),
            #[cfg(feature = "rocm")]
            DeviceLocation::Rocm { gpu_id } => format!("rocm[{gpu_id}]"),
            #[cfg(feature = "vulkan")]
            DeviceLocation::Vulkan { gpu_id } => format!("vulkan[{gpu_id}]"),
            #[cfg(feature = "wgpu")]
            DeviceLocation::Wgpu { gpu_id } => format!("wgpu[{gpu_id}]"),
        }
    }
}
