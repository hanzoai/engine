//! Pure-Rust PEFT LoRA adapter merge command (`hanzo-engine merge-lora`).

use std::path::PathBuf;

use anyhow::Result;
use clap::Args;
use hanzo_engine::lora_merge::{merge_lora, LoraMergeConfig, MergeDType};

/// Arguments for `hanzo-engine merge-lora`.
#[derive(Args, Clone, Debug)]
pub struct MergeLoraArgs {
    /// Path to base safetensors checkpoint directory (`model.safetensors` or sharded index).
    #[arg(long)]
    pub base: PathBuf,

    /// Path to HuggingFace PEFT adapter directory (`adapter_config.json` + adapter safetensors).
    #[arg(long)]
    pub adapter: PathBuf,

    /// Output directory for merged safetensors checkpoint (required unless --dry-run).
    #[arg(short = 'o', long, required_unless_present = "dry_run")]
    pub out: Option<PathBuf>,

    /// Scale multiplier applied on top of PEFT alpha/r (or alpha/sqrt(r) for rsLoRA).
    /// Use 0.0 for bit-identical passthrough or 0.0..1.0 for Pareto sweeps.
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    pub scale: f64,

    /// Output tensor dtype: preserve (default), bf16, f16, or f32.
    #[arg(long, default_value = "preserve")]
    pub dtype: MergeDType,

    /// Allow adapter keys that do not match any tensor in the base checkpoint.
    #[arg(long)]
    pub allow_unmatched: bool,

    /// Validate adapter config, key matching, and shapes without writing output files.
    #[arg(long)]
    pub dry_run: bool,

    /// Re-open written output shards and verify SHA-256 digests, finiteness, and numeric parity.
    #[arg(long)]
    pub verify: bool,

    /// Allow writing into an existing non-empty output directory.
    #[arg(long)]
    pub overwrite: bool,

    /// Emit full merge report as JSON to stdout.
    #[arg(long)]
    pub json: bool,
}

/// Execute `hanzo-engine merge-lora`.
pub fn run_merge_lora(args: MergeLoraArgs) -> Result<()> {
    let cfg = LoraMergeConfig {
        base_dir: args.base,
        adapter_dir: args.adapter,
        out_dir: args.out,
        scale: args.scale,
        dtype: args.dtype,
        allow_unmatched: args.allow_unmatched,
        dry_run: args.dry_run,
        verify: args.verify,
        overwrite: args.overwrite,
    };

    let report = merge_lora(&cfg)?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let r = &report.receipt;
    if report.dry_run {
        println!(
            "dry-run ok: {} merged / {} total tensors ({} passthrough shards, scale={}, dtype={}, rslora={})",
            r.merged_tensors,
            r.total_tensors,
            r.passthrough_shards,
            r.scale,
            r.dtype,
            r.use_rslora
        );
    } else {
        let out_display = report
            .out_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        println!(
            "{}: {} merged / {} total tensors ({} passthrough shards, scale={}, dtype={}, max_linf={:.6e}, max_l2={:.6e}, verified={}, output_sha256={})",
            out_display,
            r.merged_tensors,
            r.total_tensors,
            r.passthrough_shards,
            r.scale,
            r.dtype,
            r.max_delta_linf,
            r.max_delta_l2,
            r.verified,
            &r.output_sha256[..12.min(r.output_sha256.len())]
        );
    }
    if !r.unmatched_adapter_keys.is_empty() {
        println!(
            "unmatched adapter keys ignored (--allow-unmatched): {:?}",
            r.unmatched_adapter_keys
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::args::{Cli, Command};
    use clap::Parser;
    use hanzo_engine::lora_merge::MergeDType;
    use std::path::PathBuf;

    #[test]
    fn parse_merge_lora_full_flags() {
        let cli = Cli::try_parse_from([
            "hanzo-engine",
            "merge-lora",
            "--base",
            "/models/base",
            "--adapter",
            "/models/adapter",
            "--out",
            "/models/merged",
            "--scale",
            "0.5",
            "--dtype",
            "bf16",
            "--verify",
            "--allow-unmatched",
            "--overwrite",
            "--json",
        ])
        .unwrap();

        match cli.command {
            Command::MergeLora(args) => {
                assert_eq!(args.base, PathBuf::from("/models/base"));
                assert_eq!(args.adapter, PathBuf::from("/models/adapter"));
                assert_eq!(args.out, Some(PathBuf::from("/models/merged")));
                assert!((args.scale - 0.5).abs() < 1e-12);
                assert_eq!(args.dtype, MergeDType::Bf16);
                assert!(args.verify);
                assert!(args.allow_unmatched);
                assert!(args.overwrite);
                assert!(args.json);
                assert!(!args.dry_run);
            }
            _ => panic!("expected Command::MergeLora"),
        }
    }

    #[test]
    fn parse_merge_lora_dry_run_without_out() {
        let cli = Cli::try_parse_from([
            "hanzo-engine",
            "merge-lora",
            "--base",
            "/models/base",
            "--adapter",
            "/models/adapter",
            "--dry-run",
        ])
        .unwrap();

        match cli.command {
            Command::MergeLora(args) => {
                assert!(args.dry_run);
                assert!(args.out.is_none());
                assert_eq!(args.dtype, MergeDType::Preserve);
                assert!((args.scale - 1.0).abs() < 1e-12);
            }
            _ => panic!("expected Command::MergeLora"),
        }
    }

    #[test]
    fn parse_merge_lora_requires_out_without_dry_run() {
        let res = Cli::try_parse_from([
            "hanzo-engine",
            "merge-lora",
            "--base",
            "/models/base",
            "--adapter",
            "/models/adapter",
        ]);
        assert!(res.is_err());
    }
}
