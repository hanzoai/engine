//! Merge-out: a checkpoint with an adapter folded in, as BF16 shards. Quantized weights
//! (NVFP4 with block scales, block FP8) are dequantized and lose their scale tensors; adapted
//! weights get `scale * B A` added in F32 before the BF16 rounding; everything else is copied.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_quant::blockwise_fp8::fp8_blockwise_dequantize;
use hanzo_quant::nvfp4::ops::nvfp4_dequantize;

use crate::models::zen7_lora::{merged_delta, Adapter, Factors};

/// How the merged routed experts are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    /// Dense BF16, like every other merged weight.
    Bf16,
    /// Re-quantized to NVFP4 (ModelOpt layout: packed codes, E4M3 block scales, one F32 global
    /// per projection, gate and up sharing theirs), keeping each expert's `input_scale`.
    Nvfp4,
}

#[derive(Debug, Default)]
pub struct Report {
    pub shards: Vec<PathBuf>,
    pub dequantized: usize,
    pub merged: usize,
    pub copied: usize,
    /// Adapter modules that matched no checkpoint tensor.
    pub unmatched: Vec<String>,
    pub requantized: usize,
}

const FP8_BLOCK: usize = 128;

/// Strip any supported Zen 7 language-model tensor prefix (`model.language_model.`,
/// `language_model.model.`, or `model.`).
fn strip_lm_prefix(name: &str) -> Option<&str> {
    name.strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("language_model.model."))
        .or_else(|| name.strip_prefix("model."))
}

/// Stacked BF16 routed-expert tensor kind in canonical checkpoints.
enum StackedExpertTensor {
    /// `<prefix>layers.L.mlp.experts.gate_up_proj`: `[E, 2*I, H]` or `[E, H, 2*I]`
    GateUp { layer: usize },
    /// `<prefix>layers.L.mlp.experts.down_proj`: `[E, H, I]` or `[E, I, H]`
    Down { layer: usize },
    /// `<prefix>layers.L.mlp.switch_mlp.{gate_proj,up_proj,down_proj}.weight`: `[E, out, in]`
    SwitchWeight { layer: usize, proj: String },
}

fn stacked_expert_of(name: &str) -> Option<StackedExpertTensor> {
    let rest = strip_lm_prefix(name)?;
    let layer_rest = rest.strip_prefix("layers.")?;
    let (layer_str, tail) = layer_rest.split_once('.')?;
    let layer: usize = layer_str.parse().ok()?;
    match tail {
        "mlp.experts.gate_up_proj" => Some(StackedExpertTensor::GateUp { layer }),
        "mlp.experts.down_proj" => Some(StackedExpertTensor::Down { layer }),
        _ => {
            let proj = tail
                .strip_prefix("mlp.switch_mlp.")?
                .strip_suffix(".weight")?;
            if matches!(proj, "gate_proj" | "up_proj" | "down_proj") {
                Some(StackedExpertTensor::SwitchWeight {
                    layer,
                    proj: proj.to_string(),
                })
            } else {
                None
            }
        }
    }
}

/// The adapter module a checkpoint weight name belongs to, and its expert, if any:
/// `<prefix>layers.L.<module>.weight` or `<prefix>layers.L.mlp.experts.E.<proj>.weight`.
fn module_of(name: &str) -> Option<(String, Option<usize>)> {
    let rest = strip_lm_prefix(name)?.strip_suffix(".weight")?;
    let layer_rest = rest.strip_prefix("layers.")?;
    let (layer, tail) = layer_rest.split_once('.')?;
    if let Some(t) = tail.strip_prefix("mlp.experts.") {
        let (e, proj) = t.split_once('.')?;
        return Some((
            format!("layers.{layer}.mlp.switch_mlp.{proj}"),
            Some(e.parse().ok()?),
        ));
    }
    Some((format!("layers.{layer}.{tail}"), None))
}

fn read_gdn_v_head_layout(src_dir: &Path) -> Option<(usize, usize, usize)> {
    let raw = std::fs::read(src_dir.join("config.json")).ok()?;
    let cfg: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let kh = text.get("linear_num_key_heads")?.as_u64()? as usize;
    let vh = text.get("linear_num_value_heads")?.as_u64()? as usize;
    let dv = text.get("linear_value_head_dim")?.as_u64()? as usize;
    (kh > 0 && vh > kh && vh.is_multiple_of(kh) && dv > 0).then_some((kh, vh, dv))
}

/// Un-permute `linear_attn.out_proj` delta columns (`[hidden, vh * dv]`) from `QGatedDeltaNet`'s
/// internal tiled V-head order back to HuggingFace grouped V-head order before merging into
/// safetensors weights.
fn unpermute_gdn_out_proj_cols(
    delta: &Tensor,
    kh: usize,
    vh: usize,
    dv: usize,
) -> Result<Tensor> {
    let (_, cols) = delta.dims2()?;
    if kh == 0 || vh <= kh || !vh.is_multiple_of(kh) || vh * dv != cols {
        return Ok(delta.clone());
    }
    let g = vh / kh;
    let parts = (0..vh)
        .map(|j| {
            let k = j / g;
            let r = j % g;
            let tiled = r * kh + k;
            delta.narrow(1, tiled * dv, dv)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 1)
}

fn assert_finite_f32(t: &Tensor, name: &str) -> Result<()> {
    let vals = t.flatten_all()?.to_vec1::<f32>()?;
    if vals.iter().any(|v| !v.is_finite()) {
        hanzo_ml::bail!("FAIL-CLOSED: non-finite merged weight in `{name}`");
    }
    Ok(())
}

/// Merge optional `gate_proj` and/or `up_proj` routed LoRA factors into a canonical stacked BF16
/// `mlp.experts.gate_up_proj` tensor (`[E, 2*I, H]` or transposed `[E, H, 2*I]`), one expert at a
/// time so peak memory stays bounded even for 256-expert `[256, 1024, 2048]` shards.
fn merge_stacked_gate_up_bf16(
    name: &str,
    base: &Tensor,
    gate: Option<(&Factors, f64)>,
    up: Option<(&Factors, f64)>,
) -> Result<Tensor> {
    let (e_cnt, d1, d2) = base.dims3()?;
    let sample = gate
        .map(|(f, _)| f)
        .or_else(|| up.map(|(f, _)| f))
        .ok_or_else(|| hanzo_ml::Error::msg("merge_stacked_gate_up_bf16 called without factors"))?;
    let (fe, out_dim, in_dim) = (sample.a.dim(0)?, sample.b.dim(1)?, sample.a.dim(2)?);
    if fe != e_cnt {
        hanzo_ml::bail!(
            "adapter expert count {fe} does not match {name} expert count {e_cnt}"
        );
    }
    let transposed = if d1 == 2 * out_dim && d2 == in_dim {
        false
    } else if d1 == in_dim && d2 == 2 * out_dim {
        true
    } else {
        hanzo_ml::bail!(
            "adapter delta [{fe}, {out_dim}, {in_dim}] does not fit stacked {name} [{e_cnt}, {d1}, {d2}]"
        );
    };

    let mut out_experts = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        let mut row = base.get(e)?.to_dtype(DType::F32)?;
        if transposed {
            row = row.t()?.contiguous()?;
        }
        let mut g = row.narrow(0, 0, out_dim)?;
        let mut u = row.narrow(0, out_dim, out_dim)?;
        if let Some((f, sc)) = gate {
            let a_e = f.a.as_tensor().get(e)?.to_dtype(DType::F32)?;
            let b_e = f.b.as_tensor().get(e)?.to_dtype(DType::F32)?;
            g = (g + (b_e.matmul(&a_e)? * sc)?)?;
        }
        if let Some((f, sc)) = up {
            let a_e = f.a.as_tensor().get(e)?.to_dtype(DType::F32)?;
            let b_e = f.b.as_tensor().get(e)?.to_dtype(DType::F32)?;
            u = (u + (b_e.matmul(&a_e)? * sc)?)?;
        }
        let mut merged_e = Tensor::cat(&[&g, &u], 0)?;
        assert_finite_f32(&merged_e, name)?;
        if transposed {
            merged_e = merged_e.t()?.contiguous()?;
        }
        out_experts.push(merged_e.to_dtype(DType::BF16)?);
    }
    Tensor::stack(&out_experts, 0)?.contiguous()
}

/// Merge a routed LoRA factor into a canonical stacked BF16 `mlp.experts.down_proj` (`[E, H, I]`
/// or `[E, I, H]`) or `mlp.switch_mlp.{proj}.weight` (`[E, out, in]`), one expert at a time.
fn merge_stacked_3d_bf16(
    name: &str,
    base: &Tensor,
    f: &Factors,
    scale: f64,
    allow_transposed: bool,
) -> Result<Tensor> {
    let (e_cnt, d1, d2) = base.dims3()?;
    let (fe, out_dim, in_dim) = (f.a.dim(0)?, f.b.dim(1)?, f.a.dim(2)?);
    if fe != e_cnt {
        hanzo_ml::bail!(
            "adapter expert count {fe} does not match {name} expert count {e_cnt}"
        );
    }
    let transposed = if d1 == out_dim && d2 == in_dim {
        false
    } else if allow_transposed && d1 == in_dim && d2 == out_dim {
        true
    } else {
        hanzo_ml::bail!(
            "adapter delta [{fe}, {out_dim}, {in_dim}] does not fit stacked {name} [{e_cnt}, {d1}, {d2}]"
        );
    };

    let mut out_experts = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        let mut w_e = base.get(e)?.to_dtype(DType::F32)?;
        if transposed {
            w_e = w_e.t()?.contiguous()?;
        }
        let a_e = f.a.as_tensor().get(e)?.to_dtype(DType::F32)?;
        let b_e = f.b.as_tensor().get(e)?.to_dtype(DType::F32)?;
        let mut merged_e = (w_e + (b_e.matmul(&a_e)? * scale)?)?;
        assert_finite_f32(&merged_e, name)?;
        if transposed {
            merged_e = merged_e.t()?.contiguous()?;
        }
        out_experts.push(merged_e.to_dtype(DType::BF16)?);
    }
    Tensor::stack(&out_experts, 0)?.contiguous()
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst).map_err(hanzo_ml::Error::msg)?;
    for entry in std::fs::read_dir(src).map_err(hanzo_ml::Error::msg)? {
        let path = entry.map_err(hanzo_ml::Error::msg)?.path();
        let Some(name) = path.file_name() else {
            continue;
        };
        let target = dst.join(name);
        if path.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else if path.is_file() {
            std::fs::copy(&path, &target).map_err(hanzo_ml::Error::msg)?;
        }
    }
    Ok(())
}

/// The quantized weight's scale tensors, which a dequantized weight no longer has.
const COMPANIONS: [&str; 4] = [
    "weight_scale_inv",
    "weight_scale",
    "weight_scale_2",
    "input_scale",
];

fn dequantize(name: &str, shard: &HashMap<String, Tensor>) -> Result<Option<Tensor>> {
    let Some(prefix) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let w = &shard[name];
    let sibling = |s: &str| shard.get(&format!("{prefix}.{s}"));
    match w.dtype() {
        DType::F8E4M3 => {
            let Some(inv) = sibling("weight_scale_inv") else {
                return Ok(None);
            };
            fp8_blockwise_dequantize(w, inv, vec![FP8_BLOCK, FP8_BLOCK], DType::F32).map(Some)
        }
        DType::U8 => {
            let (Some(s), s2) = (sibling("weight_scale"), sibling("weight_scale_2")) else {
                return Ok(None);
            };
            nvfp4_dequantize(w, s, s2, DType::F32).map(Some)
        }
        _ => Ok(None),
    }
}

/// Writes `out_dir` with every shard of `shards` merged under `adapter`, plus a regenerated
/// `model.safetensors.index.json` and the non-weight files of `src_dir`.
pub fn merge_out(
    src_dir: &Path,
    shards: &[PathBuf],
    adapter: &Adapter,
    out_dir: &Path,
    experts: Experts,
) -> Result<Report> {
    std::fs::create_dir_all(out_dir).map_err(hanzo_ml::Error::msg)?;
    let gdn_v_heads = read_gdn_v_head_layout(src_dir);
    let mut report = Report::default();
    let mut used = std::collections::BTreeSet::new();
    let mut weight_map = BTreeMap::new();
    for src in shards {
        let shard = hanzo_ml::safetensors::load(src, &Device::Cpu)?;
        let mut out: HashMap<String, Tensor> = HashMap::new();
        let mut pending: BTreeMap<String, Tensor> = BTreeMap::new();
        for (name, t) in &shard {
            let companion = COMPANIONS
                .iter()
                .find_map(|c| name.strip_suffix(&format!(".{c}")))
                .is_some_and(|p| {
                    shard
                        .get(&format!("{p}.weight"))
                        .is_some_and(|w| dequantize_possible(w, p, &shard))
                });
            let keep_input_scale = experts == Experts::Nvfp4
                && name.contains(".experts.")
                && name.ends_with(".input_scale");
            if companion && !keep_input_scale {
                continue;
            }
            if keep_input_scale {
                out.insert(name.clone(), t.clone());
                report.copied += 1;
                continue;
            }

            // Canonical BF16 stacked routed experts:
            // - `<prefix>layers.L.mlp.experts.gate_up_proj` ([E, 2*I, H] or [E, H, 2*I])
            // - `<prefix>layers.L.mlp.experts.down_proj` ([E, H, I] or [E, I, H])
            // - `<prefix>layers.L.mlp.switch_mlp.{gate_proj,up_proj,down_proj}.weight` ([E, out, in])
            if let Some(stacked) = stacked_expert_of(name) {
                match stacked {
                    StackedExpertTensor::GateUp { layer } => {
                        let gk = format!("layers.{layer}.mlp.switch_mlp.gate_proj");
                        let uk = format!("layers.{layer}.mlp.switch_mlp.up_proj");
                        let g_entry = adapter
                            .modules
                            .get(&gk)
                            .map(|f| (f, adapter.module_scale(f)));
                        let u_entry = adapter
                            .modules
                            .get(&uk)
                            .map(|f| (f, adapter.module_scale(f)));
                        if g_entry.is_some() || u_entry.is_some() {
                            let merged = merge_stacked_gate_up_bf16(name, t, g_entry, u_entry)?;
                            out.insert(name.clone(), merged);
                            if g_entry.is_some() {
                                used.insert(gk);
                                report.merged += 1;
                            }
                            if u_entry.is_some() {
                                used.insert(uk);
                                report.merged += 1;
                            }
                        } else {
                            out.insert(name.clone(), t.clone());
                            report.copied += 1;
                        }
                        continue;
                    }
                    StackedExpertTensor::Down { layer } => {
                        let dk = format!("layers.{layer}.mlp.switch_mlp.down_proj");
                        if let Some(f) = adapter.modules.get(&dk) {
                            let merged = merge_stacked_3d_bf16(
                                name,
                                t,
                                f,
                                adapter.module_scale(f),
                                true,
                            )?;
                            out.insert(name.clone(), merged);
                            used.insert(dk);
                            report.merged += 1;
                        } else {
                            out.insert(name.clone(), t.clone());
                            report.copied += 1;
                        }
                        continue;
                    }
                    StackedExpertTensor::SwitchWeight { layer, proj }
                        if matches!(t.dtype(), DType::BF16 | DType::F16 | DType::F32) =>
                    {
                        let key = format!("layers.{layer}.mlp.switch_mlp.{proj}");
                        if let Some(f) = adapter.modules.get(&key) {
                            let merged = merge_stacked_3d_bf16(
                                name,
                                t,
                                f,
                                adapter.module_scale(f),
                                false,
                            )?;
                            out.insert(name.clone(), merged);
                            used.insert(key);
                            report.merged += 1;
                        } else {
                            out.insert(name.clone(), t.clone());
                            report.copied += 1;
                        }
                        continue;
                    }
                    _ => {}
                }
            }

            let dense = dequantize(name, &shard)?;
            let quantized = dense.is_some();
            let mut w = dense;
            if let Some((module, expert)) = module_of(name) {
                if let Some(f) = adapter.modules.get(&module) {
                    let base = match w.take() {
                        Some(d) => d,
                        None => t.to_dtype(DType::F32)?,
                    };
                    let mod_scale = adapter.module_scale(f);
                    let delta = merged_delta(f, mod_scale)?;
                    let mut delta = match expert {
                        Some(e) => delta.get(e)?,
                        None => delta,
                    };
                    if expert.is_none() && module.ends_with(".linear_attn.out_proj") {
                        if let Some((kh, vh, dv)) = gdn_v_heads {
                            delta = unpermute_gdn_out_proj_cols(&delta, kh, vh, dv)?;
                        }
                    }
                    if delta.dims() != base.dims() {
                        hanzo_ml::bail!(
                            "adapter delta {:?} does not fit {name} {:?}",
                            delta.dims(),
                            base.dims()
                        );
                    }
                    let sum = (base + delta)?;
                    assert_finite_f32(&sum, name)?;
                    w = Some(sum);
                    used.insert(module);
                    report.merged += 1;
                }
            }
            match w {
                Some(w) => {
                    if quantized {
                        report.dequantized += 1;
                    }
                    if experts == Experts::Nvfp4 && quantized && name.contains(".experts.") {
                        pending
                            .insert(name.clone(), w.to_dtype(DType::BF16)?.to_dtype(DType::F32)?);
                    } else {
                        out.insert(name.clone(), w.to_dtype(DType::BF16)?);
                    }
                }
                None => {
                    report.copied += 1;
                    out.insert(name.clone(), t.clone());
                }
            }
        }
        report.requantized += requantize(&pending, &mut out)?;
        let file = src
            .file_name()
            .ok_or_else(|| hanzo_ml::Error::msg("shard has no file name"))?;
        for name in out.keys() {
            weight_map.insert(name.clone(), file.to_string_lossy().into_owned());
        }
        let dst = out_dir.join(file);
        hanzo_ml::safetensors::save(&out, &dst)?;
        report.shards.push(dst);
    }
    report.unmatched = adapter
        .modules
        .keys()
        .filter(|k| !used.contains(*k))
        .cloned()
        .collect();
    let index = serde_json::json!({"metadata": {}, "weight_map": weight_map});
    std::fs::write(
        out_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).map_err(hanzo_ml::Error::msg)?,
    )
    .map_err(hanzo_ml::Error::msg)?;
    for entry in std::fs::read_dir(src_dir).map_err(hanzo_ml::Error::msg)? {
        let path = entry.map_err(hanzo_ml::Error::msg)?.path();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let Some(name) = name else { continue };
        if path.is_dir() {
            if name == "extras" {
                copy_dir_recursive(&path, &out_dir.join(&name))?;
            }
            continue;
        }
        if !path.is_file()
            || name.ends_with(".safetensors")
            || name == "model.safetensors.index.json"
        {
            continue;
        }
        if name == "config.json" {
            // Nothing in the merged weights is quantized any more.
            let mut cfg: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).map_err(hanzo_ml::Error::msg)?)
                    .map_err(hanzo_ml::Error::msg)?;
            if let Some(o) = cfg.as_object_mut() {
                o.remove("quantization_config");
                o.remove("quantization");
            }
            std::fs::write(
                out_dir.join(&name),
                serde_json::to_vec_pretty(&cfg).map_err(hanzo_ml::Error::msg)?,
            )
            .map_err(hanzo_ml::Error::msg)?;
        } else {
            std::fs::copy(&path, out_dir.join(&name)).map_err(hanzo_ml::Error::msg)?;
        }
    }
    Ok(report)
}

fn dequantize_possible(w: &Tensor, prefix: &str, shard: &HashMap<String, Tensor>) -> bool {
    match w.dtype() {
        DType::F8E4M3 => shard.contains_key(&format!("{prefix}.weight_scale_inv")),
        DType::U8 => shard.contains_key(&format!("{prefix}.weight_scale")),
        _ => false,
    }
}

/// ModelOpt's global scale: the largest block scale (E4M3 max 448) times the largest code (6).
const NVFP4_GLOBAL_DIVISOR: f32 = 6.0 * 448.0;

/// Quantizes each expert's merged projections into `out`; gate and up of one expert share a global.
fn requantize(
    pending: &BTreeMap<String, Tensor>,
    out: &mut HashMap<String, Tensor>,
) -> Result<usize> {
    use hanzo_quant::modelopt::block::quantize_nvfp4;
    let mut amax: BTreeMap<String, f32> = BTreeMap::new();
    let group = |name: &str| -> String {
        let p = name.strip_suffix(".weight").unwrap_or(name);
        let (head, proj) = p.rsplit_once('.').unwrap_or((p, ""));
        match proj {
            "gate_proj" | "up_proj" => format!("{head}.gate_up"),
            _ => p.to_string(),
        }
    };
    for (name, w) in pending {
        let m = w.abs()?.max_all()?.to_scalar::<f32>()?;
        let e = amax.entry(group(name)).or_insert(0.0);
        *e = e.max(m);
    }
    for (name, w) in pending {
        let (n, k) = w.dims2()?;
        let global = (amax[&group(name)] / NVFP4_GLOBAL_DIVISOR).max(f32::MIN_POSITIVE);
        let values = w.flatten_all()?.to_vec1::<f32>()?;
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        quantize_nvfp4(&values, global, &mut codes, &mut scales);
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let dev = w.device();
        out.insert(name.clone(), Tensor::from_vec(codes, (n, k / 2), dev)?);
        let decoded: Vec<f32> = scales
            .iter()
            .map(|b| float8::F8E4M3::from_bits(*b).to_f32())
            .collect();
        out.insert(
            format!("{prefix}.weight_scale"),
            Tensor::from_vec(decoded, (n, k / 16), dev)?.to_dtype(DType::F8E4M3)?,
        );
        out.insert(
            format!("{prefix}.weight_scale_2"),
            Tensor::new(global, dev)?,
        );
    }
    Ok(pending.len())
}
