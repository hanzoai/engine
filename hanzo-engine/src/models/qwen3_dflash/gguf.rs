use std::collections::HashMap;
use std::sync::Arc;

use hanzo_ml::quantized::gguf_file;
use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::Linear;
use hanzo_quant::{ShardedSafeTensors, ShardedVarBuilder};

use super::config::DFlash2Config;
use super::layers::{BlockConv, CandidateSelector, DFlash2Layer};
use super::model::Qwen3DFlash2;
use crate::layers::{RmsNorm, RotaryEmbedding};

impl Qwen3DFlash2 {
    /// Load a DFlash 2 draft model from a GGUF stream (`general.architecture = "dflash"`).
    ///
    /// If `block_size != 0`, overrides the block size (validated in `2..=trained_block_size`).
    pub fn load_gguf<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        block_size: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let content = gguf_file::Content::read(reader)?;
        let mut cfg = DFlash2Config::from_gguf_content(&content)?;
        if block_size != 0 {
            if !(2..=cfg.block_size()).contains(&block_size) {
                hanzo_ml::bail!(
                    "dflash block_size {block_size} is outside 2..={}, the block this checkpoint was trained on",
                    cfg.block_size()
                );
            }
            cfg.dflash_config.block_size = block_size;
        }
        if cfg.block_size() < 2 {
            hanzo_ml::bail!(
                "dflash_config.block_size {} leaves no slot to predict — slot 0 is the anchor",
                cfg.block_size()
            );
        }
        if cfg.num_fused_layers() == 0 {
            hanzo_ml::bail!(
                "dflash_config.target_layer_ids is empty — there is no context to fuse"
            );
        }

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let kernel_size = cfg.dflash_config.conv_kernel_size;
        let group_size = cfg.dflash_config.conv_group_size;
        if kernel_size == 0 {
            hanzo_ml::bail!("dflash_config.conv_kernel_size must be >= 1");
        }
        if group_size == 0 || !h.is_multiple_of(group_size) {
            hanzo_ml::bail!(
                "dflash_config.conv_group_size {group_size} must divide hidden_size {h}"
            );
        }
        let groups = h / group_size;

        let rank = cfg.dflash_config.selector_rank;
        let top_k = cfg.dflash_config.selector_top_k;
        if rank == 0 {
            hanzo_ml::bail!("dflash_config.selector_rank must be >= 1");
        }
        if top_k == 0 || top_k > cfg.vocab_size {
            hanzo_ml::bail!(
                "dflash_config.selector_top_k {top_k} must be in 1..={}",
                cfg.vocab_size
            );
        }

        let fc = gguf_linear(
            &content,
            reader,
            "fc.weight",
            &[h, cfg.num_fused_layers() * h],
            device,
            dtype,
        )?;
        let hidden_norm = gguf_rms_norm(
            &content,
            reader,
            "enc.output_norm.weight",
            h,
            cfg.rms_norm_eps,
            device,
            dtype,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("blk.{i}");
            let eps = cfg.rms_norm_eps;
            let q_proj = gguf_linear(
                &content,
                reader,
                &format!("{p}.attn_q.weight"),
                &[q_dim, h],
                device,
                dtype,
            )?;
            let k_proj = gguf_linear(
                &content,
                reader,
                &format!("{p}.attn_k.weight"),
                &[kv_dim, h],
                device,
                dtype,
            )?;
            let v_proj = gguf_linear(
                &content,
                reader,
                &format!("{p}.attn_v.weight"),
                &[kv_dim, h],
                device,
                dtype,
            )?;
            let gate_proj = gguf_linear(
                &content,
                reader,
                &format!("{p}.ffn_gate.weight"),
                &[cfg.intermediate_size, h],
                device,
                dtype,
            )?;
            let up_proj = gguf_linear(
                &content,
                reader,
                &format!("{p}.ffn_up.weight"),
                &[cfg.intermediate_size, h],
                device,
                dtype,
            )?;
            let (qkv_proj, kv_proj, gate_up_proj) =
                DFlash2Layer::from_separate_projs(q_proj, k_proj, v_proj, gate_proj, up_proj)?;
            layers.push(DFlash2Layer {
                qkv_proj,
                kv_proj,
                o_proj: gguf_linear(
                    &content,
                    reader,
                    &format!("{p}.attn_output.weight"),
                    &[h, q_dim],
                    device,
                    dtype,
                )?,
                q_norm: gguf_rms_norm(
                    &content,
                    reader,
                    &format!("{p}.attn_q_norm.weight"),
                    hd,
                    eps,
                    device,
                    dtype,
                )?,
                k_norm: gguf_rms_norm(
                    &content,
                    reader,
                    &format!("{p}.attn_k_norm.weight"),
                    hd,
                    eps,
                    device,
                    dtype,
                )?,
                input_layernorm: gguf_rms_norm(
                    &content,
                    reader,
                    &format!("{p}.attn_norm.weight"),
                    h,
                    eps,
                    device,
                    dtype,
                )?,
                post_attention_layernorm: gguf_rms_norm(
                    &content,
                    reader,
                    &format!("{p}.ffn_norm.weight"),
                    h,
                    eps,
                    device,
                    dtype,
                )?,
                gate_up_proj,
                down_proj: gguf_linear(
                    &content,
                    reader,
                    &format!("{p}.ffn_down.weight"),
                    &[h, cfg.intermediate_size],
                    device,
                    dtype,
                )?,
                attention_conv: BlockConv {
                    base_kernel: gguf_tensor(
                        &content,
                        reader,
                        &format!("{p}.attn_conv_base"),
                        &[2, kernel_size, h],
                        device,
                        dtype,
                    )?,
                    kernel_projection: gguf_linear(
                        &content,
                        reader,
                        &format!("{p}.attn_conv_proj.weight"),
                        &[2 * kernel_size * groups, h],
                        device,
                        dtype,
                    )?,
                    kernel_size,
                    group_size,
                    groups,
                },
                mlp_conv: BlockConv {
                    base_kernel: gguf_tensor(
                        &content,
                        reader,
                        &format!("{p}.ffn_conv_base"),
                        &[2, kernel_size, h],
                        device,
                        dtype,
                    )?,
                    kernel_projection: gguf_linear(
                        &content,
                        reader,
                        &format!("{p}.ffn_conv_proj.weight"),
                        &[2 * kernel_size * groups, h],
                        device,
                        dtype,
                    )?,
                    kernel_size,
                    group_size,
                    groups,
                },
            });
        }

        let norm = gguf_rms_norm(
            &content,
            reader,
            "output_norm.weight",
            h,
            cfg.rms_norm_eps,
            device,
            dtype,
        )?;
        let selector = CandidateSelector {
            hidden_projection: gguf_linear(
                &content,
                reader,
                "selector_hidden.weight",
                &[rank, h],
                device,
                dtype,
            )?,
            predecessor_codebook: gguf_tensor(
                &content,
                reader,
                "selector_predecessor.weight",
                &[cfg.vocab_size, rank],
                device,
                dtype,
            )?,
            successor_codebook: gguf_tensor(
                &content,
                reader,
                "selector_successor.weight",
                &[cfg.vocab_size, rank],
                device,
                dtype,
            )?,
            top_k,
        };

        let rotary = RotaryEmbedding::new_yarn(
            cfg.rope_theta() as f32,
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.yarn()?,
            device,
            true,
            dtype,
        )?;

        Ok(Self {
            fc,
            hidden_norm,
            layers,
            norm,
            selector,
            rotary,
            cfg,
            device: device.clone(),
            dtype,
            ctx_caches: std::sync::Mutex::new(HashMap::new()),
            mask_cache: std::sync::Mutex::new(HashMap::new()),
            mask_embed_cache: std::sync::Mutex::new(None),
        })
    }
}

pub(super) fn gguf_value_to_usize(key: &str, v: &gguf_file::Value) -> Result<usize> {
    match *v {
        gguf_file::Value::U8(x) => Ok(x as usize),
        gguf_file::Value::I8(x) if x >= 0 => Ok(x as usize),
        gguf_file::Value::U16(x) => Ok(x as usize),
        gguf_file::Value::I16(x) if x >= 0 => Ok(x as usize),
        gguf_file::Value::U32(x) => Ok(x as usize),
        gguf_file::Value::I32(x) if x >= 0 => Ok(x as usize),
        gguf_file::Value::U64(x) => Ok(x as usize),
        gguf_file::Value::I64(x) if x >= 0 => Ok(x as usize),
        _ => hanzo_ml::bail!("GGUF metadata key `{key}` expected non-negative int, got {v:?}"),
    }
}

pub(super) fn gguf_meta_usize_opt(
    content: &gguf_file::Content,
    key: &str,
) -> Result<Option<usize>> {
    content
        .metadata
        .get(key)
        .map(|v| gguf_value_to_usize(key, v))
        .transpose()
}

pub(super) fn gguf_meta_usize(content: &gguf_file::Content, key: &str) -> Result<usize> {
    gguf_meta_usize_opt(content, key)?
        .ok_or_else(|| hanzo_ml::Error::msg(format!("GGUF missing metadata key `{key}`")))
}

pub(super) fn gguf_meta_f64_opt(content: &gguf_file::Content, key: &str) -> Result<Option<f64>> {
    match content.metadata.get(key) {
        None => Ok(None),
        Some(gguf_file::Value::F32(x)) => Ok(Some(f64::from(*x))),
        Some(gguf_file::Value::F64(x)) => Ok(Some(*x)),
        Some(v) => hanzo_ml::bail!("GGUF metadata key `{key}` expected float, got {v:?}"),
    }
}

pub(super) fn gguf_meta_string_opt(
    content: &gguf_file::Content,
    key: &str,
) -> Result<Option<String>> {
    match content.metadata.get(key) {
        None => Ok(None),
        Some(gguf_file::Value::String(s)) => Ok(Some(s.clone())),
        Some(v) => hanzo_ml::bail!("GGUF metadata key `{key}` expected string, got {v:?}"),
    }
}

pub(super) fn gguf_meta_string(content: &gguf_file::Content, key: &str) -> Result<String> {
    gguf_meta_string_opt(content, key)?
        .ok_or_else(|| hanzo_ml::Error::msg(format!("GGUF missing metadata key `{key}`")))
}

pub(super) fn gguf_meta_usize_array(content: &gguf_file::Content, key: &str) -> Result<Vec<usize>> {
    let Some(gguf_file::Value::Array(items)) = content.metadata.get(key) else {
        hanzo_ml::bail!("GGUF missing or non-array metadata key `{key}`");
    };
    items.iter().map(|v| gguf_value_to_usize(key, v)).collect()
}

pub(super) fn gguf_meta_bool_array_opt(
    content: &gguf_file::Content,
    key: &str,
) -> Result<Option<Vec<bool>>> {
    let Some(v) = content.metadata.get(key) else {
        return Ok(None);
    };
    let gguf_file::Value::Array(items) = v else {
        hanzo_ml::bail!("GGUF metadata key `{key}` expected array, got {v:?}");
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match *item {
            gguf_file::Value::Bool(b) => out.push(b),
            _ => hanzo_ml::bail!("GGUF metadata array `{key}` expected bool elements"),
        }
    }
    Ok(Some(out))
}

fn gguf_tensor<R: std::io::Read + std::io::Seek>(
    content: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    expected_shape: &[usize],
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let qt = content.tensor(reader, name, device)?;
    let t = qt.dequantize(device)?.to_dtype(dtype)?;
    if t.dims() != expected_shape {
        hanzo_ml::bail!(
            "GGUF tensor `{name}` shape mismatch: expected {:?}, got {:?}",
            expected_shape,
            t.dims()
        );
    }
    Ok(t)
}

fn gguf_linear<R: std::io::Read + std::io::Seek>(
    content: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    expected_shape: &[usize],
    device: &Device,
    dtype: DType,
) -> Result<Linear> {
    Ok(Linear::new(
        gguf_tensor(content, reader, name, expected_shape, device, dtype)?,
        None,
    ))
}

fn gguf_rms_norm<R: std::io::Read + std::io::Seek>(
    content: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    size: usize,
    eps: f64,
    device: &Device,
    dtype: DType,
) -> Result<RmsNorm> {
    RmsNorm::from_w(
        gguf_tensor(content, reader, name, &[size], device, dtype)?,
        eps,
    )
}

pub(super) fn resolve_gguf_checkpoint(
    path: &std::path::Path,
) -> Result<Option<std::path::PathBuf>> {
    if path.is_file() {
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            hanzo_ml::bail!(
                "dflash checkpoint `{}` is a file but not a .gguf archive",
                path.display()
            );
        }
        return Ok(Some(path.to_path_buf()));
    }
    if path.is_dir() && !path.join("config.json").exists() {
        let mut ggufs: Vec<std::path::PathBuf> = std::fs::read_dir(path)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        ggufs.sort();
        if ggufs.len() == 1 {
            return Ok(Some(ggufs.remove(0)));
        }
        if ggufs.len() > 1 {
            hanzo_ml::bail!(
                "dflash directory `{}` has multiple .gguf files and no config.json; pass the .gguf path directly",
                path.display()
            );
        }
    }
    Ok(None)
}

/// Build a root VarBuilder over one DFlash 2 safetensors shard.
pub fn dflash_varbuilder(
    path: &std::path::Path,
    dtype: DType,
    device: &Device,
) -> Result<ShardedVarBuilder> {
    let predicate: Arc<dyn Fn(String) -> bool + Send + Sync> = Arc::new(|_| true);
    unsafe { ShardedSafeTensors::sharded(&[path], dtype, device, None, predicate) }
}
