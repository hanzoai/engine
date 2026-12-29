//! Safetensors multi-token-prediction (MTP) head loader for Zen 6 & Zen 7 (`models::zen6::Model`).
//!
//! Supports embedded `mtp.*` / `model.mtp.*` / `language_model.mtp.*` shards (`--mtp-model self`
//! or checkpoint directory) and standalone safetensors directories/files, with split
//! (`fc_embedding` + `fc_hidden`) or fused (`fc` / `eh_proj`) entry projections and mixed
//! NVFP4 / block-FP8 / MLX AFQ / BF16 / F32 weights.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder};
use serde::Deserialize;

use crate::layers::QRmsNorm;
use crate::models::hyper::{Branch, Mixer, Norm};
use crate::models::quantized_qwen3_5_moe::{FusedMoe, GatedFullAttention, PropsGGUF};
use crate::models::quantized_zen7_mtp::{EntryProj, Head, HeadFile};
use crate::models::zen7_config::{Config as Zen6Config, Model, TextConfig as Zen6TextConfig};
use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};

const PREFIX_CANDIDATES: [&str; 4] = ["mtp", "model.mtp", "language_model.mtp", ""];

#[derive(Default, Deserialize)]
struct MtpConfigShim {
    #[serde(default)]
    text_config: Option<Zen6TextConfig>,
    #[serde(default, alias = "quantization")]
    quantization_config: Option<QuantizedConfig>,
    #[serde(default)]
    modules: Vec<hanzo_quant::AfqModuleSpec>,
    #[serde(default)]
    mtp_num_hidden_layers: Option<usize>,
    #[serde(default)]
    mtp_use_dedicated_embeddings: Option<bool>,
}

fn is_st(p: &Path) -> bool {
    p.is_file()
        && p.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

fn collect_safetensors(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        if is_st(path) {
            return Ok(vec![path.to_path_buf()]);
        }
        hanzo_ml::bail!("MTP path {} is not a .safetensors file", path.display());
    }
    let mut files: Vec<PathBuf> = fs::read_dir(path)
        .map_err(|e| hanzo_ml::Error::Msg(format!("failed to list MTP {}: {e}", path.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| is_st(p))
        .collect();
    files.sort();
    if files.is_empty() {
        hanzo_ml::bail!(
            "MTP checkpoint {} has no safetensors weights",
            path.display()
        );
    }
    Ok(files)
}

fn has_linear(vb: &ShardedVarBuilder, name: &str) -> bool {
    let sub = vb.pp(name);
    sub.contains_tensor("weight")
        || sub.contains_tensor("scales")
        || sub.contains_tensor("weight_packed")
        || sub.contains_tensor("trellis_tiles")
}

fn has_quant_meta(vb: &ShardedVarBuilder) -> bool {
    vb.contains_tensor("weight_scale")
        || vb.contains_tensor("weight_packed")
        || vb.contains_tensor("weight_scale_inv")
        || vb.contains_tensor("scales")
        || vb.contains_tensor("trellis_tiles")
}

fn detect_mtp_prefix(vb: &ShardedVarBuilder) -> Option<(&'static str, bool)> {
    PREFIX_CANDIDATES.into_iter().find_map(|prefix| {
        let sub = if prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(prefix)
        };
        (has_linear(&sub, "fc_embedding") || has_linear(&sub, "fc") || has_linear(&sub, "eh_proj"))
            .then_some((prefix, prefix.is_empty()))
    })
}

fn resolve_head_meta(
    model: &Model,
    path: &Path,
    is_standalone: bool,
) -> Result<(PropsGGUF, usize, Option<QuantizedConfig>)> {
    let cfg_path = if path.is_dir() {
        Some(path.join("config.json"))
    } else {
        path.parent().map(|p| p.join("config.json"))
    };
    let raw_cfg = cfg_path
        .as_ref()
        .filter(|p| p.is_file())
        .and_then(|p| hanzo_quant::pinned::read_to_string(p).ok());
    let shim = raw_cfg
        .as_deref()
        .and_then(|raw| serde_json::from_str::<MtpConfigShim>(raw).ok())
        .unwrap_or_default();

    let (base_cfg, mut quant) = if let Some(cfg) = model.safetensors_cfg.as_ref() {
        (Some(cfg.clone()), cfg.quant()?)
    } else if let Some(cfg) = raw_cfg
        .as_deref()
        .and_then(|r| serde_json::from_str::<Zen6Config>(r).ok())
    {
        let q = cfg.quant()?;
        (Some(cfg), q)
    } else {
        (None, None)
    };
    if shim.quantization_config.is_some() {
        quant = shim.quantization_config;
    }
    if let Some(ref mut qcfg) = quant {
        if !shim.modules.is_empty() {
            qcfg.with_afq_module_specs(&shim.modules);
        }
    }

    let text_cfg = shim
        .text_config
        .as_ref()
        .or_else(|| base_cfg.as_ref().map(Zen6Config::text));
    if shim
        .mtp_use_dedicated_embeddings
        .unwrap_or_else(|| text_cfg.is_some_and(|t| t.mtp_use_dedicated_embeddings))
    {
        hanzo_ml::bail!("Zen 6 / Zen 7 MTP with dedicated embeddings is not supported");
    }
    let mtp_layers = shim
        .mtp_num_hidden_layers
        .or_else(|| text_cfg.and_then(|t| t.mtp_num_hidden_layers));
    if !is_standalone && mtp_layers.is_some_and(|n| n != 1 && n != 0) {
        hanzo_ml::bail!(
            "Zen 6 / Zen 7 MTP is one decoder layer; config declares {}",
            mtp_layers.unwrap()
        );
    }

    if let Some(cfg) = base_cfg.as_ref() {
        Ok((cfg.props()?, cfg.text().hc_count, quant))
    } else if let Some(props) = model.gguf_props.as_ref() {
        Ok((props.clone(), model.streams, quant))
    } else {
        hanzo_ml::bail!(
            "MTP safetensors checkpoint {} requires config.json or a Zen 6/7 base config",
            path.display()
        )
    }
}

fn quant_for_module(
    vb: &ShardedVarBuilder,
    quant: &Option<QuantizedConfig>,
) -> Option<QuantizedConfig> {
    if !has_quant_meta(vb) {
        return None;
    }
    if vb.contains_tensor("weight_scale_inv") {
        match quant {
            Some(
                QuantizedConfig::ModelOpt { .. }
                | QuantizedConfig::CompressedTensors { .. }
                | QuantizedConfig::Fp8 { .. },
            ) => quant.clone(),
            _ => Some(QuantizedConfig::Fp8 {
                weight_block_size: Some(vec![128, 128]),
            }),
        }
    } else {
        quant.clone()
    }
}

fn load_linear_auto(
    in_dim: usize,
    out_dim: usize,
    quant: &Option<QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    if vb.contains_tensor("weight_scale") || vb.contains_tensor("weight_packed") {
        hanzo_quant::NVFP4Layer::linear_b(in_dim, out_dim, false, vb)
    } else {
        let eff = quant_for_module(&vb, quant);
        hanzo_quant::linear_no_bias(in_dim, out_dim, &eff, vb)
    }
}

fn load_gemma_1d(
    vb: &ShardedVarBuilder,
    names: &[&str],
    folded: bool,
    dev: &Device,
) -> Result<Tensor> {
    let host = vb.clone().set_device(Device::Cpu);
    let found = names
        .iter()
        .copied()
        .find(|n| host.contains_tensor(n))
        .ok_or_else(|| {
            hanzo_ml::Error::Msg(format!("MTP `{}` missing norm {names:?}", vb.prefix()))
        })?;
    let w = host
        .get_unchecked_dtype(found, DType::F32)?
        .to_device(dev)?;
    if folded {
        Ok(w)
    } else {
        w + 1.0
    }
}

fn vocab_rows(vb: &ShardedVarBuilder, fallback_dtype: DType) -> Result<usize> {
    let host = vb.clone().set_device(Device::Cpu);
    let (key, dt) = if vb.contains_tensor("scales") {
        ("weight", DType::U32)
    } else if vb.contains_tensor("weight_packed") {
        ("weight_packed", DType::U8)
    } else {
        ("weight", fallback_dtype)
    };
    host.get_unchecked_dtype(key, dt)?.dim(0)
}

/// Load a Zen 6 / Zen 7 MTP head from a safetensors directory or `.safetensors` file.
pub(crate) fn load_safetensors_head(model: &Model, path: &Path) -> Result<HeadFile> {
    let weights = collect_safetensors(path)?;
    let vb = from_mmaped_safetensors(
        weights,
        Vec::new(),
        Some(model.dtype),
        &model.device,
        Vec::new(),
        true,
        None,
        |_| true,
        Arc::new(|_| DeviceForLoadTensor::Base),
    )?;
    let (prefix, is_standalone) = detect_mtp_prefix(&vb).ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "`--mtp-model` requested but {} carries no Zen 6 / Zen 7 safetensors MTP head (`mtp.*`, `model.mtp.*`, or standalone `fc_embedding`/`fc`/`eh_proj`).",
            path.display()
        ))
    })?;

    let (props, streams, quant) = resolve_head_meta(model, path, is_standalone)?;
    let (hidden, eps) = (props.embedding_length, props.rms_norm_eps);
    let folded = if is_standalone {
        matches!(
            quant.as_ref(),
            Some(QuantizedConfig::Afq { .. } | QuantizedConfig::OqhTrellis { .. })
        )
    } else if vb.contains_tensor("model.language_model.embed_tokens.weight")
        || vb.contains_tensor("language_model.model.embed_tokens.weight")
        || vb.contains_tensor("model.embed_tokens.weight")
    {
        Zen6Config::is_mlx_folded(&vb, Zen6Config::prefix_for_layer(&vb, 0))
    } else {
        model.mlx_folded
    };

    let mtp_vb = if prefix.is_empty() {
        vb.clone()
    } else {
        vb.pp(prefix)
    };
    let enorm_w = load_gemma_1d(
        &mtp_vb,
        &["pre_fc_norm_embedding.weight", "enorm.weight"],
        folded,
        &model.device,
    )?;
    if enorm_w.dim(0)? != hidden {
        hanzo_ml::bail!("MTP enorm width {} != hidden {hidden}", enorm_w.dim(0)?);
    }

    let hnorm_raw = load_gemma_1d(
        &mtp_vb,
        &["pre_fc_norm_hidden.weight", "hnorm.weight"],
        folded,
        &model.device,
    )?;
    let hnorm_w = match hnorm_raw.dim(0)? {
        n if n == streams * hidden => hnorm_raw.reshape((streams, hidden))?,
        n if n == hidden => hnorm_raw.unsqueeze(0)?.repeat((streams, 1))?,
        other => hanzo_ml::bail!("MTP hnorm width {other} != {streams}*{hidden} or {hidden}"),
    };
    let hnorm = Norm::new(hnorm_w, eps)?;

    let entry = if has_linear(&mtp_vb, "fc_embedding") && has_linear(&mtp_vb, "fc_hidden") {
        EntryProj::Split {
            embedding: load_linear_auto(hidden, hidden, &quant, mtp_vb.pp("fc_embedding"))?,
            hidden: load_linear_auto(hidden, hidden, &quant, mtp_vb.pp("fc_hidden"))?,
        }
    } else {
        let name = if has_linear(&mtp_vb, "eh_proj") {
            "eh_proj"
        } else {
            "fc"
        };
        EntryProj::Fused(load_linear_auto(
            2 * hidden,
            hidden,
            &quant,
            mtp_vb.pp(name),
        )?)
    };
    let enorm_w = match &entry {
        EntryProj::Split { embedding, .. }
            if embedding.supports_nvfp4_prequant(model.dtype, hidden) =>
        {
            enorm_w.to_dtype(model.dtype)?
        }
        _ => enorm_w,
    };
    let enorm = QRmsNorm::from_weight(enorm_w, f64::from(eps));

    let layer_vb = mtp_vb.pp("layers").pp(0);
    let attn_vb = layer_vb.pp("self_attn");
    let attn = GatedFullAttention::new_with_folded(
        &attn_vb,
        &props,
        &quant_for_module(&attn_vb.pp("q_proj"), &quant),
        model.rotary.clone(),
        None,
        &model.device,
        model.dtype,
        folded,
    )?;
    let hc_branch = |name: &str| {
        let bvb = layer_vb.pp(name);
        let q = quant_for_module(&bvb.pp("input_mix_weight_down"), &quant);
        Branch::new_with_quant(&bvb, streams, eps, &q, folded)
    };
    let attn_hc = hc_branch("attn_hyper_connection")?;
    let ffn_hc = hc_branch("mlp_hyper_connection")?;
    let moe = FusedMoe::new(&layer_vb.pp("mlp"), &props, &quant, model.dtype)?;
    let mixer_vb = mtp_vb.pp("hyper_connection_mixer");
    let mixer = Mixer::new_with_quant(
        &mixer_vb,
        streams,
        eps,
        &quant_for_module(&mixer_vb.pp("input_mix_weight_down"), &quant),
        folded,
    )?;

    let embed = if is_standalone && has_linear(&vb, "embed_tokens") {
        let emb_vb = vb.pp("embed_tokens");
        let vocab = vocab_rows(&emb_vb, model.dtype)?;
        let table =
            crate::models::zen6_trellis::load_oqh_embed(vocab, hidden, quant.as_ref(), emb_vb)?;
        Some(table)
    } else {
        None
    };

    let output = if is_standalone && has_linear(&vb, "lm_head") {
        let head_vb = vb.pp("lm_head");
        let vocab = vocab_rows(&head_vb, model.dtype)?;
        Some((load_linear_auto(hidden, vocab, &quant, head_vb)?, vocab))
    } else {
        None
    };

    Ok(HeadFile {
        head: Head {
            enorm,
            hnorm,
            entry,
            entry_dtype: model.dtype,
            attn,
            attn_hc,
            ffn_hc,
            moe,
            mixer,
            rotary: model.rotary.clone(),
            streams,
        },
        hidden,
        embed,
        output,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use hanzo_ml::D;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use rand_isaac::Isaac64Rng;

    use super::*;
    use crate::models::quantized_zen7::tests::tiny_model;
    use crate::models::zen7_config::tests::tiny;
    use crate::pipeline::NormalModel;
    use crate::sequence::test_sequence;
    use crate::speculative::{
        Lookup, MtpConfig, SelfSpeculative, SpeculativeKvCache, SpeculativeProposeBatchCtx,
        SpeculativeProposer, SpeculativeTargetMixin,
    };

    const SEQ: usize = 19;

    struct Fixture<'a>(&'a str, bool, bool, u64, Option<usize>);

    fn bf16(rng: &mut StdRng, shape: &[usize], lo: f32, hi: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng.random_range(lo..hi)).collect();
        Tensor::from_vec(data, shape, &Device::Cpu)?.to_dtype(DType::BF16)
    }

    fn write_mtp(path: &Path, fx: Fixture<'_>) -> Result<()> {
        let Fixture(prefix, split_entry, nvfp4_fp8, seed, vocab) = fx;
        let cfg = tiny();
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(seed);
        let p = |s: &str| {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{prefix}.{s}")
            }
        };
        let (h, hc, rank) = (
            cfg.hidden_size,
            cfg.hc_count * cfg.hidden_size,
            cfg.hc_lowrank,
        );
        let (q_dim, kv_dim) = (
            cfg.num_attention_heads * cfg.head_dim,
            cfg.num_key_value_heads * cfg.head_dim,
        );
        let (ff, sff) = (
            cfg.moe_intermediate_size,
            cfg.shared_expert_intermediate_size,
        );
        let mut st: HashMap<String, Tensor> = HashMap::new();

        for (name, len) in [
            ("pre_fc_norm_embedding.weight", h),
            ("pre_fc_norm_hidden.weight", hc),
            ("layers.0.self_attn.q_norm.weight", cfg.head_dim),
            ("layers.0.self_attn.k_norm.weight", cfg.head_dim),
        ] {
            st.insert(p(name), bf16(&mut rng, &[len], -0.1, 0.1)?);
        }
        let a_e = 1.0 / (2.0 * h as f32).sqrt();
        let ew = bf16(&mut rng, &[h, h], -a_e, a_e)?;
        let hw = bf16(&mut rng, &[h, h], -a_e, a_e)?;
        if split_entry {
            st.insert(p("fc_embedding.weight"), ew);
            st.insert(p("fc_hidden.weight"), hw);
        } else {
            st.insert(p("fc.weight"), Tensor::cat(&[&ew, &hw], 1)?);
        }

        let (a_in, a_r) = (1.0 / (hc as f32).sqrt(), 1.0 / (rank as f32).sqrt());
        for (name, inject) in [
            ("layers.0.attn_hyper_connection", true),
            ("layers.0.mlp_hyper_connection", true),
            ("hyper_connection_mixer", false),
        ] {
            let b = p(name);
            st.insert(
                format!("{b}.hc_norm.weight"),
                bf16(&mut rng, &[hc], -0.1, 0.1)?,
            );
            st.insert(
                format!("{b}.input_mix_weight_down.weight"),
                bf16(&mut rng, &[rank, hc], -a_in, a_in)?,
            );
            st.insert(
                format!("{b}.input_mix_weight_up.weight"),
                bf16(&mut rng, &[hc, rank], -a_r, a_r)?,
            );
            if inject {
                st.insert(
                    format!("{b}.block_inject_weight.weight"),
                    bf16(&mut rng, &[cfg.hc_count, hc], -a_in, a_in)?,
                );
            }
        }

        for (name, n, k) in [
            ("layers.0.self_attn.q_proj", 2 * q_dim, h),
            ("layers.0.self_attn.k_proj", kv_dim, h),
            ("layers.0.self_attn.v_proj", kv_dim, h),
            ("layers.0.self_attn.o_proj", h, q_dim),
            ("layers.0.mlp.shared_expert.gate_proj", sff, h),
            ("layers.0.mlp.shared_expert.up_proj", sff, h),
            ("layers.0.mlp.shared_expert.down_proj", h, sff),
        ] {
            let b = p(name);
            if nvfp4_fp8 {
                let w: Vec<f32> = (0..n * k).map(|_| rng.random_range(-64.0..64.0)).collect();
                let (bn, bk) = (n.div_ceil(128), k.div_ceil(128));
                let s: Vec<f32> = (0..bn * bk)
                    .map(|_| rng.random_range(0.8..1.2) / (64.0 * (k as f32).sqrt()))
                    .collect();
                st.insert(
                    format!("{b}.weight"),
                    Tensor::from_vec(w, (n, k), &dev)?.to_dtype(DType::F8E4M3)?,
                );
                st.insert(
                    format!("{b}.weight_scale_inv"),
                    Tensor::from_vec(s, (bn, bk), &dev)?,
                );
            } else {
                let a = 1.0 / (k as f32).sqrt();
                st.insert(format!("{b}.weight"), bf16(&mut rng, &[n, k], -a, a)?);
            }
        }

        let a_h = 1.0 / (h as f32).sqrt();
        st.insert(
            p("layers.0.mlp.gate.weight"),
            bf16(&mut rng, &[cfg.num_experts, h], -a_h, a_h)?,
        );
        st.insert(
            p("layers.0.mlp.shared_expert_gate.weight"),
            bf16(&mut rng, &[1, h], -a_h, a_h)?,
        );
        if nvfp4_fp8 {
            for e in 0..cfg.num_experts {
                for (proj, n, k) in [
                    ("gate_proj", ff, h),
                    ("up_proj", ff, h),
                    ("down_proj", h, ff),
                ] {
                    let b = p(&format!("layers.0.mlp.experts.{e}.{proj}"));
                    let q: Vec<u8> = (0..n * (k / 2))
                        .map(|_| rng.random_range(0..=255u8))
                        .collect();
                    let ws: Vec<f32> = (0..n * (k / 16))
                        .map(|_| rng.random_range(0.5..1.5))
                        .collect();
                    st.insert(
                        format!("{b}.weight"),
                        Tensor::from_vec(q, (n, k / 2), &dev)?,
                    );
                    st.insert(
                        format!("{b}.weight_scale"),
                        Tensor::from_vec(ws, (n, k / 16), &dev)?.to_dtype(DType::F8E4M3)?,
                    );
                    st.insert(
                        format!("{b}.weight_scale_2"),
                        Tensor::new(0.01f32 * (1.0 + (e % 3) as f32 * 0.1), &dev)?,
                    );
                    st.insert(format!("{b}.input_scale"), Tensor::new(0.03f32, &dev)?);
                }
            }
        } else {
            let a_ff = 1.0 / (ff as f32).sqrt();
            st.insert(
                p("layers.0.mlp.experts.gate_up_proj"),
                bf16(&mut rng, &[cfg.num_experts, 2 * ff, h], -a_h, a_h)?,
            );
            st.insert(
                p("layers.0.mlp.experts.down_proj"),
                bf16(&mut rng, &[cfg.num_experts, h, ff], -a_ff, a_ff)?,
            );
        }
        if let Some(v) = vocab {
            st.insert(
                "embed_tokens.weight".into(),
                bf16(&mut rng, &[v, h], -a_h, a_h)?,
            );
            st.insert("lm_head.weight".into(), bf16(&mut rng, &[v, h], -a_h, a_h)?);
        }
        hanzo_ml::safetensors::save(&st, path)?;
        Ok(())
    }

    fn fwd(model: &Model, toks: &[u32], at: usize, len: usize, verify: bool) -> Result<Tensor> {
        model.note_speculative_forward(&[SEQ]);
        model.cache.hybrid().expect_verify(verify.then_some(len));
        let ids = Tensor::new(&toks[at..at + len], &model.device)?.unsqueeze(0)?;
        let prior = vec![toks[at.saturating_sub(2)..at].to_vec()];
        let rows = if verify { (0, len) } else { (len - 1, 1) };
        model
            .forward(&ids, &prior, &[at], vec![rows], None)?
            .squeeze(0)
    }

    fn argmax(row: &Tensor) -> Result<u32> {
        row.argmax(D::Minus1)?.to_scalar::<u32>()
    }

    fn propose_hidden(
        proposer: &mut (dyn SpeculativeProposer + Send + Sync),
        toks: &[u32],
        hidden: Tensor,
    ) -> Result<crate::speculative::SpeculativeProposal> {
        let seq = test_sequence(toks.to_vec(), None);
        let mut batch = proposer.propose(
            SpeculativeProposeBatchCtx {
                sampled_tokens: &[toks[toks.len() - 1]],
                sampled_tokens_emitted: true,
                seq_ids: &[SEQ],
                base_lens: &[toks.len() - 1],
                sequences: &[&seq],
                cache: SpeculativeKvCache::Normal,
                target_hiddens: Some(hidden),
                target_hidden_layers: None,
                rng: Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0))),
            },
            None,
        )?;
        Ok(batch.proposals.remove(0))
    }

    fn propose(
        model: &Model,
        proposer: &mut (dyn SpeculativeProposer + Send + Sync),
        toks: &[u32],
        row: usize,
    ) -> Result<crate::speculative::SpeculativeProposal> {
        let hidden = model
            .speculative_target_hiddens(&[(0, row)])?
            .expect("attached MTP head stashes target streams");
        propose_hidden(proposer, toks, hidden)
    }

    fn mtp_cfg(path: &Path, n_predict: usize) -> MtpConfig {
        MtpConfig::new(path.to_string_lossy().into_owned(), Some(n_predict))
            .with_adaptive_guard(false)
    }

    #[test]
    fn safetensors_mtp_self_attach_capture_and_detach() -> Result<()> {
        let (plain, _, _d0) = tiny_model(&Device::Cpu, DType::F32)?;
        let (model, _, dir) = tiny_model(&Device::Cpu, DType::F32)?;
        let shard = dir.path().join("model-00003-of-00003.safetensors");
        write_mtp(&shard, Fixture("mtp", true, true, 0x2e07_a001, None))?;

        let self_spec =
            NormalModel::as_self_speculative(&model).expect("NormalModel exposes SelfSpeculative");
        let mut proposer =
            self_spec.attach_mtp(&MtpConfig::new("self", Some(2)).with_adaptive_guard(false))?;
        assert_eq!(proposer.proposal_len(), 2);

        let toks = [1u32, 5, 9, 3, 7, 2];
        let p_vec = fwd(&plain, &toks, 0, toks.len(), false)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let m_vec = fwd(&model, &toks, 0, toks.len(), false)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(p_vec, m_vec);

        let prop = propose(&model, &mut *proposer, &toks, 0)?;
        assert_eq!(prop.tokens.len(), 2);
        assert_eq!(
            prop.logits.as_ref().unwrap().dims(),
            &[1, 2, tiny().vocab_size]
        );

        NormalModel::set_mtp_store_spec(&model, false);
        assert!(model.speculative_target_hiddens(&[(0, 0)])?.is_none());
        let _ = fwd(&model, &[1, 5, 9, 3, 7, 2, 4], 6, 1, false)?;
        assert!(model.speculative_target_hiddens(&[(0, 0)])?.is_none());

        NormalModel::set_mtp_store_spec(&model, true);
        let _ = fwd(&model, &[1, 5, 9, 3, 7, 2, 4, 8], 7, 1, false)?;
        assert!(model.speculative_target_hiddens(&[(0, 0)])?.is_some());

        NormalModel::detach_mtp(&model);
        assert!(model.last_spec().is_none());
        assert!(model.speculative_target_hiddens(&[(0, 0)])?.is_none());
        Ok(())
    }

    #[test]
    fn safetensors_mtp_split_matches_fused_and_stacked_experts() -> Result<()> {
        let (m_split, _, _da) = tiny_model(&Device::Cpu, DType::F32)?;
        let (m_fused, _, _db) = tiny_model(&Device::Cpu, DType::F32)?;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let f_split = dir.path().join("split.safetensors");
        let f_fused = dir.path().join("fused.safetensors");
        write_mtp(&f_split, Fixture("mtp", true, false, 0x5117_0002, None))?;
        write_mtp(
            &f_fused,
            Fixture("model.mtp", false, false, 0x5117_0002, None),
        )?;

        let mut p_split = m_split.attach_mtp(&mtp_cfg(&f_split, 3))?;
        let mut p_fused = m_fused.attach_mtp(&mtp_cfg(&f_fused, 3))?;
        let toks = [3u32, 11, 2, 17, 6];
        let _ = fwd(&m_split, &toks, 0, toks.len(), false)?;
        let _ = fwd(&m_fused, &toks, 0, toks.len(), false)?;

        let a = propose(&m_split, &mut *p_split, &toks, 0)?;
        let b = propose(&m_fused, &mut *p_fused, &toks, 0)?;
        assert_eq!(a.tokens.len(), 3);
        assert_eq!(a.tokens, b.tokens);
        let diff = (a.logits.as_ref().unwrap() - b.logits.as_ref().unwrap())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-4, "split vs fused drift {diff:e}");
        Ok(())
    }

    #[test]
    fn safetensors_mtp_greedy_draft_verify_matches_serial() -> Result<()> {
        const STEPS: usize = 12;
        let prompt = [1u32, 5, 3, 7, 2, 1, 5, 3];
        let (serial_m, _, _ds) = tiny_model(&Device::Cpu, DType::F32)?;
        let mut serial_toks = prompt.to_vec();
        let mut logits = fwd(&serial_m, &serial_toks, 0, serial_toks.len(), false)?;
        for _ in 0..STEPS {
            serial_toks.push(argmax(&logits.get(0)?)?);
            logits = fwd(&serial_m, &serial_toks, serial_toks.len() - 1, 1, false)?;
        }
        let want = serial_toks[prompt.len()..].to_vec();

        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let mtp_file = dir.path().join("mtp_head.safetensors");
        write_mtp(&mtp_file, Fixture("mtp", true, true, 0x900d_0003, None))?;

        for (n_predict, lookup) in [
            (1, None),
            (2, None),
            (3, None),
            (2, Some(Lookup::new(2, 2, 2)?)),
        ] {
            let (model, _, _d) = tiny_model(&Device::Cpu, DType::F32)?;
            let mut proposer =
                model.mtp_proposer(&mtp_cfg(&mtp_file, n_predict).with_lookup(lookup))?;
            let slot = model.cache.hybrid().state_indices_host().expect("slot")[0] as usize;
            let mut toks = prompt.to_vec();
            toks.push(argmax(&fwd(&model, &toks, 0, toks.len(), false)?.get(0)?)?);
            let mut row = 0usize;
            while toks.len() < prompt.len() + STEPS {
                let drafts = propose(&model, &mut *proposer, &toks, row)?.tokens;
                assert!(drafts.len() >= n_predict);
                let at = toks.len() - 1;
                let mut verify = toks.clone();
                verify.extend(&drafts);
                let v_logits = fwd(&model, &verify, at, drafts.len() + 1, true)?;
                let mut kept = 0;
                while kept < drafts.len() && argmax(&v_logits.get(kept)?)? == drafts[kept] {
                    kept += 1;
                }
                toks.extend(&drafts[..kept]);
                toks.push(argmax(&v_logits.get(kept)?)?);
                let rejected = drafts.len() - kept;
                if rejected > 0 {
                    let mut cache = model.cache.hybrid();
                    cache.truncate_attention_to(at + 1 + kept)?;
                    cache.rewind_recurrent(slot, rejected)?;
                }
                row = kept;
            }
            proposer.retain_seqs(&[]);
            toks.truncate(prompt.len() + STEPS);
            assert_eq!(toks[prompt.len()..], want[..]);
        }
        Ok(())
    }

    #[test]
    fn safetensors_mtp_rejects_missing_head_and_vocab_mismatch() -> Result<()> {
        let (model, _, _d) = tiny_model(&Device::Cpu, DType::F32)?;
        let err = model
            .attach_mtp(&MtpConfig::new("self", Some(2)))
            .err()
            .expect("missing head");
        assert!(
            err.to_string()
                .contains("no Zen 6 / Zen 7 safetensors MTP head"),
            "{err}"
        );

        let bad_dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let bad_file = bad_dir.path().join("bad_vocab.safetensors");
        let bad = Fixture("", false, false, 0xbad0_0004, Some(tiny().vocab_size + 16));
        write_mtp(&bad_file, bad)?;
        let err = model
            .attach_mtp(&mtp_cfg(&bad_file, 1))
            .err()
            .expect("vocab mismatch");
        assert!(err.to_string().contains("vocabulary"), "{err}");
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_mtp_draft_uses_graph_batch_and_device_top1_matches_cpu() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::models::qwen3_5_mtp::{AnchorPositions, MtpOut, MtpStep, Qwen3_5MtpProposer};
        use crate::speculative::SpeculativeSharedHeads;

        let Ok(metal_dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let Device::Metal(raw_metal) = &metal_dev else {
            unreachable!();
        };

        // 1. Live Zen 6 / Zen 7 safetensors MTP head on Apple Silicon Metal across F32/F16/BF16.
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let mtp_file = dir.path().join("metal_mtp.safetensors");
        write_mtp(&mtp_file, Fixture("mtp", true, false, 0x7e7a_0005, None))?;
        let toks = [1u32, 5, 9, 3, 7, 2];
        let cfg = tiny();
        let mut rng = StdRng::seed_from_u64(0x7e7a_0099);
        let st_cpu = bf16(
            &mut rng,
            &[1, toks.len(), cfg.hc_count, cfg.hidden_size],
            -0.25,
            0.25,
        )?
        .to_dtype(DType::F32)?;
        let ids_cpu = Tensor::new(&toks[..], &Device::Cpu)?.unsqueeze(0)?;

        let (cpu_m, _, _dc) = tiny_model(&Device::Cpu, DType::F32)?;
        let mut cpu_prop = cpu_m.attach_mtp(&mtp_cfg(&mtp_file, 3))?;
        cpu_m.note_speculative_forward(&[SEQ]);
        cpu_m.observe(&ids_cpu, &st_cpu, &[0], &[(toks.len() - 1, 1)])?;
        let cpu_draft = propose(&cpu_m, &mut *cpu_prop, &toks, 0)?;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (gpu_m, _, _dg) = tiny_model(&metal_dev, dtype)?;
            let mut gpu_prop = gpu_m.attach_mtp(&mtp_cfg(&mtp_file, 3))?;
            let ids_gpu = ids_cpu.to_device(&metal_dev)?;
            let st_gpu = st_cpu.to_device(&metal_dev)?.to_dtype(dtype)?;
            gpu_m.note_speculative_forward(&[SEQ]);
            gpu_m.observe(&ids_gpu, &st_gpu, &[0], &[(toks.len() - 1, 1)])?;
            assert!(!raw_metal.is_graph_batch_active());
            let gpu_draft = propose(&gpu_m, &mut *gpu_prop, &toks, 0)?;
            assert!(!raw_metal.is_graph_batch_active());
            assert_eq!(gpu_draft.tokens.len(), 3);
            if dtype == DType::F32 {
                assert_eq!(gpu_draft.tokens, cpu_draft.tokens, "F32 Metal MTP drift");
            } else {
                let gl = gpu_draft.logits.as_ref().unwrap().to_device(&Device::Cpu)?;
                for step in 0..3 {
                    let want = argmax(&gl.get(0)?.get(step)?.to_dtype(DType::F32)?)?;
                    assert_eq!(gpu_draft.tokens[step], want, "{dtype:?} step {step}");
                }
            }
        }

        // 2. vocab=32,768 MetalGraphBatchGuard + metal_top1_batched exact parity (F32/F16/BF16),
        //    1 coalesced MTLCommandBuffer per draft step, and NaN/Inf fail-closed fallback.
        const V: usize = 32_768;
        struct Probe(Device, DType, Arc<AtomicUsize>);
        impl MtpStep for Probe {
            fn step(&mut self, _: &[usize], e: &Tensor, h: &Tensor, _: &Tensor) -> Result<MtpOut> {
                if let Device::Metal(m) = &self.0 {
                    assert!(m.is_graph_batch_active(), "expected MetalGraphBatchGuard");
                    self.2.fetch_add(1, Ordering::Relaxed);
                }
                Ok(MtpOut::same((e + h)?))
            }
            fn reset(&mut self) {}
            fn device(&self) -> &Device {
                &self.0
            }
            fn dtype(&self) -> DType {
                self.1
            }
        }

        let commits = |d: &Device| match d {
            Device::Metal(m) => m.counts().1,
            _ => 0,
        };
        let run_big =
            |dev: &Device, dt: DType, bad: Option<f32>| -> Result<(Vec<u32>, usize, u64)> {
                let mut rows = Vec::with_capacity(3 * V);
                for s in 0..3usize {
                    let mut v: Vec<f32> = (0..V)
                        .map(|j| {
                            (((s * 4099 + j * 1_664_525 + 1_013_904_223) & 0x1FF) as f32) * 0.01
                                - 4.0
                        })
                        .collect();
                    let pk = 1024 + s * 7919;
                    (v[pk], v[pk + 512]) = (9.5, 9.5);
                    if let (1, Some(bv)) = (s, bad) {
                        v[pk + 17] = bv;
                    }
                    let rt = Tensor::from_vec(v, V, &Device::Cpu)?.to_dtype(dt)?;
                    rows.extend(rt.to_dtype(DType::F32)?.to_vec1::<f32>()?);
                }
                let table = Tensor::from_vec(rows, (3, 1, V), dev)?.to_dtype(dt)?;
                let (idx, calls, d) = (
                    Arc::new(AtomicUsize::new(0)),
                    Arc::new(AtomicUsize::new(0)),
                    dev.clone(),
                );
                let heads = SpeculativeSharedHeads {
                    embed: Arc::new(move |ids: &Tensor| Tensor::zeros((ids.dim(0)?, 1, 4), dt, &d)),
                    lm_head: Arc::new(move |_: &Tensor| {
                        table.narrow(0, idx.fetch_add(1, Ordering::Relaxed), 1)
                    }),
                };
                let anchors: AnchorPositions = Arc::new(Mutex::new(Some(vec![[0, 0, 0]])));
                let mut prop = Qwen3_5MtpProposer::new(
                    Box::new(Probe(dev.clone(), dt, calls.clone())),
                    heads,
                    3,
                    anchors,
                );
                let hidden = Tensor::zeros((1, 1, 4), dt, dev)?;
                dev.synchronize()?;
                let c0 = commits(dev);
                let out = propose_hidden(&mut prop, &[1], hidden)?;
                Ok((out.tokens, calls.load(Ordering::Relaxed), commits(dev) - c0))
            };

        for dt in [DType::F32, DType::F16, DType::BF16] {
            let (want, _, _) = run_big(&Device::Cpu, dt, None)?;
            let (got, calls, commits) = run_big(&metal_dev, dt, None)?;
            assert_eq!(got, want, "vocab={V} {dt:?} Metal != CPU");
            assert_eq!((calls, commits), (3, 3), "{dt:?} guard/commit mismatch");
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(
                    run_big(&metal_dev, dt, Some(bad))?.0,
                    run_big(&Device::Cpu, dt, Some(bad))?.0
                );
            }
        }
        assert!(!raw_metal.is_graph_batch_active());
        Ok(())
    }
}
