//! The multi-token-prediction head Qwen3.5 MoE / Zen 7 checkpoints carry in `mtp.*`.
//!
//! One full-attention decoder block with the main stack's geometry (either sparse MoE or dense
//! MLP depending on checkpoint layout), fed
//! `fc(concat(pre_fc_norm_embedding(embed(token)), pre_fc_norm_hidden(hidden)))` where `hidden` is
//! the target's final-norm hidden state at that position. It shares the target's token embeddings
//! and `lm_head`.
//!
//! The head is one [`MtpStep`]; [`Qwen3_5MtpProposer`] chains it into a draft using device-resident
//! top-1 selection on Metal (`metal_top1_batched_device` inside `MetalGraphBatchGuard`) and CUDA
//! (`cuda_top1_batched_cached`).

use std::{fs, path::PathBuf, sync::Arc};

use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use crate::{
    attention::AttentionMask,
    device_map::DeviceMapper,
    kv_cache::KvCache,
    layers::{GemmaRmsNorm, Qwen3VLRotaryEmbedding},
    models::qwen3_5_mtp::{chain_cache, default_n_predict, MtpOut, MtpStep, Qwen3_5MtpProposer},
    pipeline::text_models_inputs_processor::FlashParams,
    speculative::{MtpConfig, SelfSpeculative, SpeculativeProposer},
    utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor},
};

use super::{config::TextConfig, text::DecoderLayer, Qwen3_5MoeModel};

/// The tensor that says a checkpoint carries a head.
pub const MTP_FC_WEIGHT: &str = "mtp.fc.weight";

pub struct Qwen3_5MoeMtpHead {
    pre_fc_norm_embedding: GemmaRmsNorm,
    pre_fc_norm_hidden: GemmaRmsNorm,
    fc: Arc<dyn QuantMethod>,
    layer: DecoderLayer,
    norm: GemmaRmsNorm,
    cache: KvCache,
    device: Device,
    dtype: DType,
}

impl Qwen3_5MoeMtpHead {
    /// `vb` is the checkpoint root. The head lives on the non-mapped device beside the final norm
    /// and `lm_head` it feeds, and holds KV for `max_draft` chained rows.
    pub fn load(
        vb: ShardedVarBuilder,
        cfg: &TextConfig,
        mapper: &dyn DeviceMapper,
        device: &Device,
        max_draft: usize,
    ) -> Result<Self> {
        let is_embedded = vb.contains_tensor(MTP_FC_WEIGHT);
        let is_standalone = vb.contains_tensor("fc.weight") || vb.contains_tensor("fc.scales");
        if !is_embedded && !is_standalone {
            hanzo_ml::bail!(
                "`--mtp` requested but this checkpoint carries no MTP head (`{MTP_FC_WEIGHT}` or `fc.weight`)."
            );
        }
        if is_embedded && cfg.mtp_num_hidden_layers != 1 {
            hanzo_ml::bail!(
                "Qwen3.5 MoE MTP is one decoder layer; this config declares {}",
                cfg.mtp_num_hidden_layers
            );
        }
        if cfg.mtp_use_dedicated_embeddings {
            hanzo_ml::bail!("Qwen3.5 MoE MTP with dedicated embeddings is not supported");
        }
        let mut cfg = cfg.clone();
        let (vb, add_unit_offset) = if is_embedded {
            cfg.quantization_config = None;
            (mapper.set_nm_device(vb.pp("mtp"), false), true)
        } else {
            (mapper.set_nm_device(vb, false), false)
        };

        let comm = mapper.get_comm_for(0)?;
        let rotary_emb = Arc::new(Qwen3VLRotaryEmbedding::new(
            cfg.rope_theta() as f32,
            cfg.rot_dim(),
            device,
            cfg.mrope_section().to_vec(),
        )?);
        let layer = DecoderLayer::load_full_attention(
            vb.pp("layers").pp(0),
            vb.pp("layers").pp(0),
            &cfg,
            device,
            rotary_emb,
            None,
            &comm,
            add_unit_offset,
        )?;

        Ok(Self {
            pre_fc_norm_embedding: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb.pp("pre_fc_norm_embedding"),
            )?,
            pre_fc_norm_hidden: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb.pp("pre_fc_norm_hidden"),
            )?,
            fc: ReplicatedLayer::new(
                2 * cfg.hidden_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("fc"),
            )?,
            layer,
            norm: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb.pp("norm"),
            )?,
            cache: chain_cache(max_draft),
            device: device.clone(),
            dtype: vb.dtype(),
        })
    }

    fn forward(
        &mut self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
    ) -> Result<Tensor> {
        let embeds = self.pre_fc_norm_embedding.forward(input_embeds)?;
        let hidden = self.pre_fc_norm_hidden.forward(target_hidden)?;
        let xs = self
            .fc
            .forward(&Tensor::cat(&[embeds, hidden], D::Minus1)?)?;
        let cos_sin = self
            .layer
            .rotary_emb()
            .ok_or_else(|| hanzo_ml::Error::msg("Qwen3.5 MoE MTP layer is not full attention"))?
            .compute_cos_sin(positions, xs.dtype())?;
        let xs = self.layer.forward_attention(
            &xs,
            &AttentionMask::None,
            &cos_sin,
            &mut self.cache,
            None,
            &FlashParams::empty(false),
        )?;
        self.norm.forward(&xs)
    }
}

impl MtpStep for Qwen3_5MoeMtpHead {
    fn step(
        &mut self,
        _seqs: &[usize],
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
    ) -> Result<MtpOut> {
        self.forward(input_embeds, target_hidden, positions)
            .map(MtpOut::same)
    }

    fn reset(&mut self) {
        self.cache.reset();
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn dtype(&self) -> DType {
        self.dtype
    }
}

impl SelfSpeculative for Qwen3_5MoeModel {
    fn attach_mtp(&self, cfg: &MtpConfig) -> Result<Box<dyn SpeculativeProposer + Send + Sync>> {
        let path = cfg.resolve_path()?;
        let mut weights = fs::read_dir(&path)
            .map_err(|e| {
                hanzo_ml::Error::Msg(format!(
                    "failed to list MTP checkpoint {}: {e}",
                    path.display()
                ))
            })?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect::<Vec<PathBuf>>();
        weights.sort();
        if weights.is_empty() {
            hanzo_ml::bail!(
                "MTP checkpoint {} has no safetensors weights",
                path.display()
            );
        }

        let vb = from_mmaped_safetensors(
            weights,
            Vec::new(),
            Some(self.text.dtype),
            &self.text.device,
            Vec::new(),
            true,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;
        let mut head_cfg = self.text_config.clone();
        let mtp_cfg_path = path.join("config.json");
        if let Ok(raw_cfg) = hanzo_quant::pinned::read_to_string(&mtp_cfg_path) {
            #[derive(serde::Deserialize)]
            struct MtpQuantShim {
                #[serde(default, alias = "quantization")]
                quantization_config: Option<hanzo_quant::QuantizedConfig>,
                #[serde(default)]
                modules: Vec<hanzo_quant::AfqModuleSpec>,
            }
            if let Ok(shim) = serde_json::from_str::<MtpQuantShim>(&raw_cfg) {
                if shim.quantization_config.is_some() {
                    head_cfg.quantization_config = shim.quantization_config;
                }
                if let Some(ref mut qcfg) = head_cfg.quantization_config {
                    qcfg.with_afq_module_specs(&shim.modules);
                }
            }
        }
        let n_predict = cfg
            .n_predict
            .unwrap_or(default_n_predict(self.text_config.hidden_size))
            .max(1);
        let head = Qwen3_5MoeMtpHead::load(
            vb,
            &head_cfg,
            self.text.mapper(),
            &self.text.device,
            n_predict,
        )?;
        self.text.set_store_spec(true);
        Ok(Box::new(Qwen3_5MtpProposer::new(
            Box::new(head),
            self.text.shared_heads(),
            n_predict,
            self.mtp_anchors.clone(),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_map::DummyDeviceMapper;
    use crate::models::qwen3_5_mtp::fixtures::{positions, shared_heads, synthetic};
    use crate::models::qwen3_5_mtp::AnchorPositions;
    use crate::sequence::test_sequence;
    use crate::speculative::{SpeculativeKvCache, SpeculativeProposeBatchCtx};
    use rand::SeedableRng;
    use rand_isaac::Isaac64Rng;
    use std::collections::HashMap;
    use std::sync::Mutex;

    const HIDDEN: usize = 32;
    const HEAD_DIM: usize = 32;
    const HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const MOE_INTER: usize = 16;
    const SHARED_INTER: usize = 32;
    const EXPERTS: usize = 4;
    const TOPK: usize = 2;
    const VOCAB: usize = 32;

    fn tiny_moe_config() -> TextConfig {
        serde_json::from_value(serde_json::json!({
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": 4,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "mrope_section": [4, 2, 2],
                "partial_rotary_factor": 0.5
            },
            "moe_intermediate_size": MOE_INTER,
            "shared_expert_intermediate_size": SHARED_INTER,
            "num_experts": EXPERTS,
            "num_experts_per_tok": TOPK,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "mtp_num_hidden_layers": 1
        }))
        .expect("tiny Qwen3.5 MoE text config")
    }

    fn write_moe_head(dir: &std::path::Path) -> Result<PathBuf> {
        let cpu = Device::Cpu;
        let mut st: HashMap<String, Tensor> = HashMap::new();
        let mut put = |name: &str, rows: usize, cols: usize, seed: u32| -> Result<()> {
            st.insert(name.to_string(), synthetic(rows, cols, seed, &cpu)?);
            Ok(())
        };
        put("mtp.fc.weight", HIDDEN, 2 * HIDDEN, 1)?;
        put("mtp.pre_fc_norm_embedding.weight", HIDDEN, 1, 2)?;
        put("mtp.pre_fc_norm_hidden.weight", HIDDEN, 1, 3)?;
        put("mtp.norm.weight", HIDDEN, 1, 4)?;
        put("mtp.layers.0.input_layernorm.weight", HIDDEN, 1, 5)?;
        put("mtp.layers.0.post_attention_layernorm.weight", HIDDEN, 1, 6)?;
        put(
            "mtp.layers.0.self_attn.q_proj.weight",
            2 * HEADS * HEAD_DIM,
            HIDDEN,
            7,
        )?;
        put(
            "mtp.layers.0.self_attn.k_proj.weight",
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            8,
        )?;
        put(
            "mtp.layers.0.self_attn.v_proj.weight",
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            9,
        )?;
        put(
            "mtp.layers.0.self_attn.o_proj.weight",
            HIDDEN,
            HEADS * HEAD_DIM,
            10,
        )?;
        put("mtp.layers.0.self_attn.q_norm.weight", HEAD_DIM, 1, 11)?;
        put("mtp.layers.0.self_attn.k_norm.weight", HEAD_DIM, 1, 12)?;
        put("mtp.layers.0.mlp.gate.weight", EXPERTS, HIDDEN, 13)?;
        put("mtp.layers.0.mlp.shared_expert_gate.weight", 1, HIDDEN, 14)?;
        put(
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
            SHARED_INTER,
            HIDDEN,
            15,
        )?;
        put(
            "mtp.layers.0.mlp.shared_expert.up_proj.weight",
            SHARED_INTER,
            HIDDEN,
            16,
        )?;
        put(
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            HIDDEN,
            SHARED_INTER,
            17,
        )?;
        let gate_up = synthetic(EXPERTS * HIDDEN, 2 * MOE_INTER, 20, &cpu)?.reshape((
            EXPERTS,
            HIDDEN,
            2 * MOE_INTER,
        ))?;
        let down = synthetic(EXPERTS * MOE_INTER, HIDDEN, 21, &cpu)?
            .reshape((EXPERTS, MOE_INTER, HIDDEN))?;
        st.insert("mtp.layers.0.mlp.experts.gate_up_proj".to_string(), gate_up);
        st.insert("mtp.layers.0.mlp.experts.down_proj".to_string(), down);
        for name in [
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.norm.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
        ] {
            let flat = st[name].flatten_all()?;
            st.insert(name.to_string(), flat);
        }
        let path = dir.join("model.safetensors");
        hanzo_ml::safetensors::save(&st, &path)?;
        Ok(path)
    }

    fn load_head_on(
        path: PathBuf,
        device: &Device,
        dtype: DType,
        n_predict: usize,
    ) -> Result<Qwen3_5MoeMtpHead> {
        let vb = from_mmaped_safetensors(
            vec![path],
            Vec::new(),
            Some(dtype),
            device,
            Vec::new(),
            true,
            None,
            |name: String| name.starts_with("mtp."),
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;
        let mapper = DummyDeviceMapper {
            nm_device: device.clone(),
        };
        Qwen3_5MoeMtpHead::load(vb, &tiny_moe_config(), &mapper, device, n_predict)
    }

    #[test]
    fn qwen35_moe_mtp_head_and_proposer_round_trip_cpu_and_metal() -> Result<()> {
        const N_PREDICT: usize = 3;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let path = write_moe_head(dir.path())?;

        let batch = 2;
        let embeds_cpu = synthetic(batch, HIDDEN, 31, &Device::Cpu)?.reshape((batch, 1, HIDDEN))?;
        let hidden_cpu = synthetic(batch, HIDDEN, 32, &Device::Cpu)?.reshape((batch, 1, HIDDEN))?;
        let row_pos = [[7u32, 7, 7], [9, 9, 9]];
        let row_anchors = [[7u32, 7, 7], [11, 11, 11]];
        let sampled = [5u32, 11];
        let base_lens = [8usize, 12];
        let seqs = [test_sequence(vec![1], None), test_sequence(vec![2], None)];

        // Reference per-row on CPU (`batch = 1` per row avoids the pre-existing `b > 1`
        // scratch overwrite in `attention/backends/cpu.rs::flash_attn_cpu_single_q`).
        let mut cpu_first_rows = Vec::with_capacity(batch);
        let mut cpu_tokens = Vec::with_capacity(batch);
        for row in 0..batch {
            let mut head = load_head_on(path.clone(), &Device::Cpu, DType::F32, N_PREDICT)?;
            let e = embeds_cpu.narrow(0, row, 1)?;
            let h = hidden_cpu.narrow(0, row, 1)?;
            let p = positions(&[row_pos[row]], &Device::Cpu)?;
            let first = head.forward(&e, &h, &p)?;
            assert_eq!(first.dims(), &[1, 1, HIDDEN]);
            MtpStep::reset(&mut head);
            let again = head.forward(&e, &h, &p)?;
            let drift = (&again - &first)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(drift < 1e-5, "CPU reset drift {drift}");
            MtpStep::reset(&mut head);
            cpu_first_rows.push(first);

            let anchors: AnchorPositions = Arc::new(Mutex::new(Some(vec![row_anchors[row]])));
            let mut proposer = Qwen3_5MtpProposer::new(
                Box::new(head),
                shared_heads(VOCAB, HIDDEN, &Device::Cpu)?,
                N_PREDICT,
                anchors,
            );
            let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0)));
            let out = proposer.propose(
                SpeculativeProposeBatchCtx {
                    sampled_tokens: &[sampled[row]],
                    sampled_tokens_emitted: true,
                    seq_ids: &[row],
                    base_lens: &[base_lens[row]],
                    sequences: &[&seqs[row]],
                    cache: SpeculativeKvCache::Normal,
                    target_hiddens: Some(h),
                    target_hidden_layers: None,
                    rng,
                },
                None,
            )?;
            assert_eq!(out.proposals.len(), 1);
            let prop = &out.proposals[0];
            assert_eq!(prop.tokens.len(), N_PREDICT);
            assert_eq!(prop.logits.as_ref().unwrap().dims(), &[1, N_PREDICT, VOCAB]);
            cpu_tokens.push(prop.tokens.clone());
        }
        let cpu_first = Tensor::cat(&cpu_first_rows, 0)?;

        #[cfg(feature = "metal")]
        if let Ok(metal_dev) = Device::new_metal(0) {
            let mut head = load_head_on(path, &metal_dev, DType::F32, N_PREDICT)?;
            let embeds = embeds_cpu.to_device(&metal_dev)?;
            let hidden = hidden_cpu.to_device(&metal_dev)?;
            let pos = positions(&row_pos, &metal_dev)?;

            let first = head.forward(&embeds, &hidden, &pos)?;
            assert_eq!(first.dims(), &[batch, 1, HIDDEN]);
            let diff = (&first.to_device(&Device::Cpu)? - &cpu_first)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-4, "Metal MTP hidden drift vs CPU: {diff}");

            MtpStep::reset(&mut head);
            let again = head.forward(&embeds, &hidden, &pos)?;
            let drift = (&again - &first)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(drift < 1e-5, "Metal reset drift {drift}");
            MtpStep::reset(&mut head);

            let anchors: AnchorPositions = Arc::new(Mutex::new(Some(row_anchors.to_vec())));
            let mut proposer = Qwen3_5MtpProposer::new(
                Box::new(head),
                shared_heads(VOCAB, HIDDEN, &metal_dev)?,
                N_PREDICT,
                anchors,
            );
            let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0)));
            let batch_out = proposer.propose(
                SpeculativeProposeBatchCtx {
                    sampled_tokens: &sampled,
                    sampled_tokens_emitted: true,
                    seq_ids: &[0, 1],
                    base_lens: &base_lens,
                    sequences: &[&seqs[0], &seqs[1]],
                    cache: SpeculativeKvCache::Normal,
                    target_hiddens: Some(hidden),
                    target_hidden_layers: None,
                    rng,
                },
                None,
            )?;
            assert_eq!(batch_out.proposals.len(), batch);
            let metal_tokens: Vec<Vec<u32>> = batch_out
                .proposals
                .iter()
                .map(|p| {
                    assert_eq!(p.tokens.len(), N_PREDICT);
                    assert_eq!(p.logits.as_ref().unwrap().dims(), &[1, N_PREDICT, VOCAB]);
                    p.tokens.clone()
                })
                .collect();
            assert_eq!(
                metal_tokens, cpu_tokens,
                "Metal batched MTP draft tokens drifted from CPU"
            );
        }
        Ok(())
    }
}
