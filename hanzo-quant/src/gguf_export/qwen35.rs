//! Qwen3.5 dense (`qwen35`): most layers use gated linear attention, every n-th full attention.
//!
//! The checkpoint groups linear attention's value heads by key head; GGUF readers expect them
//! tiled (`v0_k0, v0_k1, .., v1_k0, ..`), so every tensor with a value-head axis is reordered.
//! It stores its norms as the distance from 1, which GGUF readers do not add; only the norm inside
//! linear attention is stored as it is used.
//! Vision tensors are handled by [`crate::vision_policy::VisionTensorPolicy`] in `gguf_export`;
//! multi-token-prediction (`mtp.*`) tensors are left out.

use std::path::Path;

use hanzo_ml::{
    quantized::{gguf_file::Value, GgmlDType},
    DType, Device, Error, Result, Tensor,
};
use serde_json::Value as Json;

use super::{json, output_dtype, GgufOutputType, Vocab, TT_UNUSED};

pub(super) const MODEL_TYPE: &str = "qwen3_5";

pub(super) struct Config {
    context_length: u32,
    hidden: u32,
    layers: u32,
    feed_forward: u32,
    heads: u32,
    heads_kv: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    rope_dim: u32,
    rope_sections: Vec<i32>,
    interval: u32,
    conv_kernel: u32,
    key_dim: u32,
    value_dim: u32,
    keys: u32,
    values: u32,
    vocab: usize,
    eos: u32,
    pad: Option<u32>,
    template: Option<String>,
    name: String,
}

/// The factor that a stored norm weight stands for.
fn scale(stored: Tensor) -> Result<Tensor> {
    stored.to_dtype(DType::F32)? + 1.0
}

impl Config {
    /// The configuration in `dir`, or none when the model is of another type.
    pub(super) fn read(dir: &Path) -> Result<Option<Self>> {
        let root = json(&dir.join("config.json"))?;
        if root["model_type"] != MODEL_TYPE {
            return Ok(None);
        }
        let text = &root["text_config"];
        let int = |v: &Json, key: &str| {
            v[key]
                .as_u64()
                .map(|n| n as u32)
                .ok_or_else(|| Error::msg(format!("config.json has no {key}")))
        };
        let float = |v: &Json, key: &str| {
            v[key]
                .as_f64()
                .map(|n| n as f32)
                .ok_or_else(|| Error::msg(format!("config.json has no {key}")))
        };
        let rope = &text["rope_parameters"];
        let head_dim = int(text, "head_dim")?;
        let mut rope_sections: Vec<i32> = rope["mrope_section"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|n| n.as_i64().map(|n| n as i32))
            .collect();
        rope_sections.resize(4, 0);

        let interval = int(text, "full_attention_interval")?;
        let kinds = text["layer_types"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        if interval == 0
            || kinds.iter().enumerate().any(|(i, kind)| {
                (kind == "full_attention") != (i as u32 + 1).is_multiple_of(interval)
            })
        {
            return Err(Error::msg(
                "layer_types does not follow full_attention_interval, which GGUF cannot say",
            ));
        }
        let (keys, values) = (
            int(text, "linear_num_key_heads")?,
            int(text, "linear_num_value_heads")?,
        );
        if keys == 0 || values == 0 || !values.is_multiple_of(keys) {
            return Err(Error::msg(format!(
                "{values} value heads are no multiple of {keys} key heads"
            )));
        }

        // The model stops at the first id of its generation config; config.json names the padding.
        let generation = json(&dir.join("generation_config.json")).unwrap_or(Json::Null);
        let eos = [&generation["eos_token_id"], &text["eos_token_id"]]
            .into_iter()
            .find_map(|v| v.as_u64().or_else(|| v.get(0).and_then(Json::as_u64)))
            .ok_or_else(|| Error::msg("no eos_token_id"))? as u32;
        let template = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .ok()
            .or_else(|| {
                let v = json(&dir.join("tokenizer_config.json")).ok()?;
                v["chat_template"].as_str().map(str::to_string)
            });

        Ok(Some(Self {
            context_length: int(text, "max_position_embeddings")?,
            hidden: int(text, "hidden_size")?,
            layers: int(text, "num_hidden_layers")?,
            feed_forward: int(text, "intermediate_size")?,
            heads: int(text, "num_attention_heads")?,
            heads_kv: int(text, "num_key_value_heads")?,
            head_dim,
            rms_norm_eps: float(text, "rms_norm_eps")?,
            rope_theta: float(rope, "rope_theta")?,
            rope_dim: (head_dim as f32 * float(rope, "partial_rotary_factor")?) as u32,
            rope_sections,
            interval,
            conv_kernel: int(text, "linear_conv_kernel_dim")?,
            key_dim: int(text, "linear_key_head_dim")?,
            value_dim: int(text, "linear_value_head_dim")?,
            keys,
            values,
            vocab: int(text, "vocab_size")? as usize,
            eos,
            pad: generation["pad_token_id"].as_u64().map(|n| n as u32),
            template,
            name: dir
                .file_name()
                .map_or_else(|| "model".into(), |n| n.to_string_lossy().into_owned()),
        }))
    }

    /// Token names for every row of the embedding.
    pub(super) fn pad(&self, vocab: &mut Vocab) {
        for id in vocab.tokens.len()..self.vocab {
            vocab.tokens.push(format!("[PAD{id}]"));
            vocab.token_type.push(TT_UNUSED);
        }
    }

    /// The value heads' tiled order, `width` consecutive entries each, after `before` entries
    /// that keep their place.
    fn tiled(&self, before: u32, width: u32) -> Result<Tensor> {
        let each = self.values / self.keys;
        let heads = (0..each).flat_map(|v| (0..self.keys).map(move |k| k * each + v));
        let order: Vec<u32> = (0..before)
            .chain(heads.flat_map(|h| (0..width).map(move |i| before + h * width + i)))
            .collect();
        let len = order.len();
        Tensor::from_vec(order, len, &Device::Cpu)
    }

    /// The GGUF name, value and type of a checkpoint tensor, or none when it stays out.
    pub(super) fn tensor(
        &self,
        name: &str,
        load: impl FnOnce() -> Result<Tensor>,
        ty: GgufOutputType,
    ) -> Result<Option<(String, Tensor, GgmlDType)>> {
        let Some(name) = name
            .strip_prefix("model.language_model.")
            .or_else(|| name.strip_prefix("lm_head").map(|_| "lm_head.weight"))
        else {
            return Ok(None);
        };
        let full = |name: String, t: Tensor| {
            let kind = output_dtype(&t, ty);
            Ok(Some((name, t, kind)))
        };
        match name {
            "embed_tokens.weight" => return full("token_embd.weight".into(), load()?),
            "norm.weight" => return full("output_norm.weight".into(), scale(load()?)?),
            "lm_head.weight" => return full("output.weight".into(), load()?),
            _ => {}
        }
        let (layer, part) = name
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
            .ok_or_else(|| Error::msg(format!("no GGUF name for {name}")))?;
        let named = |part: &str| format!("blk.{layer}.{part}");
        let qk = 2 * self.keys * self.key_dim;

        let norm = match part {
            "input_layernorm.weight" => "attn_norm.weight",
            "post_attention_layernorm.weight" => "post_attention_norm.weight",
            "self_attn.q_norm.weight" => "attn_q_norm.weight",
            "self_attn.k_norm.weight" => "attn_k_norm.weight",
            _ => "",
        };
        if !norm.is_empty() {
            return full(named(norm), scale(load()?)?);
        }
        let plain = match part {
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "linear_attn.norm.weight" => "ssm_norm.weight",
            _ => "",
        };
        if !plain.is_empty() {
            return full(named(plain), load()?);
        }
        match part {
            "linear_attn.in_proj_qkv.weight" => full(
                named("attn_qkv.weight"),
                load()?.index_select(&self.tiled(qk, self.value_dim)?, 0)?,
            ),
            "linear_attn.in_proj_z.weight" => full(
                named("attn_gate.weight"),
                load()?.index_select(&self.tiled(0, self.value_dim)?, 0)?,
            ),
            "linear_attn.out_proj.weight" => full(
                named("ssm_out.weight"),
                load()?.index_select(&self.tiled(0, self.value_dim)?, 1)?,
            ),
            // Small, and read back as floats.
            "linear_attn.in_proj_a.weight"
            | "linear_attn.in_proj_b.weight"
            | "linear_attn.dt_bias"
            | "linear_attn.A_log"
            | "linear_attn.conv1d.weight" => {
                let t = load()?;
                let (part, t) = match part {
                    "linear_attn.conv1d.weight" => {
                        // MLX turns this tensor around and has added the 1 to the norms already.
                        if t.rank() != 3 || t.dim(1)? != 1 {
                            return Err(Error::msg(format!(
                                "{name} has the shape {:?} of an MLX copy; export the master",
                                t.dims()
                            )));
                        }
                        let order = self.tiled(qk, self.value_dim)?;
                        ("ssm_conv1d.weight", t.squeeze(1)?.index_select(&order, 0)?)
                    }
                    _ => {
                        let t = t.index_select(&self.tiled(0, 1)?, 0)?;
                        match part {
                            "linear_attn.in_proj_a.weight" => ("ssm_alpha.weight", t),
                            "linear_attn.in_proj_b.weight" => ("ssm_beta.weight", t),
                            "linear_attn.dt_bias" => ("ssm_dt.bias", t),
                            _ => ("ssm_a", t.exp()?.neg()?),
                        }
                    }
                };
                Ok(Some((named(part), t, GgmlDType::F32)))
            }
            _ => Err(Error::msg(format!("no GGUF name for {name}"))),
        }
    }

    pub(super) fn metadata(&self, vocab: &Vocab, ty: GgufOutputType) -> Vec<(&'static str, Value)> {
        let text = |s: &str| Value::String(s.to_string());
        let mut m = vec![
            ("general.architecture", text("qwen35")),
            ("general.type", text("model")),
            ("general.name", text(&self.name)),
            ("general.file_type", Value::U32(ty.file_type())),
            ("general.quantization_version", Value::U32(2)),
            ("qwen35.context_length", Value::U32(self.context_length)),
            ("qwen35.embedding_length", Value::U32(self.hidden)),
            ("qwen35.block_count", Value::U32(self.layers)),
            ("qwen35.feed_forward_length", Value::U32(self.feed_forward)),
            ("qwen35.attention.head_count", Value::U32(self.heads)),
            ("qwen35.attention.head_count_kv", Value::U32(self.heads_kv)),
            ("qwen35.attention.key_length", Value::U32(self.head_dim)),
            ("qwen35.attention.value_length", Value::U32(self.head_dim)),
            (
                "qwen35.attention.layer_norm_rms_epsilon",
                Value::F32(self.rms_norm_eps),
            ),
            ("qwen35.rope.freq_base", Value::F32(self.rope_theta)),
            ("qwen35.rope.dimension_count", Value::U32(self.rope_dim)),
            (
                "qwen35.rope.dimension_sections",
                Value::Array(self.rope_sections.iter().map(|&n| Value::I32(n)).collect()),
            ),
            ("qwen35.full_attention_interval", Value::U32(self.interval)),
            ("qwen35.ssm.conv_kernel", Value::U32(self.conv_kernel)),
            ("qwen35.ssm.state_size", Value::U32(self.key_dim)),
            ("qwen35.ssm.group_count", Value::U32(self.keys)),
            ("qwen35.ssm.time_step_rank", Value::U32(self.values)),
            (
                "qwen35.ssm.inner_size",
                Value::U32(self.values * self.value_dim),
            ),
            ("tokenizer.ggml.model", Value::String(vocab.model.clone())),
            ("tokenizer.ggml.pre", text("qwen35")),
            (
                "tokenizer.ggml.tokens",
                Value::Array(vocab.tokens.iter().cloned().map(Value::String).collect()),
            ),
            (
                "tokenizer.ggml.token_type",
                Value::Array(vocab.token_type.iter().map(|&t| Value::I32(t)).collect()),
            ),
            (
                "tokenizer.ggml.merges",
                Value::Array(vocab.merges.iter().cloned().map(Value::String).collect()),
            ),
            ("tokenizer.ggml.eos_token_id", Value::U32(self.eos)),
            ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
        ];
        if let Some(pad) = self.pad {
            m.push(("tokenizer.ggml.padding_token_id", Value::U32(pad)));
            m.push(("tokenizer.ggml.bos_token_id", Value::U32(pad)));
        }
        if let Some(template) = &self.template {
            m.push(("tokenizer.chat_template", text(template)));
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::quantized::gguf_file::Content;
    use std::{collections::HashMap, fs};

    /// Two key heads with two value heads each; every row and column carries its own number.
    fn model(dir: &Path) {
        let config = serde_json::json!({"model_type": MODEL_TYPE, "text_config": {
            "max_position_embeddings": 64, "hidden_size": 32, "num_hidden_layers": 2,
            "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "rms_norm_eps": 1e-6, "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"], "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "vocab_size": 6, "eos_token_id": 1,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25,
                                "mrope_section": [1, 1, 0]}}});
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [3, 1], "pad_token_id": 1}"#,
        )
        .unwrap();
        fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let tokenizer = serde_json::json!({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
            "added_tokens": [{"id": 3, "content": "<|im_end|>", "special": true}]});
        fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();

        let grid = |rows: usize, cols: usize| {
            let v = (0..rows * cols)
                .map(|i| (i / cols) as f32 + (i % cols) as f32 / 256.0)
                .collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu).unwrap()
        };
        let line = |n: usize| {
            Tensor::from_vec((0..n).map(|i| i as f32).collect(), n, &Device::Cpu).unwrap()
        };
        let mut t: HashMap<String, Tensor> = HashMap::new();
        let mut put = |name: &str, x: Tensor| t.insert(name.to_string(), x);
        put("model.language_model.embed_tokens.weight", grid(6, 32));
        put("model.language_model.norm.weight", line(32));
        put("model.visual.pos_embed.weight", grid(4, 32));
        put("mtp.norm.weight", line(32));
        for i in 0..2 {
            let p = format!("model.language_model.layers.{i}");
            put(&format!("{p}.input_layernorm.weight"), line(32));
            put(&format!("{p}.post_attention_layernorm.weight"), line(32));
            put(&format!("{p}.mlp.gate_proj.weight"), grid(64, 32));
            put(&format!("{p}.mlp.up_proj.weight"), grid(64, 32));
            put(&format!("{p}.mlp.down_proj.weight"), grid(32, 64));
        }
        let p = "model.language_model.layers.0.linear_attn";
        put(&format!("{p}.in_proj_qkv.weight"), grid(48, 32));
        put(&format!("{p}.in_proj_z.weight"), grid(32, 32));
        put(&format!("{p}.in_proj_a.weight"), grid(4, 32));
        put(&format!("{p}.in_proj_b.weight"), grid(4, 32));
        put(&format!("{p}.out_proj.weight"), grid(32, 32));
        put(
            &format!("{p}.conv1d.weight"),
            grid(48, 4).unsqueeze(1).unwrap(),
        );
        put(&format!("{p}.dt_bias"), line(4));
        put(&format!("{p}.A_log"), line(4));
        put(&format!("{p}.norm.weight"), line(8));
        let p = "model.language_model.layers.1.self_attn";
        put(&format!("{p}.q_proj.weight"), grid(64, 32));
        put(&format!("{p}.k_proj.weight"), grid(16, 32));
        put(&format!("{p}.v_proj.weight"), grid(16, 32));
        put(&format!("{p}.o_proj.weight"), grid(32, 32));
        put(&format!("{p}.q_norm.weight"), line(16));
        put(&format!("{p}.k_norm.weight"), line(16));
        hanzo_ml::safetensors::save(&t, dir.join("model.safetensors")).unwrap();
    }

    #[test]
    fn value_heads_are_tiled_and_everything_else_keeps_its_place() {
        let tmp = tempfile::tempdir().unwrap();
        model(tmp.path());
        let out = tmp.path().join("m.gguf");
        super::super::export_gguf(tmp.path().to_str().unwrap(), &out, GgufOutputType::F16).unwrap();
        let mut f = fs::File::open(&out).unwrap();
        let c = Content::read(&mut f).unwrap();
        let mut read = |name: &str| {
            c.tensor(&mut f, name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap()
        };
        let mut rows = |name: &str| -> Vec<u32> {
            let t = read(name);
            let t = if t.rank() == 2 {
                t.narrow(1, 0, 1).unwrap().flatten_all().unwrap()
            } else {
                t
            };
            t.to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.round() as u32)
                .collect()
        };
        // Heads k0v0 k0v1 k1v0 k1v1 become k0v0 k1v0 k0v1 k1v1.
        let heads = |before: u32| -> Vec<u32> {
            (0..before)
                .chain(
                    [0, 2, 1, 3]
                        .iter()
                        .flat_map(|h| (0..8).map(move |i| before + h * 8 + i)),
                )
                .collect()
        };
        assert_eq!(rows("blk.0.attn_qkv.weight"), heads(16));
        assert_eq!(rows("blk.0.ssm_conv1d.weight"), heads(16));
        assert_eq!(rows("blk.0.attn_gate.weight"), heads(0));
        assert_eq!(rows("blk.0.ssm_alpha.weight"), [0, 2, 1, 3]);
        assert_eq!(rows("blk.0.ssm_beta.weight"), [0, 2, 1, 3]);
        assert_eq!(rows("blk.0.ssm_dt.bias"), [0, 2, 1, 3]);
        assert_eq!(rows("blk.1.attn_q.weight"), (0..64).collect::<Vec<_>>());
        // Every norm but the one inside linear attention is stored without its 1.
        let from = |first: u32, n: u32| (first..first + n).collect::<Vec<_>>();
        assert_eq!(rows("output_norm.weight"), from(1, 32));
        for name in ["blk.0.attn_norm.weight", "blk.1.post_attention_norm.weight"] {
            assert_eq!(rows(name), from(1, 32), "{name}");
        }
        assert_eq!(rows("blk.1.attn_q_norm.weight"), from(1, 16));
        assert_eq!(rows("blk.1.attn_k_norm.weight"), from(1, 16));
        assert_eq!(rows("blk.0.ssm_norm.weight"), from(0, 8));
        let a = read("blk.0.ssm_a").to_vec1::<f32>().unwrap();
        for (a, log) in a.iter().zip([0f32, 2., 1., 3.]) {
            assert!((a + log.exp()).abs() < 1e-4);
        }
        // out_proj reads the heads: its columns move.
        let columns: Vec<u32> = read("blk.0.ssm_out.weight").to_vec2::<f32>().unwrap()[0]
            .iter()
            .map(|x| (x * 256.0).round() as u32)
            .collect();
        assert_eq!(columns, heads(0));

        // 2 (embed + norm) + 2*5 (layer norms+mlp) + 9 (linear attn) + 6 (full attn) + 1 (preserved vision pos_embed).
        assert_eq!(c.tensor_infos.len(), 2 + 2 * 5 + 9 + 6 + 1);
        assert_eq!(
            c.tensor_infos["model.visual.pos_embed.weight"].ggml_dtype,
            GgmlDType::F16
        );
        let number = |key: &str| c.metadata[key].to_u32().unwrap();
        assert_eq!(number("tokenizer.ggml.eos_token_id"), 3);
        assert_eq!(number("tokenizer.ggml.padding_token_id"), 1);
        assert_eq!(number("qwen35.rope.dimension_count"), 4);
        assert_eq!(number("qwen35.ssm.inner_size"), 32);
        assert_eq!(
            c.metadata["tokenizer.chat_template"].to_string().unwrap(),
            "{{ messages }}"
        );
        assert_eq!(
            c.metadata["tokenizer.ggml.tokens"].to_vec().unwrap().len(),
            6
        );
    }

    #[test]
    fn an_mlx_copy_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        model(tmp.path());
        let file = tmp.path().join("model.safetensors");
        let mut t = hanzo_ml::safetensors::load(&file, &Device::Cpu).unwrap();
        let conv = "model.language_model.layers.0.linear_attn.conv1d.weight";
        let turned = t[conv].transpose(1, 2).unwrap().contiguous().unwrap();
        t.insert(conv.to_string(), turned);
        hanzo_ml::safetensors::save(&t, &file).unwrap();
        let out = tmp.path().join("m.gguf");
        let err =
            super::super::export_gguf(tmp.path().to_str().unwrap(), &out, GgufOutputType::F16);
        assert!(err.unwrap_err().to_string().contains("MLX copy"));
    }

    #[test]
    fn gguf_export_preserves_vision_tensors_and_rejects_blind_vision_config() {
        use crate::vision_policy::VisionTensorPolicy;

        let tmp = tempfile::tempdir().unwrap();
        model(tmp.path());

        // Inject vision_config + ViT block linear + sensitive vision tensors.
        let cfg_path = tmp.path().join("config.json");
        let mut cfg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        cfg["image_token_id"] = serde_json::json!(248056);
        cfg["vision_start_token_id"] = serde_json::json!(248053);
        cfg["vision_end_token_id"] = serde_json::json!(248054);
        cfg["vision_config"] = serde_json::json!({
            "model_type": "qwen4_moe_vision",
            "depth": 1,
            "hidden_size": 32
        });
        fs::write(&cfg_path, cfg.to_string()).unwrap();

        let st_path = tmp.path().join("model.safetensors");
        let mut t = hanzo_ml::safetensors::load(&st_path, &Device::Cpu).unwrap();
        t.insert(
            "model.visual.blocks.0.attn.qkv.weight".into(),
            Tensor::rand(-1.0f32, 1.0f32, (64, 32), &Device::Cpu).unwrap(),
        );
        t.insert(
            "model.visual.merger.linear_fc1.weight".into(),
            Tensor::rand(-1.0f32, 1.0f32, (32, 32), &Device::Cpu).unwrap(),
        );
        hanzo_ml::safetensors::save(&t, &st_path).unwrap();

        // Default KeepUnquantized: ALL vision tensors stay F16 even under Q8_0 export.
        let out_keep = tmp.path().join("keep-q8_0.gguf");
        super::super::export_gguf(tmp.path().to_str().unwrap(), &out_keep, GgufOutputType::Q8_0)
            .unwrap();
        let mut f = fs::File::open(&out_keep).unwrap();
        let c = Content::read(&mut f).unwrap();
        assert_eq!(
            c.tensor_infos["model.visual.pos_embed.weight"].ggml_dtype,
            GgmlDType::F16
        );
        assert_eq!(
            c.tensor_infos["model.visual.merger.linear_fc1.weight"].ggml_dtype,
            GgmlDType::F16
        );
        assert_eq!(
            c.tensor_infos["model.visual.blocks.0.attn.qkv.weight"].ggml_dtype,
            GgmlDType::F16
        );
        assert!(c.metadata["vision.config_json"]
            .to_string()
            .unwrap()
            .contains("qwen4_moe_vision"));
        assert_eq!(c.metadata["vision.image_token_id"].to_u32().unwrap(), 248056);

        // QuantizeVitBlocksOnly: ViT block attn.qkv becomes Q8_0 while pos_embed & merger stay F16.
        let out_vit = tmp.path().join("vit-q8_0.gguf");
        super::super::export_gguf_with_vision_policy(
            tmp.path().to_str().unwrap(),
            &out_vit,
            GgufOutputType::Q8_0,
            VisionTensorPolicy::QuantizeVitBlocksOnly,
        )
        .unwrap();
        let mut f2 = fs::File::open(&out_vit).unwrap();
        let c2 = Content::read(&mut f2).unwrap();
        assert_eq!(
            c2.tensor_infos["model.visual.pos_embed.weight"].ggml_dtype,
            GgmlDType::F16
        );
        assert_eq!(
            c2.tensor_infos["model.visual.merger.linear_fc1.weight"].ggml_dtype,
            GgmlDType::F16
        );
        assert_eq!(
            c2.tensor_infos["model.visual.blocks.0.attn.qkv.weight"].ggml_dtype,
            GgmlDType::Q8_0
        );

        // Regression: removing all visual tensors while vision_config is set must fail loudly.
        t.retain(|k, _| !k.starts_with("model.visual."));
        hanzo_ml::safetensors::save(&t, &st_path).unwrap();
        let out_blind = tmp.path().join("blind.gguf");
        let err = super::super::export_gguf(
            tmp.path().to_str().unwrap(),
            &out_blind,
            GgufOutputType::F16,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("0 visual tensors"),
            "unexpected error: {err}"
        );
    }
}
