use hanzo_ml::{Device, Result};
#[cfg(test)]
use hanzo_ml::{DType, Tensor};
use hanzo_quant::{IsqType, ShardedVarBuilder};

use crate::speech_models::utils::apply_isq_to_layers;

pub use super::codec::{ChunkedCodecStreamer, CodecDecoder};
pub use super::talker::{CodePredictor, Talker};

use super::config::{CodecConfig, Qwen3TtsConfig};

/// Top-level Qwen3-TTS model: quantized-capable Talker + CodePredictor and F32 CodecDecoder.
pub struct Qwen3TtsModel {
    pub talker: Talker,
    pub code_predictor: CodePredictor,
    pub codec: CodecDecoder,
    device: Device,
}

impl Qwen3TtsModel {
    pub fn new(
        cfg: &Qwen3TtsConfig,
        codec_cfg: &CodecConfig,
        vb: ShardedVarBuilder,
        codec_vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let device = vb.device().clone();
        let talker = Talker::new(&cfg.talker_config, vb.pp("talker"))?;
        let code_predictor = CodePredictor::new(
            &cfg.talker_config.code_predictor_config,
            vb.pp("talker").pp("code_predictor"),
        )?;
        let codec = CodecDecoder::new(codec_cfg, codec_vb)?;
        Ok(Self {
            talker,
            code_predictor,
            codec,
            device,
        })
    }

    pub fn re_isq(&mut self, isq: IsqType) -> Result<usize> {
        let mut layers = self.talker.isq_layers();
        layers.extend(self.code_predictor.isq_layers());
        apply_isq_to_layers(layers, isq, &self.device)
    }
}

/// Additive causal mask of shape `(1, 1, t, t)`.
#[cfg(test)]
pub fn causal_mask(t: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    causal_mask_sliding(t, None, dtype, device)
}

/// Additive causal mask with optional sliding-window: position `j` attends to `i` iff
/// `i - window < j <= i` (`window == None` means full causal).
#[cfg(test)]
pub fn causal_mask_sliding(
    t: usize,
    window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![0f32; t * t];
    for i in 0..t {
        for j in 0..t {
            let masked = j > i || window.is_some_and(|w| i >= w && j <= i - w);
            if masked {
                data[i * t + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(data, (1, 1, t, t), device)?.to_dtype(dtype)
}
