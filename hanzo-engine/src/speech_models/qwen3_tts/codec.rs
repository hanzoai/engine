use std::sync::Arc;

use hanzo_ml::{DType, IndexOp, Result, Tensor, D};
use hanzo_nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module};
use hanzo_quant::ShardedVarBuilder;

use crate::{
    attention::{AttentionMask, Sdpa, SdpaParams},
    layers::{self, CausalMaskConfig, CausalMasker, RmsNorm, RotaryEmbedding},
};

use super::config::{CodecConfig, CodecDecoderConfig};

const SNAKE_NO_DIV_BY_ZERO: f64 = 1e-9;

/// `SnakeBeta`: x + (1/exp(beta)) * sin(x*exp(alpha))^2 over channels of an `(b, c, t)` tensor.
struct SnakeBeta {
    alpha: Tensor,
    beta: Tensor,
}

impl SnakeBeta {
    fn new(vb: ShardedVarBuilder, dim: usize) -> Result<Self> {
        let alpha = vb.get(dim, "alpha")?.to_dtype(DType::F32)?;
        let beta = vb.get(dim, "beta")?.to_dtype(DType::F32)?;
        Ok(Self { alpha, beta })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let dims = xs.dims3()?;
        let alpha = self.alpha.reshape((1, dims.1, 1))?.exp()?;
        let beta = self.beta.reshape((1, dims.1, 1))?.exp()?;
        let inv_beta = beta.affine(1.0, SNAKE_NO_DIV_BY_ZERO)?.recip()?;
        let sa = xs.broadcast_mul(&alpha)?.sin()?;
        let term = sa.sqr()?.broadcast_mul(&inv_beta)?;
        xs + term
    }
}

/// Causal Conv1d (left-pad-only) matching `Qwen3TTSTokenizerV2CausalConvNet`.
struct CausalConv1d {
    conv: Conv1d,
    stride: usize,
    eff_kernel: usize,
    pad_left: usize,
}

impl CausalConv1d {
    fn new(
        vb: ShardedVarBuilder,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        dilation: usize,
        stride: usize,
        groups: usize,
    ) -> Result<Self> {
        let cfg = Conv1dConfig {
            padding: 0,
            stride,
            dilation,
            groups,
            cudnn_fwd_algo: None,
        };
        let conv = layers::conv1d(in_c, out_c, kernel, cfg, vb.pp("conv"))?;
        let eff_kernel = (kernel - 1) * dilation + 1;
        Ok(Self {
            conv,
            stride,
            eff_kernel,
            pad_left: eff_kernel - stride,
        })
    }

    fn extra_padding(&self, len: usize) -> usize {
        let n_frames = (len + self.pad_left - self.eff_kernel) as f64 / self.stride as f64 + 1.0;
        let ideal =
            (n_frames.ceil() as usize - 1) * self.stride + (self.eff_kernel - self.pad_left);
        ideal.saturating_sub(len)
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let len = xs.dim(D::Minus1)?;
        let extra = self.extra_padding(len);
        let padded = xs.pad_with_zeros(D::Minus1, self.pad_left, extra)?;
        self.conv.forward(&padded)
    }
}

/// Causal transposed Conv1d matching `Qwen3TTSTokenizerV2CausalTransConvNet`:
/// standard `conv_transpose1d`, then trim `kernel - stride` from the right.
struct CausalTransConv1d {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    right_pad: usize,
}

impl CausalTransConv1d {
    fn new(
        vb: ShardedVarBuilder,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        dtype: DType,
    ) -> Result<Self> {
        let weight = vb
            .pp("conv")
            .get((in_c, out_c, kernel), "weight")?
            .to_dtype(dtype)?;
        let bias = vb.pp("conv").get(out_c, "bias")?.to_dtype(dtype)?;
        Ok(Self {
            weight,
            bias,
            stride,
            right_pad: kernel - stride,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let out = xs.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        let out = out.broadcast_add(&self.bias.reshape((1, (), 1))?)?;
        let len = out.dim(D::Minus1)?;
        if self.right_pad > 0 {
            out.narrow(D::Minus1, 0, len - self.right_pad)
        } else {
            Ok(out)
        }
    }
}

/// EMA-codebook decode: `embedding = embedding_sum / cluster_usage.clamp(min=eps)`.
struct EuclideanCodebook {
    embedding: Tensor,
}

impl EuclideanCodebook {
    fn new(vb: ShardedVarBuilder, codebook_size: usize, dim: usize, eps: f64) -> Result<Self> {
        let usage = vb
            .get(codebook_size, "cluster_usage")?
            .to_dtype(DType::F32)?
            .clamp(eps, f64::INFINITY)?;
        let sum = vb
            .get((codebook_size, dim), "embedding_sum")?
            .to_dtype(DType::F32)?;
        let embedding = sum.broadcast_div(&usage.unsqueeze(1)?)?;
        Ok(Self { embedding })
    }

    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let (b, t) = codes.dims2()?;
        let flat = codes.reshape((b * t,))?;
        let out = self.embedding.index_select(&flat, 0)?;
        out.reshape((b, t, self.embedding.dim(1)?))
    }
}

struct ResidualVectorQuantizer {
    codebooks: Vec<EuclideanCodebook>,
    output_proj: Conv1d,
}

impl ResidualVectorQuantizer {
    fn new(
        vb: ShardedVarBuilder,
        n_q: usize,
        codebook_size: usize,
        inner_dim: usize,
        output_dim: usize,
        eps: f64,
    ) -> Result<Self> {
        let vb_vq = vb.pp("vq").pp("layers");
        let codebooks = (0..n_q)
            .map(|i| {
                EuclideanCodebook::new(vb_vq.pp(i).pp("_codebook"), codebook_size, inner_dim, eps)
            })
            .collect::<Result<Vec<_>>>()?;
        let output_proj = layers::conv1d_no_bias(
            inner_dim,
            output_dim,
            1,
            Conv1dConfig::default(),
            vb.pp("output_proj"),
        )?;
        Ok(Self {
            codebooks,
            output_proj,
        })
    }

    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let mut sum: Option<Tensor> = None;
        for (i, cb) in self.codebooks.iter().enumerate() {
            let idx = codes.i((.., i, ..))?.contiguous()?;
            let q = cb.decode(&idx)?.transpose(1, 2)?;
            sum = Some(match sum {
                Some(s) => (s + q)?,
                None => q,
            });
        }
        self.output_proj.forward(&sum.unwrap())
    }
}

struct SplitResidualVectorQuantizer {
    rvq_first: ResidualVectorQuantizer,
    rvq_rest: ResidualVectorQuantizer,
    n_q_semantic: usize,
}

impl SplitResidualVectorQuantizer {
    fn new(vb: ShardedVarBuilder, cfg: &CodecDecoderConfig) -> Result<Self> {
        let inner = cfg.codebook_dim / 2;
        let n_q_semantic = cfg.num_semantic_quantizers;
        let n_q_acoustic = cfg.num_quantizers - n_q_semantic;
        let rvq_first = ResidualVectorQuantizer::new(
            vb.pp("rvq_first"),
            n_q_semantic,
            cfg.codebook_size,
            inner,
            cfg.codebook_dim,
            cfg.rms_norm_eps,
        )?;
        let rvq_rest = ResidualVectorQuantizer::new(
            vb.pp("rvq_rest"),
            n_q_acoustic,
            cfg.codebook_size,
            inner,
            cfg.codebook_dim,
            cfg.rms_norm_eps,
        )?;
        Ok(Self {
            rvq_first,
            rvq_rest,
            n_q_semantic,
        })
    }

    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let total = codes.dim(1)?;
        let first = codes.narrow(1, 0, self.n_q_semantic)?;
        let mut out = self.rvq_first.decode(&first)?;
        if total > self.n_q_semantic {
            let rest = codes.narrow(1, self.n_q_semantic, total - self.n_q_semantic)?;
            out = (out + self.rvq_rest.decode(&rest)?)?;
        }
        Ok(out)
    }
}

struct LayerScale {
    scale: Tensor,
}

impl LayerScale {
    fn new(vb: ShardedVarBuilder, dim: usize) -> Result<Self> {
        Ok(Self {
            scale: vb.get(dim, "scale")?,
        })
    }
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.broadcast_mul(&self.scale)
    }
}

struct CodecMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl CodecMlp {
    fn new(vb: ShardedVarBuilder, hidden_size: usize, intermediate_size: usize) -> Result<Self> {
        Ok(Self {
            gate_proj: layers::linear_no_bias(hidden_size, intermediate_size, vb.pp("gate_proj"))?,
            up_proj: layers::linear_no_bias(hidden_size, intermediate_size, vb.pp("up_proj"))?,
            down_proj: layers::linear_no_bias(intermediate_size, hidden_size, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?.silu()?;
        let up = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

struct CodecTransformerLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mlp: CodecMlp,
    self_attn_layer_scale: LayerScale,
    mlp_layer_scale: LayerScale,
    rope: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl CodecTransformerLayer {
    fn new(
        vb: ShardedVarBuilder,
        rope: Arc<RotaryEmbedding>,
        cfg: &CodecDecoderConfig,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let vb_a = vb.pp("self_attn");
        Ok(Self {
            q_proj: layers::linear_no_bias(h, nh * hd, vb_a.pp("q_proj"))?,
            k_proj: layers::linear_no_bias(h, nkv * hd, vb_a.pp("k_proj"))?,
            v_proj: layers::linear_no_bias(h, nkv * hd, vb_a.pp("v_proj"))?,
            o_proj: layers::linear_no_bias(nh * hd, h, vb_a.pp("o_proj"))?,
            input_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(
                h,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: CodecMlp::new(vb.pp("mlp"), h, cfg.intermediate_size)?,
            self_attn_layer_scale: LayerScale::new(vb.pp("self_attn_layer_scale"), h)?,
            mlp_layer_scale: LayerScale::new(vb.pp("mlp_layer_scale"), h)?,
            rope,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            sdpa_params: SdpaParams {
                n_kv_groups: nh / nkv,
                softcap: None,
                softmax_scale: 1.0 / (hd as f32).sqrt(),
                sliding_window: cfg.sliding_window,
                sinks: None,
            },
        })
    }

    fn attn(&self, xs: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
        let (b, t, _d) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let (q, k) = self.rope.forward(&q, &k, &[0])?;
        let attn = Sdpa.run_attention(&q, &k, &v, mask, None, &self.sdpa_params)?;
        let attn = if t == 1 {
            attn.reshape((b, 1, ()))?
        } else {
            attn.transpose(1, 2)?.reshape((b, t, ()))?
        };
        self.o_proj.forward(&attn)
    }

    fn forward(&self, xs: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
        let residual = xs;
        let h = self.input_layernorm.forward(xs)?;
        let h = self.attn(&h, mask)?;
        let xs = (residual + self.self_attn_layer_scale.forward(&h)?)?;
        let residual = &xs;
        let h = self.post_attention_layernorm.forward(&xs)?;
        let h = self.mlp.forward(&h)?;
        residual + self.mlp_layer_scale.forward(&h)?
    }
}

struct CodecPreTransformer {
    input_proj: Linear,
    layers: Vec<CodecTransformerLayer>,
    norm: RmsNorm,
    output_proj: Linear,
    sliding_window: Option<usize>,
    head_dim: usize,
}

impl CodecPreTransformer {
    fn new(vb: ShardedVarBuilder, cfg: &CodecDecoderConfig) -> Result<Self> {
        let rope = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta as f32,
            cfg.head_dim,
            cfg.max_position_embeddings.max(8192),
            vb.device(),
            true,
            vb.dtype(),
        )?);
        let input_proj = layers::linear(cfg.latent_dim, cfg.hidden_size, vb.pp("input_proj"))?;
        let vb_l = vb.pp("layers");
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| CodecTransformerLayer::new(vb_l.pp(i), rope.clone(), cfg))
            .collect::<Result<Vec<_>>>()?;
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        let output_proj = layers::linear(cfg.hidden_size, cfg.latent_dim, vb.pp("output_proj"))?;
        Ok(Self {
            input_proj,
            layers,
            norm,
            output_proj,
            sliding_window: cfg.sliding_window,
            head_dim: cfg.head_dim,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let dummy = Tensor::zeros((b, t), DType::U32, xs.device())?;
        let past: &[usize] = &[0];
        let mask = CausalMasker.make_causal_mask_with_head_dim(
            &dummy,
            &past,
            xs.dtype(),
            &CausalMaskConfig {
                sliding_window: self.sliding_window,
                force_custom: xs.device().is_cuda(),
            },
            self.head_dim,
        )?;
        let mut h = self.input_proj.forward(xs)?;
        for layer in &self.layers {
            h = layer.forward(&h, &mask)?;
        }
        let h = self.norm.forward(&h)?;
        self.output_proj.forward(&h)
    }
}

struct ConvNeXtBlock {
    dwconv: CausalConv1d,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor,
}

impl ConvNeXtBlock {
    fn new(vb: ShardedVarBuilder, dim: usize) -> Result<Self> {
        Ok(Self {
            dwconv: CausalConv1d::new(vb.pp("dwconv"), dim, dim, 7, 1, 1, dim)?,
            norm: layers::layer_norm(dim, 1e-6, vb.pp("norm"))?,
            pwconv1: layers::linear(dim, 4 * dim, vb.pp("pwconv1"))?,
            pwconv2: layers::linear(4 * dim, dim, vb.pp("pwconv2"))?,
            gamma: vb.get(dim, "gamma")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let input = xs;
        let h = self.dwconv.forward(xs)?;
        let h = h.transpose(1, 2)?.contiguous()?;
        let h = self.norm.forward(&h)?;
        let h = self.pwconv1.forward(&h)?;
        let h = h.gelu_erf()?;
        let h = self.pwconv2.forward(&h)?;
        let h = h.broadcast_mul(&self.gamma)?;
        let h = h.transpose(1, 2)?.contiguous()?;
        input + h
    }
}

struct DecoderBlock {
    pre_act: SnakeBeta,
    upconv: CausalTransConv1d,
    res_units: Vec<DecoderResidualUnit>,
}

impl DecoderBlock {
    fn new(
        vb: ShardedVarBuilder,
        in_dim: usize,
        out_dim: usize,
        upsample_rate: usize,
        dtype: DType,
    ) -> Result<Self> {
        let vb_b = vb.pp("block");
        let pre_act = SnakeBeta::new(vb_b.pp(0), in_dim)?;
        let upconv = CausalTransConv1d::new(
            vb_b.pp(1),
            in_dim,
            out_dim,
            2 * upsample_rate,
            upsample_rate,
            dtype,
        )?;
        let mut res_units = Vec::with_capacity(3);
        for (j, dilation) in [1usize, 3, 9].into_iter().enumerate() {
            res_units.push(DecoderResidualUnit::new(vb_b.pp(2 + j), out_dim, dilation)?);
        }
        Ok(Self {
            pre_act,
            upconv,
            res_units,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h = self.pre_act.forward(xs)?;
        h = self.upconv.forward(&h)?;
        for ru in &self.res_units {
            h = ru.forward(&h)?;
        }
        Ok(h)
    }
}

struct DecoderResidualUnit {
    act1: SnakeBeta,
    conv1: CausalConv1d,
    act2: SnakeBeta,
    conv2: CausalConv1d,
}

impl DecoderResidualUnit {
    fn new(vb: ShardedVarBuilder, dim: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            act1: SnakeBeta::new(vb.pp("act1"), dim)?,
            conv1: CausalConv1d::new(vb.pp("conv1"), dim, dim, 7, dilation, 1, 1)?,
            act2: SnakeBeta::new(vb.pp("act2"), dim)?,
            conv2: CausalConv1d::new(vb.pp("conv2"), dim, dim, 1, 1, 1, 1)?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let residual = xs;
        let h = self.act1.forward(xs)?;
        let h = self.conv1.forward(&h)?;
        let h = self.act2.forward(&h)?;
        let h = self.conv2.forward(&h)?;
        h + residual
    }
}

/// The full 12.5 Hz neural codec decoder (`Code2Wav`): SplitRVQ -> pre_conv ->
/// causal pre_transformer -> upsample -> conv decoder stack -> 24 kHz waveform.
pub struct CodecDecoder {
    quantizer: SplitResidualVectorQuantizer,
    pre_conv: CausalConv1d,
    pre_transformer: CodecPreTransformer,
    upsample: Vec<(CausalTransConv1d, ConvNeXtBlock)>,
    decoder_in: CausalConv1d,
    decoder_blocks: Vec<DecoderBlock>,
    decoder_act: SnakeBeta,
    decoder_out: CausalConv1d,
    cfg: CodecConfig,
}

impl CodecDecoder {
    pub fn new(cfg: &CodecConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dc = &cfg.decoder_config;
        let dtype = vb.dtype();
        let vb_d = vb.pp("decoder");

        let quantizer = SplitResidualVectorQuantizer::new(vb_d.pp("quantizer"), dc)?;
        let pre_conv = CausalConv1d::new(
            vb_d.pp("pre_conv"),
            dc.codebook_dim,
            dc.latent_dim,
            3,
            1,
            1,
            1,
        )?;
        let pre_transformer = CodecPreTransformer::new(vb_d.pp("pre_transformer"), dc)?;

        let vb_up = vb_d.pp("upsample");
        let mut upsample = Vec::with_capacity(dc.upsampling_ratios.len());
        for (i, &factor) in dc.upsampling_ratios.iter().enumerate() {
            let vb_i = vb_up.pp(i);
            let tconv = CausalTransConv1d::new(
                vb_i.pp(0),
                dc.latent_dim,
                dc.latent_dim,
                factor,
                factor,
                dtype,
            )?;
            let cnx = ConvNeXtBlock::new(vb_i.pp(1), dc.latent_dim)?;
            upsample.push((tconv, cnx));
        }

        let vb_dec = vb_d.pp("decoder");
        let decoder_in =
            CausalConv1d::new(vb_dec.pp(0), dc.latent_dim, dc.decoder_dim, 7, 1, 1, 1)?;
        let mut decoder_blocks = Vec::with_capacity(dc.upsample_rates.len());
        for (i, &rate) in dc.upsample_rates.iter().enumerate() {
            let in_dim = dc.decoder_dim >> i;
            let out_dim = dc.decoder_dim >> (i + 1);
            decoder_blocks.push(DecoderBlock::new(
                vb_dec.pp(i + 1),
                in_dim,
                out_dim,
                rate,
                dtype,
            )?);
        }
        let out_dim = dc.decoder_dim >> dc.upsample_rates.len();
        let tail_idx = dc.upsample_rates.len() + 1;
        let decoder_act = SnakeBeta::new(vb_dec.pp(tail_idx), out_dim)?;
        let decoder_out = CausalConv1d::new(vb_dec.pp(tail_idx + 1), out_dim, 1, 7, 1, 1, 1)?;

        Ok(Self {
            quantizer,
            pre_conv,
            pre_transformer,
            upsample,
            decoder_in,
            decoder_blocks,
            decoder_act,
            decoder_out,
            cfg: cfg.clone(),
        })
    }

    /// `codes`: `(b, num_quantizers, t)` -> PCM `(b, 1, samples)` in f32.
    pub fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let mut h = self.quantizer.decode(codes)?;
        h = self.pre_conv.forward(&h)?;
        h = h.transpose(1, 2)?.contiguous()?;
        h = self.pre_transformer.forward(&h)?;
        h = h.transpose(1, 2)?.contiguous()?;
        for (tconv, cnx) in &self.upsample {
            h = tconv.forward(&h)?;
            h = cnx.forward(&h)?;
        }
        h = self.decoder_in.forward(&h)?;
        for block in &self.decoder_blocks {
            h = block.forward(&h)?;
        }
        h = self.decoder_act.forward(&h)?;
        h = self.decoder_out.forward(&h)?;
        h.clamp(-1f32, 1f32)
    }

    /// Incremental windowed `Code2Wav` decode over `grouped[num_groups][T]`, emitting
    /// crossfaded PCM chunks progressively through `on_chunk(samples, is_final)`.
    pub fn decode_chunked_streaming<F>(
        &self,
        grouped: &[Vec<u32>],
        chunk_frames: usize,
        mut on_chunk: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&[f32], bool) -> Result<()>,
    {
        if grouped.is_empty() || grouped[0].is_empty() {
            return Ok(Vec::new());
        }
        let num_groups = grouped.len();
        let total_frames = grouped[0].len();
        let mut per_frame = Vec::with_capacity(total_frames);
        for t in 0..total_frames {
            per_frame.push((0..num_groups).map(|g| grouped[g][t]).collect::<Vec<_>>());
        }
        let mut streamer = ChunkedCodecStreamer::new(self, chunk_frames);
        let mut full = Vec::with_capacity(total_frames * self.total_upsample());
        let step = chunk_frames.max(1);
        for end in (step..total_frames).step_by(step) {
            streamer.push_frames(&per_frame[..end], false, &mut |pcm, is_final| {
                full.extend_from_slice(pcm);
                on_chunk(pcm, is_final)
            })?;
        }
        streamer.push_frames(&per_frame, true, &mut |pcm, is_final| {
            full.extend_from_slice(pcm);
            on_chunk(pcm, is_final)
        })?;
        Ok(full)
    }

    #[cfg(test)]
    pub fn decode_debug(&self, codes: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let quant = self.quantizer.decode(codes)?;
        let pc = self.pre_conv.forward(&quant)?;
        let pc_t = pc.transpose(1, 2)?.contiguous()?;
        let pt = self.pre_transformer.forward(&pc_t)?;
        let mut h = pt.transpose(1, 2)?.contiguous()?;
        for (tconv, cnx) in &self.upsample {
            h = tconv.forward(&h)?;
            h = cnx.forward(&h)?;
        }
        let up = h.clone();
        h = self.decoder_in.forward(&h)?;
        for block in &self.decoder_blocks {
            h = block.forward(&h)?;
        }
        h = self.decoder_act.forward(&h)?;
        h = self.decoder_out.forward(&h)?;
        let wav = h.clamp(-1f32, 1f32)?;
        Ok((quant, pc_t, pt, up, wav))
    }

    pub fn sample_rate(&self) -> usize {
        self.cfg.output_sample_rate
    }

    pub fn total_upsample(&self) -> usize {
        let dc = &self.cfg.decoder_config;
        dc.upsample_rates.iter().product::<usize>() * dc.upsampling_ratios.iter().product::<usize>()
    }

    pub fn left_context_frames(&self) -> usize {
        self.cfg
            .decoder_config
            .sliding_window
            .unwrap_or(72)
            .clamp(16, 72)
    }
}

/// Stateful incremental `Code2Wav` streamer that maintains sliding causal left context
/// and blends held-back overlap tails across consecutive chunks with raised-cosine smoothing.
pub struct ChunkedCodecStreamer<'a> {
    codec: &'a CodecDecoder,
    chunk_frames: usize,
    left_context_frames: usize,
    overlap_samples: usize,
    emitted_frames: usize,
    held_tail: Vec<f32>,
}

impl<'a> ChunkedCodecStreamer<'a> {
    pub fn new(codec: &'a CodecDecoder, chunk_frames: usize) -> Self {
        let upsample = codec.total_upsample().max(1);
        let left_context_frames = codec.left_context_frames();
        let overlap_samples = (chunk_frames.max(1) * upsample / 4).clamp(1, 128);
        Self {
            codec,
            chunk_frames: chunk_frames.max(1),
            left_context_frames,
            overlap_samples,
            emitted_frames: 0,
            held_tail: Vec::new(),
        }
    }

    /// Push the accumulated frame sequence `[0..total_frames]` (where each entry holds
    /// `num_code_groups` codebook indices). Decodes and emits newly ready PCM chunks
    /// when `total_frames - emitted_frames >= chunk_frames`, or immediately when `flush` is set.
    pub fn push_frames<F>(
        &mut self,
        all_frames: &[Vec<u32>],
        flush: bool,
        on_chunk: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[f32], bool) -> Result<()>,
    {
        let total_frames = all_frames.len();
        let pending = total_frames.saturating_sub(self.emitted_frames);
        if (!flush && pending < self.chunk_frames) || (flush && pending == 0) {
            if flush && !self.held_tail.is_empty() {
                let tail = std::mem::take(&mut self.held_tail);
                on_chunk(&tail, true)?;
            }
            return Ok(());
        }

        let win_start = self.emitted_frames.saturating_sub(self.left_context_frames);
        let win_len = total_frames - win_start;
        let groups = all_frames[0].len();
        let mut flat = Vec::with_capacity(groups * win_len);
        for g in 0..groups {
            for frame in &all_frames[win_start..total_frames] {
                flat.push(frame[g]);
            }
        }
        let device = self.codec.pre_transformer.norm.weight().device();
        let codes = Tensor::from_vec(flat, (1, groups, win_len), device)?;
        let wav = self
            .codec
            .decode(&codes)?
            .i((0, 0))?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;

        let upsample = self.codec.total_upsample();
        let prefix = (self.emitted_frames - win_start) * upsample;
        let overlap = self.held_tail.len().min(prefix);

        let mut chunk_pcm = Vec::with_capacity(overlap + wav.len().saturating_sub(prefix));
        if overlap > 0 {
            let new_overlap = &wav[prefix - overlap..prefix];
            let tail_start = self.held_tail.len() - overlap;
            if tail_start > 0 {
                chunk_pcm.extend_from_slice(&self.held_tail[..tail_start]);
            }
            for i in 0..overlap {
                let w = 0.5
                    * (1.0 - (std::f32::consts::PI * (i as f32 + 0.5) / overlap as f32).cos());
                chunk_pcm.push(
                    ((1.0 - w) * self.held_tail[tail_start + i] + w * new_overlap[i])
                        .clamp(-1.0, 1.0),
                );
            }
            self.held_tail.clear();
        }

        let new_body = &wav[prefix..];
        let holdback = if flush {
            0
        } else {
            self.overlap_samples.min(new_body.len())
        };
        chunk_pcm.extend_from_slice(&new_body[..new_body.len() - holdback]);
        self.held_tail
            .extend_from_slice(&new_body[new_body.len() - holdback..]);
        self.emitted_frames = total_frames;

        if !chunk_pcm.is_empty() || flush {
            on_chunk(&chunk_pcm, flush)?;
        }
        Ok(())
    }
}
