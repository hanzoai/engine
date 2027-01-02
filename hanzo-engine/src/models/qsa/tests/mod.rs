mod boundary;
mod core;
mod cuda_metal_verify;
mod paged;
mod prefill_gpu;
mod sliding_ttt;

pub(super) use super::*;
pub(super) use crate::attention::AttentionMask;
pub(super) use crate::layers::Qwen3VLRotaryEmbedding;
pub(super) use crate::paged_attention::AttentionBackendKind;
pub(super) use crate::pipeline::KvCache;
pub(super) use hanzo_ml::quantized::{gguf_file, GgmlDType, QTensor};
pub(super) use rand::{rngs::StdRng, Rng, SeedableRng};
pub(super) use std::collections::HashMap;

pub(crate) const HIDDEN: usize = 24;
pub(super) const ROT: usize = 8;
pub(super) const THETA: f32 = 1e7;
pub(super) const EPS: f32 = 1e-6;

/// Multiples of `1/steps` in [-1, 1]. With a small `steps` they are bf16-exact and every dot
/// product of them is exact in f32, so the f64 references rank the very same values.
pub(crate) fn grid(rng: &mut StdRng, n: usize, steps: i32) -> Vec<f32> {
    (0..n)
        .map(|_| rng.random_range(-steps..=steps) as f32 / steps as f32)
        .collect()
}

pub(super) fn wide(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

pub(crate) fn f64s(t: &Tensor) -> Result<Vec<f64>> {
    t.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()
}

/// Max error within `tol` of the reference's largest magnitude (at least 1).
pub(crate) fn within(got: &Tensor, want: &[f64], tol: f64, what: &str) -> Result<()> {
    let got = f64s(got)?;
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(1f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(err <= tol * scale, "{what}: error {err} at scale {scale}");
    Ok(())
}

pub(super) fn close(got: &Tensor, want: &[f64], what: &str) -> Result<()> {
    within(got, want, 1e-5, what)
}

/// Each bf16 value is the reference rounded once: within half a bf16 ulp of it, which is
/// `2^(⌊log2 |v|⌋ - 8)` as bf16 keeps 8 significant bits, plus the f32 arithmetic's own error.
/// A second rounding costs up to another half ulp.
pub(super) fn rounded_once(got: &Tensor, want: &[f64], what: &str) -> Result<()> {
    assert_eq!(got.dtype(), DType::BF16, "{what}: dtype");
    let got = f64s(got)?;
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let half = f64::from_bits(w.abs().to_bits() & 0x7ff0_0000_0000_0000) / 256.0;
        assert!(
            (g - w).abs() <= half + 1e-6 * scale,
            "{what}[{i}] = {g}, reference {w}: more than one rounding"
        );
    }
    Ok(())
}

/// `[3, 1, S]` MRoPE position ids with the three planes equal, as for text.
pub(crate) fn planes(pos: &[usize], dev: &Device) -> Result<Tensor> {
    let p: Vec<u32> = pos.iter().map(|&p| p as u32).collect();
    Tensor::from_vec(p.repeat(3), (3, 1, pos.len()), dev)
}

/// Gemma norm weights as the GGUF stores them, f32 `1 + w`: `w` is a bf16 checkpoint value
/// near -0.17, so most `1 + w` need more bits than bf16 keeps.
pub(super) fn folded(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| 1.0 + half::bf16::from_f32(rng.random_range(-0.3..-0.05)).to_f32())
        .collect()
}

pub(super) struct Weights {
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
}

/// A GGUF holding one QSA layer's indexer keys and `blk.3.indexer.*` tensors, projections in
/// BF16 as the real file stores them.
pub(super) fn fixture(path: &std::path::Path, cfg: &Config, rng: &mut StdRng) -> Result<Weights> {
    let w = Weights {
        q: grid(rng, cfg.heads * cfg.dim * HIDDEN, 16),
        k: grid(rng, cfg.dim * HIDDEN, 16),
        q_norm: folded(rng, cfg.dim),
        k_norm: folded(rng, cfg.dim),
    };
    let dev = Device::Cpu;
    let q = QTensor::quantize(
        &Tensor::from_vec(w.q.clone(), (cfg.heads * cfg.dim, HIDDEN), &dev)?,
        GgmlDType::BF16,
    )?;
    let k = QTensor::quantize(
        &Tensor::from_vec(w.k.clone(), (cfg.dim, HIDDEN), &dev)?,
        GgmlDType::BF16,
    )?;
    let qn = QTensor::quantize(
        &Tensor::from_vec(w.q_norm.clone(), cfg.dim, &dev)?,
        GgmlDType::F32,
    )?;
    let kn = QTensor::quantize(
        &Tensor::from_vec(w.k_norm.clone(), cfg.dim, &dev)?,
        GgmlDType::F32,
    )?;
    let tensors = [
        ("blk.3.indexer.q_proj.weight", &q),
        ("blk.3.indexer.k_proj.weight", &k),
        ("blk.3.indexer.q_norm.weight", &qn),
        ("blk.3.indexer.k_norm.weight", &kn),
    ];
    let u32v = |v: usize| gguf_file::Value::U32(v as u32);
    let ratios = gguf_file::Value::Array(
        [0, 0, 0, cfg.ratio as i32]
            .map(gguf_file::Value::I32)
            .to_vec(),
    );
    let arch = gguf_file::Value::String("zen6".to_string());
    let (heads, dim, top_k) = (u32v(cfg.heads), u32v(cfg.dim), u32v(cfg.blocks * cfg.ratio));
    let metadata = [
        ("general.architecture", &arch),
        ("zen6.attention.indexer.head_count", &heads),
        ("zen6.attention.indexer.key_length", &dim),
        ("zen6.attention.indexer.top_k", &top_k),
        ("zen6.attention.compress_ratios", &ratios),
    ];
    let mut file = std::fs::File::create(path).map_err(hanzo_ml::Error::msg)?;
    gguf_file::write(&mut file, &metadata, &tensors)?;
    Ok(w)
}

/// Layer 3's config and indexer, read back from the GGUF at `path`.
pub(super) fn load(path: &std::path::Path) -> Result<(Config, Indexer)> {
    let mut files = [std::fs::File::open(path).map_err(hanzo_ml::Error::msg)?];
    let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
    let mut ct = Content::from_readers(&mut readers)?;
    let cfg = Config::from_gguf(
        &ContentMetadata {
            path_prefix: "zen6",
            metadata: ct.get_metadata(),
        },
        3,
    )?
    .expect("layer 3 has an indexer");
    let indexer = Indexer::from_gguf(&mut ct, "blk.3", cfg, EPS, &Device::Cpu)?;
    Ok((cfg, indexer))
}

/// Paged caches holding rows `[token, heads, dim]` of tokens placed through `table`, NaN in
/// every other slot: the standard `[blocks, heads, dim / x, size, x]` and
/// `[blocks, heads, dim, size]` by the index arithmetic of the engine's `reshape_and_cache`
/// kernels, and FlashInfer's `[blocks, heads, size, dim]` of each.
#[allow(clippy::type_complexity)]
pub(super) fn paged(
    k: &[f32],
    v: &[f32],
    table: &[u32],
    (blocks, heads, dim, size, x): (usize, usize, usize, usize, usize),
) -> Result<((Tensor, Tensor), (Tensor, Tensor))> {
    let n = blocks * heads * dim * size;
    let (mut kc, mut vc) = (vec![f32::NAN; n], vec![f32::NAN; n]);
    let (mut kh, mut vh) = (vec![f32::NAN; n], vec![f32::NAN; n]);
    for t in 0..k.len() / (heads * dim) {
        let (b, o) = (table[t / size] as usize, t % size);
        for h in 0..heads {
            for d in 0..dim {
                let src = (t * heads + h) * dim + d;
                kc[(((b * heads + h) * (dim / x) + d / x) * size + o) * x + d % x] = k[src];
                vc[((b * heads + h) * dim + d) * size + o] = v[src];
                kh[((b * heads + h) * size + o) * dim + d] = k[src];
                vh[((b * heads + h) * size + o) * dim + d] = v[src];
            }
        }
    }
    let dev = Device::Cpu;
    Ok((
        (
            Tensor::from_vec(kc, (blocks, heads, dim / x, size, x), &dev)?,
            Tensor::from_vec(vc, (blocks, heads, dim, size), &dev)?,
        ),
        (
            Tensor::from_vec(kh, (blocks, heads, size, dim), &dev)?,
            Tensor::from_vec(vh, (blocks, heads, size, dim), &dev)?,
        ),
    ))
}

/// The layer shape: 4 query heads over 2 K/V heads of 16, 8 of them rotary, and an indexer of
/// 2 heads of 16 keeping 2 groups of 4, a width of 11 tokens.
pub(crate) const LAYER: (usize, usize, usize) = (4, 2, 16);
pub(crate) const LAYER_QSA: Config = Config {
    heads: 2,
    dim: 16,
    ratio: 4,
    blocks: 2,
};

/// The layer [`layer`] builds.
pub(crate) type Layer = (GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding);

/// One attention block `blk.3` with its indexer, eager, and the rotary it shares with it.
pub(crate) fn layer(dir: &std::path::Path) -> Result<Layer> {
    use crate::models::quantized_qwen3_5_moe::PropsGGUF;
    let (heads, kv_heads, hd) = LAYER;
    let path = dir.join("layer.gguf");
    let mut rng = StdRng::seed_from_u64(0x7173_6107);
    fixture(&path, &LAYER_QSA, &mut rng)?;
    let mut tensors = Vec::new();
    for (name, shape) in [
        ("attn_q", vec![2 * heads * hd, HIDDEN]),
        ("attn_k", vec![kv_heads * hd, HIDDEN]),
        ("attn_v", vec![kv_heads * hd, HIDDEN]),
        ("attn_output", vec![HIDDEN, heads * hd]),
        ("attn_q_norm", vec![hd]),
        ("attn_k_norm", vec![hd]),
    ] {
        let n: usize = shape.iter().product();
        let shift = if shape.len() == 1 { 1.0 } else { 0.0 };
        let data: Vec<f32> = (0..n)
            .map(|_| shift + rng.random_range(-0.4f32..0.4))
            .collect();
        let t = QTensor::quantize(
            &Tensor::from_vec(data, shape, &Device::Cpu)?,
            GgmlDType::F32,
        )?;
        tensors.push((format!("blk.3.{name}.weight"), t));
    }
    // The indexer's file, with the attention tensors added.
    let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
    let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
    let mut ct = Content::from_readers(&mut readers)?;
    for name in ["q_proj", "k_proj", "q_norm", "k_norm"] {
        let name = format!("blk.3.indexer.{name}.weight");
        let t = ct.tensor(&name, &Device::Cpu)?;
        tensors.push((name, t));
    }
    let metadata: Vec<(String, gguf_file::Value)> = ct
        .get_metadata()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let full = dir.join("full.gguf");
    let mut file = std::fs::File::create(&full).map_err(hanzo_ml::Error::msg)?;
    gguf_file::write(
        &mut file,
        &metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect::<Vec<_>>(),
        &tensors
            .iter()
            .map(|(n, t)| (n.as_str(), t))
            .collect::<Vec<_>>(),
    )?;
    let mut files = [std::fs::File::open(&full).map_err(hanzo_ml::Error::msg)?];
    let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
    let mut ct = Content::from_readers(&mut readers)?;
    let props = PropsGGUF {
        head_count: heads,
        head_count_kv: kv_heads,
        block_count: 4,
        embedding_length: HIDDEN,
        rms_norm_eps: EPS,
        max_seq_len: 64,
        rope_freq_base: THETA,
        head_dim: hd,
        rot_dim: ROT,
        mrope_section: vec![2, 1, 1],
        full_attention_interval: 4,
        conv_kernel: 4,
        head_k_dim: 4,
        head_v_dim: 4,
        num_k_heads: 1,
        num_v_heads: 1,
        num_experts: None,
        num_experts_per_tok: 0,
        moe_intermediate_size: 0,
        is_moe: false,
        nextn_predict_layers: 0,
        shared_global_kv: None,
    };
    let dev = Device::Cpu;
    let rotary = Qwen3VLRotaryEmbedding::new(THETA, ROT, &dev, vec![2, 1, 1])?;
    let attn = GatedFullAttention::load(
        &mut ct,
        "blk.3",
        &props,
        Arc::new(rotary.clone()),
        None,
        &dev,
        DType::F32,
    )?
    .qsa();
    let indexer = Indexer::from_gguf(&mut ct, "blk.3", LAYER_QSA, EPS, &dev)?;
    Ok((attn, indexer, rotary))
}

/// `u` through the layer in chunks of `chunks` tokens on fresh eager caches, the way the
/// model feeds it: its causal mask for a prompt chunk, none for a single token.
pub(super) fn run(
    (attn, indexer, rotary): &(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding),
    u: &Tensor,
    chunks: &[usize],
    qsa: bool,
) -> Result<Tensor> {
    let dev = Device::Cpu;
    let (mut kv, mut index) = (
        KvCache::new_normal(2, 4096, 16),
        KvCache::new_normal(2, 4096, 16),
    );
    let (mut a, mut out) = (0, Vec::new());
    for &n in chunks {
        let pos: Vec<usize> = (a..a + n).collect();
        let cos_sin = rotary.compute_cos_sin(&planes(&pos, &dev)?, DType::F32)?;
        let mask = if n == 1 {
            AttentionMask::None
        } else {
            let m: Vec<f32> = (0..n)
                .flat_map(|i| {
                    (0..a + n).map(move |t| if t <= a + i { 0.0 } else { f32::NEG_INFINITY })
                })
                .collect();
            AttentionMask::Custom(Tensor::from_vec(m, (n, a + n), &dev)?)
        };
        let x = u.narrow(1, a, n)?;
        out.push(if qsa {
            let batch = Batch::new(indexer.cfg, &[a], n, None, &dev)?;
            let store = Store {
                kv: &mut kv,
                index: &mut index,
                paged: None,
                keep: None,
            };
            forward(attn, indexer, &x, &mask, &cos_sin, &batch, store)?
        } else {
            attn.forward(&x, &mask, &cos_sin, &mut kv, None)?
        });
        a += n;
    }
    Tensor::cat(&out, 1)
}

/// Helper: build a real `(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)` with custom
/// `max_seq_len`, `qsa_cfg`, and optional deterministic orthogonal projections for needle/sink
/// experiments.
pub(super) fn build_sliding_layer(
    dir: &std::path::Path,
    max_seq_len: usize,
    qsa_cfg: Config,
    structured_weights: bool,
) -> Result<(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)> {
    use crate::models::quantized_qwen3_5_moe::PropsGGUF;
    let heads = 4usize;
    let kv_heads = 2usize;
    let hd = 16usize;
    let hidden = HIDDEN;
    let rot_dim = ROT; // 8 of 16 rotated -> 8 unrotated semantic channels (matches Zen 7 partial RoPE)
    let mut rng = StdRng::seed_from_u64(0x7173_7377);
    let mut tensors = Vec::new();

    let make_mat = |rows: usize, cols: usize, rng: &mut StdRng, ident: bool| -> Vec<f32> {
        if ident {
            let mut m = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let c = r % cols;
                m[r * cols + c] = 1.0;
            }
            m
        } else {
            (0..rows * cols)
                .map(|_| rng.random_range(-0.35f32..0.35))
                .collect()
        }
    };

    // Main attention weights: if `structured_weights`, make q/k/v map hidden channels directly
    // into head channels (with gate = +2.0 so sigmoid(gate) ~ 0.88) so needle/sink subspaces
    // are cleanly separable without artificial weight hacks.
    let mut q_data = make_mat(2 * heads * hd, hidden, &mut rng, false);
    let mut k_data = make_mat(kv_heads * hd, hidden, &mut rng, false);
    let mut v_data = make_mat(kv_heads * hd, hidden, &mut rng, false);
    let mut o_data = make_mat(hidden, heads * hd, &mut rng, false);
    let mut iq_data = make_mat(qsa_cfg.heads * qsa_cfg.dim, hidden, &mut rng, false);
    let mut ik_data = make_mat(qsa_cfg.dim, hidden, &mut rng, false);
    let qn_data = if structured_weights {
        vec![2.0f32; hd]
    } else {
        folded(&mut rng, hd)
    };
    let kn_data = if structured_weights {
        vec![1.0f32; hd]
    } else {
        folded(&mut rng, hd)
    };
    let iqn_data = if structured_weights {
        vec![1.0f32; qsa_cfg.dim]
    } else {
        folded(&mut rng, qsa_cfg.dim)
    };
    let ikn_data = if structured_weights {
        vec![1.0f32; qsa_cfg.dim]
    } else {
        folded(&mut rng, qsa_cfg.dim)
    };

    if structured_weights {
        q_data.fill(0.0);
        k_data.fill(0.0);
        v_data.fill(0.0);
        o_data.fill(0.0);
        iq_data.fill(0.0);
        ik_data.fill(0.0);
        // Map hidden[0..hd] -> each head's Q, K, V, and gate channel 0 -> +1.0.
        for h in 0..heads {
            for d in 0..hd {
                let q_row = h * (2 * hd) + d;
                q_data[q_row * hidden + (d % hidden)] = 1.0;
                let gate_row = h * (2 * hd) + hd + d;
                q_data[gate_row * hidden + (d % hidden)] = 0.5;
            }
        }
        for h in 0..kv_heads {
            for d in 0..hd {
                k_data[(h * hd + d) * hidden + (d % hidden)] = 1.0;
                v_data[(h * hd + d) * hidden + (d % hidden)] = 1.0;
            }
        }
        for out_i in 0..hidden {
            let col = out_i % (heads * hd);
            o_data[out_i * (heads * hd) + col] = 1.0;
        }
        for h in 0..qsa_cfg.heads {
            for d in 0..qsa_cfg.dim {
                iq_data[(h * qsa_cfg.dim + d) * hidden + (d % hidden)] = 1.0;
            }
        }
        for d in 0..qsa_cfg.dim {
            ik_data[d * hidden + (d % hidden)] = 1.0;
        }
    }

    let dev = Device::Cpu;
    let qtz = |data: Vec<f32>, shape: &[usize]| -> Result<QTensor> {
        QTensor::quantize(&Tensor::from_vec(data, shape, &dev)?, GgmlDType::F32)
    };
    tensors.push((
        "blk.3.attn_q.weight",
        qtz(q_data, &[2 * heads * hd, hidden])?,
    ));
    tensors.push((
        "blk.3.attn_k.weight",
        qtz(k_data, &[kv_heads * hd, hidden])?,
    ));
    tensors.push((
        "blk.3.attn_v.weight",
        qtz(v_data, &[kv_heads * hd, hidden])?,
    ));
    tensors.push((
        "blk.3.attn_output.weight",
        qtz(o_data, &[hidden, heads * hd])?,
    ));
    tensors.push(("blk.3.attn_q_norm.weight", qtz(qn_data, &[hd])?));
    tensors.push(("blk.3.attn_k_norm.weight", qtz(kn_data, &[hd])?));
    tensors.push((
        "blk.3.indexer.q_proj.weight",
        qtz(iq_data, &[qsa_cfg.heads * qsa_cfg.dim, hidden])?,
    ));
    tensors.push((
        "blk.3.indexer.k_proj.weight",
        qtz(ik_data, &[qsa_cfg.dim, hidden])?,
    ));
    tensors.push((
        "blk.3.indexer.q_norm.weight",
        qtz(iqn_data, &[qsa_cfg.dim])?,
    ));
    tensors.push((
        "blk.3.indexer.k_norm.weight",
        qtz(ikn_data, &[qsa_cfg.dim])?,
    ));

    let u32v = |v: usize| gguf_file::Value::U32(v as u32);
    let ratios = gguf_file::Value::Array(
        [0, 0, 0, qsa_cfg.ratio as i32]
            .map(gguf_file::Value::I32)
            .to_vec(),
    );
    let arch = gguf_file::Value::String("zen6".to_string());
    let (ih, id, itk) = (
        u32v(qsa_cfg.heads),
        u32v(qsa_cfg.dim),
        u32v(qsa_cfg.blocks * qsa_cfg.ratio),
    );
    let metadata = [
        ("general.architecture", &arch),
        ("zen6.attention.indexer.head_count", &ih),
        ("zen6.attention.indexer.key_length", &id),
        ("zen6.attention.indexer.top_k", &itk),
        ("zen6.attention.compress_ratios", &ratios),
    ];
    let path = dir.join(format!("sliding_{structured_weights}_{max_seq_len}.gguf"));
    let mut file = std::fs::File::create(&path).map_err(hanzo_ml::Error::msg)?;
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (*n, t)).collect();
    gguf_file::write(&mut file, &metadata, &tensor_refs)?;

    let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
    let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
    let mut ct = Content::from_readers(&mut readers)?;
    let props = PropsGGUF {
        head_count: heads,
        head_count_kv: kv_heads,
        block_count: 4,
        embedding_length: hidden,
        rms_norm_eps: EPS,
        max_seq_len,
        rope_freq_base: THETA,
        head_dim: hd,
        rot_dim,
        mrope_section: vec![2, 1, 1],
        full_attention_interval: 4,
        conv_kernel: 4,
        head_k_dim: 4,
        head_v_dim: 4,
        num_k_heads: 1,
        num_v_heads: 1,
        num_experts: None,
        num_experts_per_tok: 0,
        moe_intermediate_size: 0,
        is_moe: false,
        nextn_predict_layers: 0,
        shared_global_kv: None,
    };
    let rotary = Qwen3VLRotaryEmbedding::new(THETA, rot_dim, &dev, vec![2, 1, 1])?;
    let attn = GatedFullAttention::load(
        &mut ct,
        "blk.3",
        &props,
        Arc::new(rotary.clone()),
        None,
        &dev,
        DType::F32,
    )?
    .qsa();
    let indexer = Indexer::from_gguf(&mut ct, "blk.3", qsa_cfg, EPS, &dev)?;
    Ok((attn, indexer, rotary))
}
