use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use hanzo_ml::quantized::gguf_file;
use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::Linear;
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;

use super::config::DFlash2Config;
use super::gguf::dflash_varbuilder;
use super::layers::{BlockConv, CandidateSelector, DFlash2Layer};
use super::model::{block_mask, context_range, Qwen3DFlash2};
use super::proposer::DFlash2Proposer;
use crate::layers::{RmsNorm, RotaryEmbedding};
use crate::sequence::test_sequence;
use crate::speculative::{
    SpeculativeKvCache, SpeculativeProposeBatchCtx, SpeculativeProposer, SpeculativeSharedHeads,
};

const CKPT_DIR: &str = "/home/z/work/zen/hf/dflash/Qwen3.8-27B-DFlash2";

/// Checkpoint override (env `DFLASH_CKPT`) so the load tests can point at ANY
/// DFlash 2 checkpoint.
fn ckpt_dir() -> String {
    std::env::var("DFLASH_CKPT").unwrap_or_else(|_| CKPT_DIR.to_string())
}

/// Build a `BlockConv` straight from tensors: the conv is pure arithmetic, so it
/// is testable without a checkpoint.
fn conv(base: Vec<f32>, hidden: usize, kernel: usize, group_size: usize) -> Result<BlockConv> {
    let dev = Device::Cpu;
    let groups = hidden / group_size;
    Ok(BlockConv {
        base_kernel: Tensor::from_vec(base, (2, kernel, hidden), &dev)?,
        // Zero projection ⇒ no per-slot correction, so only `base_kernel` acts.
        kernel_projection: Linear::new(
            Tensor::zeros((2 * kernel * groups, hidden), DType::F32, &dev)?,
            None,
        ),
        kernel_size: kernel,
        group_size,
        groups,
    })
}

/// The published init — unit self-tap, zero predecessor tap, zero correction —
/// makes the conv the identity, which is what lets a fresh DFlash 2 start out
/// numerically equal to plain DFlash.
#[test]
fn dflash_conv_identity_is_passthrough() -> Result<()> {
    let dev = Device::Cpu;
    let (hidden, kernel, group_size, slots) = (4usize, 2usize, 2usize, 3usize);
    let mut base = vec![0f32; 2 * kernel * hidden];
    for half in 0..2 {
        for c in 0..hidden {
            base[half * kernel * hidden + c] = 1.0; // tap 0 == self
        }
    }
    let c = conv(base, hidden, kernel, group_size)?;
    let x = Tensor::from_vec(
        (0..(slots * hidden)).map(|v| v as f32).collect::<Vec<_>>(),
        (slots, hidden),
        &dev,
    )?;
    let (pre, taps) = c.prepare(&x)?;
    assert_eq!(pre.to_vec2::<f32>()?, x.to_vec2::<f32>()?);
    assert_eq!(c.finish(&x, &taps)?.to_vec2::<f32>()?, x.to_vec2::<f32>()?);
    Ok(())
}

/// The predecessor tap reads slot `t-1` of the SAME block; slot 0 reads zero.
/// That boundary is what keeps one block's draft independent of the last.
#[test]
fn dflash_conv_predecessor_tap_stops_at_the_block_start() -> Result<()> {
    let dev = Device::Cpu;
    let (hidden, kernel, group_size, slots) = (4usize, 2usize, 2usize, 3usize);
    let mut base = vec![0f32; 2 * kernel * hidden];
    for half in 0..2 {
        for c in 0..hidden {
            base[half * kernel * hidden + hidden + c] = 1.0; // tap 1 == predecessor
        }
    }
    let c = conv(base, hidden, kernel, group_size)?;
    let x = Tensor::from_vec(
        (0..(slots * hidden))
            .map(|v| (v + 1) as f32)
            .collect::<Vec<_>>(),
        (slots, hidden),
        &dev,
    )?;
    let (out, _) = c.prepare(&x)?;
    let out = out.to_vec2::<f32>()?;
    let src = x.to_vec2::<f32>()?;
    assert_eq!(out[0], vec![0f32; hidden], "slot 0 must read zero padding");
    assert_eq!(out[1], src[0]);
    assert_eq!(out[2], src[1]);
    Ok(())
}

/// The selector overrides a per-slot argmax when the pairwise term says the
/// neighbours disagree — the whole point of walking a path instead of taking
/// each slot's top-1 independently.
#[test]
fn dflash_selector_walk_follows_the_pairwise_score() -> Result<()> {
    let dev = Device::Cpu;
    let (vocab, rank, hidden, slots) = (6usize, 2usize, 2usize, 1usize);

    // Gate = predecessor_codebook[prev] * hidden_projection(h). Identity
    // projection and a unit predecessor row make the gate the anchor's row.
    let mut predecessor = vec![0f32; vocab * rank];
    predecessor[3 * rank] = 1.0; // anchor token 3 -> [1, 0]
    let mut successor = vec![0f32; vocab * rank];
    successor[5 * rank] = 10.0; // token 5 scores +10 after token 3
    let selector = CandidateSelector {
        // 0.5 over a 2-wide all-ones hidden makes H(h) = [1, 1], so the gate is
        // exactly the predecessor's codebook row and the arithmetic stays legible.
        hidden_projection: Linear::new(Tensor::full(0.5f32, (rank, hidden), &dev)?, None),
        predecessor_codebook: Tensor::from_vec(predecessor, (vocab, rank), &dev)?,
        successor_codebook: Tensor::from_vec(successor, (vocab, rank), &dev)?,
        top_k: 3,
    };

    let hidden_t = Tensor::ones((slots, hidden), DType::F32, &dev)?;
    // Token 4 is the unary argmax; token 5 trails it but wins on the pair score.
    let mut logits = vec![0f32; slots * vocab];
    logits[4] = 2.0;
    logits[5] = 1.0;
    logits[1] = 0.5;
    let logits = Tensor::from_vec(logits, (slots, vocab), &dev)?;

    let (tokens, rows) = selector.walk(&hidden_t, &logits, 3, 0.0)?;
    assert_eq!(tokens, vec![5]);

    // The returned row is the proposal distribution: scores on the candidates,
    // -inf everywhere else, so softmax is exactly what the walk drew from.
    let row = rows.to_vec2::<f32>()?[0].clone();
    assert!((row[5] - 11.0).abs() < 1e-5, "row[5] = {}", row[5]);
    assert!((row[4] - 2.0).abs() < 1e-5, "row[4] = {}", row[4]);
    assert!(row[0].is_infinite() && row[0].is_sign_negative());
    assert!(row[2].is_infinite() && row[2].is_sign_negative());
    Ok(())
}

/// With a zero successor codebook every score collapses to the draft's own
/// logit, so the walk degenerates to per-slot argmax — the published init.
#[test]
fn dflash_selector_zero_codebook_is_plain_argmax() -> Result<()> {
    let dev = Device::Cpu;
    let (vocab, rank, hidden, slots) = (5usize, 2usize, 2usize, 2usize);
    let selector = CandidateSelector {
        hidden_projection: Linear::new(Tensor::ones((rank, hidden), DType::F32, &dev)?, None),
        predecessor_codebook: Tensor::ones((vocab, rank), DType::F32, &dev)?,
        successor_codebook: Tensor::zeros((vocab, rank), DType::F32, &dev)?,
        top_k: 2,
    };
    let hidden_t = Tensor::ones((slots, hidden), DType::F32, &dev)?;
    let mut logits = vec![0f32; slots * vocab];
    logits[2] = 5.0; // slot 0 -> token 2
    logits[vocab + 4] = 5.0; // slot 1 -> token 4
    let logits = Tensor::from_vec(logits, (slots, vocab), &dev)?;
    let (tokens, _) = selector.walk(&hidden_t, &logits, 0, 0.0)?;
    assert_eq!(tokens, vec![2, 4]);
    Ok(())
}

/// `layer_window` must honour BOTH switches: a window only applies to a
/// `sliding_attention` layer of a config that turned sliding on.
#[test]
fn dflash_layer_window_needs_both_switches() -> Result<()> {
    let mut cfg: DFlash2Config = serde_json::from_str(
        r#"{
          "vocab_size": 8, "hidden_size": 4, "intermediate_size": 8,
          "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
          "head_dim": 2, "rms_norm_eps": 1e-6, "max_position_embeddings": 16,
          "rope_parameters": {"rope_theta": 10000.0},
          "dflash_config": {"block_size": 4, "conv_group_size": 2, "conv_kernel_size": 2,
            "mask_token_id": 7, "selector_rank": 2, "selector_top_k": 2,
            "target_layer_ids": [0, 1]},
          "sliding_window": 32, "use_sliding_window": true,
          "layer_types": ["sliding_attention", "full_attention"]
        }"#,
    )
    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
    assert_eq!(cfg.layer_window(0), Some(32));
    assert_eq!(cfg.layer_window(1), None);
    assert_eq!(cfg.layer_window(9), None);
    cfg.use_sliding_window = false;
    assert_eq!(cfg.layer_window(0), None);
    assert_eq!(cfg.draft_len(), 3);
    assert_eq!(cfg.num_fused_layers(), 2);
    Ok(())
}

/// Dropping context rows older than the window must be lossless, and no more than
/// lossless: every dropped column is `-inf` for every slot, the kept columns read exactly
/// as they do in the unsliced mask, and the oldest kept region still holds a visible key —
/// so a bound off by one in either direction fails here.
#[test]
fn dflash_window_slice_drops_only_invisible_context() -> Result<()> {
    let dev = Device::Cpu;
    let (bs, w) = (8usize, 16usize);
    for anchor_pos in [w - 1, w, w + 1, 100, 1000] {
        let ctx_len = anchor_pos;
        let ctx_start = ctx_len.saturating_sub(w);
        let full =
            block_mask(0, ctx_len, bs, anchor_pos, Some(w), &dev, DType::F32)?.to_vec2::<f32>()?;
        let sliced = block_mask(
            ctx_start,
            ctx_len - ctx_start,
            bs,
            anchor_pos,
            Some(w),
            &dev,
            DType::F32,
        )?
        .to_vec2::<f32>()?;
        for (slot, (full_row, sliced_row)) in full.iter().zip(&sliced).enumerate() {
            assert!(
                full_row[..ctx_start]
                    .iter()
                    .all(|v| *v == f32::NEG_INFINITY),
                "anchor {anchor_pos} slot {slot}: a dropped row was visible"
            );
            assert_eq!(
                &full_row[ctx_start..],
                &sliced_row[..],
                "anchor {anchor_pos} slot {slot}: slicing changed what is visible"
            );
        }
        if ctx_start > 0 {
            // Slot 0 reaches furthest back; its oldest visible key must sit in the kept
            // region's first two columns, or the slice keeps more than the window needs.
            assert!(
                sliced[0][..2].iter().any(|v| *v == 0.0),
                "anchor {anchor_pos}: the slice keeps rows no slot can see"
            );
        }
    }
    Ok(())
}

/// A capture that keeps only `reach + block` positions must hand the draft the very rows the
/// whole prefix would, at every anchor a verify can land on. A capture that starts later
/// than the reach shortens the context and nothing else.
#[test]
fn dflash_context_range_is_the_same_from_a_bounded_window() {
    let (reach, block) = (16usize, 8usize);
    let retain = reach + block;
    for verified_to in [retain, retain + 1, 100, 1000] {
        // After a verify the capture holds the newest `retain` rows ending at `verified_to`;
        // the next anchor sits anywhere in the block that verify covered.
        let bounded = verified_to - retain..verified_to;
        for anchor_pos in verified_to + 1 - block..=verified_to {
            assert_eq!(
                context_range(Some(reach), bounded.clone(), anchor_pos),
                context_range(Some(reach), 0..verified_to, anchor_pos),
                "verified_to {verified_to} anchor {anchor_pos}"
            );
        }
    }
    assert_eq!(context_range(Some(reach), 0..10, 10), 0..10);
    assert_eq!(context_range(Some(reach), 95..100, 100), 95..100);
    assert_eq!(context_range(None, 0..100, 60), 0..60);
    assert_eq!(context_range(None, 40..100, 60), 40..60);
}

/// End-to-end over the real checkpoint IF present (skips gracefully otherwise):
/// fused target hiddens + an anchor -> `block_size - 1` in-vocab tokens whose
/// proposal rows are `[block_size - 1, vocab]`. No GPU, no model download — the
/// target's embedding and head are stubbed with deterministic tensors.
#[test]
fn dflash_load_and_draft_block() -> Result<()> {
    let dir_s = ckpt_dir();
    let dir = std::path::Path::new(&dir_s);
    let weights = dir.join("model.safetensors");
    if !weights.exists() {
        eprintln!("skipping: checkpoint not found at {}", weights.display());
        return Ok(());
    }

    let dev = Device::Cpu;
    let cfg = DFlash2Config::from_json_file(dir.join("config.json"))?;
    let block = cfg.block_size();
    let draft_len = cfg.draft_len();
    let n_fused = cfg.num_fused_layers();
    let h = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let vb = dflash_varbuilder(&weights, DType::F32, &dev)?;
    let model = Qwen3DFlash2::load(cfg, vb)?;

    // Stand in for the target's embedding table and head.
    let table = Tensor::randn(0f32, 0.02f32, (vocab, h), &dev)?;
    let head_w = Tensor::randn(0f32, 0.02f32, (vocab, h), &dev)?;
    let embed = |ids: &Tensor| -> Result<Tensor> {
        let flat = ids.flatten_all()?;
        let rows = table.index_select(&flat, 0)?;
        rows.reshape((ids.dim(0)?, ids.dim(1)?, h))
    };
    let lm_head = |hidden: &Tensor| -> Result<Tensor> { hidden.matmul(&head_w.t()?.contiguous()?) };

    let ctx_len = 12usize;
    let mut hiddens = Vec::with_capacity(n_fused);
    for _ in 0..n_fused {
        hiddens.push(Tensor::randn(0f32, 1f32, (ctx_len, h), &dev)?);
    }

    let hiddens = crate::speculative::HiddenWindow::new(0, hiddens)?;
    let (tokens, logits) = model.draft_block(&hiddens, 12345, ctx_len, &embed, &lm_head, 0.0)?;
    assert_eq!(tokens.dims(), &[draft_len]);
    assert_eq!(logits.dims(), &[draft_len, vocab]);
    assert_eq!(draft_len, block - 1);

    let toks = tokens.to_vec1::<u32>()?;
    assert!(
        toks.iter().all(|&t| (t as usize) < vocab),
        "draft token out of vocab range"
    );
    // Every row must carry at least one finite score — an all-`-inf` row would
    // mean the walk proposed from an empty candidate set.
    for row in logits.to_vec2::<f32>()? {
        assert!(row.iter().any(|v| v.is_finite()));
    }
    eprintln!("dflash draft tokens = {toks:?}");
    Ok(())
}

#[test]
fn dflash_gguf_metadata_and_synthetic_load() -> Result<()> {
    use hanzo_ml::quantized::{GgmlDType, QTensor};
    use std::io::Cursor;

    let dev = Device::Cpu;
    let (vocab, h, inter, heads, kv_heads, hd) =
        (16usize, 32usize, 64usize, 4usize, 2usize, 8usize);
    let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
    let (layers_n, block_size, kernel, group_size, rank, top_k) =
        (2usize, 4usize, 2usize, 2usize, 32usize, 4usize);
    let groups = h / group_size;
    let target_layers_1based = [2u32, 6u32, 10u32];
    let fused = target_layers_1based.len();

    let kv_owned: Vec<(&str, gguf_file::Value)> = vec![
        (
            "general.architecture",
            gguf_file::Value::String("dflash".into()),
        ),
        ("dflash.block_count", gguf_file::Value::U32(layers_n as u32)),
        ("dflash.context_length", gguf_file::Value::U32(64)),
        ("dflash.embedding_length", gguf_file::Value::U32(h as u32)),
        (
            "dflash.feed_forward_length",
            gguf_file::Value::U32(inter as u32),
        ),
        (
            "dflash.attention.head_count",
            gguf_file::Value::U32(heads as u32),
        ),
        (
            "dflash.attention.head_count_kv",
            gguf_file::Value::U32(kv_heads as u32),
        ),
        (
            "dflash.attention.key_length",
            gguf_file::Value::U32(hd as u32),
        ),
        (
            "dflash.attention.layer_norm_rms_epsilon",
            gguf_file::Value::F32(1e-6),
        ),
        ("dflash.rope.freq_base", gguf_file::Value::F32(10_000_000.0)),
        (
            "dflash.rope.scaling.type",
            gguf_file::Value::String("yarn".into()),
        ),
        ("dflash.rope.scaling.factor", gguf_file::Value::F32(4.0)),
        (
            "dflash.rope.scaling.original_context_length",
            gguf_file::Value::U32(16),
        ),
        (
            "dflash.block_size",
            gguf_file::Value::U32(block_size as u32),
        ),
        (
            "dflash.conv_kernel_size",
            gguf_file::Value::U32(kernel as u32),
        ),
        (
            "dflash.conv_group_size",
            gguf_file::Value::U32(group_size as u32),
        ),
        ("dflash.selector_rank", gguf_file::Value::U32(rank as u32)),
        ("dflash.selector_top_k", gguf_file::Value::U32(top_k as u32)),
        (
            "dflash.target_layers",
            gguf_file::Value::Array(
                target_layers_1based
                    .iter()
                    .map(|&v| gguf_file::Value::U32(v))
                    .collect(),
            ),
        ),
        ("dflash.attention.sliding_window", gguf_file::Value::U32(32)),
        (
            "dflash.attention.sliding_window_pattern",
            gguf_file::Value::Array(vec![
                gguf_file::Value::Bool(true),
                gguf_file::Value::Bool(false),
            ]),
        ),
        ("tokenizer.ggml.mask_token_id", gguf_file::Value::U32(7)),
    ];

    let mut tensors_owned: Vec<(String, QTensor)> = Vec::new();
    let mut push_t = |name: &str, shape: &[usize], quant: bool| -> Result<()> {
        let len: usize = shape.iter().product();
        let t = Tensor::full(0.05f32, len, &dev)?.reshape(shape)?;
        let dt = if quant {
            GgmlDType::Q8_0
        } else {
            GgmlDType::F32
        };
        tensors_owned.push((name.to_string(), QTensor::quantize(&t, dt)?));
        Ok(())
    };
    push_t("fc.weight", &[h, fused * h], true)?;
    push_t("enc.output_norm.weight", &[h], false)?;
    push_t("output_norm.weight", &[h], false)?;
    push_t("selector_hidden.weight", &[rank, h], true)?;
    push_t("selector_predecessor.weight", &[vocab, rank], true)?;
    push_t("selector_successor.weight", &[vocab, rank], true)?;
    for i in 0..layers_n {
        let p = format!("blk.{i}");
        push_t(&format!("{p}.attn_norm.weight"), &[h], false)?;
        push_t(&format!("{p}.ffn_norm.weight"), &[h], false)?;
        push_t(&format!("{p}.attn_q.weight"), &[q_dim, h], true)?;
        push_t(&format!("{p}.attn_k.weight"), &[kv_dim, h], true)?;
        push_t(&format!("{p}.attn_v.weight"), &[kv_dim, h], true)?;
        push_t(&format!("{p}.attn_output.weight"), &[h, q_dim], true)?;
        push_t(&format!("{p}.attn_q_norm.weight"), &[hd], false)?;
        push_t(&format!("{p}.attn_k_norm.weight"), &[hd], false)?;
        push_t(&format!("{p}.attn_conv_base"), &[2, kernel, h], false)?;
        push_t(
            &format!("{p}.attn_conv_proj.weight"),
            &[2 * kernel * groups, h],
            true,
        )?;
        push_t(&format!("{p}.ffn_conv_base"), &[2, kernel, h], false)?;
        push_t(
            &format!("{p}.ffn_conv_proj.weight"),
            &[2 * kernel * groups, h],
            true,
        )?;
        push_t(&format!("{p}.ffn_gate.weight"), &[inter, h], true)?;
        push_t(&format!("{p}.ffn_up.weight"), &[inter, h], true)?;
        push_t(&format!("{p}.ffn_down.weight"), &[h, inter], true)?;
    }

    let kv_refs: Vec<(&str, &gguf_file::Value)> = kv_owned.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> =
        tensors_owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &kv_refs, &tensor_refs)?;

    let mut reader = Cursor::new(buf.into_inner());
    let model = Qwen3DFlash2::load_gguf(&mut reader, 3, &dev, DType::F32)?;
    assert_eq!(model.config().dflash_config.target_layer_ids, vec![1, 5, 9]);
    assert_eq!(model.config().dflash_config.mask_token_id, 7);
    assert_eq!(model.config().block_size(), 3);
    assert_eq!(model.config().draft_len(), 2);
    assert_eq!(model.config().layer_window(0), Some(32));
    assert_eq!(model.config().layer_window(1), None);
    assert!(model.config().yarn()?.is_some());

    let embed_w = Tensor::randn(0f32, 0.1f32, (vocab, h), &dev)?;
    let head_w = Tensor::randn(0f32, 0.1f32, (vocab, h), &dev)?;
    let embed = |ids: &Tensor| -> Result<Tensor> {
        let flat = ids.flatten_all()?;
        embed_w
            .index_select(&flat, 0)?
            .reshape((ids.dim(0)?, ids.dim(1)?, h))
    };
    let lm_head = |hidden: &Tensor| -> Result<Tensor> { hidden.matmul(&head_w.t()?.contiguous()?) };
    let hiddens = (0..fused)
        .map(|_| Tensor::randn(0f32, 1f32, (6, h), &dev))
        .collect::<Result<Vec<_>>>()?;
    let window = crate::speculative::HiddenWindow::new(0, hiddens)?;
    let (tokens, logits) = model.draft_block(&window, 2, 6, &embed, &lm_head, 0.0)?;
    assert_eq!(tokens.dims(), &[2]);
    assert_eq!(logits.dims(), &[2, vocab]);
    for row in logits.to_vec2::<f32>()? {
        assert!(row.iter().any(|v| v.is_finite()));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_dflash_selector_and_gqa_attention_parity() -> Result<()> {
    let cuda_dev = Device::new_cuda(0)?;
    let cpu_dev = Device::Cpu;
    let (vocab, rank, hidden, slots, top_k) = (128usize, 8usize, 16usize, 4usize, 6usize);

    let proj_w = Tensor::randn(0f32, 0.2f32, (rank, hidden), &cpu_dev)?;
    let pred_cb = Tensor::randn(0f32, 0.2f32, (vocab, rank), &cpu_dev)?;
    let succ_cb = Tensor::randn(0f32, 0.2f32, (vocab, rank), &cpu_dev)?;
    let hidden_cpu = Tensor::randn(0f32, 0.5f32, (slots, hidden), &cpu_dev)?;
    let logits_cpu = Tensor::randn(0f32, 2.0f32, (slots, vocab), &cpu_dev)?;

    let sel_cpu = CandidateSelector {
        hidden_projection: Linear::new(proj_w.clone(), None),
        predecessor_codebook: pred_cb.clone(),
        successor_codebook: succ_cb.clone(),
        top_k,
    };
    let (cpu_tokens, cpu_rows) = sel_cpu.walk(&hidden_cpu, &logits_cpu, 7, 0.0)?;

    let sel_cuda = CandidateSelector {
        hidden_projection: Linear::new(proj_w.to_device(&cuda_dev)?, None),
        predecessor_codebook: pred_cb.to_device(&cuda_dev)?,
        successor_codebook: succ_cb.to_device(&cuda_dev)?,
        top_k,
    };
    let hidden_cuda = hidden_cpu.to_device(&cuda_dev)?;
    let logits_cuda = logits_cpu.to_device(&cuda_dev)?;
    let (cuda_tokens, cuda_rows) = sel_cuda.walk(&hidden_cuda, &logits_cuda, 7, 0.0)?;
    assert_eq!(cuda_tokens, cpu_tokens);

    let (no_logit_tokens, no_logits) =
        sel_cuda.walk_inner(&hidden_cuda, &logits_cuda, 7, 0.0, false)?;
    assert_eq!(no_logit_tokens, cpu_tokens);
    assert!(no_logits.is_none());

    let cpu_v = cpu_rows.flatten_all()?.to_vec1::<f32>()?;
    let cuda_v = cuda_rows
        .to_device(&cpu_dev)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for i in 0..cpu_v.len() {
        if cpu_v[i].is_infinite() {
            assert!(cuda_v[i].is_infinite() && cuda_v[i].is_sign_negative());
        } else {
            assert!(
                (cpu_v[i] - cuda_v[i]).abs() < 1e-4,
                "selector walk logit mismatch at {i}: {} vs {}",
                cpu_v[i],
                cuda_v[i]
            );
        }
    }

    // Compare GQA-reshaped DFlash2 attention (with narrowed ctx_kv) against repeat_kv reference.
    let cfg: DFlash2Config = serde_json::from_str(
        r#"{
          "vocab_size": 128, "hidden_size": 16, "intermediate_size": 32,
          "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 1,
          "head_dim": 4, "max_position_embeddings": 64, "rms_norm_eps": 1e-6,
          "rope_parameters": {"rope_theta": 10000.0},
          "dflash_config": {
            "target_layer_ids": [0], "mask_token_id": 1, "block_size": 4,
            "conv_group_size": 16, "conv_kernel_size": 2,
            "selector_rank": 8, "selector_top_k": 6
          }
        }"#,
    )
    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
    let make_lin = |out_d: usize, in_d: usize| -> Result<Linear> {
        Ok(Linear::new(
            Tensor::randn(0f32, 0.2f32, (out_d, in_d), &cuda_dev)?,
            None,
        ))
    };
    let make_conv = || -> Result<BlockConv> {
        Ok(BlockConv {
            base_kernel: Tensor::zeros((2, 2, 16), DType::F32, &cuda_dev)?,
            kernel_projection: make_lin(4, 16)?,
            kernel_size: 2,
            group_size: 16,
            groups: 1,
        })
    };
    let q_proj = make_lin(16, 16)?;
    let k_proj = make_lin(4, 16)?;
    let v_proj = make_lin(4, 16)?;
    let gate_proj = make_lin(32, 16)?;
    let up_proj = make_lin(32, 16)?;
    let (qkv_proj, kv_proj, gate_up_proj) = DFlash2Layer::from_separate_projs(
        q_proj.clone(),
        k_proj.clone(),
        v_proj.clone(),
        gate_proj,
        up_proj,
    )?;
    let layer = DFlash2Layer {
        qkv_proj,
        kv_proj,
        o_proj: make_lin(16, 16)?,
        q_norm: RmsNorm::from_w(Tensor::ones(4, DType::F32, &cuda_dev)?, 1e-6)?,
        k_norm: RmsNorm::from_w(Tensor::ones(4, DType::F32, &cuda_dev)?, 1e-6)?,
        input_layernorm: RmsNorm::from_w(Tensor::ones(16, DType::F32, &cuda_dev)?, 1e-6)?,
        post_attention_layernorm: RmsNorm::from_w(Tensor::ones(16, DType::F32, &cuda_dev)?, 1e-6)?,
        gate_up_proj,
        down_proj: make_lin(16, 32)?,
        attention_conv: make_conv()?,
        mlp_conv: make_conv()?,
    };
    let model = Qwen3DFlash2 {
        fc: make_lin(16, 16)?,
        hidden_norm: RmsNorm::from_w(Tensor::ones(16, DType::F32, &cuda_dev)?, 1e-6)?,
        layers: vec![layer],
        norm: RmsNorm::from_w(Tensor::ones(16, DType::F32, &cuda_dev)?, 1e-6)?,
        selector: sel_cuda,
        rotary: RotaryEmbedding::new_yarn(1e4, 4, 64, None, &cuda_dev, true, DType::F32)?,
        cfg,
        device: cuda_dev.clone(),
        dtype: DType::F32,
        ctx_caches: std::sync::Mutex::new(HashMap::new()),
        mask_cache: std::sync::Mutex::new(HashMap::new()),
        mask_embed_cache: std::sync::Mutex::new(None),
    };
    let x = Tensor::randn(0f32, 0.3f32, (4, 16), &cuda_dev)?;
    let k_big = Tensor::randn(0f32, 0.3f32, (1, 16, 4), &cuda_dev)?;
    let v_big = Tensor::randn(0f32, 0.3f32, (1, 16, 4), &cuda_dev)?;
    // Narrowed context slice (off = 6, len = 10) to verify strided cuBLAS handling.
    let k_ctx = k_big.narrow(1, 6, 10)?;
    let v_ctx = v_big.narrow(1, 6, 10)?;
    let pos = Tensor::from_vec(vec![16u32, 17, 18, 19], (4,), &cuda_dev)?;
    let (cos_d, sin_d) = model.rope_cos_sin(&pos)?;
    let mask = block_mask(6, 10, 4, 16, Some(12), &cuda_dev, DType::F32)?;
    let got = model.attention(
        &model.layers[0],
        &x,
        &[(k_ctx.clone(), v_ctx.clone())],
        &cos_d,
        &sin_d,
        Some(&mask),
    )?;

    // Explicit repeat_kv + Tensor::cat reference.
    let l = &model.layers[0];
    let q = apply_rope(
        &hanzo_nn::ops::rms_norm(
            &q_proj.forward(&x)?.reshape((4, 4, 4))?.contiguous()?,
            l.q_norm.weight(),
            1e-6,
        )?
        .transpose(0, 1)?
        .contiguous()?,
        &cos_d,
        &sin_d,
    )?;
    let kn = apply_rope(
        &hanzo_nn::ops::rms_norm(
            &k_proj.forward(&x)?.reshape((4, 1, 4))?.contiguous()?,
            l.k_norm.weight(),
            1e-6,
        )?
        .transpose(0, 1)?
        .contiguous()?,
        &cos_d,
        &sin_d,
    )?;
    let vn = v_proj
        .forward(&x)?
        .reshape((4, 1, 4))?
        .transpose(0, 1)?
        .contiguous()?;
    let k_cat = repeat_kv(&Tensor::cat(&[&k_ctx, &kn], 1)?, 4)?;
    let v_cat = repeat_kv(&Tensor::cat(&[&v_ctx, &vn], 1)?, 4)?;
    let ref_scores = q
        .matmul(&k_cat.transpose(1, 2)?.contiguous()?)?
        .affine(0.5, 0.0)?
        .broadcast_add(&mask.unsqueeze(0)?)?;
    let ref_probs = hanzo_nn::ops::softmax_last_dim(&ref_scores)?;
    let ref_out = l.o_proj.forward(
        &ref_probs
            .matmul(&v_cat.contiguous()?)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((4, 16))?,
    )?;

    let got_v = got.flatten_all()?.to_vec1::<f32>()?;
    let ref_v = ref_out.flatten_all()?.to_vec1::<f32>()?;
    for i in 0..got_v.len() {
        assert!(
            (got_v[i] - ref_v[i]).abs() < 1e-4,
            "gqa attention mismatch at {i}: {} vs {}",
            got_v[i],
            ref_v[i]
        );
    }
    Ok(())
}

#[test]
fn dflash_proposer_batched_drafts_per_seq_and_evicts_ctx_caches() -> Result<()> {
    let dev = Device::Cpu;
    let cfg: DFlash2Config = serde_json::from_str(
        r#"{
          "hidden_size": 4,
          "intermediate_size": 8,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 2,
          "rms_norm_eps": 1e-6,
          "vocab_size": 16,
          "max_position_embeddings": 64,
          "rope_parameters": { "rope_theta": 10000.0 },
          "dflash_config": {
            "target_layer_ids": [0],
            "block_size": 4,
            "mask_token_id": 15,
            "selector_top_k": 4,
            "selector_rank": 2,
            "conv_kernel_size": 2,
            "conv_group_size": 2
          }
        }"#,
    )
    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;

    let zero_conv = || -> Result<BlockConv> {
        let mut base = vec![0f32; 2 * 2 * 4];
        for half in 0..2 {
            for c in 0..4 {
                base[half * 2 * 4 + c] = 1.0;
            }
        }
        Ok(BlockConv {
            base_kernel: Tensor::from_vec(base, (2, 2, 4), &dev)?,
            kernel_projection: Linear::new(Tensor::zeros((2 * 2 * 2, 4), DType::F32, &dev)?, None),
            kernel_size: 2,
            group_size: 2,
            groups: 2,
        })
    };

    let (qkv_proj, kv_proj, gate_up_proj) = DFlash2Layer::from_separate_projs(
        Linear::new(Tensor::ones((4, 4), DType::F32, &dev)?, None),
        Linear::new(Tensor::ones((2, 4), DType::F32, &dev)?, None),
        Linear::new(Tensor::ones((2, 4), DType::F32, &dev)?, None),
        Linear::new(Tensor::zeros((8, 4), DType::F32, &dev)?, None),
        Linear::new(Tensor::zeros((8, 4), DType::F32, &dev)?, None),
    )?;
    let layer = DFlash2Layer {
        qkv_proj,
        kv_proj,
        o_proj: Linear::new(Tensor::zeros((4, 4), DType::F32, &dev)?, None),
        q_norm: RmsNorm::from_w(Tensor::ones(2, DType::F32, &dev)?, 1e-6)?,
        k_norm: RmsNorm::from_w(Tensor::ones(2, DType::F32, &dev)?, 1e-6)?,
        input_layernorm: RmsNorm::from_w(Tensor::ones(4, DType::F32, &dev)?, 1e-6)?,
        post_attention_layernorm: RmsNorm::from_w(Tensor::ones(4, DType::F32, &dev)?, 1e-6)?,
        gate_up_proj,
        down_proj: Linear::new(Tensor::zeros((4, 8), DType::F32, &dev)?, None),
        attention_conv: zero_conv()?,
        mlp_conv: zero_conv()?,
    };
    let model = Qwen3DFlash2 {
        fc: Linear::new(Tensor::eye(4, DType::F32, &dev)?, None),
        hidden_norm: RmsNorm::from_w(Tensor::ones(4, DType::F32, &dev)?, 1e-6)?,
        layers: vec![layer],
        norm: RmsNorm::from_w(Tensor::ones(4, DType::F32, &dev)?, 1e-6)?,
        selector: CandidateSelector {
            hidden_projection: Linear::new(Tensor::zeros((2, 4), DType::F32, &dev)?, None),
            predecessor_codebook: Tensor::zeros((16, 2), DType::F32, &dev)?,
            successor_codebook: Tensor::zeros((16, 2), DType::F32, &dev)?,
            top_k: 4,
        },
        rotary: RotaryEmbedding::new(10_000.0, 2, 64, &dev, true, DType::F32)?,
        cfg,
        device: dev.clone(),
        dtype: DType::F32,
        ctx_caches: std::sync::Mutex::new(HashMap::new()),
        mask_cache: std::sync::Mutex::new(HashMap::new()),
        mask_embed_cache: std::sync::Mutex::new(None),
    };

    let emb_w = Tensor::ones((16, 4), DType::F32, &dev)?;
    let lm_w = Tensor::from_vec(
        (0..16 * 4)
            .map(|i| (i % 7) as f32 * 0.1)
            .collect::<Vec<_>>(),
        (16, 4),
        &dev,
    )?;
    let heads = SpeculativeSharedHeads {
        embed: Arc::new(move |ids: &Tensor| {
            let flat = ids.flatten_all()?;
            emb_w.index_select(&flat, 0)
        }),
        lm_head: Arc::new(move |h: &Tensor| h.matmul(&lm_w.t()?)),
    };

    let mut proposer = DFlash2Proposer::new(model, heads);
    let s1 = test_sequence(vec![1, 2, 3], None);
    let s2 = test_sequence(vec![4, 5, 6, 7], None);
    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));

    let w1 = crate::speculative::HiddenWindow {
        start: 0,
        layers: vec![Tensor::ones((3, 4), DType::F32, &dev)?],
        stream_id: 11,
    };
    let w2 = crate::speculative::HiddenWindow {
        start: 0,
        layers: vec![Tensor::full(2.0f32, (4, 4), &dev)?],
        stream_id: 22,
    };

    // Batched propose (B = 2) drafts uniform width (block_size - 1 = 3) for both sequences.
    let batch = proposer.propose_with_hidden_batch(
        SpeculativeProposeBatchCtx {
            sampled_tokens: &[3, 7],
            sampled_tokens_emitted: true,
            seq_ids: &[101, 202],
            base_lens: &[3, 4],
            sequences: &[&s1, &s2],
            cache: SpeculativeKvCache::Normal,
            target_hiddens: None,
            target_hidden_layers: None,
            rng: rng.clone(),
        },
        &[Some(w1.clone()), Some(w2.clone())],
        None,
    )?;
    assert_eq!(batch.proposals.len(), 2);
    assert_eq!(batch.proposals[0].tokens.len(), 3);
    assert_eq!(batch.proposals[1].tokens.len(), 3);
    assert_eq!(proposer.ctx_cache_len(), 2);

    // Missing one sequence's hidden window stands down the entire batch cleanly.
    let stood_down = proposer.propose_with_hidden_batch(
        SpeculativeProposeBatchCtx {
            sampled_tokens: &[3, 7],
            sampled_tokens_emitted: true,
            seq_ids: &[101, 202],
            base_lens: &[3, 4],
            sequences: &[&s1, &s2],
            cache: SpeculativeKvCache::Normal,
            target_hiddens: None,
            target_hidden_layers: None,
            rng,
        },
        &[Some(w1), None],
        None,
    )?;
    assert!(stood_down.proposals.iter().all(|p| p.tokens.is_empty()));

    // Evicting seq 202 drops its context cache while preserving seq 101.
    proposer.retain_seqs(&[101]);
    assert_eq!(proposer.ctx_cache_len(), 1);
    Ok(())
}
