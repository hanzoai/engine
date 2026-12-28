//! A tiny random Qwen3.5 on CPU, without paged attention: prefill in the chunks of
//! `plan_non_paged_hybrid_chunks`, checkpoint and restore through the sequence-level prefix cache,
//! in the order the engine does it.

use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Shape, Tensor};
use hanzo_nn::{var_builder::SimpleBackend, Init};
use hanzo_quant::ShardedSafeTensors;

use super::plan_non_paged_hybrid_chunks as plan;
use crate::{
    attention::AttentionMask,
    device_map::DummyDeviceMapper,
    kv_cache::{EitherCache, HybridCache, HybridLayerCache},
    layers_masker::{CausalMaskConfig, CausalMasker, PastKvLenCache},
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, MultimodalModel,
        NormalLoadingMetadata,
    },
    prefix_cacher::{MatchingCache, PrefixCacheManagerV2},
    sequence::test_sequence,
    vision_models::qwen3_5::{Config, Qwen3_5Model},
};

const VOCAB: usize = 64;
const CHUNK: usize = 4096;

/// How far a logit may move when the same tokens are computed in different forwards. The sums are
/// the same; the CPU's f32 products are grouped by forward length.
const TOLERANCE: f32 = 1e-4;

/// Weights drawn from the tensor's own name, so every load is the same model.
struct Seeded;

impl SimpleBackend for Seeded {
    fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let mut state = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        let norm = name.contains("norm") && s.rank() == 1;
        let values: Vec<f32> = (0..s.elem_count())
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
                if norm {
                    1.0
                } else {
                    (unit - 0.5) * 0.5
                }
            })
            .collect();
        Tensor::from_vec(values, s, dev)?.to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> Result<Tensor> {
        hanzo_ml::bail!("{name}: the shape is unknown")
    }

    fn contains_tensor(&self, name: &str) -> bool {
        name.ends_with(".weight") && !name.starts_with("vision_tower")
    }
}

fn model() -> Result<Qwen3_5Model> {
    let config: Config = serde_json::from_value(serde_json::json!({
        "text_config": {
            "head_dim": 16, "vocab_size": VOCAB, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "hidden_act": "silu", "max_position_embeddings": 8192, "rms_norm_eps": 1e-6,
            "full_attention_interval": 2,
            "rope_parameters": {
                "rope_theta": 10000.0, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.5
            },
            "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_num_key_heads": 1, "linear_num_value_heads": 2
        },
        "vision_config": {
            "depth": 0, "hidden_size": 8, "out_hidden_size": 32, "intermediate_size": 8,
            "num_heads": 2, "in_channels": 1, "patch_size": 2, "spatial_merge_size": 1,
            "temporal_patch_size": 2, "num_position_embeddings": 4,
            "deepstack_visual_indexes": []
        },
        "image_token_id": 60, "video_token_id": 61,
        "vision_start_token_id": 62, "vision_end_token_id": 63,
        "tie_word_embeddings": false
    }))
    .map_err(hanzo_ml::Error::wrap)?;
    let dev = Device::Cpu;
    let vb = ShardedSafeTensors::wrap(Box::new(Seeded), DType::F32, dev.clone());
    let meta = NormalLoadingMetadata {
        weights: Vec::new(),
        mapper: Box::new(DummyDeviceMapper {
            nm_device: dev.clone(),
        }),
        loading_isq: false,
        real_device: dev,
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        switch_linear_adapter_layers: Vec::new(),
    };
    Qwen3_5Model::new(&config, vb, false, meta, AttentionImplementation::Eager)
}

/// One forward of `tokens` at `offset`; the logits of the last `rows` positions.
fn forward(model: &Qwen3_5Model, tokens: &[u32], offset: usize, rows: usize) -> Result<Vec<f32>> {
    let input = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
    let offsets = [offset];
    let context_lens = [(tokens.len() - rows, rows)];
    let positions = [offset + tokens.len()];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &positions, None, &flash);
    let args = model.default_model_specific_args(&input);
    MultimodalModel::forward(model, &input, None, args, &mut ctx)?
        .flatten_all()?
        .to_vec1()
}

fn hybrid(model: &Qwen3_5Model) -> EitherCache {
    MultimodalModel::cache(model).clone()
}

/// A fresh recurrent slot, selected for the next forwards.
fn slot(hybrid: &mut HybridCache) -> Result<usize> {
    let slot = hybrid.allocate_seq().expect("a free recurrent slot");
    for layer in &mut hybrid.caches {
        if let HybridLayerCache::Attention(kv) = layer {
            kv.reset();
        }
    }
    hybrid.set_state_indices(Some(Tensor::new(&[slot as u32], &Device::Cpu)?));
    hybrid.set_state_indices_host(Some(vec![slot as u32]));
    Ok(slot)
}

fn argmax(logits: &[f32]) -> u32 {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    best as u32
}

struct Reply {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
    cached: usize,
}

struct Server {
    model: Qwen3_5Model,
    cacher: PrefixCacheManagerV2,
}

impl Server {
    fn new() -> Result<Self> {
        Ok(Self {
            model: model()?,
            cacher: PrefixCacheManagerV2::new(16, false, false),
        })
    }

    /// Greedy `n` tokens after `prompt`, then the finished sequence goes into the prefix cache.
    fn request(&mut self, prompt: &[u32], n: usize) -> Result<Reply> {
        let hit = self
            .cacher
            .search_for_matching_cache(prompt, None, None, None, None)?;
        let id = *test_sequence(prompt.to_vec(), None).id();
        let cache = hybrid(&self.model);
        let slot = slot(&mut cache.hybrid())?;
        let mut cached = 0;
        if let Some(MatchingCache::Normal {
            normal,
            recurrent_snapshots,
            prefix_checkpoints,
            toks,
            offset,
            ..
        }) = hit
        {
            assert_eq!(toks, prompt[offset..]);
            let mut state = cache.hybrid();
            state.restore_recurrent_state(
                slot,
                &recurrent_snapshots.expect("a hybrid hit carries state"),
            )?;
            for (layer, kv) in state.caches.iter_mut().zip(normal) {
                if let (HybridLayerCache::Attention(into), Some(kv)) = (layer, kv) {
                    *into = kv;
                }
            }
            self.cacher
                .stage_shared_recurrent_checkpoints(id, prefix_checkpoints);
            cached = offset;
        }

        let mut last = Vec::new();
        for (start, end) in plan(cached, prompt.len(), CHUNK) {
            last = forward(&self.model, &prompt[start..end], start, 1)?;
            let checkpoint = cache.hybrid().snapshot_recurrent_state_to_host(slot)?;
            self.cacher.stage_recurrent_checkpoint(id, checkpoint);
        }

        let mut all = prompt.to_vec();
        let mut logits = vec![last];
        for _ in 1..n {
            let token = argmax(logits.last().expect("a row"));
            all.push(token);
            logits.push(forward(&self.model, &[token], all.len() - 1, 1)?);
        }
        let tokens: Vec<u32> = logits.iter().map(|row| argmax(row)).collect();

        // The sequence holds its last sampled token, which the model has not read.
        all.push(tokens[n - 1]);
        let mut seq = test_sequence(all, None);
        let mut state = cache.hybrid();
        *seq.normal_cache() = state
            .caches
            .iter()
            .map(|layer| layer.as_kv_cache().cloned())
            .collect();
        let end = state.snapshot_recurrent_state(slot)?;
        self.cacher.add_sequence(&mut seq, Some(end));
        state.free_seq(slot);

        Ok(Reply {
            tokens,
            logits,
            cached,
        })
    }
}

/// The logits of every position of `prompt` from one forward with its whole causal matrix.
fn one_forward(prompt: &[u32]) -> Result<Vec<f32>> {
    let model = model()?;
    slot(&mut hybrid(&model).hybrid())?;
    forward(&model, prompt, 0, prompt.len())
}

fn last_row(rows: &[f32]) -> &[f32] {
    &rows[rows.len() - VOCAB..]
}

fn words(len: usize, seed: u64) -> Vec<u32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(7);
            (state >> 33) as u32 % 50
        })
        .collect()
}

fn joined(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

fn distance(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn assert_same(hit: &Reply, cold: &Reply) {
    assert_eq!(hit.tokens, cold.tokens);
    for (step, (a, b)) in hit.logits.iter().zip(&cold.logits).enumerate() {
        let off = distance(a, b);
        assert!(off <= TOLERANCE, "step {step}: logits differ by {off}");
    }
}

#[test]
fn a_hit_on_a_shared_beginning_gives_the_cold_tokens() -> Result<()> {
    let shared = words(2000, 1);
    let ask = |seed| joined(&[&shared, &words(30, seed)]);

    let mut server = Server::new()?;
    assert_eq!(server.request(&ask(2), 4)?.cached, 0);
    for seed in [3, 4] {
        let hit = server.request(&ask(seed), 4)?;
        // The last 256-token boundary inside the shared beginning.
        assert_eq!(hit.cached, 1792);
        assert_same(&hit, &Server::new()?.request(&ask(seed), 4)?);
    }
    Ok(())
}

#[test]
fn an_exact_extension_resumes_from_the_end() -> Result<()> {
    let first = words(400, 9);
    let mut server = Server::new()?;
    let reply = server.request(&first, 3)?;
    let next = joined(&[&first, &reply.tokens, &words(20, 10)]);
    let second = server.request(&next, 3)?;
    assert_eq!(second.cached, first.len() + 2);
    assert_same(&second, &Server::new()?.request(&next, 3)?);
    Ok(())
}

#[test]
fn logits_equal_the_whole_matrix_forward() -> Result<()> {
    // One chunk, one stop inside the prompt, then several chunks.
    for len in [200, 500, 2600] {
        let prompt = words(len, 12);
        let cold = Server::new()?.request(&prompt, 1)?;
        let off = distance(&cold.logits[0], last_row(&one_forward(&prompt)?));
        assert!(off <= TOLERANCE, "{len} tokens: logits differ by {off}");
    }

    let shared = words(600, 13);
    let b = joined(&[&shared, &words(40, 15)]);
    let mut server = Server::new()?;
    server.request(&joined(&[&shared, &words(40, 14)]), 1)?;
    let hit = server.request(&b, 1)?;
    assert_eq!(hit.cached, 512);
    let off = distance(&hit.logits[0], last_row(&one_forward(&b)?));
    assert!(off <= TOLERANCE, "cached beginning: logits differ by {off}");
    Ok(())
}

/// Every position of every chunk, not only the last: a chunk whose mask let a position see a later
/// one would differ from the whole-matrix forward.
#[test]
fn later_chunks_stay_causal_within_the_chunk() -> Result<()> {
    let prompt = words(700, 16);
    let whole = one_forward(&prompt)?;

    let model = model()?;
    slot(&mut hybrid(&model).hybrid())?;
    let chunks = plan(0, prompt.len(), CHUNK);
    assert_eq!(chunks, [(0, 256), (256, 512), (512, 700)]);
    for (start, end) in chunks {
        let rows = forward(&model, &prompt[start..end], start, end - start)?;
        let off = distance(&rows, &whole[start * VOCAB..end * VOCAB]);
        assert!(off <= TOLERANCE, "chunk at {start}: logits differ by {off}");
    }
    Ok(())
}

/// Without a fused causal kernel the mask of a long prompt's chunk is `rows x context`, never
/// `context x context`.
#[test]
fn a_chunk_of_a_long_prompt_is_masked_by_its_own_rows() -> Result<()> {
    let longest = plan(0, 129_500, CHUNK)
        .iter()
        .map(|(start, end)| end - start)
        .max();
    assert_eq!(longest, Some(CHUNK));

    let (past, rows) = (12_288, 512);
    let ids = Tensor::zeros((1, rows), DType::U32, &Device::Cpu)?;
    let offsets = [past];
    let mask = CausalMasker.make_causal_mask_with_head_dim(
        &ids,
        &offsets.as_slice() as &dyn PastKvLenCache,
        DType::F32,
        &CausalMaskConfig::default(),
        256,
    )?;
    let AttentionMask::Custom(mask) = mask else {
        panic!("the CPU has no fused causal kernel, got {mask:?}");
    };
    assert_eq!(mask.dims(), [rows, past + rows]);
    Ok(())
}
