use std::collections::HashMap;
use std::time::Instant;

use hanzo_ml::{DType, Device, Module, Result, Shape, Tensor, D};
use hanzo_nn::Linear;
use hanzo_quant::ShardedVarBuilder;

use super::config::DFlash2Config;
use super::layers::{
    CandidateSelector, DFlash2Layer, DFlashContextCache, DFlashContextSegment,
    DFLASH_CTX_TAIL_FLUSH,
};
use super::TargetLmHead;
use crate::layers::{linear_no_bias, RmsNorm, RotaryEmbedding};
use crate::speculative::TargetTokenEmbedder;

pub struct Qwen3DFlash2 {
    pub(super) fc: Linear,
    pub(super) hidden_norm: RmsNorm,
    pub(super) layers: Vec<DFlash2Layer>,
    pub(super) norm: RmsNorm,
    pub(super) selector: CandidateSelector,
    pub(super) rotary: RotaryEmbedding,
    pub(super) cfg: DFlash2Config,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) ctx_caches: std::sync::Mutex<HashMap<usize, DFlashContextCache>>,
    pub(super) mask_cache: std::sync::Mutex<HashMap<(usize, usize, usize, Option<usize>), Tensor>>,
    pub(super) mask_embed_cache: std::sync::Mutex<Option<Tensor>>,
}

impl Qwen3DFlash2 {
    /// The dtype the draft computes in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// Load every DFlash 2 tensor from a root VarBuilder (no `model.` prefix).
    pub fn load(cfg: DFlash2Config, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let device = vb.device().clone();
        let dtype = vb.dtype();

        if cfg.block_size() < 2 {
            return Err(hanzo_ml::Error::msg(format!(
                "dflash_config.block_size {} leaves no slot to predict — slot 0 is the anchor",
                cfg.block_size()
            )));
        }
        if cfg.num_fused_layers() == 0 {
            return Err(hanzo_ml::Error::msg(
                "dflash_config.target_layer_ids is empty — there is no context to fuse",
            ));
        }

        let fc = linear_no_bias(cfg.num_fused_layers() * h, h, vb.pp("fc")).map_err(|e| {
            hanzo_ml::Error::msg(format!(
                "fc.weight: expected [hidden {h}, {} fused layers * hidden {h}] — {e}",
                cfg.num_fused_layers()
            ))
        })?;
        let hidden_norm = RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("hidden_norm"))?;

        let allow_parallel = !matches!(
            std::env::var("HANZO_PARALLEL_LOAD").as_deref(),
            Ok("0" | "false" | "FALSE" | "no" | "NO")
        ) && (device.is_metal() || device.is_cpu())
            && cfg.num_hidden_layers > 1;
        let layers = if allow_parallel {
            use rayon::prelude::*;
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 8);
            match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                Ok(pool) => pool.install(|| {
                    (0..cfg.num_hidden_layers)
                        .into_par_iter()
                        .map(|i| DFlash2Layer::load(&cfg, vb.pp("layers").pp(i), i))
                        .collect::<Result<Vec<_>>>()
                })?,
                Err(_) => (0..cfg.num_hidden_layers)
                    .into_par_iter()
                    .map(|i| DFlash2Layer::load(&cfg, vb.pp("layers").pp(i), i))
                    .collect::<Result<Vec<_>>>()?,
            }
        } else {
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                layers.push(DFlash2Layer::load(&cfg, vb.pp("layers").pp(i), i)?);
            }
            layers
        };

        let norm = RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("norm"))?;
        let selector = CandidateSelector::load(&cfg, vb.pp("candidate_selector"))?;

        let rotary = RotaryEmbedding::new_yarn(
            cfg.rope_theta() as f32,
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.yarn()?,
            &device,
            true, // gpt-neox / rotate_half convention (Qwen3)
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
            device,
            dtype,
            ctx_caches: std::sync::Mutex::new(HashMap::new()),
            mask_cache: std::sync::Mutex::new(HashMap::new()),
            mask_embed_cache: std::sync::Mutex::new(None),
        })
    }

    /// full-attention layer sees the whole context.
    pub fn reach(&self) -> Option<usize> {
        (0..self.layers.len())
            .map(|layer| self.cfg.layer_window(layer))
            .try_fold(0usize, |widest, window| window.map(|w| widest.max(w)))
    }

    fn probe_row(
        &self,
        target_hiddens: &crate::speculative::HiddenWindow,
        abs_pos: usize,
    ) -> Result<Vec<f32>> {
        let Some(first_layer) = target_hiddens.layers.first() else {
            return Ok(Vec::new());
        };
        if abs_pos < target_hiddens.start {
            return Ok(Vec::new());
        }
        let rel = abs_pos - target_hiddens.start;
        let (rows, cols) = first_layer.dims2()?;
        if rel >= rows {
            return Ok(Vec::new());
        }
        first_layer
            .narrow(0, rel, 1)?
            .narrow(1, 0, cols.min(8))?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    fn project_context_slice(
        &self,
        target_hiddens: &crate::speculative::HiddenWindow,
        slice_start: usize,
        slice_end: usize,
    ) -> Result<Vec<(Tensor, Tensor)>> {
        const CHUNK: usize = 2048;
        let dev = &self.device;
        let hd = self.cfg.head_dim;
        let nkv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps as f32;
        let n_layers = self.layers.len();
        let mut layer_ks: Vec<Vec<Tensor>> = vec![Vec::new(); n_layers];
        let mut layer_vs: Vec<Vec<Tensor>> = vec![Vec::new(); n_layers];

        let mut c_start = slice_start;
        while c_start < slice_end {
            let c_end = (c_start + CHUNK).min(slice_end);
            let c_len = c_end - c_start;
            let ctx_parts = target_hiddens
                .rows(c_start, c_end)?
                .iter()
                .map(|t| t.to_device(dev)?.to_dtype(self.dtype))
                .collect::<Result<Vec<_>>>()?;
            let ctx_refs: Vec<&Tensor> = ctx_parts.iter().collect();
            let ctx_cat = Tensor::cat(&ctx_refs, D::Minus1)?; // [c_len, num_fused * hidden]
            let tctx = self.hidden_norm.forward(&self.fc.forward(&ctx_cat)?)?; // [c_len, hidden]
            drop(ctx_cat);
            drop(ctx_parts);

            let pos: Vec<u32> = (c_start as u32..c_end as u32).collect();
            let pos_t = Tensor::from_vec(pos, (c_len,), dev)?;
            let (cos_ctx, sin_ctx) = self.rope_cos_sin(&pos_t)?;

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let kv_dim = nkv * hd;
                let kv_ctx = layer.kv_proj.forward(&tctx)?;
                let k_ctx = kv_ctx.narrow(1, 0, kv_dim)?.reshape((c_len, nkv, hd))?;
                let k_ctx =
                    hanzo_nn::ops::rms_norm(&k_ctx.contiguous()?, layer.k_norm.weight(), eps)?;
                let k_ctx = k_ctx.transpose(0, 1)?.contiguous()?;
                let k_ctx = apply_rope(&k_ctx, &cos_ctx, &sin_ctx)?;

                let v_ctx = kv_ctx
                    .narrow(1, kv_dim, kv_dim)?
                    .reshape((c_len, nkv, hd))?
                    .transpose(0, 1)?
                    .contiguous()?;
                layer_ks[layer_idx].push(k_ctx);
                layer_vs[layer_idx].push(v_ctx);
            }
            c_start = c_end;
        }

        let mut out = Vec::with_capacity(n_layers);
        for (ks, vs) in layer_ks.into_iter().zip(layer_vs.into_iter()) {
            let k_full = if ks.len() == 1 {
                ks.into_iter().next().unwrap()
            } else {
                let refs: Vec<&Tensor> = ks.iter().collect();
                Tensor::cat(&refs, 1)?
            };
            let v_full = if vs.len() == 1 {
                vs.into_iter().next().unwrap()
            } else {
                let refs: Vec<&Tensor> = vs.iter().collect();
                Tensor::cat(&refs, 1)?
            };
            out.push((k_full, v_full));
        }
        Ok(out)
    }

    /// Evict cached per-sequence DFlash context K/V projections for finished sequences.
    pub(super) fn retain_ctx_caches(&self, live: &[usize]) {
        if let Ok(mut guard) = self.ctx_caches.lock() {
            guard.retain(|id, _| live.contains(id));
        }
    }

    #[cfg(test)]
    pub(super) fn ctx_cache_len(&self) -> usize {
        self.ctx_caches.lock().map(|g| g.len()).unwrap_or(0)
    }

    fn resolve_context_kv_for_seq(
        &self,
        seq_id: usize,
        target_hiddens: &crate::speculative::HiddenWindow,
        ctx_start: usize,
        ctx_end: usize,
    ) -> Result<Vec<DFlashContextSegment>> {
        let mut guard = self
            .ctx_caches
            .lock()
            .map_err(|_| hanzo_ml::Error::msg("dflash ctx_caches lock poisoned"))?;
        if ctx_end <= ctx_start {
            guard.remove(&seq_id);
            return Ok(Vec::new());
        }

        let clone_segments = |cache: &DFlashContextCache| -> Vec<DFlashContextSegment> {
            let mut segs = Vec::with_capacity(2);
            if let Some(ref trunk) = cache.trunk {
                segs.push(DFlashContextSegment {
                    start_pos: trunk.start_pos,
                    end_pos: trunk.end_pos,
                    layer_kv: trunk.layer_kv.clone(),
                });
            }
            if let Some(ref tail) = cache.tail {
                segs.push(DFlashContextSegment {
                    start_pos: tail.start_pos,
                    end_pos: tail.end_pos,
                    layer_kv: tail.layer_kv.clone(),
                });
            }
            segs
        };

        if let Some(cache) = guard.get_mut(&seq_id) {
            let cached_start = cache.start_pos();
            let cached_end = cache.end_pos();
            let identity_ok = if target_hiddens.stream_id != 0 {
                cache.stream_id == target_hiddens.stream_id
            } else {
                self.probe_row(target_hiddens, cached_end - 1)
                    .map(|p| p == cache.last_row_probe)
                    .unwrap_or(false)
            };
            let can_extend = cached_start <= ctx_start
                && ctx_start <= cached_end
                && cached_end <= ctx_end
                && cached_end > 0
                && identity_ok;
            if can_extend {
                if ctx_start > cached_start {
                    if let Some(ref mut trunk) = cache.trunk {
                        if ctx_start < trunk.end_pos {
                            let trim = ctx_start - trunk.start_pos;
                            let kept = trunk.end_pos - ctx_start;
                            for (k_c, v_c) in &mut trunk.layer_kv {
                                *k_c = k_c.narrow(1, trim, kept)?;
                                *v_c = v_c.narrow(1, trim, kept)?;
                            }
                            trunk.start_pos = ctx_start;
                        } else {
                            cache.trunk = None;
                        }
                    }
                    if let Some(ref mut tail) = cache.tail {
                        if ctx_start > tail.start_pos && ctx_start < tail.end_pos {
                            let trim = ctx_start - tail.start_pos;
                            let kept = tail.end_pos - ctx_start;
                            for (k_c, v_c) in &mut tail.layer_kv {
                                *k_c = k_c.narrow(1, trim, kept)?;
                                *v_c = v_c.narrow(1, trim, kept)?;
                            }
                            tail.start_pos = ctx_start;
                        } else if ctx_start >= tail.end_pos {
                            cache.tail = None;
                        }
                    }
                }
                if ctx_end > cached_end {
                    let delta_kv =
                        self.project_context_slice(target_hiddens, cached_end, ctx_end)?;
                    match cache.tail.as_mut() {
                        Some(tail) => {
                            for ((k_c, v_c), (k_d, v_d)) in tail.layer_kv.iter_mut().zip(delta_kv) {
                                *k_c = Tensor::cat(&[&*k_c, &k_d], 1)?;
                                *v_c = Tensor::cat(&[&*v_c, &v_d], 1)?;
                            }
                            tail.end_pos = ctx_end;
                        }
                        None => {
                            cache.tail = Some(DFlashContextSegment {
                                start_pos: cached_end,
                                end_pos: ctx_end,
                                layer_kv: delta_kv,
                            });
                        }
                    }
                    if target_hiddens.stream_id == 0 {
                        cache.last_row_probe = self.probe_row(target_hiddens, ctx_end - 1)?;
                    }
                    if cache
                        .tail
                        .as_ref()
                        .is_some_and(|tail| tail.end_pos - tail.start_pos >= DFLASH_CTX_TAIL_FLUSH)
                    {
                        let tail = cache.tail.take().unwrap();
                        if let Some(trunk) = cache.trunk.as_mut() {
                            for ((k_c, v_c), (k_d, v_d)) in
                                trunk.layer_kv.iter_mut().zip(tail.layer_kv)
                            {
                                *k_c = Tensor::cat(&[&*k_c, &k_d], 1)?;
                                *v_c = Tensor::cat(&[&*v_c, &v_d], 1)?;
                            }
                            trunk.end_pos = tail.end_pos;
                        } else {
                            cache.trunk = Some(tail);
                        }
                    }
                }
                return Ok(clone_segments(cache));
            }
        }

        let layer_kv = self.project_context_slice(target_hiddens, ctx_start, ctx_end)?;
        let last_row_probe = if target_hiddens.stream_id == 0 {
            self.probe_row(target_hiddens, ctx_end - 1)?
        } else {
            Vec::new()
        };
        guard.insert(
            seq_id,
            DFlashContextCache {
                trunk: Some(DFlashContextSegment {
                    start_pos: ctx_start,
                    end_pos: ctx_end,
                    layer_kv,
                }),
                tail: None,
                stream_id: target_hiddens.stream_id,
                last_row_probe,
            },
        );
        Ok(clone_segments(guard.get(&seq_id).unwrap()))
    }

    /// Draft one block: `block_size - 1` tokens from one forward.
    ///
    /// * `target_hiddens` — the `num_fused_layers` target decoder-layer hidden
    ///   states (`target_layer_ids`) for the positions the window holds. The draft
    ///   reads what falls inside its reach before the anchor; a window that starts
    ///   later than that only shortens its context.
    /// * `anchor_token` — the last confirmed token, seeding block slot 0.
    /// * `anchor_pos` — RoPE position of the anchor; block slot `i` sits at
    ///   `anchor_pos + i`.
    /// * `embed` / `lm_head` — the target's embedding table and head; DFlash has
    ///   neither of its own.
    /// * `temperature` — selector walk temperature (`< 1e-5` ⇒ argmax).
    ///
    /// Returns `(tokens [block_size - 1] u32, logits [block_size - 1, vocab] f32)`,
    /// where each logit row is the selector's proposal distribution for that slot.
    #[cfg(test)]
    pub fn draft_block(
        &self,
        target_hiddens: &crate::speculative::HiddenWindow,
        anchor_token: u32,
        anchor_pos: usize,
        embed: &TargetTokenEmbedder<'_>,
        lm_head: &TargetLmHead<'_>,
        temperature: f64,
    ) -> Result<(Tensor, Tensor)> {
        let (tokens, maybe_logits) = self.draft_block_inner_for_seq(
            0,
            target_hiddens,
            anchor_token,
            anchor_pos,
            embed,
            lm_head,
            temperature,
            true,
            None,
        )?;
        let logits = maybe_logits.ok_or_else(|| {
            hanzo_ml::Error::msg("draft_block internal error: missing proposal logits")
        })?;
        let tokens_t = Tensor::from_vec(tokens, (self.cfg.block_size() - 1,), &self.device)?;
        Ok((tokens_t, logits))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_block_inner_for_seq(
        &self,
        seq_id: usize,
        target_hiddens: &crate::speculative::HiddenWindow,
        anchor_token: u32,
        anchor_pos: usize,
        embed: &TargetTokenEmbedder<'_>,
        lm_head: &TargetLmHead<'_>,
        temperature: f64,
        need_logits: bool,
        block_size_override: Option<usize>,
    ) -> Result<(Vec<u32>, Option<Tensor>)> {
        let prof = crate::engine_env_bool("ENGINE_DFLASH_PROFILE", "HANZO_DFLASH_PROFILE", false)
            || (std::env::var_os("ENGINE_DFLASH_PROFILE").is_none()
                && std::env::var_os("HANZO_DFLASH_PROFILE")
                    .is_some_and(|v| v != "0" && v != "false" && !v.is_empty()));
        let t_total = Instant::now();
        let dev = &self.device;
        let max_bs = self.cfg.block_size();
        let bs = block_size_override.map_or(max_bs, |v| v.clamp(2, max_bs));

        if target_hiddens.layers.len() != self.cfg.num_fused_layers() {
            return Err(hanzo_ml::Error::msg(format!(
                "draft_block expected {} target hidden states, got {}",
                self.cfg.num_fused_layers(),
                target_hiddens.layers.len()
            )));
        }
        if anchor_token as usize >= self.cfg.vocab_size {
            return Err(hanzo_ml::Error::msg(format!(
                "anchor token {anchor_token} is outside the draft vocab {}",
                self.cfg.vocab_size
            )));
        }

        // 1. Resolve cached context K/V across draft rounds (only projecting newly accepted
        //    delta tokens on rounds 2..N).
        let t0 = Instant::now();
        let held = target_hiddens.start..target_hiddens.end()?;
        let std::ops::Range {
            start: ctx_start,
            end: ctx_end,
        } = context_range(self.reach(), held, anchor_pos);
        let ctx_kv = self.resolve_context_kv_for_seq(seq_id, target_hiddens, ctx_start, ctx_end)?;
        let ms_ctx = t0.elapsed().as_secs_f64() * 1e3;

        let mask_row = {
            let mut guard = self
                .mask_embed_cache
                .lock()
                .map_err(|_| hanzo_ml::Error::msg("dflash mask_embed_cache lock poisoned"))?;
            if let Some(ref row) = *guard {
                row.clone()
            } else {
                let mask_id =
                    Tensor::new(&[self.cfg.dflash_config.mask_token_id], dev)?.reshape((1, 1))?;
                let row = as_2d(&embed(&mask_id)?)?
                    .to_dtype(self.dtype)?
                    .contiguous()?;
                *guard = Some(row.clone());
                row
            }
        };
        let anchor_id = Tensor::new(&[anchor_token], dev)?.reshape((1, 1))?;
        let anchor_row = as_2d(&embed(&anchor_id)?)?.to_dtype(self.dtype)?;
        let mask_rows = mask_row.broadcast_as((bs - 1, self.cfg.hidden_size))?;
        let mut hstate = Tensor::cat(&[&anchor_row, &mask_rows], 0)?;

        // 3. RoPE tables for the draft block positions.
        let draft_pos: Vec<u32> = (0..bs as u32).map(|i| anchor_pos as u32 + i).collect();
        let draft_pos_t = Tensor::from_vec(draft_pos, (bs,), dev)?;
        let (cos_draft, sin_draft) = self.rope_cos_sin(&draft_pos_t)?;

        // 4. Per-layer window slicing and mask construction (memoized by window + cached).
        let t_mask = Instant::now();
        let mut masks: Vec<Option<Tensor>> = Vec::with_capacity(self.layers.len());
        let mut layer_starts: Vec<usize> = Vec::with_capacity(self.layers.len());
        for layer_idx in 0..self.layers.len() {
            let window = self.cfg.layer_window(layer_idx);
            let layer_ctx_start = match window {
                Some(w) => anchor_pos
                    .saturating_sub(w.saturating_sub(1))
                    .max(ctx_start)
                    .min(ctx_end),
                None => ctx_start,
            };
            let layer_ctx_len = ctx_end.saturating_sub(layer_ctx_start);
            layer_starts.push(layer_ctx_start);

            let max_dist = (anchor_pos + bs - 1).saturating_sub(layer_ctx_start);
            let all_unmasked = ctx_end <= anchor_pos && window.is_none_or(|w| max_dist < w);
            let mask = if all_unmasked {
                None
            } else if let Some(earlier) = (0..layer_idx)
                .find(|&e| self.cfg.layer_window(e) == window && layer_starts[e] == layer_ctx_start)
            {
                masks[earlier].clone()
            } else if ctx_end <= anchor_pos {
                let key = (anchor_pos - layer_ctx_start, layer_ctx_len, bs, window);
                let mut guard = self
                    .mask_cache
                    .lock()
                    .map_err(|_| hanzo_ml::Error::msg("dflash mask_cache lock poisoned"))?;
                if let Some(cached) = guard.get(&key) {
                    Some(cached.clone())
                } else {
                    let m = block_mask(
                        layer_ctx_start,
                        layer_ctx_len,
                        bs,
                        anchor_pos,
                        window,
                        &self.device,
                        self.dtype,
                    )?;
                    if guard.len() >= 16 {
                        guard.clear();
                    }
                    guard.insert(key, m.clone());
                    Some(m)
                }
            } else {
                Some(block_mask(
                    layer_ctx_start,
                    layer_ctx_len,
                    bs,
                    anchor_pos,
                    window,
                    &self.device,
                    self.dtype,
                )?)
            };
            masks.push(mask);
        }
        let ms_mask = t_mask.elapsed().as_secs_f64() * 1e3;

        // 5. Backbone. Each sublayer is convolved on the way in and on the way out,
        //    with the taps predicted once from the sublayer's input.
        let t_layers = Instant::now();
        for (layer_idx, (layer, mask)) in self.layers.iter().zip(masks.iter()).enumerate() {
            let residual = hstate;
            let normed = layer.input_layernorm.forward(&residual)?;
            let (normed, attention_taps) = layer.attention_conv.prepare(&normed)?;
            let need_start = layer_starts[layer_idx];
            let mut layer_ctx_segs: Vec<(Tensor, Tensor)> = Vec::with_capacity(ctx_kv.len());
            for seg in &ctx_kv {
                let s0 = need_start.max(seg.start_pos);
                let s1 = ctx_end.min(seg.end_pos);
                if s1 > s0 {
                    let (ref k_c, ref v_c) = seg.layer_kv[layer_idx];
                    let off = s0 - seg.start_pos;
                    let len = s1 - s0;
                    layer_ctx_segs.push((k_c.narrow(1, off, len)?, v_c.narrow(1, off, len)?));
                }
            }
            let attn = self.attention(
                layer,
                &normed,
                &layer_ctx_segs,
                &cos_draft,
                &sin_draft,
                mask.as_ref(),
            )?;
            hstate = layer
                .attention_conv
                .finish_residual(&attn, &attention_taps, &residual)?;

            let residual = hstate;
            let normed = layer.post_attention_layernorm.forward(&residual)?;
            let (normed, mlp_taps) = layer.mlp_conv.prepare(&normed)?;
            let inter = self.cfg.intermediate_size;
            let gate_up = layer.gate_up_proj.forward(&normed)?;
            let gate = gate_up.narrow(1, 0, inter)?;
            let up = gate_up.narrow(1, inter, inter)?;
            let act = crate::ops::mul_and_act(&gate, &up, crate::layers::Activation::Silu)?;
            let mlp = layer.down_proj.forward(&act)?;
            hstate = layer.mlp_conv.finish_residual(&mlp, &mlp_taps, &residual)?;
        }
        let hstate = self.norm.forward(&hstate)?; // [bs, hidden]
        let ms_layers = t_layers.elapsed().as_secs_f64() * 1e3;

        // 6. Slot 0 carries the anchor and is never a prediction; decode the rest
        //    through the target's head.
        let t_head = Instant::now();
        let predicted = hstate.narrow(0, 1, bs - 1)?.contiguous()?; // [bs - 1, hidden]
        let logits = lm_head(&predicted)?;
        let logits = as_2d(&logits)?; // [bs - 1, vocab]
        let vocab = logits.dim(D::Minus1)?;
        if vocab > self.cfg.vocab_size {
            return Err(hanzo_ml::Error::msg(format!(
                "target head emitted {vocab} logits but the selector codebooks cover {}",
                self.cfg.vocab_size
            )));
        }
        let ms_head = t_head.elapsed().as_secs_f64() * 1e3;

        // 7. Walk the selector for a block whose slots agree with each other.
        let t_walk = Instant::now();
        let (tokens, proposal_logits) = self.selector.walk_inner(
            &predicted,
            &logits,
            anchor_token,
            temperature,
            need_logits,
        )?;
        let ms_walk = t_walk.elapsed().as_secs_f64() * 1e3;
        if prof {
            let ms_tot = t_total.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[dflash-prof] ctx={} bs={} tot={:.2}ms (ctx_kv={:.2} mask={:.2} layers={:.2} head={:.2} walk={:.2})",
                ctx_end - ctx_start,
                bs,
                ms_tot,
                ms_ctx,
                ms_mask,
                ms_layers,
                ms_head,
                ms_walk
            );
        }

        Ok((tokens, proposal_logits))
    }

    // --- internals -------------------------------------------------------

    /// DFlash attention for one layer. `x`: block hidden `[bs, hidden]`;
    /// `ctx_kv`: cached `(k_ctx_roped, v_ctx)` segments of shape `[nkv, seg_len, hd]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &self,
        layer: &DFlash2Layer,
        x: &Tensor,
        ctx_kv: &[(Tensor, Tensor)],
        cos_draft: &Tensor,
        sin_draft: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let bs = x.dim(0)?;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let nrep = nh / nkv;
        let eps = self.cfg.rms_norm_eps as f32;

        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let qkv = layer.qkv_proj.forward(x)?;

        let q = qkv.narrow(1, 0, q_dim)?.reshape((bs, nh, hd))?;
        let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, layer.q_norm.weight(), eps)?;
        let q = q.transpose(0, 1)?.contiguous()?;
        let q = apply_rope(&q, cos_draft, sin_draft)?;

        let k_noise = qkv.narrow(1, q_dim, kv_dim)?.reshape((bs, nkv, hd))?;
        let k_noise = hanzo_nn::ops::rms_norm(&k_noise.contiguous()?, layer.k_norm.weight(), eps)?;
        let k_noise = k_noise.transpose(0, 1)?.contiguous()?;
        let k_noise = apply_rope(&k_noise, cos_draft, sin_draft)?;

        let v_noise = qkv
            .narrow(1, q_dim + kv_dim, kv_dim)?
            .reshape((bs, nkv, hd))?
            .transpose(0, 1)?
            .contiguous()?;

        // GQA-reshaped attention avoids concatenating full K/V context caches and avoids
        // expanding KV heads `nrep`x with `repeat_kv`.
        let scale = 1.0 / (hd as f64).sqrt();
        let q_gqa = q.reshape((nkv, nrep * bs, hd))?;
        let s_noise = q_gqa.matmul(&k_noise.transpose(1, 2)?)?; // [nkv, nrep * bs, bs]
        let mut s_parts: Vec<Tensor> = Vec::with_capacity(ctx_kv.len() + 1);
        let mut ctx_len = 0usize;
        for (k_ctx, _v_ctx) in ctx_kv {
            let seg_len = k_ctx.dim(1)?;
            if seg_len > 0 {
                s_parts.push(q_gqa.matmul(&k_ctx.transpose(1, 2)?)?); // [nkv, nrep * bs, seg_len]
                ctx_len += seg_len;
            }
        }
        let scores = if ctx_len > 0 {
            s_parts.push(s_noise);
            let s_refs: Vec<&Tensor> = s_parts.iter().collect();
            let s = Tensor::cat(&s_refs, 2)?;
            s.reshape((nh, bs, ctx_len + bs))?.affine(scale, 0.0)?
        } else {
            s_noise.reshape((nh, bs, bs))?.affine(scale, 0.0)?
        };
        let scores = match mask {
            Some(m) => scores.broadcast_add(&m.unsqueeze(0)?)?,
            None => scores,
        };
        let probs = hanzo_nn::ops::softmax_last_dim(&scores)?;
        let probs_gqa = probs.reshape((nkv, nrep * bs, ctx_len + bs))?;
        let out_gqa = if ctx_len > 0 {
            let mut acc: Option<Tensor> = None;
            let mut offset = 0usize;
            for (_k_ctx, v_ctx) in ctx_kv {
                let seg_len = v_ctx.dim(1)?;
                if seg_len == 0 {
                    continue;
                }
                let p_seg = probs_gqa.narrow(2, offset, seg_len)?.contiguous()?;
                let term = p_seg.matmul(v_ctx)?;
                acc = Some(match acc {
                    Some(prev) => prev.add(&term)?,
                    None => term,
                });
                offset += seg_len;
            }
            let p_noise = probs_gqa.narrow(2, ctx_len, bs)?.contiguous()?;
            let noise_term = p_noise.matmul(&v_noise)?;
            match acc {
                Some(prev) => prev.add(&noise_term)?,
                None => noise_term,
            }
        } else {
            probs_gqa.matmul(&v_noise)?
        };
        let out = out_gqa
            .reshape((nh, bs, hd))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((bs, nh * hd))?;
        layer.o_proj.forward(&out)
    }

    /// Gather the neox RoPE cos/sin rows `[L, hd/2]` for the given positions.
    fn rope_cos_sin(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        let (cos, sin) = self.rotary.get_cos_sin()?; // [max_pos, hd/2]
        let cos = cos.index_select(positions, 0)?; // [L, hd/2]
        let sin = sin.index_select(positions, 0)?;
        Ok((cos, sin))
    }
}

/// The context positions a draft at `anchor_pos` reads, given the positions `held`. Rows at or
/// past the anchor are never attended, and nothing older than `reach` is visible to any layer.
pub(super) fn context_range(
    reach: Option<usize>,
    held: std::ops::Range<usize>,
    anchor_pos: usize,
) -> std::ops::Range<usize> {
    let end = anchor_pos.min(held.end);
    let start = reach
        .map_or(0, |w| end.saturating_sub(w))
        .max(held.start)
        .min(end);
    start..end
}

/// Additive attention mask `[bs, ctx_len + bs]`: `0` where attended, `-inf`
/// where masked. Context column `j` holds absolute position `ctx_start + j`.
/// Context columns are attended iff they precede the anchor;
/// every block column is attended (the block is bidirectional — a slot reads
/// the mask tokens after it, which is what lets one forward fill the block).
/// A `window` additionally keeps only keys within it, symmetrically and
/// exclusively, matching the reference's decode-time band.
pub(super) fn block_mask(
    ctx_start: usize,
    ctx_len: usize,
    bs: usize,
    anchor_pos: usize,
    window: Option<usize>,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let kl = ctx_len + bs;
    let neg = f32::NEG_INFINITY;
    let mut data = Vec::with_capacity(bs * kl);
    for i in 0..bs {
        let query_pos = anchor_pos + i;
        for j in 0..kl {
            let in_block = j >= ctx_len;
            let key_pos = if in_block {
                anchor_pos + (j - ctx_len)
            } else {
                ctx_start + j
            };
            let mut keep = in_block || key_pos < anchor_pos;
            if let Some(w) = window {
                keep &= query_pos.abs_diff(key_pos) < w;
            }
            data.push(if keep { 0f32 } else { neg });
        }
    }
    Tensor::from_vec(data, (bs, kl), device)?.to_dtype(dtype)
}

/// `vb.get`, but the error says what the tensor is FOR. The shard reports a bare
/// path and a shape mismatch; a draft whose `dflash_config` disagrees with its own
/// weights is otherwise a puzzle to read.
pub(super) fn named<S: Into<Shape>>(
    vb: &ShardedVarBuilder,
    name: &str,
    shape: S,
    layout: &str,
) -> Result<Tensor> {
    let shape: Shape = shape.into();
    let dims = shape.dims().to_vec();
    vb.get(shape, name)
        .map_err(|e| hanzo_ml::Error::msg(format!("{layout} = {dims:?} — {e}")))
}

/// Squeeze an optional leading batch dim: `[1, n, h]` or `[n, h]` → `[n, h]`.
pub(super) fn as_2d(t: &Tensor) -> Result<Tensor> {
    match t.rank() {
        2 => Ok(t.clone()),
        3 => {
            let (b, _, _) = t.dims3()?;
            if b != 1 {
                return Err(hanzo_ml::Error::msg(format!(
                    "draft tensor batch dim must be 1, got {b}"
                )));
            }
            t.squeeze(0)
        }
        r => Err(hanzo_ml::Error::msg(format!(
            "draft tensor must be rank 2 or 3, got rank {r}"
        ))),
    }
}

/// neox `rotate_half`: split the last dim in half → `[-x2, x1]`.
pub(super) fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let x1 = x.narrow(D::Minus1, 0, d / 2)?;
    let x2 = x.narrow(D::Minus1, d / 2, d / 2)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

/// Apply neox RoPE. `x`: `[heads, L, head_dim]`; `cos`/`sin`: `[L, head_dim / 2]` (or `[L, head_dim]`).
pub(super) fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let hd = x.dim(D::Minus1)?;
    if cos.dim(D::Minus1)? * 2 == hd {
        return hanzo_nn::rotary_emb::rope(&x.unsqueeze(0)?.contiguous()?, cos, sin)?.squeeze(0);
    }
    let cos = cos.unsqueeze(0)?; // [1, L, head_dim]
    let sin = sin.unsqueeze(0)?;
    let rot = rotate_half(x)?;
    x.broadcast_mul(&cos)?.add(&rot.broadcast_mul(&sin)?)
}

/// GQA key/value expansion (repeat_interleave): `[nkv, L, d]` → `[nkv*nrep, L, d]`.
#[allow(dead_code)]
pub(super) fn repeat_kv(x: &Tensor, nrep: usize) -> Result<Tensor> {
    if nrep == 1 {
        return Ok(x.clone());
    }
    let (nkv, l, d) = x.dims3()?;
    x.unsqueeze(1)?
        .broadcast_as((nkv, nrep, l, d))?
        .contiguous()?
        .reshape((nkv * nrep, l, d))
}

/// Pick one candidate slot from its scores: `temperature < 1e-5` ⇒ first argmax,
/// else a multinomial draw over `softmax(scores / temperature)`. The draw is over
/// the selector's `top_k` candidates, not the vocabulary — the walk cannot leave
/// the candidate set.
/// The `k` largest entries of `row`, largest first: their indices and values. NaN is never
/// chosen; ties go to the lower index.
pub(super) fn top_k_of(row: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut idx: Vec<u32> = (0..row.len() as u32)
        .filter(|&i| !row[i as usize].is_nan())
        .collect();
    let k = k.min(idx.len());
    let larger_first = |&a: &u32, &b: &u32| {
        row[b as usize]
            .partial_cmp(&row[a as usize])
            .expect("NaN was filtered out")
            .then(a.cmp(&b))
    };
    if k > 0 {
        idx.select_nth_unstable_by(k - 1, larger_first);
    }
    idx.truncate(k);
    idx.sort_unstable_by(larger_first);
    let vals = idx.iter().map(|&i| row[i as usize]).collect();
    (idx, vals)
}

pub(super) fn select_candidate(scores: &[f32], temperature: f64) -> usize {
    if scores.is_empty() {
        return 0;
    }
    if temperature < 1e-5 {
        let mut best = 0usize;
        for (i, s) in scores.iter().enumerate() {
            if *s > scores[best] {
                best = i;
            }
        }
        return best;
    }
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = scores
        .iter()
        .map(|v| (f64::from(*v - mx) / temperature).exp() as f32)
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    use rand::Rng;
    let r: f32 = rand::rng().random::<f32>();
    let mut acc = 0f32;
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if r <= acc {
            return i;
        }
    }
    probs.len() - 1
}
