use hanzo_ml::{DType, Module, Result, Tensor};
use hanzo_nn::Linear;
use hanzo_quant::ShardedVarBuilder;

use super::config::DFlash2Config;
use super::model::{named, select_candidate, top_k_of};
use crate::layers::{linear_no_bias, RmsNorm};

pub(super) struct BlockConv {
    /// `[2, kernel_size, hidden]` — row 0 the pre-sublayer taps, row 1 the post-.
    pub(super) base_kernel: Tensor,
    /// `hidden -> 2 * kernel_size * groups`, read back as `[2, kernel_size, groups]`.
    pub(super) kernel_projection: Linear,
    pub(super) kernel_size: usize,
    pub(super) group_size: usize,
    pub(super) groups: usize,
}

impl BlockConv {
    pub(super) fn load(cfg: &DFlash2Config, vb: ShardedVarBuilder, name: &str) -> Result<Self> {
        let h = cfg.hidden_size;
        let kernel_size = cfg.dflash_config.conv_kernel_size;
        let group_size = cfg.dflash_config.conv_group_size;
        if kernel_size == 0 {
            return Err(hanzo_ml::Error::msg(
                "dflash_config.conv_kernel_size must be >= 1",
            ));
        }
        if group_size == 0 || !h.is_multiple_of(group_size) {
            return Err(hanzo_ml::Error::msg(format!(
                "dflash_config.conv_group_size {group_size} must divide hidden_size {h}"
            )));
        }
        let groups = h / group_size;
        Ok(Self {
            base_kernel: named(
                &vb,
                "base_kernel",
                (2, kernel_size, h),
                &format!("{name}.base_kernel: [pre/post, kernel, hidden]"),
            )?,
            kernel_projection: linear_no_bias(
                h,
                2 * kernel_size * groups,
                vb.pp("kernel_projection"),
            )
            .map_err(|e| {
                hanzo_ml::Error::msg(format!(
                    "{name}.kernel_projection.weight: expected \
                         [2 * kernel {kernel_size} * groups {groups}, hidden {h}] — {e}"
                ))
            })?,
            kernel_size,
            group_size,
            groups,
        })
    }

    pub(super) fn prepare(&self, hidden: &Tensor) -> Result<(Tensor, Tensor)> {
        let slots = hidden.dim(0)?;
        let dynamic = self.kernel_projection.forward(hidden)?.reshape((
            slots,
            2,
            self.kernel_size,
            self.groups,
        ))?;
        Ok((self.convolve(hidden, &dynamic, 0, None)?, dynamic))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn finish(&self, hidden: &Tensor, dynamic: &Tensor) -> Result<Tensor> {
        self.convolve(hidden, dynamic, 1, None)
    }

    pub(super) fn finish_residual(
        &self,
        hidden: &Tensor,
        dynamic: &Tensor,
        residual: &Tensor,
    ) -> Result<Tensor> {
        self.convolve(hidden, dynamic, 1, Some(residual))
    }

    pub(super) fn convolve(
        &self,
        hidden: &Tensor,
        dynamic: &Tensor,
        half: usize,
        residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        if let Some(out) = hanzo_ml::dflash2_qsa::try_dflash2_block_conv(
            hidden,
            dynamic,
            &self.base_kernel,
            residual,
            self.kernel_size,
            self.group_size,
            half,
        )? {
            return Ok(out);
        }

        let (slots, hidden_size) = hidden.dims2()?;
        let x = hidden.reshape((slots, self.groups, self.group_size))?;
        let base = self.base_kernel.narrow(0, half, 1)?.reshape((
            self.kernel_size,
            self.groups,
            self.group_size,
        ))?;
        let dyn_half = dynamic.narrow(1, half, 1)?.squeeze(1)?;
        let mut out: Option<Tensor> = None;
        for offset in 0..self.kernel_size {
            if offset >= slots {
                break;
            }
            let shifted = if offset == 0 {
                x.clone()
            } else {
                x.narrow(0, 0, slots - offset)?
                    .pad_with_zeros(0, offset, 0)?
            };
            let taps = base.narrow(0, offset, 1)?.broadcast_add(
                &dyn_half
                    .narrow(1, offset, 1)?
                    .reshape((slots, self.groups, 1))?,
            )?;
            let term = taps.mul(&shifted)?;
            out = Some(match out {
                Some(acc) => acc.add(&term)?,
                None => term,
            });
        }
        let conv_out = match out {
            Some(acc) => acc.reshape((slots, hidden_size))?,
            None => Tensor::zeros((slots, hidden_size), hidden.dtype(), hidden.device())?,
        };
        match residual {
            Some(res) => conv_out.add(res),
            None => Ok(conv_out),
        }
    }
}

/// Pairwise path selector over each slot's top-`k` candidates.
///
/// The codebooks are bare parameters, not `nn.Embedding` modules, so the
/// checkpoint keys are `candidate_selector.{predecessor,successor}_codebook` with
/// no trailing `.weight`.
pub(super) struct CandidateSelector {
    /// `hidden -> rank`: the context gate `H(h_t)`.
    pub(super) hidden_projection: Linear,
    /// `[vocab, rank]` — indexed by the *predecessor* token, the `A` factor.
    pub(super) predecessor_codebook: Tensor,
    /// `[vocab, rank]` — indexed by the *candidate* token, the `B` factor.
    pub(super) successor_codebook: Tensor,
    pub(super) top_k: usize,
}

impl CandidateSelector {
    pub(super) fn load(cfg: &DFlash2Config, vb: ShardedVarBuilder) -> Result<Self> {
        let rank = cfg.dflash_config.selector_rank;
        let top_k = cfg.dflash_config.selector_top_k;
        let vocab = cfg.vocab_size;
        if rank == 0 {
            return Err(hanzo_ml::Error::msg(
                "dflash_config.selector_rank must be >= 1",
            ));
        }
        if top_k == 0 || top_k > vocab {
            return Err(hanzo_ml::Error::msg(format!(
                "dflash_config.selector_top_k {top_k} must be in 1..={vocab}"
            )));
        }
        Ok(Self {
            hidden_projection: linear_no_bias(cfg.hidden_size, rank, vb.pp("hidden_projection"))
                .map_err(|e| {
                    hanzo_ml::Error::msg(format!(
                        "candidate_selector.hidden_projection.weight: expected \
                     [rank {rank}, hidden {}] — {e}",
                        cfg.hidden_size
                    ))
                })?,
            predecessor_codebook: named(
                &vb,
                "predecessor_codebook",
                (vocab, rank),
                "candidate_selector.predecessor_codebook: [vocab, rank]",
            )?,
            successor_codebook: named(
                &vb,
                "successor_codebook",
                (vocab, rank),
                "candidate_selector.successor_codebook: [vocab, rank]",
            )?,
            top_k,
        })
    }

    /// Trace one coherent path left to right through the per-slot candidate lists.
    ///
    /// Slot `t`'s score is `U_t(b) + ⟨A(prev) ⊙ H(h_t), B(b)⟩`, where `prev` is the
    /// token the walk committed at `t-1` (the anchor at `t = 0`). Returns the path
    /// plus, per slot, a full-vocabulary logit row carrying those scores on the
    /// candidates and `-inf` elsewhere: `softmax` of a row is exactly the
    /// distribution the walk drew from, which is the `q` the verifier's rejection
    /// step needs. A draft supported only on the candidate set is the point — the
    /// walk can never emit anything outside it.
    #[cfg(test)]
    pub(super) fn walk(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchor_token: u32,
        temperature: f64,
    ) -> Result<(Vec<u32>, Tensor)> {
        let (tokens, maybe_rows) =
            self.walk_inner(hidden, logits, anchor_token, temperature, true)?;
        let rows = maybe_rows.ok_or_else(|| {
            hanzo_ml::Error::msg("selector.walk internal error: missing proposal logits")
        })?;
        Ok((tokens, rows))
    }

    pub(super) fn walk_inner(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchor_token: u32,
        temperature: f64,
        need_logits: bool,
    ) -> Result<(Vec<u32>, Option<Tensor>)> {
        let device = hidden.device().clone();
        let (slots, vocab) = logits.dims2()?;
        let top_k = self.top_k.min(vocab);
        if slots == 0 {
            let empty = if need_logits {
                Some(Tensor::zeros((0, vocab), DType::F32, &device)?)
            } else {
                None
            };
            return Ok((Vec::new(), empty));
        }

        let mut cuda_flat_ids: Option<Tensor> = None;
        let (candidates, unary): (Vec<Vec<u32>>, Vec<Vec<f32>>) =
            if let Some((vals, ids)) = hanzo_ml::dflash2_qsa::try_dflash2_topk(logits, top_k)? {
                if temperature < 1e-5 && !need_logits {
                    let gate_hidden = self.hidden_projection.forward(hidden)?;
                    if let Some(out_tokens) = hanzo_ml::dflash2_qsa::try_dflash2_greedy_walk(
                        &vals,
                        &ids,
                        &gate_hidden,
                        &self.predecessor_codebook,
                        &self.successor_codebook,
                        anchor_token,
                    )? {
                        let toks = out_tokens.to_vec1::<u32>()?;
                        if let Some(bad_slot) = toks.iter().position(|&t| t == u32::MAX) {
                            hanzo_ml::bail!("slot {bad_slot} has no finite logit");
                        }
                        return Ok((toks, None));
                    }
                }
                let vals_h = vals.to_vec2::<f32>()?;
                let ids_h = ids.to_vec2::<u32>()?;
                let mut cands = Vec::with_capacity(slots);
                let mut uns = Vec::with_capacity(slots);
                let mut all_finite = true;
                for s in 0..slots {
                    let mut sc = Vec::with_capacity(top_k);
                    let mut su = Vec::with_capacity(top_k);
                    for (&id, &v) in ids_h[s].iter().zip(vals_h[s].iter()) {
                        if id != u32::MAX && v.is_finite() {
                            sc.push(id);
                            su.push(v);
                        } else {
                            all_finite = false;
                        }
                    }
                    cands.push(sc);
                    uns.push(su);
                }
                if all_finite {
                    cuda_flat_ids = Some(ids.flatten_all()?);
                }
                (cands, uns)
            } else if logits.device().is_cuda()
                && matches!(logits.dtype(), DType::F32 | DType::BF16 | DType::F16)
                && top_k > 0
            {
                let crate::ops::TopKOutput { values, indices } =
                    crate::ops::TopKLastDimOp::topk(&logits.contiguous()?, top_k)?;
                let vals_h = values.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let ids_h = indices.to_vec2::<u32>()?;
                let mut cands = Vec::with_capacity(slots);
                let mut uns = Vec::with_capacity(slots);
                let mut all_finite = true;
                for s in 0..slots {
                    let mut sc = Vec::with_capacity(top_k);
                    let mut su = Vec::with_capacity(top_k);
                    for (&id, &v) in ids_h[s].iter().zip(vals_h[s].iter()) {
                        if id != u32::MAX && v.is_finite() {
                            sc.push(id);
                            su.push(v);
                        } else {
                            all_finite = false;
                        }
                    }
                    cands.push(sc);
                    uns.push(su);
                }
                if all_finite {
                    cuda_flat_ids = Some(indices.flatten_all()?);
                }
                (cands, uns)
            } else {
                let rows_h = logits
                    .contiguous()?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?;
                rows_h.iter().map(|row| top_k_of(row, top_k)).unzip()
            };

        let gate_hidden = self.hidden_projection.forward(hidden)?; // [slots, rank]
        let rank = gate_hidden.dim(1)?;
        let all_full = top_k > 0 && candidates.iter().all(|c| c.len() == top_k);
        let weighted_succ = if all_full {
            let flat_ids = match cuda_flat_ids {
                Some(t) => t,
                None => {
                    let flat: Vec<u32> =
                        candidates.iter().flat_map(|c| c.iter().copied()).collect();
                    Tensor::from_vec(flat, (slots * top_k,), &device)?
                }
            };
            let succ = self.successor_codebook.index_select(&flat_ids, 0)?; // [slots * top_k, rank]
            Some(
                succ.reshape((slots, top_k, rank))?
                    .broadcast_mul(&gate_hidden.unsqueeze(1)?)?
                    .transpose(1, 2)?
                    .contiguous()?, // [slots, rank, top_k]
            )
        } else {
            None
        };

        let mut tokens = Vec::with_capacity(slots);
        let mut rows = if need_logits {
            vec![f32::NEG_INFINITY; slots * vocab]
        } else {
            Vec::new()
        };

        let total_ws = slots.saturating_mul(rank).saturating_mul(top_k);
        if let Some(ws) = weighted_succ.as_ref().filter(|_| total_ws <= 2_000_000) {
            let mut pred_ids = Vec::with_capacity(1 + (slots - 1) * top_k);
            pred_ids.push(anchor_token);
            for slot in 0..slots - 1 {
                pred_ids.extend_from_slice(&candidates[slot]);
            }
            let pred_t = Tensor::from_vec(pred_ids, (1 + (slots - 1) * top_k,), &device)?;
            let pred_vecs = self
                .predecessor_codebook
                .index_select(&pred_t, 0)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            let ws_flat = ws.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;

            let mut prev_cand_idx = 0usize;
            for slot in 0..slots {
                let ids_h = &candidates[slot];
                let prev_vec = if slot == 0 {
                    &pred_vecs[0]
                } else {
                    &pred_vecs[1 + (slot - 1) * top_k + prev_cand_idx]
                };
                let ws_slot = &ws_flat[slot * rank * top_k..(slot + 1) * rank * top_k];
                let mut scores = unary[slot].clone();
                for (r, &pv) in prev_vec.iter().enumerate() {
                    let row_w = &ws_slot[r * top_k..(r + 1) * top_k];
                    for (s, &w) in scores.iter_mut().zip(row_w.iter()) {
                        *s += pv * w;
                    }
                }
                if need_logits {
                    for (i, &id) in ids_h.iter().enumerate() {
                        rows[slot * vocab + id as usize] = scores[i];
                    }
                }
                prev_cand_idx = select_candidate(&scores, temperature);
                tokens.push(ids_h[prev_cand_idx]);
            }
        } else {
            let mut previous = anchor_token;
            for slot in 0..slots {
                let ids_h = &candidates[slot];
                if ids_h.is_empty() {
                    hanzo_ml::bail!("slot {slot} has no finite logit");
                }
                let prev_row = self
                    .predecessor_codebook
                    .narrow(0, previous as usize, 1)?
                    .contiguous()?; // [1, rank]
                let pairwise: Vec<f32> = if let Some(ref ws) = weighted_succ {
                    let slot_ws = ws.narrow(0, slot, 1)?.squeeze(0)?; // [rank, top_k]
                    prev_row
                        .matmul(&slot_ws)?
                        .to_dtype(DType::F32)?
                        .squeeze(0)?
                        .to_vec1::<f32>()?
                } else {
                    let gate = prev_row.mul(&gate_hidden.narrow(0, slot, 1)?)?;
                    let ids = Tensor::from_vec(ids_h.clone(), (ids_h.len(),), &device)?;
                    let successors = self.successor_codebook.index_select(&ids, 0)?;
                    gate.matmul(&successors.t()?.contiguous()?)?
                        .to_dtype(DType::F32)?
                        .squeeze(0)?
                        .to_vec1::<f32>()?
                };
                let scores: Vec<f32> = unary[slot]
                    .iter()
                    .zip(pairwise.iter())
                    .map(|(u, p)| u + p)
                    .collect();
                if need_logits {
                    for (i, &id) in ids_h.iter().enumerate() {
                        rows[slot * vocab + id as usize] = scores[i];
                    }
                }
                previous = ids_h[select_candidate(&scores, temperature)];
                tokens.push(previous);
            }
        }
        let proposal_logits = if need_logits {
            Some(Tensor::from_vec(rows, (slots, vocab), &device)?)
        } else {
            None
        };
        Ok((tokens, proposal_logits))
    }
}

/// One DFlash 2 decoder layer: a Qwen3 layer whose attention keys/values come from
/// `[fused_context ‖ block]`, with a two-tap conv wrapped around each sublayer.
pub(super) struct DFlash2Layer {
    pub(super) qkv_proj: Linear,
    pub(super) kv_proj: Linear,
    pub(super) o_proj: Linear,
    pub(super) q_norm: RmsNorm,
    pub(super) k_norm: RmsNorm,
    pub(super) input_layernorm: RmsNorm,
    pub(super) post_attention_layernorm: RmsNorm,
    pub(super) gate_up_proj: Linear,
    pub(super) down_proj: Linear,
    pub(super) attention_conv: BlockConv,
    pub(super) mlp_conv: BlockConv,
}

impl DFlash2Layer {
    pub(super) fn from_separate_projs(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        gate_proj: Linear,
        up_proj: Linear,
    ) -> Result<(Linear, Linear, Linear)> {
        let q_dim = q_proj.weight().dim(0)?;
        let kv_dim = k_proj.weight().dim(0)?;
        let qkv_w =
            Tensor::cat(&[q_proj.weight(), k_proj.weight(), v_proj.weight()], 0)?.contiguous()?;
        let kv_w = qkv_w.narrow(0, q_dim, 2 * kv_dim)?;
        let gate_up_w = Tensor::cat(&[gate_proj.weight(), up_proj.weight()], 0)?.contiguous()?;
        Ok((
            Linear::new(qkv_w, None),
            Linear::new(kv_w, None),
            Linear::new(gate_up_w, None),
        ))
    }

    pub(super) fn load(cfg: &DFlash2Config, vb: ShardedVarBuilder, index: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let eps = cfg.rms_norm_eps;

        let va = vb.pp("self_attn");
        let q_proj = linear_no_bias(h, q_dim, va.pp("q_proj"))?;
        let k_proj = linear_no_bias(h, kv_dim, va.pp("k_proj"))?;
        let v_proj = linear_no_bias(h, kv_dim, va.pp("v_proj"))?;
        let gate_proj = linear_no_bias(h, cfg.intermediate_size, vb.pp("mlp").pp("gate_proj"))?;
        let up_proj = linear_no_bias(h, cfg.intermediate_size, vb.pp("mlp").pp("up_proj"))?;
        let (qkv_proj, kv_proj, gate_up_proj) =
            Self::from_separate_projs(q_proj, k_proj, v_proj, gate_proj, up_proj)?;

        Ok(Self {
            qkv_proj,
            kv_proj,
            o_proj: linear_no_bias(q_dim, h, va.pp("o_proj"))?,
            q_norm: RmsNorm::new(hd, eps, va.pp("q_norm"))?,
            k_norm: RmsNorm::new(hd, eps, va.pp("k_norm"))?,
            input_layernorm: RmsNorm::new(h, eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(h, eps, vb.pp("post_attention_layernorm"))?,
            gate_up_proj,
            down_proj: linear_no_bias(cfg.intermediate_size, h, vb.pp("mlp").pp("down_proj"))?,
            attention_conv: BlockConv::load(
                cfg,
                vb.pp("attention_conv"),
                &format!("layers.{index}.attention_conv"),
            )?,
            mlp_conv: BlockConv::load(cfg, vb.pp("mlp_conv"), &format!("layers.{index}.mlp_conv"))?,
        })
    }
}

pub(super) const DFLASH_CTX_TAIL_FLUSH: usize = 512;

pub(super) struct DFlashContextSegment {
    pub(super) start_pos: usize,
    pub(super) end_pos: usize,
    pub(super) layer_kv: Vec<(Tensor, Tensor)>,
}

pub(super) struct DFlashContextCache {
    pub(super) trunk: Option<DFlashContextSegment>,
    pub(super) tail: Option<DFlashContextSegment>,
    pub(super) stream_id: u64,
    pub(super) last_row_probe: Vec<f32>,
}

impl DFlashContextCache {
    pub(super) fn start_pos(&self) -> usize {
        if let Some(ref trunk) = self.trunk {
            trunk.start_pos
        } else if let Some(ref tail) = self.tail {
            tail.start_pos
        } else {
            0
        }
    }

    pub(super) fn end_pos(&self) -> usize {
        if let Some(ref tail) = self.tail {
            tail.end_pos
        } else if let Some(ref trunk) = self.trunk {
            trunk.end_pos
        } else {
            0
        }
    }
}
