use crate::attention::{DualAttentionLayer, FidelityMetrics, SplitMix64, compute_fidelity, sdpa_head_against_storage, sdpa_head_lsa_bucket_sparse, sdpa_head_masked};
use crate::cache::{CacheRegime, DualKvCache, HeadKvStorage};
use crate::error::DuoAttnError;
use crate::profile::{HeadRole, ModelIdentity};

#[derive(Clone, Debug)]
/// Multi-layer causal GQA attention model for DuoAttention.
pub struct DualAttentionModel {
    identity: ModelIdentity,
    d_model: usize,
    layers: Vec<DualAttentionLayer>,
    /// True fraction of retrieval heads baked into the model weights.
    true_retrieval_ratio: f32,
}

impl DualAttentionModel {
    /// Constructs a deterministic multi-layer GQA model whose head specialization is
    /// uniquely determined by `identity.model_checkpoint_id`.
    ///
    /// Two models with distinct `model_checkpoint_id` values have genuinely distinct
    /// retrieval-head positions, reflecting the real-world fact that DuoAttention head
    /// masks are checkpoint-specific and cannot be safely transferred across models.
    pub fn from_identity(
        identity: ModelIdentity,
        true_retrieval_ratio: f32,
    ) -> Result<Self, DuoAttnError> {
        identity.validate()?;
        if !(0.0..=1.0).contains(&true_retrieval_ratio) || true_retrieval_ratio.is_nan() {
            return Err(DuoAttnError::InvalidConfig(format!(
                "true_retrieval_ratio must be in [0.0, 1.0], got {true_retrieval_ratio}"
            )));
        }

        // Derive a deterministic checkpoint seed from the model_checkpoint_id via SHA-256.
        let digest = crate::sha256::Sha256::new();
        let mut h = digest;
        h.update_len_prefixed(b"hanzo-duoattn/model-weights/v1");
        h.update_len_prefixed(identity.model_checkpoint_id.as_bytes());
        h.update_u64(identity.num_attn_layers as u64);
        h.update_u64(identity.num_kv_heads as u64);
        h.update_u64(identity.head_dim as u64);
        let bytes = h.finalize();
        let seed = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let mut rng = SplitMix64::new(seed);

        let total_kv = identity.total_kv_heads();
        let target_ret = ((true_retrieval_ratio as f64) * (total_kv as f64))
            .round()
            .clamp(1.0, total_kv as f64) as usize;

        // Deterministic checkpoint-specific permutation of which heads are retrieval heads.
        let mut perm: Vec<usize> = (0..total_kv).collect();
        for i in (1..total_kv).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let mut roles = vec![HeadRole::Streaming; total_kv];
        let mut slot_ids = vec![0usize; total_kv];
        for (rank, &idx) in perm.iter().take(target_ret).enumerate() {
            roles[idx] = HeadRole::Retrieval;
            slot_ids[idx] = rank;
        }

        let d_model = identity.num_q_heads * identity.head_dim;
        let mut layers = Vec::with_capacity(identity.num_attn_layers);
        for l in 0..identity.num_attn_layers {
            let start = l * identity.num_kv_heads;
            let end = start + identity.num_kv_heads;
            layers.push(DualAttentionLayer::try_new_deterministic(
                d_model,
                identity.num_q_heads,
                identity.num_kv_heads,
                identity.head_dim,
                &roles[start..end],
                &slot_ids[start..end],
                &mut rng,
            )?);
        }

        Ok(Self {
            identity,
            d_model,
            layers,
            true_retrieval_ratio,
        })
    }

    /// Returns the model's immutable identity.
    #[must_use]
    pub fn identity(&self) -> &ModelIdentity {
        &self.identity
    }

    /// Hidden dimension (`num_q_heads * head_dim`).
    #[must_use]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    /// Fraction of heads that genuinely exhibit retrieval behavior in this checkpoint.
    #[must_use]
    pub const fn true_retrieval_ratio(&self) -> f32 {
        self.true_retrieval_ratio
    }

    /// Attention layers slice.
    #[must_use]
    pub fn layers(&self) -> &[DualAttentionLayer] {
        &self.layers
    }

    /// Ground-truth retrieval head coordinates for post-hoc calibration precision/recall auditing.
    #[must_use]
    pub fn diagnostic_true_roles(&self) -> Vec<HeadRole> {
        let mut out = Vec::with_capacity(self.identity.total_kv_heads());
        for layer in &self.layers {
            for h in 0..layer.num_kv_heads {
                out.push(layer.diagnostic_true_role(h));
            }
        }
        out
    }

    /// Fail-closed verification that `cache` was constructed for this exact checkpoint identity
    /// and architecture before mutating cache state.
    fn verify_cache_identity(&self, cache: &DualKvCache) -> Result<(), DuoAttnError> {
        let cm = cache.model();
        if cm == &self.identity {
            return Ok(());
        }
        if cm.model_checkpoint_id != self.identity.model_checkpoint_id {
            return Err(DuoAttnError::ModelMismatch {
                profile_model: cm.model_checkpoint_id.clone(),
                target_model: self.identity.model_checkpoint_id.clone(),
            });
        }
        if cm.num_layers != self.identity.num_layers {
            return Err(DuoAttnError::ArchitectureMismatch {
                field: "num_layers",
                profile_value: cm.num_layers,
                target_value: self.identity.num_layers,
            });
        }
        if cm.num_attn_layers != self.identity.num_attn_layers {
            return Err(DuoAttnError::ArchitectureMismatch {
                field: "num_attn_layers",
                profile_value: cm.num_attn_layers,
                target_value: self.identity.num_attn_layers,
            });
        }
        if cm.num_q_heads != self.identity.num_q_heads {
            return Err(DuoAttnError::ArchitectureMismatch {
                field: "num_q_heads",
                profile_value: cm.num_q_heads,
                target_value: self.identity.num_q_heads,
            });
        }
        if cm.num_kv_heads != self.identity.num_kv_heads {
            return Err(DuoAttnError::ArchitectureMismatch {
                field: "num_kv_heads",
                profile_value: cm.num_kv_heads,
                target_value: self.identity.num_kv_heads,
            });
        }
        if cm.head_dim != self.identity.head_dim {
            return Err(DuoAttnError::ArchitectureMismatch {
                field: "head_dim",
                profile_value: cm.head_dim,
                target_value: self.identity.head_dim,
            });
        }
        Err(DuoAttnError::InvalidConfig(
            "cache layer layout does not match executing DualAttentionModel".to_string(),
        ))
    }

    /// Runs a full causal forward pass over `token_embeddings` (`[seq_len, d_model]`),
    /// populating `cache` incrementally starting at `cache.seq_len()` (preserving logical
    /// positions across chunked prefill and multi-turn continuations) and returning the
    /// final token's hidden state `[d_model]`.
    pub fn forward_sequence(
        &self,
        token_embeddings: &[Vec<f32>],
        cache: &mut DualKvCache,
    ) -> Result<Vec<f32>, DuoAttnError> {
        if token_embeddings.is_empty() {
            return Err(DuoAttnError::InvalidConfig(
                "token_embeddings must be non-empty".to_string(),
            ));
        }
        self.verify_cache_identity(cache)?;
        let base_pos = cache.seq_len();
        let mut hidden = Vec::new();
        for (offset, emb) in token_embeddings.iter().enumerate() {
            hidden = self.forward_step(base_pos + offset, emb, cache)?;
        }
        Ok(hidden)
    }

    /// Runs one autoregressive step at logical `position`, appending KV to `cache` and
    /// executing real multi-head GQA attention across every attention layer.
    pub fn forward_step(
        &self,
        position: usize,
        input_embedding: &[f32],
        cache: &mut DualKvCache,
    ) -> Result<Vec<f32>, DuoAttnError> {
        self.verify_cache_identity(cache)?;
        if input_embedding.len() != self.d_model {
            return Err(DuoAttnError::DimensionMismatch {
                context: "DualAttentionModel::forward_step(input_embedding)",
                expected: self.d_model,
                actual: input_embedding.len(),
            });
        }
        let lsa_params = match cache.regime() {
            CacheRegime::LsaBucketSparse {
                sink_tokens,
                window_tokens,
                bucket_size,
                top_k,
            } => Some((*sink_tokens, *window_tokens, *bucket_size, *top_k)),
            _ => None,
        };
        let mut x = input_embedding.to_vec();
        let q_dim = self.identity.num_q_heads * self.identity.head_dim;
        let kv_dim = self.identity.num_kv_heads * self.identity.head_dim;
        let d = self.identity.head_dim;
        let group = self.identity.gqa_group_size();

        let mut q = vec![0.0_f32; q_dim];
        let mut k = vec![0.0_f32; kv_dim];
        let mut v = vec![0.0_f32; kv_dim];
        let mut attn_concat = vec![0.0_f32; q_dim];
        let mut proj_out = vec![0.0_f32; self.d_model];

        for (l, layer) in self.layers.iter().enumerate() {
            let normed = crate::attention::rms_norm(&x);
            layer.project_qkv(&normed, &mut q, &mut k, &mut v);
            cache.append_layer_step(l, position, &k, &v)?;

            for qh in 0..self.identity.num_q_heads {
                let kvh = qh / group;
                let storage = cache.head_storage(l, kvh)?;
                let q_slice = &q[qh * d..(qh + 1) * d];
                let out_slice = &mut attn_concat[qh * d..(qh + 1) * d];
                if let Some((sink_tokens, window_tokens, bucket_size, top_k)) = lsa_params {
                    sdpa_head_lsa_bucket_sparse(
                        q_slice,
                        storage,
                        position,
                        layer.kv_pos_decay[kvh],
                        sink_tokens,
                        window_tokens,
                        bucket_size,
                        top_k,
                        out_slice,
                    )?;
                } else {
                    sdpa_head_against_storage(
                        q_slice,
                        storage,
                        position,
                        layer.kv_pos_decay[kvh],
                        out_slice,
                    )?;
                }
            }

            layer.project_output(&attn_concat, &mut proj_out);
            for i in 0..self.d_model {
                x[i] += 0.35 * proj_out[i];
            }
        }
        Ok(x)
    }

    /// Computes per-layer, per-KV-head `(O_full - O_stream)` discrepancy vectors projected through `W_O`
    /// across evaluation positions `eval_positions` of a calibration sequence.
    ///
    /// Used by [`crate::calibrate::calibrate_model`] to construct the exact DuoAttention
    /// Gram matrices and optimize `alpha_{l,h} in [0, 1]` without inspecting `latent_true_roles`.
    pub fn collect_calibration_discrepancies(
        &self,
        token_embeddings: &[Vec<f32>],
        eval_positions: &[usize],
        sink_tokens: usize,
        window_tokens: usize,
    ) -> Result<Vec<Vec<Vec<Vec<f32>>>>, DuoAttnError> {
        let seq_len = token_embeddings.len();
        if seq_len == 0 {
            return Err(DuoAttnError::InvalidConfig(
                "calibration sequence must be non-empty".to_string(),
            ));
        }
        for emb in token_embeddings {
            if emb.len() != self.d_model {
                return Err(DuoAttnError::DimensionMismatch {
                    context: "collect_calibration_discrepancies(emb)",
                    expected: self.d_model,
                    actual: emb.len(),
                });
            }
        }

        let num_l = self.identity.num_attn_layers;
        let num_q = self.identity.num_q_heads;
        let num_kv = self.identity.num_kv_heads;
        let d = self.identity.head_dim;
        let group = self.identity.gqa_group_size();

        // Result shape: [layer][kv_head][eval_pos_idx][d_model]
        let mut discrepancies = vec![vec![Vec::with_capacity(eval_positions.len()); num_kv]; num_l];

        // Propagate hidden states through the exact full-attention teacher trajectory
        // (matching DuoAttention teacher-forced distillation, arXiv:2410.10819 Eq. 3).
        let mut hidden_seq: Vec<Vec<f32>> = token_embeddings.to_vec();

        for (l, layer) in self.layers.iter().enumerate() {
            // Project Q, K, V for every token in the sequence.
            let mut q_all = vec![vec![0.0_f32; seq_len * d]; num_q];
            let mut k_all = vec![vec![0.0_f32; seq_len * d]; num_kv];
            let mut v_all = vec![vec![0.0_f32; seq_len * d]; num_kv];

            let mut q_buf = vec![0.0_f32; num_q * d];
            let mut k_buf = vec![0.0_f32; num_kv * d];
            let mut v_buf = vec![0.0_f32; num_kv * d];

            for (pos, h_vec) in hidden_seq.iter().enumerate() {
                let normed = crate::attention::rms_norm(h_vec);
                layer.project_qkv(&normed, &mut q_buf, &mut k_buf, &mut v_buf);
                for qh in 0..num_q {
                    q_all[qh][pos * d..(pos + 1) * d].copy_from_slice(&q_buf[qh * d..(qh + 1) * d]);
                }
                for kvh in 0..num_kv {
                    k_all[kvh][pos * d..(pos + 1) * d]
                        .copy_from_slice(&k_buf[kvh * d..(kvh + 1) * d]);
                    v_all[kvh][pos * d..(pos + 1) * d]
                        .copy_from_slice(&v_buf[kvh * d..(kvh + 1) * d]);
                }
            }

            // Record full-vs-streaming discrepancy for each KV head at eval_positions.
            let mut full_group = vec![0.0_f32; group * d];
            let mut stream_group = vec![0.0_f32; group * d];
            let mut diff_group = vec![0.0_f32; group * d];
            let mut diff_proj = vec![0.0_f32; self.d_model];

            for &pos in eval_positions {
                if pos >= seq_len {
                    continue;
                }
                for kvh in 0..num_kv {
                    let decay = layer.kv_pos_decay[kvh];
                    for g in 0..group {
                        let qh = kvh * group + g;
                        let q_slice = &q_all[qh][pos * d..(pos + 1) * d];
                        sdpa_head_masked(
                            q_slice,
                            &k_all[kvh],
                            &v_all[kvh],
                            d,
                            pos,
                            decay,
                            None,
                            &mut full_group[g * d..(g + 1) * d],
                        );
                        sdpa_head_masked(
                            q_slice,
                            &k_all[kvh],
                            &v_all[kvh],
                            d,
                            pos,
                            decay,
                            Some((sink_tokens, window_tokens)),
                            &mut stream_group[g * d..(g + 1) * d],
                        );
                    }
                    for i in 0..group * d {
                        diff_group[i] = full_group[i] - stream_group[i];
                    }
                    layer.project_kv_group_output(kvh, &diff_group, &mut diff_proj);
                    discrepancies[l][kvh].push(diff_proj.clone());
                }
            }

            // Advance hidden_seq using teacher (full) attention for next layer.
            if l + 1 < num_l {
                let mut attn_concat = vec![0.0_f32; num_q * d];
                let mut proj_out = vec![0.0_f32; self.d_model];
                for (pos, h_vec) in hidden_seq.iter_mut().enumerate() {
                    for qh in 0..num_q {
                        let kvh = qh / group;
                        let q_slice = &q_all[qh][pos * d..(pos + 1) * d];
                        sdpa_head_masked(
                            q_slice,
                            &k_all[kvh],
                            &v_all[kvh],
                            d,
                            pos,
                            layer.kv_pos_decay[kvh],
                            None,
                            &mut attn_concat[qh * d..(qh + 1) * d],
                        );
                    }
                    layer.project_output(&attn_concat, &mut proj_out);
                    for i in 0..self.d_model {
                        h_vec[i] += 0.35 * proj_out[i];
                    }
                }
            }
        }

        Ok(discrepancies)
    }
}

