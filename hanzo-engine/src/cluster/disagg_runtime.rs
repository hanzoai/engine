//! Self-contained disaggregated runtime engine wrapper owning a live [`CacheEngine`],
//! [`KVCacheManager`], optional [`HybridCache`], and [`LocalEngineContract`].

use hanzo_ml::{DType, Device, Tensor};

use crate::kv_cache::{
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
};
use crate::paged_attention::{
    CacheConfig, CacheEngine, KVCacheManager, KvCacheLayout, KvLayers, ModelConfigMetadata,
    PagedCacheType,
};

use super::{
    export_hzhs_state, import_hzhs_state_allocating, DisaggContractBinding, DisaggError,
    HzhsExportParams, HzhsExportResult, HzhsHydrationResult, LocalEngineContract,
};

/// Owns a live [`CacheEngine`], [`KVCacheManager`], optional [`HybridCache`], and
/// [`LocalEngineContract`] for server-side disaggregated prefill export and decode hydration.
pub struct DisaggRuntimeEngine {
    pub cache_engine: CacheEngine,
    pub kv_manager: KVCacheManager,
    pub hybrid_cache: Option<HybridCache>,
    pub cache_type: PagedCacheType,
    pub block_size: usize,
    pub contract: LocalEngineContract,
    next_request_id: usize,
}

impl DisaggRuntimeEngine {
    pub fn new(
        cache_engine: CacheEngine,
        kv_manager: KVCacheManager,
        hybrid_cache: Option<HybridCache>,
        cache_type: PagedCacheType,
        contract: LocalEngineContract,
    ) -> Self {
        let block_size = kv_manager.block_size();
        Self {
            cache_engine,
            kv_manager,
            hybrid_cache,
            cache_type,
            block_size,
            contract,
            next_request_id: 1,
        }
    }

    /// Constructs a real CPU-backed hybrid Zen 7-style runtime engine (interleaved GDN F32
    /// recurrent + Conv1D layers and PagedAttention KV layers) for deterministic CPU testing
    /// and local disaggregated serving.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_cpu(
        num_gpu_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_attn_layers: usize,
        num_gdn_layers: usize,
        kv_dtype: DType,
        cache_type: PagedCacheType,
        contract: LocalEngineContract,
    ) -> Result<Self, DisaggError> {
        let total_layers = num_attn_layers + num_gdn_layers;
        let mut layer_types = Vec::with_capacity(total_layers);
        let mut attn_indices = Vec::with_capacity(num_attn_layers);
        for i in 0..total_layers {
            if i < num_gdn_layers {
                layer_types.push(HybridLayerType::Recurrent);
            } else {
                layer_types.push(HybridLayerType::Attention);
                attn_indices.push(i);
            }
        }
        let model_cfg = KvLayers::new(
            ModelConfigMetadata {
                max_seq_len: num_gpu_blocks * block_size,
                num_layers: total_layers,
                hidden_size: num_kv_heads * head_dim,
                num_kv_heads,
                num_attn_heads: num_kv_heads,
                sliding_window: None,
                k_head_dim: head_dim,
                v_head_dim: head_dim,
                kv_cache_layout: KvCacheLayout::StandardNoFlashInfer,
            },
            attn_indices,
        );
        let cache_cfg = CacheConfig {
            block_size,
            num_gpu_blocks,
            cache_type,
            backing: Default::default(),
        };
        let cache_engine = CacheEngine::new(&model_cfg, &cache_cfg, kv_dtype, &Device::Cpu, vec![])
            .map_err(|e| DisaggError::StateIo {
                reason: format!("CacheEngine::new failed: {e}"),
            })?;
        let mut kv_manager = KVCacheManager::new(num_gpu_blocks, block_size, false, vec![0]);
        kv_manager
            .block_pool_mut()
            .back_with(cache_engine.clone());

        let hybrid_cache = if num_gdn_layers > 0 {
            let rec_cfg = RecurrentLayerConfig {
                conv_dim: 4,
                conv_width: 4,
                state_dims: vec![2, 2, 2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            };
            let hc_cfg =
                HybridCacheConfig::uniform(layer_types, num_gpu_blocks * block_size, rec_cfg);
            Some(
                HybridCache::new(hc_cfg, &Device::Cpu).map_err(|e| DisaggError::StateIo {
                    reason: format!("HybridCache::new failed: {e}"),
                })?,
            )
        } else {
            None
        };

        Ok(Self::new(
            cache_engine,
            kv_manager,
            hybrid_cache,
            cache_type,
            contract,
        ))
    }

    /// Runs a deterministic prefill write for `prompt_tokens` into freshly allocated PagedAttention
    /// blocks + `HybridCache` recurrent slot, exports the verified `HZHS` v1 envelope, and
    /// releases the temporary prefill blocks/slot.
    #[allow(clippy::cast_precision_loss)]
    pub fn prefill_and_export(
        &mut self,
        prompt_tokens: &[u32],
        binding: &DisaggContractBinding,
    ) -> Result<HzhsExportResult, DisaggError> {
        let req_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        let alloc_tokens = prompt_tokens.len().max(1);

        let Some(block_ids) = self.kv_manager.allocate_slots(req_id, alloc_tokens, &[]) else {
            return Err(DisaggError::StateIo {
                reason: "prefill engine has insufficient free KV blocks".to_string(),
            });
        };

        // Deterministically seed allocated KV blocks from prompt_tokens so prefill outputs are
        // reproducible and bit-exact across export -> import round-trips.
        let seed_sum: u64 = prompt_tokens
            .iter()
            .enumerate()
            .fold(17u64, |acc, (i, &t)| {
                acc.wrapping_mul(31)
                    .wrapping_add(u64::from(t))
                    .wrapping_add(u64::try_from(i).unwrap_or(0))
            });
        {
            let guard = self.cache_engine.get_kv_cache();
            for (layer_idx, (k_cache, v_cache)) in guard.iter().enumerate() {
                if k_cache.elem_count() == 0 {
                    continue;
                }
                let mut k_shape = vec![1usize];
                k_shape.extend_from_slice(&k_cache.dims()[1..]);
                let mut v_shape = vec![1usize];
                v_shape.extend_from_slice(&v_cache.dims()[1..]);
                let k_elems: usize = k_shape.iter().product();
                let v_elems: usize = v_shape.iter().product();
                for (bi, &block_id) in block_ids.iter().enumerate() {
                    let base = seed_sum
                        .wrapping_add((layer_idx as u64).wrapping_mul(1009))
                        .wrapping_add((bi as u64).wrapping_mul(131));
                    let k_vals: Vec<f32> = (0..k_elems)
                        .map(|j| (((base.wrapping_add(j as u64)) % 251) as f32 - 125.0) * 0.01)
                        .collect();
                    let v_vals: Vec<f32> = (0..v_elems)
                        .map(|j| (((base.wrapping_add(7 + j as u64)) % 251) as f32 - 125.0) * 0.01)
                        .collect();
                    let k_blk = Tensor::from_vec(k_vals, k_shape.as_slice(), k_cache.device())
                        .and_then(|t| t.to_dtype(k_cache.dtype()))
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("seed K block failed: {e}"),
                        })?;
                    let v_blk = Tensor::from_vec(v_vals, v_shape.as_slice(), v_cache.device())
                        .and_then(|t| t.to_dtype(v_cache.dtype()))
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("seed V block failed: {e}"),
                        })?;
                    k_cache
                        .slice_set(&k_blk, 0, block_id)
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("write K block failed: {e}"),
                        })?;
                    v_cache
                        .slice_set(&v_blk, 0, block_id)
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("write V block failed: {e}"),
                        })?;
                }
            }
        }

        let recurrent_slot = if let Some(hc) = self.hybrid_cache.as_mut() {
            let slot = hc.allocate_seq().ok_or_else(|| {
                self.kv_manager.free(req_id);
                DisaggError::StateIo {
                    reason: "prefill HybridCache has no free recurrent slot".to_string(),
                }
            })?;
            let slot_u32 = u32::try_from(slot).unwrap_or(0);
            for (layer_idx, cache) in hc.caches.iter_mut().enumerate() {
                let HybridLayerCache::Recurrent(pool) = cache else {
                    continue;
                };
                if !pool.is_materialized() {
                    continue;
                }
                let conv_elems = pool.config().conv_dim * pool.config().conv_width;
                let conv_vals: Vec<f32> = (0..conv_elems)
                    .map(|j| {
                        (((seed_sum
                            .wrapping_add((layer_idx as u64).wrapping_mul(53))
                            .wrapping_add(j as u64))
                            % 199) as f32
                            - 99.0)
                            * 0.02
                    })
                    .collect();
                let conv_t = Tensor::from_vec(
                    conv_vals,
                    (1, pool.config().conv_dim, pool.config().conv_width),
                    pool.device(),
                )
                .and_then(|t| t.to_dtype(pool.config().conv_dtype))
                .map_err(|e| DisaggError::StateIo {
                    reason: format!("seed Conv1D failed: {e}"),
                })?;
                pool.scatter_conv_state(&[slot_u32], &conv_t).map_err(|e| {
                    DisaggError::StateIo {
                        reason: format!("scatter Conv1D failed: {e}"),
                    }
                })?;
                if !pool.conv_only() {
                    let mut shape = vec![1usize];
                    shape.extend_from_slice(&pool.config().state_dims);
                    let rec_elems: usize = shape.iter().product();
                    let rec_vals: Vec<f32> = (0..rec_elems)
                        .map(|j| {
                            (((seed_sum
                                .wrapping_add((layer_idx as u64).wrapping_mul(97))
                                .wrapping_add(j as u64))
                                % 211) as f32
                                - 105.0)
                                * 0.015
                        })
                        .collect();
                    let rec_t = Tensor::from_vec(rec_vals, shape.as_slice(), pool.device())
                        .and_then(|t| t.to_dtype(pool.config().state_dtype))
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("seed GDN failed: {e}"),
                        })?;
                    pool.scatter_recurrent_state(&[slot_u32], &rec_t)
                        .map_err(|e| DisaggError::StateIo {
                            reason: format!("scatter GDN failed: {e}"),
                        })?;
                }
                pool.set_seqlen_offset(slot, prompt_tokens.len());
            }
            Some(slot)
        } else {
            None
        };

        let export = export_hzhs_state(
            &self.cache_engine,
            self.hybrid_cache.as_ref(),
            &HzhsExportParams {
                prompt_tokens,
                block_size: self.block_size,
                cache_type: self.cache_type,
                block_ids: &block_ids,
                recurrent_slot_idx: recurrent_slot,
                contract: binding,
            },
        );

        // Release prefill worker's temporary blocks and recurrent slot after export.
        self.kv_manager.free(req_id);
        if let (Some(hc), Some(slot)) = (self.hybrid_cache.as_mut(), recurrent_slot) {
            hc.free_seq(slot);
        }

        export
    }

    /// Strictly verifies and hydrates an incoming `HZHS` v1 wire payload into this decode engine,
    /// returning `(request_id, allocated_block_ids, HzhsHydrationResult)`.
    pub fn hydrate_from_hzhs(
        &mut self,
        wire_bytes: &[u8],
        max_payload_bytes: usize,
    ) -> Result<(usize, Vec<usize>, HzhsHydrationResult), DisaggError> {
        let req_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        let (block_ids, hydrated) = import_hzhs_state_allocating(
            wire_bytes,
            &self.cache_engine,
            &mut self.kv_manager,
            req_id,
            self.hybrid_cache.as_mut(),
            self.cache_type,
            &self.contract,
            max_payload_bytes,
        )?;
        Ok((req_id, block_ids, hydrated))
    }

    /// Releases a hydrated decode request's KV blocks and optional recurrent slot once decoding
    /// completes.
    pub fn release_hydrated(&mut self, request_id: usize, recurrent_slot_idx: Option<usize>) {
        self.kv_manager.free(request_id);
        if let (Some(hc), Some(slot)) = (self.hybrid_cache.as_mut(), recurrent_slot_idx) {
            hc.free_seq(slot);
        }
    }
}
