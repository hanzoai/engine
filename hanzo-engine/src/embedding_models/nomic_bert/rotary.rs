//! Partial RoPE: one cache per device, applied to query and key.

use hanzo_ml::{DType, Device, Result, Tensor};
use std::{collections::HashMap, sync::Arc};

use super::config::NomicBertConfig;
use crate::{device_map::DeviceMapper, layers::RotaryEmbedding};

/// One RoPE cache per device, shared by the layers on it.
pub(super) fn rope_caches(
    cfg: &NomicBertConfig,
    mapper: &dyn DeviceMapper,
    real_device: &Device,
    dtype: DType,
) -> Result<HashMap<hanzo_ml::DeviceLocation, Arc<RotaryEmbedding>>> {
    let mut ropes = HashMap::new();
    for layer_idx in 0..cfg.n_layer {
        let device = mapper.device_for(layer_idx, false).unwrap_or(real_device);
        if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(device.location()) {
            e.insert(Arc::new(RotaryEmbedding::new_partial(
                cfg.rotary_emb_base as f32,
                cfg.rotary_dim(),
                cfg.n_positions,
                device,
                !cfg.rotary_emb_interleaved,
                dtype,
            )?));
        }
    }
    Ok(ropes)
}

/// Rotate the leading head dimensions of `query` and `key` (`[B, H, L, D]`).
pub(super) fn apply_rope(
    rotary_emb: &RotaryEmbedding,
    query: &Tensor,
    key: &Tensor,
    is_neox: bool,
) -> Result<(Tensor, Tensor)> {
    let (batch_size, _, seq_len, _) = query.dims4()?;
    // The cache holds rotary_dim/2 columns, so later dimensions pass through unrotated.
    let (cos, sin) = rotary_emb.get_cos_sin()?;
    let mut cos = cos.narrow(0, 0, seq_len)?;
    let mut sin = sin.narrow(0, 0, seq_len)?;
    // The CUDA kernel takes one cache row for every token in the batch.
    if query.device().is_cuda() && batch_size > 1 {
        cos = cos.repeat((batch_size, 1))?;
        sin = sin.repeat((batch_size, 1))?;
    }
    let (query, key) = crate::layers::apply_rotary_selected_qk(query, key, &cos, &sin, is_neox)?;
    // The CUDA rotary kernel returns a transposed view.
    Ok((query.contiguous()?, key.contiguous()?))
}
