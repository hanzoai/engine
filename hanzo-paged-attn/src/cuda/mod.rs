pub const USE_FP8: bool = cfg!(has_fp8);

mod backend;
mod ffi;

pub use backend::{
    concat_and_cache_mla, context_attention_fwd_mla, copy_blocks, flash_attn_sinks,
    flash_attn_sinks_varlen, flashinfer_decode, flashinfer_decode_scaled, flashinfer_mla_decode,
    flashinfer_prefill, flashinfer_prefill_scaled, gather_kv_cache, gather_kv_cache_flashinfer,
    gather_kv_cache_flashinfer_scaled, gather_kv_cache_tail_into, gather_mla_cache,
    is_flashinfer_cache, kv_scale_update, paged_attention, reshape_and_cache,
    reshape_and_cache_flashinfer, reshape_and_cache_flashinfer_scaled, swap_blocks,
};
