use std::any::Any;

use hanzo_ml::Tensor;

pub(crate) mod clip;
pub(crate) mod conformer;
pub mod delta_cache;
pub mod delta_context;
pub mod delta_session;

pub use delta_cache::{
    gather_dirty_patches, tile_quantized_fnv64, DeltaCacheConfig, DeltaMetrics, DeltaPatchCache,
    DeltaPlan, DeltaPlanKind, DeltaStepStats,
};
pub use delta_context::{
    active_delta_stream_depth, current_delta_stream, DeltaStreamContext, DeltaStreamGuard,
    DeltaStreamScope,
};
pub use delta_session::{
    DeltaRegistrySummary, DeltaSessionConfig, DeltaStreamTelemetry, DeltaViTSessionRegistry,
    DeltaViTTower, DEFAULT_DELTA_SESSION_TTL, DEFAULT_MAX_DELTA_SESSIONS,
    HEADER_DELTA_VIT_DIRTY_RATIO, HEADER_DELTA_VIT_EFFECTIVE_HZ, HEADER_DELTA_VIT_ENCODE_MS,
    HEADER_DELTA_VIT_FLOP_REDUCTION, HEADER_DELTA_VIT_FRAMES, HEADER_DELTA_VIT_FULL_FRAMES,
    HEADER_DELTA_VIT_MODE, HEADER_DELTA_VIT_REUSE_HITS, HEADER_DELTA_VIT_SPARSE_HITS,
    HEADER_DELTA_VIT_STREAM_ID,
};
pub use qwen3_vl::{Qwen3VLVisionConfig, Qwen3VLVisionModel};
pub use zen7_vl::{Zen7VisionConfig, Zen7VisionTower};
pub(crate) mod idefics2;
pub(crate) use idefics2::idefics2_input_processor;
pub(crate) mod image_processor;
pub(crate) mod llava;
pub(crate) mod mllama;
pub(crate) mod phi3;
pub(crate) use phi3::phi3_inputs_processor;
pub(crate) mod preprocessor_config;
pub(crate) mod processor_config;
pub(crate) mod qwen2_5_vl;
pub(crate) mod qwen2vl;
pub(crate) use llava::llava15;
pub(crate) use llava::llava_inputs_processor;
pub(crate) use llava::llava_next;
pub(crate) use llava::llava_next_inputs_processor;
pub(crate) mod idefics3;
pub(crate) mod minicpmo;
pub(crate) mod minicpmo5;
pub(crate) mod phi4;
pub(crate) use phi4::inputs_processor;
pub(crate) mod gemma3;
pub(crate) mod gemma3n;
pub(crate) mod gemma4;
pub(crate) mod llama4;
pub(crate) mod mistral3;
pub(crate) mod qwen3_5;
pub(crate) mod qwen3_5_moe;
pub(crate) mod qwen3_omni;
pub(crate) mod qwen3_vl;
pub(crate) mod qwen3_vl_moe;
pub(crate) mod s3fd;
pub(crate) mod siglip;
pub(crate) mod voxtral;
pub(crate) mod zen7_vl;

use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};

pub(crate) struct ModelInputs {
    pub input_ids: Tensor,
    pub seqlen_offsets: Vec<usize>,
    pub context_lens: Vec<(usize, usize)>,
    pub position_ids: Vec<usize>,
    pub pixel_values: Option<Tensor>,
    pub model_specific_args: Box<dyn Any>,
    pub paged_attn_meta: Option<PagedAttentionInputMetadata>,
    pub flash_meta: FlashParams,
}
