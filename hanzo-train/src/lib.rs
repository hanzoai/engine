//! `hanzo-train` — native Rust LoRA fine-tuning for the Hanzo engine.
//!
//! A small, Tinker-shaped API over the engine's ML stack (`hanzo-ml` autograd,
//! `hanzo-nn` layers + AdamW). Phase 1 covers one vertical slice: LoRA supervised
//! fine-tuning of a Llama / Qwen2-family decoder (SmolLM2, Qwen2.5), with the base
//! weights frozen and only the LoRA factors trained. A saved adapter is written in
//! PEFT layout so the existing engine loads it for inference.
//!
//! The four primitives ([`create_lora_training_client`], [`TrainingClient::forward_backward`],
//! [`TrainingClient::optim_step`], [`TrainingClient::sample`],
//! [`TrainingClient::save_weights_and_get_sampling_client`]) mirror Thinking Machines' Tinker.

#![deny(warnings)]

pub mod client;
pub mod config;
pub mod data;
pub mod device;
pub mod distill;
mod gdn;
pub mod loader;
pub mod lora;
pub mod loss;
pub mod merge;
pub mod model;
pub mod provenance;
pub mod qat;
pub mod qwen3_5;
pub mod run;
pub mod safeguards;
pub mod save;
pub mod suffix;
pub mod types;
pub mod ui_grpo;
pub mod vision_train;

pub use client::{
    create_lora_training_client, create_lora_training_client_from_engine, HeldOutEval,
    TrainingClient,
};
pub use device::{
    format_device, format_dtype, release_device_cache, resolve_training_dtype,
    select_training_device, select_training_device_and_dtype, TrainDType, TrainDevice,
};
pub use distill::{run_distill, DistillConfig, DistillMode, DistillReport};
pub use loader::BaseModel;
pub use provenance::{
    HardwareFingerprint, MlDsa65Attestation, ProvenanceReceiptInput, TrainingProvenanceReceipt,
    PROVENANCE_RECEIPT_FILENAME, PROVENANCE_RECEIPT_SCHEMA,
};
pub use qat::{pack_ternary_afq2, project_frob_balls, ste_fake_quantize, QatConfig, QatMode};
pub use run::{run_sft, run_sft_with_client, SftConfig, SftReport};
pub use safeguards::{
    cosine_lr, detect_bos_collapse, detect_bos_collapse_detailed,
    detect_bos_collapse_with_targets, plan_training_steps, scheduled_lr, swap_dir_atomic,
    write_json_0644, BestAdapterMeta, BosCollapseReport, DistillSummary, EvalDecision,
    EvalSnapshot, EvalTracker, FirstTokenPred, StepPlan, TrainingSafeguards,
    BEST_ADAPTER_META_FILENAME, DEFAULT_BOS_COLLAPSE_SHARE, DISTILL_SUMMARY_FILENAME,
    MAX_TARGET_EPOCHS, MEMORIZATION_MIN_HELD_OUT_IMPROVEMENT,
};
pub use config::{
    ModelConfig, VisionTrainConfig, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID,
    DEFAULT_VISION_END_TOKEN_ID, DEFAULT_VISION_START_TOKEN_ID,
};
pub use suffix::{resolve_head_chunk_tokens, LayerWeightMode, DEFAULT_HEAD_CHUNK_TOKENS};
pub use types::{
    AdamParams, Datum, ForwardBackwardOutput, LoraConfig, ModelInput, SamplingParams,
    UiActionTarget,
};
pub use ui_grpo::{
    bbox_iou, group_normalize_advantages, grpo_rlvr_token_loss, grpo_ui_group_loss,
    parse_ui_action, score_ui_action, score_ui_response, UiAction, UiGrpoConfig,
    UiGrpoGroupOutput, UiGrpoRollout, UiRewardBreakdown,
};
pub use vision_train::{
    apply_partial_rope_3d, build_mrope_position_ids, compute_interleaved_mrope_cos_sin,
    interleaved_mrope_planes, load_visual_embeds, scatter_visual_embeds, VisualMergerAdapter,
};
