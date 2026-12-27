//! Helper routines for request admission, tokenization/detokenization, preallocated cache setup,
//! reasoning parser configuration, and fit validation.
//!
//! Extracted from `engine/add_request.rs` so every engine module stays focused and `<= 1,000` lines.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use either::Either;
use hanzo_ml::Tensor;
use tokio::sync::mpsc::Sender;
use tracing::warn;

use crate::{
    get_mut_arcmutex,
    pipeline::{KvCache, NormalCache, SupportedModality},
    prefix_cacher::MatchingCache,
    request::{DetokenizationRequest, TokenizationRequest},
    sequence::Sequence,
    ModelCategory, RequestMessage, Response, StopTokens,
};

use super::Engine;

impl Engine {
    /// Wrap a streaming request's downstream `Sender<Response>` through [`AsyncStreamRelay`] when
    /// `OVERLAP_SCHED` is enabled, pruning finished relay handles to keep `self.handles` bounded.
    pub(super) fn wrap_streaming_responder(
        &self,
        is_streaming: bool,
        downstream: Sender<Response>,
    ) -> Sender<Response> {
        if !is_streaming || !self.async_stream_relay.is_enabled() {
            return downstream;
        }
        let (tx, handle) = self.async_stream_relay.wrap_streaming_responder(downstream);
        if let Some(h) = handle {
            let mut handles = get_mut_arcmutex!(self.handles);
            handles.retain(|existing| !existing.is_finished());
            handles.push(h);
        }
        tx
    }

    /// Resolve `StopTokens` into `(stop_token_ids, stop_strings)`, validating against the token
    /// trie and sending a `ValidationError` to `response` if invalid.
    pub(super) async fn resolve_stop_tokens(
        &self,
        stop_toks: &Option<StopTokens>,
        response: &Sender<Response>,
    ) -> Result<(Vec<u32>, Vec<String>), ()> {
        match stop_toks {
            None => Ok((vec![], vec![])),
            Some(StopTokens::Ids(ref i)) => {
                let tok_env = get_mut_arcmutex!(self.pipeline).get_metadata().tok_env();
                for id in i {
                    if let Some(tok_env) = tok_env.as_ref() {
                        let tok_trie = tok_env.tok_trie();
                        if tok_trie.has_extensions(tok_trie.token(*id)) {
                            response
                                .send(Response::ValidationError(
                                    format!(
                                        "Stop token {:?} is also a prefix of other tokens and cannot be used as a stop token.",
                                        tok_trie.token_str(*id)
                                    )
                                    .into(),
                                ))
                                .await
                                .unwrap_or_else(|_| warn!("Receiver disconnected"));
                            return Err(());
                        }
                    }
                }
                Ok((i.clone(), vec![]))
            }
            Some(StopTokens::Seqs(ref s)) => {
                let mut stop_toks = Vec::new();
                let mut stop_strings: Vec<String> = Vec::new();
                let (tok_env, tokenizer) = {
                    let pipeline = get_mut_arcmutex!(self.pipeline);
                    (pipeline.get_metadata().tok_env(), pipeline.tokenizer())
                };
                for stop_txt in s {
                    let Some(tokenizer) = &tokenizer else {
                        response
                            .send(Response::ValidationError(
                                "Completion requests require the pipeline to have a tokenizer"
                                    .into(),
                            ))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return Err(());
                    };
                    let toks = match tokenizer.encode_fast(stop_txt.to_string(), true) {
                        Ok(enc) => enc.get_ids().to_vec(),
                        Err(e) => {
                            let _ = response.send(Response::InternalError(e)).await;
                            return Err(());
                        }
                    };
                    if toks.len() == 1 {
                        if tok_env.as_ref().is_some_and(|tok_env| {
                            let tok_trie = tok_env.tok_trie();
                            tok_trie.has_extensions(tok_trie.token(toks[0]))
                        }) {
                            stop_strings.push(stop_txt.clone());
                        } else {
                            stop_toks.push(toks[0]);
                        }
                    } else {
                        stop_strings.push(stop_txt.clone());
                    }
                }
                Ok((stop_toks, stop_strings))
            }
        }
    }

    /// Build preallocated per-layer KV tensors for non-paged `NormalCache` sequences.
    pub(super) async fn build_seq_preallocated_cache(
        &self,
        prompt_len: usize,
        response: &Sender<Response>,
    ) -> Result<Option<Vec<Option<(Tensor, Tensor)>>>, ()> {
        if !matches!(
            get_mut_arcmutex!(self.pipeline).category(),
            ModelCategory::Text | ModelCategory::Multimodal { .. }
        ) {
            return Ok(None);
        }

        let (metadata, device, needs_preallocated_cache) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            let needs_preallocated_cache = match pipeline.cache() {
                crate::pipeline::EitherCache::Normal(normal) => normal
                    .lock()
                    .unwrap()
                    .0
                    .iter()
                    .map(|cache| matches!(cache, KvCache::Normal { .. }))
                    .collect(),
                _ => Vec::new(),
            };
            (
                pipeline.get_metadata(),
                pipeline.device(),
                needs_preallocated_cache,
            )
        };
        let model_metadata = metadata
            .model_metadata
            .as_ref()
            .expect("If a model has a NormalCache it must have a model metadata");
        let required_blocks = prompt_len.div_ceil(NormalCache::CACHE_GROW_SIZE);
        let max_seq_len = required_blocks * NormalCache::CACHE_GROW_SIZE;
        let dtype = metadata.activation_dtype;
        let mut layer_caches = Vec::with_capacity(model_metadata.num_layers());
        for layer_idx in 0..model_metadata.num_layers() {
            if !needs_preallocated_cache
                .get(layer_idx)
                .copied()
                .unwrap_or(false)
                || !model_metadata.uses_own_kv_cache_for_layer(layer_idx)
            {
                layer_caches.push(None);
                continue;
            }

            let k_shape = (
                1usize,
                model_metadata.num_kv_heads_for_layer(layer_idx),
                max_seq_len,
                model_metadata.k_head_dim_for_layer(layer_idx),
            );
            let v_shape = (
                1usize,
                model_metadata.num_kv_heads_for_layer(layer_idx),
                max_seq_len,
                model_metadata.v_head_dim_for_layer(layer_idx),
            );

            let k_seq_cache = match Tensor::zeros(k_shape, dtype, &device) {
                Ok(x) => x,
                Err(_) => {
                    response
                        .send(Response::InternalError(
                            "Failed to allocate preallocated KV cache."
                                .to_string()
                                .into(),
                        ))
                        .await
                        .unwrap_or_else(|_| warn!("Receiver disconnected"));
                    return Err(());
                }
            };
            let v_seq_cache = if k_shape == v_shape {
                k_seq_cache.clone()
            } else {
                match Tensor::zeros(v_shape, dtype, &device) {
                    Ok(x) => x,
                    Err(_) => {
                        response
                            .send(Response::InternalError(
                                "Failed to allocate preallocated KV cache."
                                    .to_string()
                                    .into(),
                            ))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return Err(());
                    }
                }
            };
            layer_caches.push(Some((k_seq_cache, v_seq_cache)));
        }
        Ok(Some(layer_caches))
    }

    /// Configure Harmony, Gemma channel, Gemma turn, or `<think>` reasoning parsers and budget
    /// tracking on `seq`, returning the pipeline's tokenizer when available.
    pub(super) fn configure_sequence_reasoning(
        &self,
        seq: &mut Sequence,
    ) -> Option<std::sync::Arc<tokenizers::Tokenizer>> {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if let Some(chat_template) = pipeline.get_chat_template() {
            if let Some(format) =
                crate::reasoning_parsers::format::ReasoningFormat::from_template(&chat_template)
            {
                if matches!(
                    format,
                    crate::reasoning_parsers::format::ReasoningFormat::Harmony
                ) {
                    if !crate::reasoning_parsers::harmony::is_harmony_encoding_ready() {
                        if let Err(e) = tokio::task::block_in_place(|| {
                            crate::reasoning_parsers::harmony::prewarm_harmony_encoding();
                            Ok::<(), anyhow::Error>(())
                        }) {
                            warn!("Failed to initialize Harmony encoding: {e}");
                        }
                    }
                    match crate::reasoning_parsers::HarmonyContext::new() {
                        Ok(ctx) => seq.enable_reasoning(
                            crate::reasoning_parsers::ReasoningMode::Harmony,
                            Box::new(ctx),
                        ),
                        Err(e) => warn!("Failed to enable Harmony mode: {e}"),
                    }
                    seq.enable_harmony_reasoning_budget();
                } else if let Some(ctx) = format.tag_parser(seq.get_initial_prompt()) {
                    seq.enable_tag_reasoning_budget(ctx.clone());
                    seq.enable_reasoning(
                        crate::reasoning_parsers::ReasoningMode::TagBased,
                        Box::new(ctx),
                    );
                }
            }
        }
        pipeline.tokenizer()
    }

    /// Look up and restore non-paged sequence prefix cache (and hybrid recurrent snapshot if any).
    pub(super) async fn apply_normal_prefix_cache(
        &self,
        mut seq: Sequence,
        has_memory_session: bool,
        response: &Sender<Response>,
    ) -> Option<Sequence> {
        let (prefill_cache, looked_up) = if has_memory_session {
            (None, false)
        } else {
            let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);
            let found = match prefix_cacher.search_for_matching_cache(
                seq.get_toks(),
                seq.cache_salt(),
                seq.image_hashes(),
                seq.audio_hashes(),
                seq.video_hashes(),
            ) {
                Ok(v) => v,
                Err(e) => {
                    let _ = response.send(Response::InternalError(e.into())).await;
                    return None;
                }
            };
            (found, prefix_cacher.holds_sequences())
        };
        if looked_up {
            let cached = match &prefill_cache {
                Some(MatchingCache::Normal { offset, .. }) => *offset,
                None => 0,
            };
            self.logger.add_prefix_lookup(cached);
        }

        seq = match prefill_cache {
            Some(MatchingCache::Normal {
                normal,
                recurrent_snapshots,
                prefix_checkpoints,
                images_to_keep,
                audios_to_keep,
                videos_to_keep,
                toks,
                offset,
            }) => {
                let mut restore_ok = true;
                if let Some(snapshots) = recurrent_snapshots {
                    let pipeline = get_mut_arcmutex!(self.pipeline);
                    if !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache() {
                        let mut hybrid_cache = pipeline.cache().hybrid();
                        let slot_idx = seq.recurrent_state_idx().or_else(|| {
                            let idx = hybrid_cache.allocate_seq();
                            if let Some(slot) = idx {
                                seq.set_recurrent_state_idx(Some(slot));
                            }
                            idx
                        });
                        if let Some(slot_idx) = slot_idx {
                            if let Err(e) =
                                hybrid_cache.restore_recurrent_state(slot_idx, &snapshots)
                            {
                                tracing::warn!(
                                    "Failed to restore recurrent state from prefix cache: {e}; falling back to full prefill"
                                );
                                restore_ok = false;
                            }
                        } else {
                            tracing::warn!(
                                "No recurrent state slot available for prefix-cache hit on sequence {}; falling back to full prefill",
                                seq.id()
                            );
                            restore_ok = false;
                        }
                    }
                }

                if restore_ok {
                    if !prefix_checkpoints.is_empty() {
                        get_mut_arcmutex!(self.prefix_cacher)
                            .stage_shared_recurrent_checkpoints(*seq.id(), prefix_checkpoints);
                    }
                    seq.keep_num_images(images_to_keep);
                    seq.keep_num_audios(audios_to_keep);
                    seq.keep_num_videos(videos_to_keep);
                    seq.prefill_v2_normal(normal, toks, offset)
                } else {
                    seq
                }
            }
            None => seq,
        };
        Some(seq)
    }

    pub(super) async fn tokenize_text(&self, request: TokenizationRequest) {
        match request.text {
            Either::Left(messages) => {
                let pipeline = &*get_mut_arcmutex!(self.pipeline);
                let tools = request.tools.unwrap_or_default();
                let template = pipeline.get_processor().process(
                    pipeline,
                    messages,
                    request.add_generation_prompt,
                    request.add_special_tokens,
                    request.enable_thinking,
                    request.reasoning_effort,
                    request.preserve_thinking,
                    tools,
                );
                let toks = match template {
                    Ok((toks, _)) => toks,
                    Err(e) => {
                        request
                            .response
                            .send(Err(e))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return;
                    }
                };
                request
                    .response
                    .send(Ok(toks))
                    .await
                    .expect("Sender disconnected unexpectedly!");
            }
            Either::Right(text) => {
                let pipeline = &*get_mut_arcmutex!(self.pipeline);
                let tokenizer = pipeline.tokenizer();
                let tokenizer = match tokenizer {
                    Some(tokenizer) => tokenizer,
                    None => {
                        request
                            .response
                            .send(Err(anyhow::Error::msg(
                                "Pipeline does not include a toksnizer.",
                            )))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return;
                    }
                };
                let toks = crate::utils::fast_tokenizer::encode_prompt_cached(
                    &tokenizer,
                    &text,
                    request.add_special_tokens,
                );
                let toks = match toks {
                    Ok(toks) => toks,
                    Err(e) => {
                        request
                            .response
                            .send(Err(e))
                            .await
                            .unwrap_or_else(|_| warn!("Receiver disconnected"));
                        return;
                    }
                };
                request
                    .response
                    .send(Ok(toks))
                    .await
                    .expect("Sender disconnected unexpectedly!");
            }
        };
    }

    pub(super) async fn detokenize_text(&self, request: DetokenizationRequest) {
        let tokenizer = get_mut_arcmutex!(self.pipeline).tokenizer();
        self.async_stream_relay
            .dispatch_detokenize_request(tokenizer, request)
            .await;
    }
}

/// Bypass hidden-state-capturing drafters (DFlash 2 / DSpark) for looped `passes > 1` sequences
/// so they decode serially at the requested loop depth instead of failing with a hidden-capture
/// error, while keeping `passes == 1` requests on full-speed speculative decoding.
pub(super) fn should_force_serial_for_request(
    explicit_serial: bool,
    passes: usize,
    drafter: Option<&crate::speculative::SpeculativeAttachInfo>,
) -> bool {
    explicit_serial
        || (passes > 1
            && drafter
                .is_some_and(crate::speculative::SpeculativeAttachInfo::requires_hidden_capture))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn resolve_passes_with_mode(
    limits: Option<crate::recurrence::Limits>,
    trained_passes: Option<usize>,
    request: Option<crate::recurrence::Passes>,
    reasoning_effort: Option<&str>,
    server_mode: crate::recurrence::LoopMode,
) -> Result<(usize, bool, crate::recurrence::LoopMode), String> {
    resolve_passes_with_mode_and_thinking(
        limits,
        trained_passes,
        request,
        reasoning_effort,
        true,
        server_mode,
    )
}

pub(super) fn resolve_passes_with_mode_and_thinking(
    limits: Option<crate::recurrence::Limits>,
    trained_passes: Option<usize>,
    request: Option<crate::recurrence::Passes>,
    reasoning_effort: Option<&str>,
    thinking_enabled: bool,
    server_mode: crate::recurrence::LoopMode,
) -> Result<(usize, bool, crate::recurrence::LoopMode), String> {
    if request.is_none() && !thinking_enabled {
        return Ok((1, false, crate::recurrence::LoopMode::Fixed));
    }
    let allow_effort_loops = crate::recurrence::effort_loops_enabled();
    match limits {
        Some(l) => l.resolve_request_with_mode(
            request,
            reasoning_effort,
            trained_passes,
            allow_effort_loops,
            server_mode,
        ),
        None => {
            if matches!(
                request,
                Some(crate::recurrence::Passes::Auto | crate::recurrence::Passes::Adaptive)
            ) {
                return Err(
                    "passes=\"auto\"/\"adaptive\" requires compatible loop weights; this model has no loop"
                        .to_string(),
                );
            }
            crate::recurrence::Limits { default: 1, max: 1 }
                .resolve_request_with_mode(
                    request,
                    reasoning_effort,
                    None,
                    allow_effort_loops,
                    crate::recurrence::LoopMode::Fixed,
                )
                .map_err(|e| format!("{e}; this model has no loop"))
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn resolve_passes(
    limits: Option<crate::recurrence::Limits>,
    trained_passes: Option<usize>,
    request: Option<crate::recurrence::Passes>,
    reasoning_effort: Option<&str>,
) -> Result<(usize, bool), String> {
    resolve_passes_with_mode(
        limits,
        trained_passes,
        request,
        reasoning_effort,
        crate::recurrence::LoopMode::Fixed,
    )
    .map(|(n, auto, _)| (n, auto))
}

pub(super) fn unreadable_input(
    messages: &RequestMessage,
    input: &[SupportedModality],
) -> Option<&'static str> {
    match messages {
        RequestMessage::EmbeddingImage { .. } if !input.contains(&SupportedModality::Vision) => {
            Some("This model embeds text only and cannot read an image. Send text, or use an image embedding model.")
        }
        _ => None,
    }
}

/// Refuses a prompt, or a `max_tokens`, the context cannot hold.
pub(super) fn check_fit_with_unlimited(
    prompt: usize,
    context: usize,
    max_tokens: Option<usize>,
    unlimited_qsa: bool,
) -> Result<(), String> {
    if unlimited_qsa {
        return Ok(());
    }
    if prompt >= context {
        return Err(format!(
            "the prompt does not fit: it is {prompt} tokens and the context is {context}, {} tokens over. Shorten the prompt, or raise the context.",
            prompt - context
        ));
    }
    let room = context - prompt;
    match max_tokens {
        Some(want) if want > room => Err(format!(
            "max_tokens {want} does not fit: prompt is {prompt} tokens and the context is {context}, leaving room for {room}."
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
fn check_fit(prompt: usize, context: usize, max_tokens: Option<usize>) -> Result<(), String> {
    check_fit_with_unlimited(prompt, context, max_tokens, false)
}

#[cfg(test)]
mod tests {
    use super::{check_fit, unreadable_input};
    use crate::{pipeline::SupportedModality, RequestMessage};

    #[test]
    fn a_text_embedder_refuses_an_image() {
        let image = || RequestMessage::EmbeddingImage {
            images: vec![image::DynamicImage::new_rgb8(1, 1)],
        };
        let text = RequestMessage::Embedding {
            prompt: "a query".into(),
        };
        assert!(unreadable_input(&image(), &[SupportedModality::Text]).is_some());
        assert_eq!(
            unreadable_input(&image(), &[SupportedModality::Vision]),
            None
        );
        assert_eq!(unreadable_input(&text, &[SupportedModality::Text]), None);
    }

    #[test]
    fn a_prompt_must_leave_room_for_the_requested_tokens() {
        assert_eq!(check_fit(100, 4096, Some(3996)), Ok(()));
        assert_eq!(check_fit(100, 4096, None), Ok(()));
        assert_eq!(
            check_fit(100, 4096, Some(3997)),
            Err("max_tokens 3997 does not fit: prompt is 100 tokens and the context is 4096, leaving room for 3996.".to_string())
        );
        assert_eq!(
            check_fit(4096, 4096, None),
            Err("the prompt does not fit: it is 4096 tokens and the context is 4096, 0 tokens over. Shorten the prompt, or raise the context.".to_string())
        );
        assert_eq!(
            check_fit(5000, 4096, Some(1)),
            Err("the prompt does not fit: it is 5000 tokens and the context is 4096, 904 tokens over. Shorten the prompt, or raise the context.".to_string())
        );
    }

    #[test]
    fn resolve_passes_keeps_l1_default_and_refuses_auto_on_unlooped_model() {
        use super::resolve_passes;
        use crate::recurrence::{Limits, Passes};

        assert_eq!(resolve_passes(None, None, None, None), Ok((1, false)));
        assert_eq!(
            resolve_passes(None, None, Some(Passes::Count(1)), None),
            Ok((1, false))
        );
        let auto_err = resolve_passes(None, None, Some(Passes::Auto), None)
            .expect_err("passes=auto on unlooped model must fail closed");
        assert!(auto_err.contains("this model has no loop"));
        assert!(resolve_passes(None, None, Some(Passes::Count(2)), None).is_err());

        let lim = Limits { default: 1, max: 3 };
        assert_eq!(
            resolve_passes(Some(lim), Some(3), None, None),
            Ok((1, false))
        );
        assert_eq!(
            resolve_passes(Some(lim), Some(3), Some(Passes::Auto), None),
            Ok((3, true))
        );
        assert_eq!(
            resolve_passes(Some(lim), Some(3), Some(Passes::Count(2)), None),
            Ok((2, false))
        );
        assert!(resolve_passes(Some(lim), Some(3), Some(Passes::Count(4)), None).is_err());
    }

    #[test]
    fn dflash_bypasses_speculation_when_passes_gt_1_and_keeps_dflash_at_passes_1() {
        use super::should_force_serial_for_request;
        use crate::speculative::SpeculativeAttachInfo;

        let dflash = SpeculativeAttachInfo::dflash(16);
        let dspark = SpeculativeAttachInfo::dspark(8, 0.5);
        let lookup = SpeculativeAttachInfo::prompt_lookup(2, 4, 5);

        assert!(!should_force_serial_for_request(false, 1, Some(&dflash)));
        assert!(should_force_serial_for_request(true, 1, Some(&dflash)));

        assert!(should_force_serial_for_request(false, 2, Some(&dflash)));
        assert!(should_force_serial_for_request(false, 3, Some(&dflash)));
        assert!(should_force_serial_for_request(false, 9, Some(&dflash)));
        assert!(should_force_serial_for_request(false, 3, Some(&dspark)));

        assert!(!should_force_serial_for_request(false, 3, Some(&lookup)));
        assert!(!should_force_serial_for_request(false, 3, None));
    }

    #[test]
    fn effort_xhigh_clamps_to_loaded_max_passes_without_error() {
        use super::resolve_passes;
        use crate::recurrence::{Limits, Passes};

        let lim3 = Limits { default: 1, max: 3 };
        if std::env::var_os("ENGINE_ZEN7_EFFORT_LOOPS").is_none() {
            assert_eq!(
                resolve_passes(Some(lim3), Some(3), None, Some("low")),
                Ok((1, false))
            );
            assert_eq!(
                resolve_passes(Some(lim3), Some(3), None, Some("medium")),
                Ok((2, false))
            );
            assert_eq!(
                resolve_passes(Some(lim3), Some(3), None, Some("high")),
                Ok((3, false))
            );
            assert_eq!(
                resolve_passes(Some(lim3), Some(3), None, Some("xhigh")),
                Ok((3, false))
            );
        }
        assert!(resolve_passes(Some(lim3), Some(3), Some(Passes::Count(9)), None).is_err());

        // `enable_thinking == Some(false)` keeps 1 pass unless explicit `passes` overrides.
        assert_eq!(
            super::resolve_passes_with_mode_and_thinking(
                Some(lim3),
                Some(3),
                None,
                Some("high"),
                false,
                crate::recurrence::LoopMode::Adaptive,
            ),
            Ok((1, false, crate::recurrence::LoopMode::Fixed))
        );
        assert_eq!(
            super::resolve_passes_with_mode_and_thinking(
                Some(lim3),
                Some(3),
                Some(Passes::Count(2)),
                Some("high"),
                false,
                crate::recurrence::LoopMode::Fixed,
            ),
            Ok((2, false, crate::recurrence::LoopMode::Fixed))
        );
    }

    #[test]
    fn qsa_unlimited_window_admits_beyond_max_seq_len_and_guards_when_off() {
        use super::check_fit_with_unlimited;
        use crate::kv_cache::QsaSlidingWindowConfig;
        use crate::paged_attention::{CacheConfig, PagedCacheType};
        use crate::pipeline::{GeneralMetadata, Modalities, ModelKind};
        use hanzo_ml::DType;

        let make_meta = |qsa_sliding_capable: bool, paged: bool| GeneralMetadata {
            max_seq_len: 64,
            llg_factory: None,
            no_kv_cache: false,
            no_prefix_cache: false,
            num_hidden_layers: 4,
            eos_tok: vec![1],
            kind: ModelKind::Normal,
            is_xlora: false,
            activation_dtype: DType::BF16,
            sliding_window: None,
            cache_config: if paged {
                Some(CacheConfig {
                    block_size: 16,
                    num_gpu_blocks: 64,
                    cache_type: PagedCacheType::Auto,
                })
            } else {
                None
            },
            cache_engine: None,
            model_metadata: None,
            modalities: Modalities {
                input: vec![SupportedModality::Text],
                output: vec![SupportedModality::Text],
            },
            qsa_sliding_capable,
        };

        {
            let _off = QsaSlidingWindowConfig::scoped_test_override(None);
            let zen7_eager = make_meta(true, false);
            assert!(!zen7_eager.qsa_unlimited_window_active());
            assert!(check_fit_with_unlimited(
                1024,
                zen7_eager.context_len(),
                Some(256),
                zen7_eager.qsa_unlimited_window_active()
            )
            .is_err());
            assert!(check_fit_with_unlimited(
                32,
                zen7_eager.context_len(),
                Some(128),
                zen7_eager.qsa_unlimited_window_active()
            )
            .is_err());
        }

        {
            let _on =
                QsaSlidingWindowConfig::scoped_test_override(Some(QsaSlidingWindowConfig::zen7()));
            let zen7_eager = make_meta(true, false);
            let zen7_paged = make_meta(true, true);
            let non_qsa_eager = make_meta(false, false);

            assert!(zen7_eager.qsa_unlimited_window_active());
            assert!(!zen7_paged.qsa_unlimited_window_active());
            assert!(!non_qsa_eager.qsa_unlimited_window_active());

            assert_eq!(
                check_fit_with_unlimited(
                    1024,
                    zen7_eager.context_len(),
                    Some(1024),
                    zen7_eager.qsa_unlimited_window_active()
                ),
                Ok(())
            );
            assert_eq!(
                check_fit_with_unlimited(
                    500_000,
                    262_144,
                    Some(16_384),
                    zen7_eager.qsa_unlimited_window_active()
                ),
                Ok(())
            );

            assert!(check_fit_with_unlimited(
                1024,
                zen7_paged.context_len(),
                Some(64),
                zen7_paged.qsa_unlimited_window_active()
            )
            .is_err());
            assert!(check_fit_with_unlimited(
                1024,
                non_qsa_eager.context_len(),
                Some(64),
                non_qsa_eager.qsa_unlimited_window_active()
            )
            .is_err());
        }
    }
}
