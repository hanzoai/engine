#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use crate::{
    diffusion_models::animation::AnimationGenerationParams,
    request::NormalRequest,
    sequence::SeqStepType,
    tools::{ToolCallingMatcher, ToolChoice},
    ModelCategory, RequestMessage, Response,
};
use hanzo_audio::AudioInput;
use std::{
    ops::Deref,
    sync::{atomic::Ordering, Arc},
    time::{SystemTime, UNIX_EPOCH},
};
use tracing::warn;

use crate::{
    get_mut_arcmutex, handle_seq_error,
    request::Request,
    sampler::Sampler,
    sequence::{Sequence, SequenceGroup},
};

use super::{
    add_request_helpers::{
        check_fit_with_unlimited, resolve_passes_with_mode_and_thinking,
        should_force_serial_for_request, unreadable_input,
    },
    agentic_loop, Engine, TERMINATE_ALL_NEXT_STEP,
};

impl Engine {
    pub async fn handle_request(self: Arc<Self>, request: Request) {
        match request {
            Request::Normal(request) => {
                let is_chat = matches!(
                    &request.messages,
                    RequestMessage::Chat { .. } | RequestMessage::MultimodalChat { .. }
                );
                let in_agentic_loop =
                    request.max_tool_rounds == agentic_loop::AGENTIC_LOOP_REENTRY_SENTINEL;
                let has_tooling = !self.tool_callbacks.is_empty()
                    && request.tools.as_ref().is_some_and(|t| !t.is_empty());
                let has_search = request.web_search_options.is_some();
                let has_code_exec =
                    request.enable_code_execution && !self.tool_callbacks.is_empty();
                let has_agentic =
                    request.max_tool_rounds.is_some() || request.tool_dispatch_url.is_some();

                if is_chat
                    && !in_agentic_loop
                    && (has_search || has_tooling || has_code_exec || has_agentic)
                {
                    agentic_loop::agentic_loop(self.clone(), *request).await;
                } else if request.files.as_ref().is_some_and(|f| !f.is_empty()) {
                    // `request.files` is set but nothing would produce them. Reject rather than silently degrading to a plain chat.
                    let _ = request
                        .response
                        .send(crate::Response::ValidationError(
                            "request.files is set but no agentic surface is enabled \
                             (enable_code_execution / tools / web_search / \
                             max_tool_rounds / tool_dispatch_url). Files cannot be \
                             produced without one of these."
                                .into(),
                        ))
                        .await;
                } else {
                    self.add_request(*request).await;
                }
            }
            Request::ReIsq(level) => {
                match get_mut_arcmutex!(self.pipeline).re_isq_model(level) {
                    Ok(()) => {
                        // In-situ requantization invalidates cached KV and recurrent prefix snapshots.
                        if let Err(e) = get_mut_arcmutex!(self.prefix_cacher).evict_all_caches() {
                            warn!("Failed to evict prefix caches after ISQ requantization: {e:?}");
                        }
                    }
                    Err(e) => {
                        warn!("ISQ requantization failed: {e:?}");
                    }
                }
            }
            Request::Tokenize(req) => self.tokenize_text(req).await,
            Request::Detokenize(req) => self.detokenize_text(req).await,
            Request::Terminate => (),
            Request::TerminateAllSeqsNextStep => {
                TERMINATE_ALL_NEXT_STEP.store(true, Ordering::SeqCst)
            }
        }
    }

    pub(super) async fn add_request(&self, request: NormalRequest) {
        let admitted = std::time::Instant::now();
        let is_chat = matches!(
            request.messages,
            RequestMessage::Chat { .. } | RequestMessage::MultimodalChat { .. }
        );
        let echo_prompt = matches!(
            request.messages,
            RequestMessage::Completion {
                echo_prompt: true,
                ..
            }
        );

        let best_of = match request.messages {
            RequestMessage::Completion { best_of, .. } => best_of,
            RequestMessage::Chat { .. }
            | RequestMessage::CompletionTokens(_)
            | RequestMessage::MultimodalChat { .. }
            | RequestMessage::ImageGeneration { .. }
            | RequestMessage::SpeechGeneration { .. }
            | RequestMessage::AudioTranscription { .. }
            | RequestMessage::Animation { .. }
            | RequestMessage::Embedding { .. }
            | RequestMessage::EmbeddingTokens { .. }
            | RequestMessage::EmbeddingImage { .. } => None,
        };
        let truncate_sequence = request.truncate_sequence;
        if is_chat
            && !get_mut_arcmutex!(self.pipeline)
                .get_chat_template()
                .as_ref()
                .is_some_and(|ch_t| ch_t.has_chat_template())
        {
            request
                    .response
                    .send(Response::ValidationError(
                        "Received messages for a model which does not have a chat template. Either use a different model or pass a single string as the prompt".into(),
                    ))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
            return;
        }

        // Verify the model's category matches the messages received.
        match (
            get_mut_arcmutex!(self.pipeline).category(),
            &request.messages,
        ) {
            (
                ModelCategory::Text | ModelCategory::Multimodal { .. },
                RequestMessage::Chat { .. }
                | RequestMessage::MultimodalChat { .. }
                | RequestMessage::Completion { .. }
                | RequestMessage::CompletionTokens(_),
            ) => (),
            (ModelCategory::Diffusion, RequestMessage::ImageGeneration { .. }) => (),
            (ModelCategory::Speech, RequestMessage::SpeechGeneration { .. }) => (),
            (ModelCategory::Audio, RequestMessage::AudioTranscription { .. }) => (),
            (ModelCategory::Animation, RequestMessage::Animation { .. }) => (),
            (
                ModelCategory::Embedding,
                RequestMessage::Embedding { .. }
                | RequestMessage::EmbeddingTokens { .. }
                | RequestMessage::EmbeddingImage { .. },
            ) => (),
            _ => {
                request
                    .response
                    .send(Response::ValidationError(
                        "Received a request incompatible for this model's category.".into(),
                    ))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        }

        let input = get_mut_arcmutex!(self.pipeline)
            .get_metadata()
            .modalities
            .input
            .clone();
        if let Some(refusal) = unreadable_input(&request.messages, &input) {
            request
                .response
                .send(Response::ValidationError(refusal.into()))
                .await
                .unwrap_or_else(|_| warn!("Receiver disconnected"));
            return;
        }

        let (req_reasoning_effort, req_thinking_disabled) = match &request.messages {
            RequestMessage::Chat {
                enable_thinking,
                reasoning_effort,
                ..
            }
            | RequestMessage::MultimodalChat {
                enable_thinking,
                reasoning_effort,
                ..
            } => (
                reasoning_effort.map(|e| e.as_str()),
                *enable_thinking == Some(false),
            ),
            _ => (None, false),
        };
        let (limits, trained_passes, latent_caps) = {
            let p = get_mut_arcmutex!(self.pipeline);
            (
                p.recurrence(),
                p.recurrence_trained_passes(),
                p.latent_edit_capabilities(),
            )
        };
        if let Some(ref plan) = request.latent_edit {
            if !latent_caps.backend_qualified || !latent_caps.supported {
                let msg = latent_caps.unsupported_reason.unwrap_or_else(|| {
                    format!(
                        "unsupported_model: model '{}' on backend '{}' does not support request-scoped latent editing",
                        latent_caps.architecture, latent_caps.backend
                    )
                });
                request
                    .response
                    .send(Response::ValidationError(msg.into()))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
            if plan.coordinate_revision != latent_caps.coordinate_revision {
                let err = crate::latent_edit::LatentEditError::StaleCoordinateRevision {
                    expected: latent_caps.coordinate_revision.clone(),
                    provided: plan.coordinate_revision.clone(),
                };
                request
                    .response
                    .send(Response::ValidationError(err.to_string().into()))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
            if let Err(err) = plan.check_not_expired(crate::latent_edit::now_unix_ms()) {
                request
                    .response
                    .send(Response::ValidationError(err.to_string().into()))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        }
        let effective_policy = match request
            .inference_policy
            .unwrap_or_default()
            .merge_with_default(&crate::policy::default_inference_policy())
            .validate()
        {
            Ok(p) => p,
            Err(msg) => {
                request
                    .response
                    .send(Response::ValidationError(msg.into()))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        };
        let requested_passes = request.passes.or_else(|| {
            effective_policy
                .loop_passes
                .map(|p| crate::recurrence::Passes::Count(usize::from(p)))
        });
        let (passes, mut auto_passes, seq_loop_mode) = match resolve_passes_with_mode_and_thinking(
            limits,
            trained_passes,
            requested_passes,
            req_reasoning_effort,
            !req_thinking_disabled,
            crate::recurrence::loop_mode(),
        ) {
            Ok(triple) => triple,
            Err(refusal) => {
                request
                    .response
                    .send(Response::ValidationError(refusal.into()))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        };
        if effective_policy.early_halt_rms.is_some() && passes > 1 {
            auto_passes = true;
        }
        if auto_passes {
            crate::recurrence::LAP_METRICS.record_auto_request();
        }

        let images = match request.messages {
            RequestMessage::MultimodalChat { ref images, .. } => Some(images.clone()),
            RequestMessage::Animation { ref frames, .. } => Some(frames.clone()),
            RequestMessage::EmbeddingImage { ref images, .. } => Some(images.clone()),
            _ => None,
        };

        let audios = match request.messages {
            RequestMessage::MultimodalChat { ref audios, .. } => Some(audios.clone()),
            RequestMessage::AudioTranscription { ref audio, .. } => Some(vec![audio.clone()]),
            RequestMessage::Animation {
                ref pcm,
                sample_rate,
                ..
            } => Some(vec![AudioInput {
                samples: (**pcm).clone(),
                sample_rate: sample_rate as u32,
                channels: 1,
            }]),
            _ => None,
        };
        let asr_language = match request.messages {
            RequestMessage::AudioTranscription { ref language, .. } => language.clone(),
            _ => None,
        };
        let videos = match request.messages {
            RequestMessage::MultimodalChat { ref videos, .. } => Some(videos.clone()),
            _ => None,
        };
        let has_tools = request.tools.as_ref().is_some_and(|t| !t.is_empty());
        let xml_calls = has_tools
            && get_mut_arcmutex!(self.pipeline)
                .get_chat_template()
                .as_ref()
                .is_some_and(|ch_t| ch_t.uses_xml_tool_calls());
        let matcher = Arc::new(
            handle_seq_error!(
                ToolCallingMatcher::new(
                    request.tool_choice.unwrap_or(ToolChoice::Auto),
                    request.tools.as_deref(),
                ),
                request.response
            )
            .with_xml_calls(xml_calls),
        );
        // A forced call starts in the prompt, rendered with thinking off.
        let prefill = if is_chat {
            matcher.forced_prefix()
        } else {
            None
        };

        let image_generation_format = match &request.messages {
            RequestMessage::ImageGeneration { format, .. } => Some(*format),
            _ => None,
        };

        let seq_step_type = match &request.messages {
            RequestMessage::ImageGeneration { .. }
            | RequestMessage::SpeechGeneration { .. }
            | RequestMessage::AudioTranscription { .. }
            | RequestMessage::Animation { .. }
            | RequestMessage::Embedding { .. }
            | RequestMessage::EmbeddingTokens { .. }
            | RequestMessage::EmbeddingImage { .. } => SeqStepType::OneShot,
            _ => SeqStepType::PromptAndDecode,
        };

        let diffusion_params = match &request.messages {
            RequestMessage::ImageGeneration {
                generation_params, ..
            } => Some(generation_params.clone()),
            _ => None,
        };

        let animation_params = match &request.messages {
            RequestMessage::Animation { kind, fps, .. } => Some(AnimationGenerationParams {
                fps: *fps,
                kind: *kind,
            }),
            _ => None,
        };

        let image_gen_save_file = match &request.messages {
            RequestMessage::ImageGeneration { save_file, .. } => save_file.clone(),
            _ => None,
        };
        let mut added_seq = false;

        let (mut prompt_tokens, prompt_text) = match request.messages {
            RequestMessage::Chat {
                messages,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
            }
            | RequestMessage::MultimodalChat {
                images: _,
                audios: _,
                videos: _,
                messages,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
            } => {
                let pipeline = &*get_mut_arcmutex!(self.pipeline);
                let tools = request.tools.unwrap_or_default();
                let (enable_thinking, reasoning_effort) = if prefill.is_some() {
                    // Forced tool prefill runs with thinking off; also clear `reasoning_effort`
                    // so templates such as Zen 7 do not raise `Conflicting thinking settings`.
                    (Some(false), None)
                } else {
                    (enable_thinking, reasoning_effort)
                };
                let template = pipeline.get_processor().process(
                    pipeline,
                    messages,
                    true,
                    true,
                    enable_thinking,
                    reasoning_effort,
                    preserve_thinking,
                    tools,
                );
                let (mut toks, mut text) = handle_seq_error!(template, request.response);
                if let Some(prefill) = &prefill {
                    let ids = pipeline
                        .tokenizer()
                        .ok_or_else(|| anyhow::Error::msg("a forced tool call needs a tokenizer"))
                        .and_then(|tokenizer| {
                            crate::utils::fast_tokenizer::encode_prompt_cached(
                                &tokenizer,
                                prefill.as_str(),
                                false,
                            )
                        });
                    toks.extend_from_slice(&handle_seq_error!(ids, request.response));
                    text.push_str(prefill);
                }
                (toks, text)
            }
            RequestMessage::Completion { text, .. }
            | RequestMessage::Embedding { prompt: text } => {
                let Some(tokenizer) = &get_mut_arcmutex!(self.pipeline).tokenizer() else {
                    request
                        .response
                        .send(Response::ValidationError(
                            "Completion requests require the pipeline to have a tokenizer".into(),
                        ))
                        .await
                        .unwrap_or_else(|_| warn!("Receiver disconnected"));
                    return;
                };
                let prompt =
                    crate::utils::fast_tokenizer::encode_prompt_cached(tokenizer, &text, true);
                (handle_seq_error!(prompt, request.response), text)
            }
            RequestMessage::ImageGeneration { prompt, .. }
            | RequestMessage::SpeechGeneration { prompt } => (vec![u32::MAX], prompt),
            RequestMessage::Animation { .. } | RequestMessage::AudioTranscription { .. } => {
                (vec![u32::MAX], String::new())
            }
            // Image is carried on the sequence (see `images` above); the pixel tensor is
            // built by the I-JEPA inputs processor, so a placeholder token suffices here.
            RequestMessage::EmbeddingImage { .. } => (vec![u32::MAX], String::new()),
            RequestMessage::CompletionTokens(it)
            | RequestMessage::EmbeddingTokens { prompt: it } => {
                let Some(tokenizer) = &get_mut_arcmutex!(self.pipeline).tokenizer() else {
                    request
                        .response
                        .send(Response::ValidationError(
                            "Completion requests w/ raw tokens require the pipeline to have a tokenizer".into(),
                        ))
                        .await
                        .unwrap_or_else(|_| warn!("Receiver disconnected"));
                    return;
                };
                let prompt = tokenizer
                    .decode(&it, false)
                    .map_err(|e| anyhow::Error::msg(e.to_string()));
                (it, handle_seq_error!(prompt, request.response))
            }
        };
        if prompt_tokens.is_empty() {
            request
                .response
                .send(Response::ValidationError(
                    "Received an empty prompt.".into(),
                ))
                .await
                .unwrap_or_else(|_| warn!("Receiver disconnected"));
            return;
        }

        let (category, context, unlimited_qsa) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            let meta = pipeline.get_metadata();
            (
                pipeline.category(),
                meta.context_len(),
                meta.qsa_unlimited_window_active(),
            )
        };
        let generates = matches!(
            category,
            ModelCategory::Text | ModelCategory::Multimodal { .. }
        );
        if generates && !unlimited_qsa && truncate_sequence && prompt_tokens.len() >= context {
            // Truncate from the start, keeping room for the requested tokens, or for one.
            let prompt_len = prompt_tokens.len();
            let sampling_max = request
                .sampling_params
                .max_len
                .map_or(1, |max_len| max_len.min(context));
            let slice_start = prompt_len.saturating_sub(context.saturating_sub(sampling_max));
            prompt_tokens = prompt_tokens[slice_start..].to_vec();
            warn!("Prompt for request {} was {} tokens over the model maximum length. The first {slice_start} tokens were truncated to make space for generation.", request.id, prompt_len - context);
        } else if matches!(category, ModelCategory::Embedding) && prompt_tokens.len() > context {
            if !truncate_sequence {
                request
                    .response
                    .send(Response::ValidationError(
                        format!("Prompt sequence length is greater than {context}, perhaps consider using `truncate_sequence`?").into(),
                    ))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
            let currently_over = prompt_tokens.len() - context;
            prompt_tokens.truncate(context);
            warn!("Prompt for request {} was {currently_over} tokens over the model maximum length. The last {currently_over} tokens were truncated to make space for generation.", request.id);
        }
        if generates {
            if let Err(e) = check_fit_with_unlimited(
                prompt_tokens.len(),
                context,
                request.sampling_params.max_len,
                unlimited_qsa,
            ) {
                request
                    .response
                    .send(Response::ValidationError(e.into()))
                    .await
                    .unwrap_or_else(|_| warn!("Receiver disconnected"));
                return;
            }
        }

        let topk = request
            .sampling_params
            .top_k
            .map(|x| x as i64)
            .unwrap_or(-1);
        let topp = request.sampling_params.top_p.unwrap_or(1.0);
        let minp = request.sampling_params.min_p.unwrap_or(0.0);
        let num_hidden_layers = get_mut_arcmutex!(self.pipeline)
            .get_metadata()
            .num_hidden_layers;

        let Ok((stop_toks, stop_strings)) = self
            .resolve_stop_tokens(&request.sampling_params.stop_toks, &request.response)
            .await
        else {
            return;
        };

        let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
            request.sampling_params.n_choices,
            request.is_streaming,
            is_chat,
            best_of,
        )));

        let tokenizer = get_mut_arcmutex!(self.pipeline).tokenizer();

        let mut logits_processors = request.logits_processors.unwrap_or_default();
        if let Some(bias) = request.sampling_params.logits_bias.clone() {
            if !bias.is_empty() {
                logits_processors.push(Arc::new(crate::sampler::LogitBias(bias)));
            }
        }
        let has_processors = !logits_processors.is_empty();
        let sampler = Sampler::new(
            Some(request.sampling_params.temperature.unwrap_or(1.0)),
            request.sampling_params.top_n_logprobs,
            tokenizer,
            request.sampling_params.frequency_penalty,
            request.sampling_params.presence_penalty,
            request.sampling_params.repetition_penalty,
            request.sampling_params.dry_params,
            topk,
            topp,
            minp,
            logits_processors,
        );
        let sampler = handle_seq_error!(sampler, request.response);

        if request.sampling_params.n_choices == 0 {
            request
                .response
                .send(Response::ValidationError(
                    "Number of choices must be greater than 0.".into(),
                ))
                .await
                .unwrap_or_else(|_| warn!("Receiver disconnected"));
            return;
        }

        // The tokens that close the think block when its budget runs out. Only
        // `<think>` templates have a budget; Harmony and Gemma channels are not closed early.
        // When `thinking_budget` is omitted on a thinking-enabled request with `max_len`, enforce
        // the 85% think-budget guard so long derivations close `</think>` gracefully instead of
        // burning 100% of `max_tokens` inside `<think>` and returning empty content.
        let think_guard = crate::reasoning_parsers::tag_based::think_budget_guard_enabled();
        let want_thinking_close = !req_thinking_disabled
            && prefill.is_none()
            && (request.sampling_params.thinking_budget.is_some()
                || (think_guard && request.sampling_params.max_len.is_some()));
        let thinking_close = if want_thinking_close {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            let think_tags = pipeline.get_chat_template().is_some_and(|template| {
                !template.is_harmony_format()
                    && !template.uses_channel_tags()
                    && template.uses_think_tags()
            });
            match pipeline.tokenizer() {
                Some(tokenizer) if think_tags => handle_seq_error!(
                    crate::reasoning_parsers::tag_based::thinking_close_for_max_len(
                        &tokenizer,
                        request.sampling_params.max_len,
                    ),
                    request.response
                ),
                _ => None,
            }
        } else {
            None
        };
        let effective_thinking_budget = thinking_close.as_ref().and_then(|close| {
            crate::reasoning_parsers::tag_based::resolve_effective_thinking_budget(
                request.sampling_params.thinking_budget,
                request.sampling_params.max_len,
                close.len(),
                think_guard,
            )
        });

        let memory_session = if let Some(history) = request.session_memory.as_ref() {
            let opened = (|| -> anyhow::Result<_> {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                anyhow::ensure!(
                    pipeline.supports_session_memory()
                        && request.sampling_params.n_choices == 1
                        && !request.is_streaming
                        && !request.truncate_sequence
                        && !request.return_raw_logits
                        && request.latent_edit.is_none()
                        && request.memory_banks.is_none()
                        && !has_processors
                        && !has_tools
                        && is_chat
                        && !auto_passes
                        && seq_loop_mode != crate::recurrence::LoopMode::Adaptive
                        && pipeline.drafter().is_none(),
                    "incompatible model or decoding options for isolated session memory"
                );
                let measured = pipeline
                    .measured()
                    .ok_or_else(|| anyhow::anyhow!("session memory needs a measured model"))?;
                anyhow::ensure!(
                    measured.unmeasured().is_empty() && measured.mounted_sha256().is_none(),
                    "session memory needs a clean model state"
                );
                let tokenizer = pipeline
                    .tokenizer()
                    .ok_or_else(|| anyhow::anyhow!("session memory needs an exact tokenizer"))?;
                Ok(history.open(
                    &tokenizer,
                    &prompt_text,
                    &prompt_tokens,
                    &measured.identity_sha256(),
                )?)
            })();
            match opened {
                Ok(session) => Some(session),
                Err(err) => {
                    let _ = request
                        .response
                        .send(Response::ValidationError(err.to_string().into()))
                        .await;
                    return;
                }
            }
        } else {
            None
        };

        // Wrap streaming responses through the bounded AsyncStreamRelay when OVERLAP_SCHED is
        // enabled so downstream SSE backpressure never stalls the GPU decode loop.
        let seq_responder =
            self.wrap_streaming_responder(request.is_streaming, request.response.clone());

        // Add sequences
        for response_index in 0..request.sampling_params.n_choices {
            let factory = get_mut_arcmutex!(self.pipeline)
                .get_metadata()
                .llg_factory
                .clone();
            let recognizer = match Self::build_sequence_recognizer(&factory, &request.constraint) {
                Ok(recognizer) => recognizer,
                Err(err) => {
                    request
                        .response
                        .send(Response::ValidationError(
                            format!("Invalid grammar. {err}").into(),
                        ))
                        .await
                        .unwrap_or_else(|_| warn!("Receiver disconnected"));
                    return;
                }
            };

            let block_size = get_mut_arcmutex!(self.pipeline)
                .get_metadata()
                .cache_config
                .clone()
                .map(|conf| conf.block_size);

            let eos_toks = get_mut_arcmutex!(self.pipeline)
                .get_metadata()
                .eos_tok
                .clone();

            let Ok(seq_preallocated_cache) = self
                .build_seq_preallocated_cache(prompt_tokens.len(), &request.response)
                .await
            else {
                return;
            };

            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time travel has occurred!");
            let mut seq = Sequence::new_waiting(
                prompt_tokens.clone(),
                prompt_text.clone(),
                *get_mut_arcmutex!(self.id).deref(),
                now.as_millis(),
                num_hidden_layers,
                seq_responder.clone(),
                sampler.clone(),
                stop_toks.clone(),
                stop_strings.clone(),
                request.sampling_params.max_len,
                request.return_logprobs,
                get_mut_arcmutex!(self.pipeline).get_metadata().is_xlora,
                group.clone(),
                response_index,
                now.as_secs(),
                recognizer,
                request.suffix.clone(),
                if echo_prompt {
                    Some(prompt_text.clone())
                } else {
                    None
                },
                images.clone(),
                audios.clone(),
                videos.clone(),
                block_size,
                if has_tools {
                    Some(matcher.clone())
                } else {
                    None
                },
                image_generation_format,
                seq_step_type,
                diffusion_params.clone(),
                image_gen_save_file.clone(),
                seq_preallocated_cache,
                request.return_raw_logits,
                eos_toks,
            );

            seq.admitted = admitted;
            let mut memory_scope = match request.memory_namespaces.as_ref() {
                Some(ns) => crate::memory::RequestMemoryScope::namespaces(ns.iter().cloned()),
                None if std::env::var("HANZO_MEMORY_ALLOW_UNSCOPED").ok().as_deref()
                    == Some("1") =>
                {
                    crate::memory::RequestMemoryScope::all()
                }
                None => crate::memory::RequestMemoryScope::public_only(),
            };
            if let Some(bank_ids) = request.memory_banks.as_ref() {
                memory_scope = memory_scope.with_bank_ids(bank_ids.iter().cloned());
            }
            if let Some(session) = &memory_session {
                memory_scope = crate::memory::RequestMemoryScope::none();
                memory_scope.session = Some(session.clone());
            }
            seq.set_memory_scope(memory_scope);

            let (
                pinned_memory_snapshot,
                active_adapter_sku,
                has_switch_adapter,
                delta_salt_tag,
                exec_backend,
                attached_drafter,
                measured,
            ) = {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                let snap = pipeline.memory_overlay_snapshot().ok().flatten();
                let req_id = request.model_id.as_deref();
                let has_sw = req_id.is_some_and(|id| pipeline.has_switch_linear_adapter(id));
                let has_dl = req_id.is_some_and(|id| pipeline.has_compressed_delta_bundle(id));
                let sku = if has_sw || has_dl {
                    req_id.map(str::to_string)
                } else {
                    None
                };
                let delta_tag = pipeline.compressed_delta_cache_tag(sku.as_deref());
                let backend = crate::recurrence::device_backend_name(&pipeline.device());
                let drafter = pipeline.drafter();
                let measured = pipeline.measured();
                (snap, sku, has_sw, delta_tag, backend, drafter, measured)
            };
            let memory_salt_tag = pinned_memory_snapshot
                .as_ref()
                .and_then(|snap| snap.cache_salt_tag(seq.memory_scope()));
            seq.set_run_binding(
                crate::run_record::RunBinding {
                    identity_sha256: measured.as_ref().map(|m| m.identity_sha256()),
                    mounted_sha256: measured.as_ref().and_then(|m| m.mounted_sha256()),
                    adapter: active_adapter_sku.clone(),
                    delta: delta_salt_tag.clone(),
                    memory: memory_salt_tag.clone(),
                    session_memory: None,
                    drafter: attached_drafter.as_ref().map(|d| d.name().to_string()),
                    unmeasured: measured
                        .as_ref()
                        .map(|m| m.unmeasured())
                        .unwrap_or_default(),
                },
                measured,
            );
            seq.set_memory_snapshot(pinned_memory_snapshot);
            seq.set_passes(passes);
            seq.set_auto_passes(auto_passes);
            seq.set_loop_mode(seq_loop_mode);
            seq.set_inference_policy((!effective_policy.is_default()).then_some(effective_policy));
            seq.set_execution_admission(exec_backend, passes, auto_passes);
            seq.set_adapter_sku(active_adapter_sku.clone());
            let latent_salt_tag = if let Some(ref plan) = request.latent_edit {
                let recorder = Arc::new(crate::latent_edit::LatentEditReceiptBuilder::new(
                    plan,
                    exec_backend,
                ));
                seq.set_latent_edit(Some(Arc::clone(plan)), Some(recorder));
                Some(plan.cache_salt_tag())
            } else {
                None
            };
            // A prefix block holds the KV of the passes, SwitchLinear adapter, and
            // CompressedDeltaBundle that wrote it, so only equal pass counts, equal adapter SKUs,
            // and equal content-addressed delta bundles share prefix/KV/recurrent cache.
            let salt =
                crate::memory::combine_cache_salt(request.cache_salt.clone(), memory_salt_tag);
            let salt = if seq_loop_mode == crate::recurrence::LoopMode::Adaptive {
                crate::memory::combine_cache_salt(salt, Some(format!("passes:adaptive:{passes}")))
            } else if auto_passes {
                crate::memory::combine_cache_salt(salt, Some(format!("passes:auto:{passes}")))
            } else if passes > 1 {
                crate::memory::combine_cache_salt(salt, Some(format!("passes:{passes}")))
            } else {
                salt
            };
            let salt = if has_switch_adapter {
                if let Some(ref sku) = active_adapter_sku {
                    let norm = crate::models::zen7_adapters::normalize_adapter_sku(sku);
                    crate::memory::combine_cache_salt(salt, Some(format!("switch_adapter:{norm}")))
                } else {
                    salt
                }
            } else {
                salt
            };
            let salt = crate::memory::combine_cache_salt(salt, delta_salt_tag);
            let salt = crate::memory::combine_cache_salt(salt, latent_salt_tag);
            let salt = crate::memory::combine_cache_salt(salt, effective_policy.cache_salt_tag());
            // No reusable KV or recurrent prefix may stand in for observing this history.
            let salt = if memory_session.is_some() {
                crate::memory::combine_cache_salt(salt, Some(uuid::Uuid::new_v4().to_string()))
            } else {
                salt
            };
            seq.set_cache_salt(salt);
            if let Some(params) = animation_params {
                seq.set_animation_params(params);
            }
            if asr_language.is_some() {
                seq.set_asr_language(asr_language.clone());
            }

            // Only "track" a new sequence if it is a traditional one
            if matches!(seq_step_type, SeqStepType::PromptAndDecode) {
                self.logger.add_new_sequence();
            }

            // Enable reasoning parser + reasoning token budget tracker from the chat template.
            let reasoning_tokenizer = self.configure_sequence_reasoning(&mut seq);

            // Per-request generation controls.
            seq.set_constraint(&request.constraint);
            if let Some(seed) = request.sampling_params.seed {
                // Each choice draws its own stream, so n > 1 does not repeat one answer.
                seq.set_seed(seed.wrapping_add(response_index as u64));
            }
            seq.set_serial(
                memory_session.is_some()
                    || request.latent_edit.is_some()
                    || should_force_serial_for_request(
                        request.sampling_params.serial,
                        passes,
                        attached_drafter.as_ref(),
                    ),
            );
            if let Some(limit) = request.sampling_params.reasoning_max_tokens {
                if let Some(tokenizer) = reasoning_tokenizer.clone() {
                    handle_seq_error!(
                        seq.set_reasoning_budget(limit, tokenizer),
                        request.response
                    );
                } else {
                    handle_seq_error!(
                        Err::<(), _>(anyhow::anyhow!(
                            "reasoning_max_tokens / thinking.budget_tokens requires a tokenizer"
                        )),
                        request.response
                    );
                }
            } else if let (Some(budget), Some(close)) =
                (effective_thinking_budget, &thinking_close)
            {
                seq.set_thinking_budget(budget, close.clone());
                if let Some(tokenizer) = reasoning_tokenizer.as_ref() {
                    seq.configure_reasoning_tokenizer(tokenizer);
                }
            } else if let (Some(budget), Some(tokenizer)) = (
                request.sampling_params.thinking_budget,
                reasoning_tokenizer.clone(),
            ) {
                // Enforce explicit thinking budgets on Harmony / GemmaChannel / GemmaThought too
                // (where Hanzo's `<think>`-specific graceful close lead does not apply).
                if let Err(err) = seq.set_reasoning_budget(budget, tokenizer) {
                    warn!("Skipping reasoning budget enforcement for this template: {err}");
                }
            } else if let Some(tokenizer) = reasoning_tokenizer.as_ref() {
                seq.configure_reasoning_tokenizer(tokenizer);
            }
            if let Some(prefill) = &prefill {
                seq.seed_completion(prefill);
            }

            // NOTE: Do NOT allocate a hybrid recurrent-state pool slot eagerly at request arrival
            // time. Excess concurrent requests sit in `scheduler.waiting` until admitted; allocating
            // slots up front for queued requests causes unbounded pool doubling and CUDA OOM under
            // concurrent bursts (e.g. 20-64 requests). Slots are allocated at scheduler admission
            // in `Engine::run` (or lazily in `clone_in_cache` / non-paged prefix restore below).

            // Run the inputs processor to normalize multimodal prompts before prefix-cache lookup.
            // Rely on the sequence's attached modalities rather than just the top-level request
            // fields so historical images/audios in a reconstructed multi-turn conversation
            // still get their prompt rewrite and mm-feature setup before cache matching.
            if seq.has_images() || seq.has_audios() || seq.has_videos() {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                let _ = pipeline.get_processor().inputs_processor().process_inputs(
                    pipeline.tokenizer(),
                    &mut [&mut seq],
                    true,
                    pipeline.get_metadata().is_xlora,
                    &pipeline.device(),
                    pipeline.get_metadata().no_kv_cache,
                    None,
                    false,
                    pipeline.get_metadata().sliding_window,
                    pipeline.get_input_processor_config(),
                    None,
                    pipeline.device_mapper(),
                );
                // Media expand in the prompt: check the fit on the length the model reads.
                if let Err(e) = check_fit_with_unlimited(
                    seq.get_toks().len(),
                    context,
                    request.sampling_params.max_len,
                    unlimited_qsa,
                ) {
                    if let Some(slot) = seq.recurrent_state_idx() {
                        if pipeline.cache().is_hybrid() {
                            pipeline.cache().hybrid().free_seq(slot);
                        }
                    }
                    request
                        .response
                        .send(Response::ValidationError(e.into()))
                        .await
                        .unwrap_or_else(|_| warn!("Receiver disconnected"));
                    return;
                }
            }

            let Some(seq) = self
                .apply_normal_prefix_cache(seq, memory_session.is_some(), &request.response)
                .await
            else {
                return;
            };

            *get_mut_arcmutex!(self.id) += 1;
            get_mut_arcmutex!(self.scheduler).add_seq(seq);
            added_seq = true;
        }
        if added_seq {
            self.pending_notify.notify_one();
        }
    }
}
