//! Paged-attention step execution, rate-limited backpressure logging, and step `t+1` overlap
//! lookahead integration.

use rand_isaac::Isaac64Rng;
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, LazyLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::{
    get_mut_arcmutex, handle_pipeline_forward_error,
    paged_attention::{
        supports_flashinfer_fp8_kv_for_model, AttentionBackendKind, PagedAttentionSchedulerOutput,
        PagedCacheType,
    },
    pipeline::{text_models_inputs_processor::PagedAttentionMeta, CacheBackendMetadata},
    response::{ChatCompletionResponse, Choice, CompletionChoice, ResponseMessage},
    scheduler::Scheduler,
    sequence::{SeqStepType, Sequence, SequenceState, StopReason},
    CompletionResponse,
};

use super::{
    hybrid_prefix::ForwardProgressMonitor,
    logger::Phase,
    overlap_scheduler::{CommittedLookahead, LookaheadOutcome, SequenceStepSnapshot},
    Engine, TERMINATE_ALL_NEXT_STEP,
};

/// Minimum interval between repeated hot-loop backpressure warnings.
pub(super) const BACKPRESSURE_WARN_INTERVAL_SECS: u64 = 5;
/// Brief yield duration when the engine loop makes zero forward progress (e.g. saturated
/// recurrent pool with no active decode/prefill), preventing 100% CPU busy-spinning while
/// keeping active decode/prefill completely untouched.
pub(super) const EMPTY_STEP_BACKOFF: Duration = Duration::from_millis(5);

/// Monotonic process-local epoch for lock-free warning rate limiters.
static WARN_RATE_LIMIT_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Lock-free rate limiter for hot-loop warning logs.
///
/// Emits the first event immediately and suppresses subsequent events until at least
/// `interval_ms` milliseconds have elapsed, returning the exact count of suppressed
/// events on the next permitted emission.
pub(crate) struct WarnRateLimiter {
    /// Monotonic timestamp (ms since `WARN_RATE_LIMIT_EPOCH`, biased by +1 so `0` means never emitted).
    last_emit_ms: AtomicU64,
    /// Events suppressed since the previous permitted emission.
    suppressed: AtomicU64,
    interval_ms: u64,
}

impl WarnRateLimiter {
    /// Create a rate limiter with an interval in seconds (const-constructible for `static`s).
    pub(crate) const fn from_secs(secs: u64) -> Self {
        Self {
            last_emit_ms: AtomicU64::new(0),
            suppressed: AtomicU64::new(0),
            interval_ms: secs.saturating_mul(1000),
        }
    }

    #[cfg(test)]
    pub(crate) fn new(interval: Duration) -> Self {
        Self {
            last_emit_ms: AtomicU64::new(0),
            suppressed: AtomicU64::new(0),
            interval_ms: u64::try_from(interval.as_millis()).unwrap_or(u64::MAX),
        }
    }

    /// Check whether a warning may be emitted now using the process-local monotonic clock.
    /// Returns `Some(suppressed)` when allowed, or `None` when suppressed.
    #[inline]
    pub(crate) fn check(&self) -> Option<u64> {
        let now_ms = u64::try_from(WARN_RATE_LIMIT_EPOCH.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.check_at(now_ms)
    }

    /// Deterministic timestamp-injected variant for lock-free checking and unit tests.
    #[inline]
    pub(crate) fn check_at(&self, now_ms: u64) -> Option<u64> {
        let stamped = now_ms.saturating_add(1);
        loop {
            let last = self.last_emit_ms.load(Ordering::Relaxed);
            if last != 0 && stamped.saturating_sub(last) < self.interval_ms {
                self.suppressed.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if self
                .last_emit_ms
                .compare_exchange(last, stamped, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Some(self.suppressed.swap(0, Ordering::AcqRel));
            }
        }
    }

    #[cfg(test)]
    fn pending_suppressed(&self) -> u64 {
        self.suppressed.load(Ordering::Relaxed)
    }
}

/// Decide whether the engine loop should yield briefly after a zero-progress scheduling tick.
#[inline]
pub(super) fn should_backoff_empty_step(has_active: bool, consecutive_empty_steps: u32) -> bool {
    !has_active || consecutive_empty_steps >= 2
}

/// Resolve the per-step [`AttentionBackendKind`] for `PagedAttentionMeta` given the cache type,
/// the model's baseline backend, and whether native FlashInfer FP8 (`F8E4M3`) KV cache is
/// supported and enabled on the active device.
///
/// Packed `U32` quantized caches (`Int8`/`Q4`/`Q3`) always route through `Standard`; `F8E4M3`
/// routes through `FlashInfer` when both the model and the native FP8 path support it, falling
/// back cleanly to `Standard` otherwise.
#[inline]
pub(crate) fn select_step_attention_backend(
    cache_type: Option<PagedCacheType>,
    model_backend: AttentionBackendKind,
    flashinfer_fp8_supported: bool,
) -> AttentionBackendKind {
    match cache_type {
        Some(PagedCacheType::Int8 | PagedCacheType::Q4 | PagedCacheType::Q3) => {
            AttentionBackendKind::Standard
        }
        Some(PagedCacheType::F8E4M3) => {
            if model_backend == AttentionBackendKind::FlashInfer && flashinfer_fp8_supported {
                AttentionBackendKind::FlashInfer
            } else {
                AttentionBackendKind::Standard
            }
        }
        Some(PagedCacheType::Auto) | None => model_backend,
    }
}

/// Move a sequence on after its prompt step. A one-shot sequence (an image) is done. A sequence
/// the prompt step itself finished (a one-token budget, or EOS first) stays finished; only a
/// running one goes on to decode.
pub(super) fn after_prompt_step(seq: &Sequence) {
    match seq.sequence_stepping_type() {
        SeqStepType::OneShot => seq.set_state(SequenceState::Done(StopReason::GeneratedImage)),
        SeqStepType::PromptAndDecode => {
            if seq.is_running() || matches!(seq.getstate(), SequenceState::RunningPrefillPrompt) {
                seq.set_state(SequenceState::RunningCompletion)
            }
        }
    }
}

/// Outcome of executing one paged-attention step inside `Engine::run`.
pub(super) enum PagedStepControl {
    /// Step executed cleanly; optionally carries a validated step `t+1` lookahead batch.
    Executed {
        next_lookahead: Option<CommittedLookahead>,
    },
    /// Pipeline forward error occurred (`handle_pipeline_forward_error!` handled sequences);
    /// caller should immediately `continue 'lp`.
    ContinueLoop,
    /// Zero forward progress on this tick (e.g. recurrent pool or KV fallback requeued all);
    /// caller should optionally back off and `continue 'lp`.
    EmptyTick { has_active: bool },
}

impl Engine {
    /// Execute one paged-attention step (prefill or decode), overlapping step `t+1` lookahead
    /// preparation with step `t` execution when `OVERLAP_SCHED` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn execute_paged_step(
        &self,
        scheduler: &mut dyn Scheduler,
        mut output: PagedAttentionSchedulerOutput,
        rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
        run_start: Instant,
        consecutive_empty_steps: &mut u32,
        progress_monitor: &mut ForwardProgressMonitor,
    ) -> PagedStepControl {
        // Drain any RAII-reclaimed or preempted recurrent slots immediately so newly admitted
        // prompts can reuse them without growing or deferring.
        self.drain_scheduler_recurrent_slots(scheduler);

        if output.scheduled.is_empty() {
            if scheduler.waiting_len() > 0 {
                let has_active = scheduler.running_len() > 0;
                *consecutive_empty_steps = consecutive_empty_steps.saturating_add(1);
                progress_monitor.record_empty_tick(false);
                self.diagnose_forward_progress_stall(scheduler, progress_monitor);
                if should_backoff_empty_step(has_active, *consecutive_empty_steps) {
                    self.reap_finished_sequences(scheduler);
                    return PagedStepControl::EmptyTick { has_active };
                }
            }
            return PagedStepControl::Executed {
                next_lookahead: None,
            };
        }

        let is_prompt = get_mut_arcmutex!(output.scheduled[0]).is_prompt();

        if is_prompt && !self.admit_hybrid_recurrent_slots(scheduler, &mut output) {
            let has_active = scheduler.running_len() > 0;
            *consecutive_empty_steps = consecutive_empty_steps.saturating_add(1);
            progress_monitor.record_empty_tick(true);
            self.diagnose_forward_progress_stall(scheduler, progress_monitor);
            return PagedStepControl::EmptyTick { has_active };
        }

        self.logger.beat(if is_prompt {
            Phase::Prefill
        } else {
            Phase::Decode
        });

        if is_prompt {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time travel has occurred!")
                .as_millis();
            for seq in output.scheduled.iter() {
                let mut seq_guard = get_mut_arcmutex!(seq);
                if !seq_guard.prefill_started() {
                    seq_guard.prompt_timestamp = Some(now);
                    seq_guard.set_step_start_instant();
                }
            }
            if !self.restore_hybrid_recurrent_prefixes(scheduler, &mut output) {
                let has_active = scheduler.running_len() > 0;
                *consecutive_empty_steps = consecutive_empty_steps.saturating_add(1);
                progress_monitor.record_empty_tick(true);
                self.diagnose_forward_progress_stall(scheduler, progress_monitor);
                return PagedStepControl::EmptyTick { has_active };
            }
        }

        *consecutive_empty_steps = 0;

        let block_size = scheduler.block_size().unwrap();
        let kv_cache_manager = scheduler.kv_cache_manager().unwrap();
        let has_waiting_or_prefilling =
            scheduler.waiting_len() > 0 || scheduler.prefilling_len() > 0;

        // Overlap step t+1 lookahead metadata preparation with step t's forward+sampling pass
        // for steady-state paged decode batches when OVERLAP_SCHED is enabled.
        let lookahead_task = if !is_prompt && self.overlap_scheduler.is_enabled() {
            let snapshots = {
                let kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                output
                    .scheduled
                    .iter()
                    .map(|seq_arc| {
                        let seq = get_mut_arcmutex!(seq_arc);
                        SequenceStepSnapshot::capture(&seq, &kv_mgr)
                    })
                    .collect::<Vec<_>>()
            };
            self.overlap_scheduler.spawn_prepare_lookahead(
                snapshots,
                block_size,
                has_waiting_or_prefilling,
            )
        } else {
            None
        };

        let mut guards = output
            .scheduled
            .iter_mut()
            .map(|seq| seq.lock().unwrap())
            .collect::<Vec<_>>();
        let mut guards_mut = guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();

        let pre_step_offsets: Vec<usize> = guards_mut
            .iter()
            .map(|seq| seq.prefill_chunk_offset())
            .collect();

        let res = {
            let mut pipeline = get_mut_arcmutex!(self.pipeline);
            if guards_mut.is_empty() {
                Ok(Duration::ZERO)
            } else {
                let pipeline_meta = pipeline.get_metadata();
                let cache_type = pipeline_meta.cache_config.as_ref().map(|c| c.cache_type);
                let model_backend = pipeline_meta
                    .model_metadata
                    .as_ref()
                    .map(|metadata| metadata.attention_backend_kind())
                    .unwrap_or(AttentionBackendKind::Standard);
                let flashinfer_fp8_supported = matches!(cache_type, Some(PagedCacheType::F8E4M3))
                    && pipeline_meta.model_metadata.as_ref().is_some_and(|meta| {
                        supports_flashinfer_fp8_kv_for_model(
                            meta.as_ref(),
                            pipeline_meta.activation_dtype,
                            &pipeline.device(),
                        )
                    });
                let metadata = PagedAttentionMeta {
                    block_size,
                    sliding_window: pipeline_meta.sliding_window,
                    attention_backend: select_step_attention_backend(
                        cache_type,
                        model_backend,
                        flashinfer_fp8_supported,
                    ),
                    kv_cache_manager: kv_cache_manager.clone(),
                };

                let return_raw_logits = guards_mut[0].return_raw_logits;
                assert!(
                    guards_mut
                        .iter()
                        .all(|seq| seq.return_raw_logits == return_raw_logits),
                    "All sequences must either return raw logits, or not."
                );

                pipeline
                    .step(
                        &mut guards_mut,
                        is_prompt,
                        return_raw_logits,
                        &mut *get_mut_arcmutex!(self.prefix_cacher),
                        self.disable_eos_stop,
                        rng.clone(),
                        CacheBackendMetadata::PagedAttention { metadata },
                    )
                    .await
            }
        };

        // Join the overlapped lookahead task (already finished during GPU execution).
        let prepared_plan = match lookahead_task {
            Some(handle) => handle.await.ok().flatten(),
            None => None,
        };

        let step_exec_time = match res {
            Ok(t) => t,
            Err(e) => {
                let mut err_opt: Option<hanzo_ml::Result<Duration>> = Some(Err(e));
                'err_lp: while let Some(err_res) = err_opt.take() {
                    let _ = handle_pipeline_forward_error!(
                        "step",
                        err_res,
                        &mut guards_mut,
                        self.pipeline,
                        'err_lp,
                        self.prefix_cacher
                    );
                }
                // Drop per-sequence locks and reap errored sequences immediately so their KV
                // blocks and recurrent slots return to the pool before the next tick.
                drop(guards_mut);
                drop(guards);
                self.reap_finished_sequences(scheduler);
                return PagedStepControl::ContinueLoop;
            }
        };

        scheduler.record_step_duration(step_exec_time);
        self.logger.beat(Phase::Loop);

        let total_processed_tokens: usize = guards_mut
            .iter()
            .zip(pre_step_offsets.iter())
            .map(|(seq, &before)| {
                if is_prompt {
                    let delta = seq.prefill_chunk_offset().saturating_sub(before);
                    if delta > 0 {
                        delta
                    } else {
                        seq.get_toks().len().saturating_sub(seq.prefix_cache_len())
                    }
                } else {
                    1
                }
            })
            .sum();
        self.logger.add_tokens_processed(total_processed_tokens);
        progress_monitor.record_progress(total_processed_tokens);

        self.capture_hybrid_recurrent_snapshots(scheduler, &guards_mut);

        if self.is_debug {
            let ms_from_last_run = run_start.elapsed().as_secs_f64();
            if !guards.is_empty() {
                let lengths = guards
                    .iter()
                    .map(|seq| seq.len().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let (prompt_lengths, completion_lengths) = if is_prompt {
                    (lengths, String::new())
                } else {
                    (String::new(), lengths)
                };
                tracing::info!(
                    "Prompt[{}] Completion[{}] - {}ms",
                    prompt_lengths,
                    completion_lengths,
                    ms_from_last_run * 1000.,
                );
            }
        }

        if is_prompt {
            #[allow(clippy::cast_precision_loss)]
            for mut seq in guards {
                if seq.is_prefill_in_progress() {
                    continue;
                }
                after_prompt_step(&seq);
                if let Some(start) = seq.step_start_instant {
                    let duration = start.elapsed();
                    seq.prompt_tok_per_sec = seq.len() as f32 / duration.as_secs_f32();
                    if seq.total_prompt_time.is_none() {
                        seq.total_prompt_time = Some(duration.as_millis());
                    }
                    seq.step_start_instant = None;
                }
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("Time travel has occurred!")
                    .as_millis();
                seq.prompt_timestamp = Some(now);
            }
            get_mut_arcmutex!(self.pipeline).device().trim();
            return PagedStepControl::Executed {
                next_lookahead: None,
            };
        }

        // Release per-sequence mutex guards before reconciling lookahead plan.
        drop(guards);

        let next_lookahead = if let Some(plan) = prepared_plan {
            let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
            let prefix_caching_enabled = kv_mgr.caching_enabled();
            let terminate_requested = TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst);
            match self.overlap_scheduler.reconcile_and_commit(
                plan,
                output.scheduled,
                &mut kv_mgr,
                scheduler.waiting_len(),
                scheduler.prefilling_len(),
                prefix_caching_enabled,
                terminate_requested,
            ) {
                LookaheadOutcome::Committed(committed) => Some(committed),
                LookaheadOutcome::Invalidated { .. } => None,
            }
        } else {
            None
        };

        PagedStepControl::Executed { next_lookahead }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        after_prompt_step, should_backoff_empty_step, WarnRateLimiter,
        BACKPRESSURE_WARN_INTERVAL_SECS,
    };
    use crate::sequence::{test_sequence, SequenceState, StopReason};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn a_prompt_step_finish_is_kept() {
        let seq = test_sequence(vec![1, 2, 3], None);
        seq.set_state(SequenceState::RunningPrompt);
        after_prompt_step(&seq);
        assert!(seq.is_completion());

        let seq = test_sequence(vec![1, 2, 3], None);
        seq.set_state(SequenceState::Done(StopReason::Length(1)));
        after_prompt_step(&seq);
        assert!(matches!(
            seq.getstate(),
            SequenceState::Done(StopReason::Length(1))
        ));
    }

    #[test]
    fn warn_rate_limiter_suppresses_burst_and_reports_count_after_window() {
        let limiter = WarnRateLimiter::new(Duration::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS));
        let mut emitted = Vec::new();
        for i in 0..10_000u64 {
            let now_ms = i / 100;
            if let Some(suppressed) = limiter.check_at(now_ms) {
                emitted.push((now_ms, suppressed));
            }
        }
        assert_eq!(
            emitted,
            vec![(0, 0)],
            "10,000 events within 100 ms must emit exactly once"
        );
        assert_eq!(limiter.pending_suppressed(), 9_999);
        assert_eq!(limiter.check_at(4_999), None);
        assert_eq!(limiter.pending_suppressed(), 10_000);

        let limiter_exact =
            WarnRateLimiter::new(Duration::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS));
        let mut burst_emits = 0u64;
        for i in 0..10_000u64 {
            if limiter_exact.check_at(i / 100).is_some() {
                burst_emits += 1;
            }
        }
        assert_eq!(burst_emits, 1);
        assert_eq!(limiter_exact.check_at(5_000), Some(9_999));
        assert_eq!(limiter_exact.pending_suppressed(), 0);
        assert_eq!(limiter_exact.check_at(5_001), None);
        assert_eq!(limiter_exact.pending_suppressed(), 1);
        assert_eq!(limiter_exact.check_at(10_000), Some(1));
    }

    #[test]
    fn warn_rate_limiter_real_clock_caps_rapid_burst() {
        let limiter = WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
        let mut emits = 0u64;
        for _ in 0..10_000 {
            if let Some(suppressed) = limiter.check() {
                assert_eq!(suppressed, 0);
                emits += 1;
            }
        }
        assert_eq!(emits, 1);
        assert_eq!(limiter.pending_suppressed(), 9_999);
    }

    #[test]
    fn warn_rate_limiter_concurrent_conservation() {
        let limiter = Arc::new(WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS));
        let threads = 8;
        let per_thread = 1_250u64;
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let lim = Arc::clone(&limiter);
                std::thread::spawn(move || {
                    let mut emitted = 0u64;
                    let mut reported_suppressed = 0u64;
                    for _ in 0..per_thread {
                        if let Some(sup) = lim.check() {
                            emitted += 1;
                            reported_suppressed += sup;
                        }
                    }
                    (emitted, reported_suppressed)
                })
            })
            .collect();

        let (mut total_emitted, mut total_reported) = (0u64, 0u64);
        for h in handles {
            let (e, r) = h.join().unwrap();
            total_emitted += e;
            total_reported += r;
        }
        assert_eq!(total_emitted, 1);
        assert_eq!(
            total_emitted + total_reported + limiter.pending_suppressed(),
            threads as u64 * per_thread
        );
    }

    #[test]
    fn empty_step_backoff_policy_preserves_active_latency_and_stops_spins() {
        assert!(!should_backoff_empty_step(true, 1));
        assert!(should_backoff_empty_step(true, 2));
        assert!(should_backoff_empty_step(true, 10));
        assert!(should_backoff_empty_step(false, 1));
        assert!(should_backoff_empty_step(false, 2));
    }

    #[test]
    fn step_attention_backend_allows_flashinfer_for_native_fp8_and_fails_closed() {
        use super::select_step_attention_backend;
        use crate::paged_attention::{AttentionBackendKind, PagedCacheType};

        // Native FP8 routes through FlashInfer when supported & enabled and model uses FlashInfer.
        assert_eq!(
            select_step_attention_backend(
                Some(PagedCacheType::F8E4M3),
                AttentionBackendKind::FlashInfer,
                true,
            ),
            AttentionBackendKind::FlashInfer
        );
        // Falls back to Standard when FlashInfer FP8 is disabled / unsupported (< sm_89, etc.).
        assert_eq!(
            select_step_attention_backend(
                Some(PagedCacheType::F8E4M3),
                AttentionBackendKind::FlashInfer,
                false,
            ),
            AttentionBackendKind::Standard
        );
        // Respects Standard baseline models even when device supports FP8 FlashInfer.
        assert_eq!(
            select_step_attention_backend(
                Some(PagedCacheType::F8E4M3),
                AttentionBackendKind::Standard,
                true,
            ),
            AttentionBackendKind::Standard
        );
        // Packed U32 quantized KV caches always route through Standard.
        for packed in [PagedCacheType::Int8, PagedCacheType::Q4, PagedCacheType::Q3] {
            assert_eq!(
                select_step_attention_backend(Some(packed), AttentionBackendKind::FlashInfer, true),
                AttentionBackendKind::Standard
            );
        }
        // Auto / None preserve the model's backend.
        for auto_or_none in [Some(PagedCacheType::Auto), None] {
            assert_eq!(
                select_step_attention_backend(
                    auto_or_none,
                    AttentionBackendKind::FlashInfer,
                    false,
                ),
                AttentionBackendKind::FlashInfer
            );
            assert_eq!(
                select_step_attention_backend(auto_or_none, AttentionBackendKind::Standard, true),
                AttentionBackendKind::Standard
            );
        }
    }
}
