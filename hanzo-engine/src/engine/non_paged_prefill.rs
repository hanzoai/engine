//! Bounded chunked prefill and recurrent-prefix checkpointing for non-paged hybrid models.
//!
//! Under non-paged attention (default on Apple Silicon Metal for Qwen3.5 / Zen 5 / Zen 6),
//! `PrefixCacheManagerV2::add_sequence` historically only captured a single hybrid GDN recurrent
//! snapshot at sequence completion (`consumed = prompt + gen`). Any warm request sharing a prefix
//! of length `P < prompt + gen` with a distinct suffix missed (`consumed <= P` was false -> 0
//! cached tokens).
//!
//! Chunking non-paged hybrid prefill into bounded spans serves two purposes simultaneously:
//! 1. Captures exact Host-RAM GDN recurrent checkpoints at chunk & prompt boundaries (Gate 8),
//!    so warm requests sharing a prefix of length `P` immediately reuse the longest checkpoint
//!    `<= P` with bit-identical recurrent state (`warm_prefix_cached_tokens > 0`).
//! 2. Keeps peak activation memory and Metal command-buffer runtime bounded on long-context
//!    prefills (e.g. 129.5K tokens, Gate 10).

use std::sync::Arc;
use std::time::{Duration, Instant};

use hanzo_ml::{Device, IndexOp, Tensor};
use rand_isaac::Isaac64Rng;

use crate::{
    get_mut_arcmutex,
    pipeline::{
        resolve_paged_prefill_chunk_size, CacheBackendMetadata, CacheInstruction,
        ForwardInputsResult, InputProcessorOutput, Pipeline, TAIL_STRIDE,
    },
    prefix_cacher::PrefixCacheManagerV2,
    sequence::Sequence,
};

use super::Engine;

/// Fine-grained checkpoint stride for prefixes `< 2048` tokens (so e.g. a 2,000-token shared
/// system prompt hits 1,792 cached tokens immediately on the first warm request).
const FINE_CHECKPOINT_STRIDE: usize = 256;
const FINE_CHECKPOINT_LIMIT: usize = 2048;

/// Medium checkpoint stride for prefixes in `[2048, 4096)`.
const MEDIUM_CHECKPOINT_STRIDE: usize = 512;
const MEDIUM_CHECKPOINT_LIMIT: usize = 4096;

/// Plan non-paged hybrid prefill chunks over `[start, total)` bounded by `max_chunk`.
///
/// Aligns early boundaries to `256` (`< 2048`) and `512` (`< 4096`) tokens so warm requests
/// sharing common system/repo prefixes immediately hit a nearby recurrent checkpoint, then steps
/// by `max_chunk` (default `4096`) for long contexts so 129.5K prefills stay fast and bounded.
/// One more boundary falls `TAIL_STRIDE` tokens before the end.
pub(crate) fn plan_non_paged_hybrid_chunks(
    start: usize,
    total: usize,
    max_chunk: usize,
) -> Vec<(usize, usize)> {
    if start >= total {
        return Vec::new();
    }
    let max_chunk = max_chunk.max(1);
    let mut chunks = Vec::new();
    let mut pos = start;
    while pos < total {
        let stride = if pos < FINE_CHECKPOINT_LIMIT {
            FINE_CHECKPOINT_STRIDE.min(max_chunk)
        } else if pos < MEDIUM_CHECKPOINT_LIMIT {
            MEDIUM_CHECKPOINT_STRIDE.min(max_chunk)
        } else {
            max_chunk
        };
        let next_aligned = ((pos / stride) + 1).saturating_mul(stride);
        let end = next_aligned.min(total);
        chunks.push((pos, end));
        pos = end;
    }
    let tail = total.saturating_sub(TAIL_STRIDE);
    if let Some(at) = chunks
        .iter()
        .position(|&(from, to)| from < tail && tail < to)
    {
        let (from, to) = chunks[at];
        chunks[at] = (from, tail);
        chunks.insert(at + 1, (tail, to));
    }
    chunks
}

fn stage_hybrid_checkpoints_for_seqs(
    pipeline: &(impl Pipeline + ?Sized),
    prefix_cacher: &mut PrefixCacheManagerV2,
    input_seqs: &[&mut Sequence],
    skip_finished: bool,
) {
    if !pipeline.has_hybrid_cache() || !prefix_cacher.holds_sequences() {
        return;
    }
    let hybrid_cache = pipeline.cache().hybrid();
    for seq in input_seqs.iter() {
        if skip_finished && seq.is_finished_paged_attn() {
            continue;
        }
        let Some(slot_idx) = seq.recurrent_state_idx() else {
            continue;
        };
        match hybrid_cache.snapshot_recurrent_state_to_host(slot_idx) {
            Ok(snaps) => prefix_cacher.stage_recurrent_checkpoint(*seq.id(), snaps),
            Err(e) => {
                tracing::warn!(
                    seq_id = seq.id(),
                    "non-paged hybrid checkpoint snapshot failed: {e}"
                );
            }
        }
    }
}

fn restore_saved_prefill_toks(input_seqs: &mut [&mut Sequence], saved: Vec<Option<Vec<u32>>>) {
    for (seq, toks) in input_seqs.iter_mut().zip(saved) {
        if let Some(t) = toks {
            seq.set_prefill_toks(t);
        } else {
            seq.reset_prefill_toks();
        }
    }
}

impl Engine {
    /// Execute a non-paged prompt step, using chunked prefill + recurrent checkpointing for
    /// eligible hybrid-cache prompts and falling back to single-shot `pipeline.step` otherwise.
    pub(super) async fn execute_non_paged_prompt_step(
        &self,
        input_seqs: &mut [&mut Sequence],
        return_raw_logits: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> hanzo_ml::Result<Duration> {
        let mut pipeline = get_mut_arcmutex!(self.pipeline);
        let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);

        let post_op = if !self.no_kv_cache {
            CacheInstruction::Out
        } else {
            CacheInstruction::Reset {
                load_preallocated_cache: false,
                reset_non_granular: false,
            }
        };
        let pre_op = if input_seqs[0].token_offset() != 0 {
            CacheInstruction::In
        } else {
            CacheInstruction::Reset {
                load_preallocated_cache: true,
                reset_non_granular: false,
            }
        };

        let has_hybrid = !self.no_kv_cache && pipeline.has_hybrid_cache();
        let has_multimodal = input_seqs
            .iter()
            .any(|s| s.has_images() || s.has_audios() || s.has_videos());
        let base_offset = input_seqs[0].token_offset();
        let remaining_len = input_seqs[0].get_toks().len();
        let uniform_batch = input_seqs
            .iter()
            .all(|s| s.token_offset() == base_offset && s.get_toks().len() == remaining_len);

        let chunks = if has_hybrid
            && !return_raw_logits
            && !pipeline.get_metadata().is_xlora
            && !has_multimodal
            && uniform_batch
            && remaining_len > 0
        {
            plan_non_paged_hybrid_chunks(
                base_offset,
                base_offset + remaining_len,
                resolve_paged_prefill_chunk_size(),
            )
        } else {
            Vec::new()
        };

        if chunks.len() <= 1 {
            let dur = pipeline
                .step(
                    input_seqs,
                    true,
                    return_raw_logits,
                    &mut *prefix_cacher,
                    self.disable_eos_stop,
                    rng,
                    CacheBackendMetadata::DefaultInstructions { pre_op, post_op },
                )
                .await?;
            // Capture the exact prompt-boundary recurrent state before decode steps advance it.
            if has_hybrid && !return_raw_logits {
                stage_hybrid_checkpoints_for_seqs(&*pipeline, &mut prefix_cacher, input_seqs, true);
            }
            return Ok(dur);
        }

        let remaining_toks: Vec<Vec<u32>> =
            input_seqs.iter().map(|s| s.get_toks().to_vec()).collect();
        let saved_prefill_toks: Vec<Option<Vec<u32>>> = input_seqs
            .iter_mut()
            .map(|s| s.take_prefill_toks())
            .collect();

        let mut exec_duration = Duration::ZERO;
        let mut final_logits: Vec<Option<Tensor>> = vec![None; input_seqs.len()];
        let last_chunk_idx = chunks.len() - 1;

        for (chunk_idx, &(chunk_start, chunk_end)) in chunks.iter().enumerate() {
            let rel_start = chunk_start - base_offset;
            let rel_end = chunk_end - base_offset;
            for (seq, toks) in input_seqs.iter_mut().zip(&remaining_toks) {
                seq.set_prefill_toks(toks[rel_start..rel_end].to_vec());
            }

            let processed = pipeline
                .get_processor()
                .inputs_processor()
                .process_inputs(
                    pipeline.tokenizer(),
                    input_seqs,
                    true,
                    pipeline.get_metadata().is_xlora,
                    &pipeline.device(),
                    pipeline.get_metadata().no_kv_cache,
                    Some((1, rel_start)),
                    false,
                    pipeline.get_metadata().sliding_window,
                    pipeline.get_input_processor_config(),
                    None,
                    pipeline.device_mapper(),
                )
                .map_err(hanzo_ml::Error::msg);

            let InputProcessorOutput {
                inputs,
                seq_indices,
            } = match processed {
                Ok(out) => out,
                Err(e) => {
                    restore_saved_prefill_toks(input_seqs, saved_prefill_toks);
                    for seq in input_seqs.iter() {
                        prefix_cacher.clear_staged_recurrent_checkpoints(*seq.id());
                    }
                    return Err(e);
                }
            };

            if chunk_idx == 0 {
                match pre_op {
                    CacheInstruction::In => pipeline.clone_in_cache(input_seqs),
                    CacheInstruction::Nothing => (),
                    CacheInstruction::Reset {
                        load_preallocated_cache,
                        reset_non_granular,
                    } => pipeline.set_none_cache(
                        input_seqs,
                        reset_non_granular,
                        false,
                        load_preallocated_cache,
                    ),
                    _ => unreachable!("Unreachable PRE cache op."),
                }
            }

            let ids: Vec<usize> = seq_indices
                .iter()
                .map(|&idx| *input_seqs[idx].id())
                .collect();
            pipeline.note_forward_sequences(&ids);
            pipeline.cache().hybrid().expect_verify(None);

            let start = Instant::now();
            let raw_logits = match pipeline.forward_inputs(inputs, false) {
                Ok(r) => r,
                Err(e) => {
                    restore_saved_prefill_toks(input_seqs, saved_prefill_toks);
                    for seq in input_seqs.iter() {
                        prefix_cacher.clear_staged_recurrent_checkpoints(*seq.id());
                    }
                    return Err(e);
                }
            };
            exec_duration += start.elapsed();

            if chunk_idx < last_chunk_idx {
                stage_hybrid_checkpoints_for_seqs(
                    &*pipeline,
                    &mut prefix_cacher,
                    input_seqs,
                    false,
                );
            } else {
                let logits_tensor = match raw_logits {
                    ForwardInputsResult::CausalGeneration { logits } => logits,
                    other => {
                        restore_saved_prefill_toks(input_seqs, saved_prefill_toks);
                        for seq in input_seqs.iter() {
                            prefix_cacher.clear_staged_recurrent_checkpoints(*seq.id());
                        }
                        hanzo_ml::bail!(
                            "non-paged chunked hybrid prefill expected CausalGeneration logits, got {:?}",
                            std::mem::discriminant(&other)
                        );
                    }
                };
                for (logit_idx, seq_idx) in seq_indices.into_iter().enumerate() {
                    final_logits[seq_idx] = Some(logits_tensor.i(logit_idx)?);
                }
            }
        }

        match post_op {
            CacheInstruction::Out => pipeline.clone_out_cache(input_seqs),
            CacheInstruction::Nothing => (),
            CacheInstruction::Reset {
                load_preallocated_cache,
                reset_non_granular,
            } => pipeline.set_none_cache(
                input_seqs,
                reset_non_granular,
                false,
                load_preallocated_cache,
            ),
            _ => unreachable!("Unreachable POST cache op."),
        }

        // Stage the exact prompt-boundary recurrent checkpoint BEFORE sampling so sequences that
        // complete on the very first token (e.g. max_tokens = 1) still persist all checkpoints.
        stage_hybrid_checkpoints_for_seqs(&*pipeline, &mut prefix_cacher, input_seqs, false);
        restore_saved_prefill_toks(input_seqs, saved_prefill_toks);

        let sample_start = Instant::now();
        let final_results: Vec<Option<ForwardInputsResult>> = final_logits
            .iter()
            .map(|l| {
                l.as_ref()
                    .map(|logits| ForwardInputsResult::CausalGeneration {
                        logits: logits.clone(),
                    })
            })
            .collect();
        let logits_on_cpu = final_logits.len() > 1
            && !crate::pipeline::sampling::can_batch_sample_on_cuda(input_seqs, &final_results)
            && !crate::pipeline::sampling::can_batch_sample_on_metal(input_seqs, &final_results);
        let causal_logits = final_logits
            .into_iter()
            .map(|l| {
                let logits = l.expect("missing final chunk forward result");
                if logits_on_cpu {
                    logits.to_device(&Device::Cpu)
                } else {
                    Ok(logits)
                }
            })
            .collect::<hanzo_ml::Result<Vec<_>>>()?;

        pipeline
            .sample_causal_gen(
                input_seqs,
                causal_logits,
                &mut *prefix_cacher,
                self.disable_eos_stop,
                rng,
            )
            .await?;
        exec_duration += sample_start.elapsed();
        Ok(exec_duration)
    }
}

#[cfg(test)]
mod tests {
    use super::plan_non_paged_hybrid_chunks;

    #[test]
    fn non_paged_hybrid_chunk_plan_short_2000_warm_and_129k() {
        // No longer than the tail: one chunk.
        assert_eq!(plan_non_paged_hybrid_chunks(0, 64, 4096), vec![(0, 64)]);
        // Otherwise one boundary `TAIL_STRIDE` before the end.
        assert_eq!(
            plan_non_paged_hybrid_chunks(0, 200, 4096),
            vec![(0, 136), (136, 200)]
        );

        // Gate 8 cold prompt (2,000 shared + 100 Q1 = 2,100): hits 1792 and 2048 boundaries.
        let cold = plan_non_paged_hybrid_chunks(0, 2100, 4096);
        assert_eq!(
            cold,
            vec![
                (0, 256),
                (256, 512),
                (512, 768),
                (768, 1024),
                (1024, 1280),
                (1280, 1536),
                (1536, 1792),
                (1792, 2036),
                (2036, 2048),
                (2048, 2100),
            ]
        );

        // Gate 8 warm hit starting at 1792 for 2,080-token prompt: only small chunks.
        assert_eq!(
            plan_non_paged_hybrid_chunks(1792, 2080, 4096),
            vec![(1792, 2016), (2016, 2048), (2048, 2080)]
        );

        // The same context asked twice: the second request resumes at the first one's tail
        // boundary and reads only what follows.
        assert_eq!(
            plan_non_paged_hybrid_chunks(0, 900, 4096).last(),
            Some(&(836, 900))
        );
        assert_eq!(
            plan_non_paged_hybrid_chunks(836, 904, 4096),
            vec![(836, 840), (840, 904)]
        );

        // Gate 10 129.5K prompt: every chunk <= 4096 tokens, contiguous and exhaustive.
        let long = plan_non_paged_hybrid_chunks(0, 129_500, 4096);
        assert_eq!(long.first().unwrap().0, 0);
        assert_eq!(long.last().unwrap().1, 129_500);
        assert!(
            long.len() <= 45,
            "expected <= 45 chunks, got {}",
            long.len()
        );
        for w in long.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
        for &(s, e) in &long {
            assert!(e > s && e - s <= 4096);
        }
    }
}
