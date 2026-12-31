//! Distillation of a model whose lower layers are frozen, over states computed once.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use super::{finish, validate_distill_config, DistillConfig, DistillReport, Trained};
use crate::client::{Aim, SuffixRow, SuffixScore, TrainingClient};
use crate::data::load_examples_with_meta;
use crate::device::release_device_cache;
use crate::model::UpperLayers;
use crate::provenance::sha256_file_streaming;
use crate::safeguards::{
    plan_training_steps, scheduled_lr, swap_dir_atomic, write_json_0644, BestAdapterMeta,
    EvalDecision, EvalSnapshot, EvalTracker, BEST_ADAPTER_META_FILENAME,
};
use crate::suffix::LayerWeightMode;
use crate::types::AdamParams;

/// Share of the steps that raise the learning rate to its full value.
const WARMUP: f64 = 0.05;
/// Learning rate at the end, relative to the full value.
const FLOOR: f64 = 0.1;
/// Steps that share one draw of the noise on the upper layers.
const DRAW: usize = 10;
/// Periodic Metal device synchronization cadence to flush command buffers cleanly.
const METAL_SYNC_EVERY: usize = 16;

/// Learning rate of `step` (from 1): a linear rise, then a cosine fall.
fn rate(step: usize, steps: usize, full: f64) -> f64 {
    let rise = (steps as f64 * WARMUP).ceil().max(1.0);
    let at = step as f64;
    if at <= rise {
        return full * at / rise;
    }
    let part = (at - rise) / (steps as f64 - rise).max(1.0);
    full * (FLOOR + (1.0 - FLOOR) * 0.5 * (1.0 + (std::f64::consts::PI * part).cos()))
}

/// Deterministically select up to `sample` `Aim::Answer` indices, balanced across category labels
/// when present and across evenly spaced corpus strata when uncategorized.
///
/// When `sample == 0` or `sample >= answer_count`, returns every `Aim::Answer` index.
fn select_stratified_indices(
    items: &[(Aim, Option<&str>)],
    sample: usize,
    seed: u64,
) -> Vec<usize> {
    let answer_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, (aim, _))| (*aim == Aim::Answer).then_some(idx))
        .collect();
    let total = answer_indices.len();
    if sample == 0 || sample >= total {
        return answer_indices;
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let has_categories = answer_indices.iter().any(|&i| items[i].1.is_some());

    if !has_categories {
        let mut selected = Vec::with_capacity(sample);
        for s in 0..sample {
            let lo = s * total / sample;
            let hi = (s + 1) * total / sample;
            let pick = if hi > lo + 1 {
                rng.random_range(lo..hi)
            } else {
                lo
            };
            selected.push(answer_indices[pick]);
        }
        return selected;
    }

    // Group answer indices deterministically by category name (BTreeMap guarantees canonical order).
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &idx in &answer_indices {
        let key = items[idx].1.unwrap_or("");
        groups.entry(key).or_default().push(idx);
    }
    let mut entries: Vec<(&str, Vec<usize>)> = groups.into_iter().collect();
    for (_, bucket) in &mut entries {
        bucket.shuffle(&mut rng);
    }

    let num_groups = entries.len();
    let mut quotas = vec![0usize; num_groups];
    if sample < num_groups {
        // Pick the largest categories first (deterministic tie-break by category key).
        let mut order: Vec<usize> = (0..num_groups).collect();
        order.sort_by(|&a, &b| {
            entries[b]
                .1
                .len()
                .cmp(&entries[a].1.len())
                .then_with(|| entries[a].0.cmp(entries[b].0))
        });
        for &g in order.iter().take(sample) {
            quotas[g] = 1;
        }
    } else {
        // Largest-remainder (Hamilton) proportional allocation with guaranteed >= 1 per category.
        let total_i = total as i128;
        let sample_i = sample as i128;
        for (g, (_, bucket)) in entries.iter().enumerate() {
            quotas[g] = ((bucket.len() * sample) / total).max(1).min(bucket.len());
        }
        let mut assigned: usize = quotas.iter().sum();
        while assigned < sample {
            let best = (0..num_groups)
                .filter(|&g| quotas[g] < entries[g].1.len())
                .max_by(|&a, &b| {
                    let da = entries[a].1.len() as i128 * sample_i - quotas[a] as i128 * total_i;
                    let db = entries[b].1.len() as i128 * sample_i - quotas[b] as i128 * total_i;
                    da.cmp(&db)
                        .then_with(|| entries[a].1.len().cmp(&entries[b].1.len()))
                        .then_with(|| entries[b].0.cmp(entries[a].0))
                })
                .expect("sample < total guarantees a group with remaining capacity");
            quotas[best] += 1;
            assigned += 1;
        }
        while assigned > sample {
            let worst = (0..num_groups)
                .filter(|&g| quotas[g] > 1)
                .min_by(|&a, &b| {
                    let da = entries[a].1.len() as i128 * sample_i - quotas[a] as i128 * total_i;
                    let db = entries[b].1.len() as i128 * sample_i - quotas[b] as i128 * total_i;
                    da.cmp(&db)
                        .then_with(|| quotas[b].cmp(&quotas[a]))
                        .then_with(|| entries[b].0.cmp(entries[a].0))
                })
                .expect("sample >= num_groups guarantees a group with quota > 1");
            quotas[worst] -= 1;
            assigned -= 1;
        }
    }

    let mut selected = Vec::with_capacity(sample);
    for ((_, bucket), quota) in entries.into_iter().zip(quotas) {
        selected.extend(bucket.into_iter().take(quota));
    }
    selected.sort_unstable();
    selected
}

/// Stratified selection wrapper over [`SuffixRow`] slices.
fn select_stratified_train_indices(rows: &[SuffixRow], sample: usize, seed: u64) -> Vec<usize> {
    let meta: Vec<(Aim, Option<&str>)> = rows
        .iter()
        .map(|r| (r.aim, r.category.as_deref()))
        .collect();
    select_stratified_indices(&meta, sample, seed)
}

/// Scores of both sets as the BF16 master gives them and, with `group`, as its 4-bit copy will
/// (streamed one layer and one `lm_head` vocab slice at a time with zero full-suffix duplication).
fn scores(
    client: &TrainingClient,
    upper: &UpperLayers,
    group: Option<usize>,
    head_chunk_tokens: usize,
    sets: [&[&SuffixRow]; 2],
) -> anyhow::Result<[Vec<SuffixScore>; 2]> {
    let started = Instant::now();
    let set_names = ["train", "held_out"];
    let mut out = [Vec::new(), Vec::new()];
    for ((scores, rows), name) in out.iter_mut().zip(sets).zip(set_names) {
        if !rows.is_empty() {
            tracing::info!(
                split = name,
                rows = rows.len(),
                mode = "exact",
                "scoring suffix split"
            );
        }
        scores.push(client.score_suffix_refs_with_mode(
            upper,
            true,
            LayerWeightMode::Exact,
            rows,
            head_chunk_tokens,
        )?);
    }
    if let Some(g) = group {
        let mode = LayerWeightMode::Rounded { group: g };
        for ((scores, rows), name) in out.iter_mut().zip(sets).zip(set_names) {
            if !rows.is_empty() {
                tracing::info!(
                    split = name,
                    rows = rows.len(),
                    mode = "rounded",
                    round_group = g,
                    secs = started.elapsed().as_secs_f64(),
                    "scoring suffix split"
                );
            }
            scores.push(client.score_suffix_refs_with_mode(
                upper,
                false,
                mode,
                rows,
                head_chunk_tokens,
            )?);
        }
    }
    release_device_cache(client.device())?;
    Ok(out)
}

/// Record one held-out suffix score in `tracker` and atomically update `best_dir` when
/// `--save-best` is enabled and this step is a new non-collapsed best.
#[allow(clippy::too_many_arguments)]
fn record_held_eval(
    client: &TrainingClient,
    cfg: &DistillConfig,
    tracker: &mut EvalTracker,
    best_dir: &Path,
    saved_best: &mut Option<PathBuf>,
    step: usize,
    train_ce: f64,
    held_exact: &SuffixScore,
) -> anyhow::Result<Option<String>> {
    let held_exact_rate = if held_exact.rows > 0 {
        held_exact.exact_rows as f64 / held_exact.rows as f64
    } else {
        0.0
    };
    let snap = EvalSnapshot {
        step,
        train_ce,
        held_out_ce: held_exact.ce,
        held_out_top1: held_exact.top1_rate,
        held_out_exact: held_exact_rate,
        bos_top_token_share: held_exact.bos_top_token_share,
        bos_collapse_detected: held_exact.bos_collapse_detected,
        bos_top_token: held_exact.bos_top_token.clone(),
    };
    let decision = tracker.record(snap);
    if cfg.safeguards.save_best && decision.is_new_best {
        let staging = best_dir.with_extension("staging");
        let _ = fs::remove_dir_all(&staging);
        client.save_weights_with_receipt(&staging, None, None)?;
        let meta = BestAdapterMeta {
            step,
            held_out_ce: held_exact.ce,
            train_ce,
            held_out_top1: held_exact.top1_rate,
            held_out_exact: held_exact_rate,
        };
        write_json_0644(staging.join(BEST_ADAPTER_META_FILENAME), &meta)?;
        swap_dir_atomic(&staging, best_dir, step)?;
        *saved_best = Some(best_dir.to_path_buf());
    }
    Ok(match decision {
        EvalDecision {
            stop_reason: Some(reason),
            ..
        } => Some(reason),
        _ => None,
    })
}

pub(super) fn run(
    mut client: TrainingClient,
    dataset: &Path,
    cfg: &DistillConfig,
) -> anyhow::Result<DistillReport> {
    validate_distill_config(cfg)?;
    anyhow::ensure!(
        cfg.sample_prompt.is_none(),
        "no sample: the frozen layers are freed"
    );
    client.set_dataset_sha256(sha256_file_streaming(dataset)?);
    let load = |path: &Path| -> anyhow::Result<Vec<SuffixRow>> {
        let data: Vec<_> = load_examples_with_meta(path, &client)?
            .into_iter()
            .map(|ex| {
                (
                    ex.datum,
                    if ex.use_kl { Aim::Hold } else { Aim::Answer },
                    ex.category,
                )
            })
            .collect();
        client.suffix_rows_with_categories(&data, cfg.round_group)
    };
    let started = Instant::now();
    tracing::info!(dataset = %dataset.display(), "loading training dataset for suffix distill");
    let rows = load(dataset)?;
    let held_path = cfg
        .held
        .as_deref()
        .or(cfg.safeguards.held_out.as_deref());
    let held = match held_path {
        Some(path) => {
            tracing::info!(held = %path.display(), "loading held-out dataset for suffix distill");
            load(path)?
        }
        None => Vec::new(),
    };
    let upper = client.upper_layers()?;
    client.drop_frozen_layers()?;
    tracing::info!(
        train_rows = rows.len(),
        held_rows = held.len(),
        secs = started.elapsed().as_secs_f64(),
        "dropped frozen lower layers and input embeddings"
    );

    let step_plan = plan_training_steps(
        rows.len(),
        cfg.batch_size,
        cfg.steps,
        cfg.safeguards.target_epochs,
    )?;
    let planned_steps = step_plan.steps;
    let explicit_score_every = if cfg.score_every > 0 {
        cfg.score_every
    } else {
        cfg.safeguards.score_every.unwrap_or(0)
    };
    let eval_score_every = if explicit_score_every > 0 {
        explicit_score_every
    } else if held_path.is_some() || cfg.safeguards.uses_held_out_guards() {
        planned_steps.max(1)
    } else {
        0
    };
    let custom_lr_schedule =
        cfg.safeguards.min_lr_ratio.is_some() || cfg.safeguards.warmup_steps.is_some();

    let total_train_answer = rows.iter().filter(|r| r.aim == Aim::Answer).count();
    let train_eval_indices =
        select_stratified_train_indices(&rows, cfg.score_train_sample, cfg.seed);
    let train_eval: Vec<&SuffixRow> = train_eval_indices.iter().map(|&i| &rows[i]).collect();
    // Always score 100% of held-out rows regardless of --score-train-sample.
    let held_eval: Vec<&SuffixRow> = held.iter().collect();
    let held_answer_count = held.iter().filter(|r| r.aim == Aim::Answer).count();
    let train_scored_rows = format!("{}/{}", train_eval.len(), total_train_answer);
    let sets = [train_eval.as_slice(), held_eval.as_slice()];

    let before = if cfg.skip_initial_score {
        tracing::info!(
            rows = rows.len(),
            train_scored_rows = %train_scored_rows,
            held_rows = held_answer_count,
            secs = started.elapsed().as_secs_f64(),
            "skipped scores before training (--skip-initial-score)"
        );
        [Vec::new(), Vec::new()]
    } else {
        let initial = scores(&client, &upper, cfg.round_group, cfg.head_chunk_tokens, sets)?;
        tracing::info!(
            rows = rows.len(),
            train_scored_rows = %train_scored_rows,
            held_rows = held_answer_count,
            secs = started.elapsed().as_secs_f64(),
            train = ?initial[0],
            held_out = ?initial[1],
            "scores before training"
        );
        initial
    };

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut order: Vec<usize> = Vec::new();
    let mut noise_seed: u64 = 0;
    let mut drawn = 0usize;
    let mut history = Vec::with_capacity(planned_steps);
    let mut window_answer_ce: Vec<f64> = Vec::new();
    let mut window_loss: Vec<f64> = Vec::new();
    let mut tokens = 0usize;
    let mut skipped_steps = 0usize;
    let mut tracker = EvalTracker::from_safeguards(&cfg.safeguards);
    let best_dir = cfg
        .safeguards
        .best_adapter_dir
        .clone()
        .unwrap_or_else(|| cfg.out.join("best_adapter"));
    let mut saved_best: Option<PathBuf> = None;
    let mut steps_completed = 0usize;
    let mut early_stopped = false;
    let started = Instant::now();
    for step in 1..=planned_steps {
        let mut batch = Vec::with_capacity(cfg.batch_size);
        while batch.len() < cfg.batch_size {
            if order.is_empty() {
                order.extend(0..rows.len());
                order.shuffle(&mut rng);
            }
            batch.push(&rows[order.pop().expect("just filled")]);
        }
        let has_answer_row = batch.iter().any(|r| r.aim == Aim::Answer);
        let group = cfg.round_group.filter(|_| rng.random_bool(0.5));
        let mode = match group {
            Some(g) => {
                if drawn.is_multiple_of(DRAW) {
                    noise_seed = rng.random::<u64>();
                }
                drawn += 1;
                LayerWeightMode::Noisy {
                    group: g,
                    seed: noise_seed,
                }
            }
            None => LayerWeightMode::Exact,
        };
        let out = client.forward_backward_suffix_with_mode(
            &upper,
            group.is_none(),
            mode,
            &batch,
            cfg.ce_weight,
            cfg.kl_beta,
            cfg.kl_temperature,
            cfg.head_chunk_tokens,
        )?;
        let lr = if custom_lr_schedule {
            scheduled_lr(
                cfg.lr,
                step,
                planned_steps,
                cfg.safeguards.min_lr_ratio,
                cfg.safeguards.warmup_steps,
            )
        } else {
            rate(step, planned_steps, cfg.lr)
        };
        let adam = AdamParams {
            lr,
            ..AdamParams::default()
        };
        if !client.guarded_optim_step(out.loss, adam)? {
            skipped_steps += 1;
            tracing::warn!(
                step,
                loss = out.loss,
                ce = out.metrics["ce"],
                kl = out.metrics["kl"],
                exact = group.is_none(),
                skipped_steps,
                "non-finite loss or gradient; zeroed grads and skipped optimizer step"
            );
        } else {
            steps_completed = step;
            if client.is_metal() && step % METAL_SYNC_EVERY == 0 {
                release_device_cache(client.device())?;
            }
            history.push(out.loss);
            window_loss.push(f64::from(out.loss));
            if has_answer_row && cfg.ce_weight > 0.0 {
                window_answer_ce.push(f64::from(out.metrics["ce"]));
            }
            tokens += out.num_tokens;
            tracing::info!(
                step,
                lr,
                loss = out.loss,
                ce = out.metrics["ce"],
                kl = out.metrics["kl"],
                exact = group.is_none(),
                secs = started.elapsed().as_secs_f64(),
                "step"
            );
        }
        if explicit_score_every > 0 && step % explicit_score_every == 0 && step < planned_steps {
            drawn = 0;
            if client.is_metal() {
                release_device_cache(client.device())?;
            }
            let now = scores(&client, &upper, cfg.round_group, cfg.head_chunk_tokens, sets)?;
            tracing::info!(
                step,
                train_scored_rows = %train_scored_rows,
                held_rows = held_answer_count,
                train = ?now[0],
                held_out = ?now[1],
                "scores"
            );
            // Scores do not show what a model says elsewhere, so every scored step can be served.
            let kept = cfg.out.join(format!("step-{step}")).join("adapter");
            client.save_weights_and_get_sampling_client(kept)?;

            if held_answer_count > 0 {
                if let Some(held_exact) = now[1].first() {
                    let train_ce = if !window_answer_ce.is_empty() {
                        window_answer_ce.iter().sum::<f64>() / window_answer_ce.len() as f64
                    } else if !window_loss.is_empty() {
                        window_loss.iter().sum::<f64>() / window_loss.len() as f64
                    } else {
                        f64::from(out.loss)
                    };
                    window_answer_ce.clear();
                    window_loss.clear();
                    if let Some(reason) = record_held_eval(
                        &client,
                        cfg,
                        &mut tracker,
                        &best_dir,
                        &mut saved_best,
                        step,
                        train_ce,
                        held_exact,
                    )? {
                        tracing::warn!(step, reason = %reason, "suffix distill early stopping triggered");
                        early_stopped = true;
                        break;
                    }
                }
            }
        }
    }
    release_device_cache(client.device())?;
    let elapsed_secs = started.elapsed().as_secs_f64();
    let after = scores(&client, &upper, cfg.round_group, cfg.head_chunk_tokens, sets)?;
    tracing::info!(
        train_scored_rows = %train_scored_rows,
        held_rows = held_answer_count,
        skipped_steps,
        train = ?after[0],
        held_out = ?after[1],
        "scores after training"
    );

    // Feed the final `after` held-out score into EvalTracker + --save-best without double-scoring
    // or creating a redundant `step-N/adapter` when training finished planned_steps cleanly.
    if !early_stopped && steps_completed > 0 && eval_score_every > 0 && held_answer_count > 0 {
        if let Some(held_exact) = after[1].first() {
            let train_ce = if !window_answer_ce.is_empty() {
                window_answer_ce.iter().sum::<f64>() / window_answer_ce.len() as f64
            } else if !window_loss.is_empty() {
                window_loss.iter().sum::<f64>() / window_loss.len() as f64
            } else {
                history.last().map(|&l| f64::from(l)).unwrap_or(0.0)
            };
            window_answer_ce.clear();
            window_loss.clear();
            let _ = record_held_eval(
                &client,
                cfg,
                &mut tracker,
                &best_dir,
                &mut saved_best,
                steps_completed,
                train_ce,
                held_exact,
            )?;
        }
    }

    let final_train_ce = if !window_answer_ce.is_empty() {
        Some(window_answer_ce.iter().sum::<f64>() / window_answer_ce.len() as f64)
    } else if !window_loss.is_empty() {
        Some(window_loss.iter().sum::<f64>() / window_loss.len() as f64)
    } else {
        tracker
            .eval_history()
            .last()
            .map(|e| e.train_ce)
            .or_else(|| history.last().map(|&l| f64::from(l)))
    };
    let mut summary = tracker.into_summary(steps_completed, final_train_ce);
    if summary.final_held_out_ce.is_none() {
        if let Some(held_exact) = after[1].first() {
            if held_exact.rows > 0 && held_exact.ce.is_finite() {
                summary.final_held_out_ce = Some(held_exact.ce);
            }
        }
    }
    let trained = Trained {
        dataset: dataset.to_path_buf(),
        examples: rows.len(),
        steps_completed,
        history,
        tokens,
        elapsed_secs,
        summary,
        best_adapter: saved_best,
    };
    let mut report = finish(client, cfg, trained)?;
    let ([train_before, held_before], [train_after, held_after]) = (before, after);
    report.train_scores = vec![train_before, train_after];
    report.held_scores = vec![held_before, held_after];
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{rate, select_stratified_indices};
    use crate::client::Aim;

    #[test]
    fn the_rate_rises_to_full_and_falls_to_a_tenth() {
        let lr = |s| rate(s, 200, 1.0);
        assert!((lr(1) - 0.1).abs() < 1e-9 && (lr(10) - 1.0).abs() < 1e-9);
        assert!((lr(200) - 0.1).abs() < 1e-9);
        assert!((10..200).all(|s| lr(s + 1) < lr(s)));
        assert!((rate(1, 1, 0.5) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn stratified_sample_is_deterministic_and_balanced_across_categories() {
        let mut items = Vec::new();
        for _ in 0..60 {
            items.push((Aim::Answer, Some("identity")));
        }
        for _ in 0..30 {
            items.push((Aim::Answer, Some("privacy")));
        }
        for _ in 0..10 {
            items.push((Aim::Answer, Some("cyber")));
        }
        // Hold rows must never be selected for answer scoring.
        for _ in 0..20 {
            items.push((Aim::Hold, Some("kl_anchor")));
        }

        // sample=0 returns all 100 Answer rows.
        assert_eq!(select_stratified_indices(&items, 0, 42).len(), 100);
        // sample >= total returns all 100 Answer rows.
        assert_eq!(select_stratified_indices(&items, 150, 42).len(), 100);

        let a = select_stratified_indices(&items, 20, 42);
        let b = select_stratified_indices(&items, 20, 42);
        assert_eq!(a, b, "same seed must select identical indices");
        assert_eq!(a.len(), 20);
        assert!(a.windows(2).all(|w| w[0] < w[1]), "indices must be strictly ascending");

        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for &idx in &a {
            assert_eq!(items[idx].0, Aim::Answer);
            *counts.entry(items[idx].1.unwrap()).or_default() += 1;
        }
        // 60:30:10 with sample=20 -> 12:6:2 exact proportional representation.
        assert_eq!(counts["identity"], 12);
        assert_eq!(counts["privacy"], 6);
        assert_eq!(counts["cyber"], 2);
        assert!(!counts.contains_key("kl_anchor"));
    }

    #[test]
    fn stratified_sample_handles_small_budgets_and_uncategorized_corpora() {
        let mut categorized = Vec::new();
        for _ in 0..10 {
            categorized.push((Aim::Answer, Some("a")));
        }
        for _ in 0..5 {
            categorized.push((Aim::Answer, Some("b")));
        }
        for _ in 0..2 {
            categorized.push((Aim::Answer, Some("c")));
        }
        // sample < num_groups selects largest categories deterministically.
        let tiny = select_stratified_indices(&categorized, 2, 7);
        assert_eq!(tiny.len(), 2);
        assert_eq!(categorized[tiny[0]].1, Some("a"));
        assert_eq!(categorized[tiny[1]].1, Some("b"));

        // Uncategorized corpus spreads picks across contiguous corpus strata.
        let uncat: Vec<(Aim, Option<&str>)> = (0..100).map(|_| (Aim::Answer, None)).collect();
        let s1 = select_stratified_indices(&uncat, 10, 99);
        let s2 = select_stratified_indices(&uncat, 10, 99);
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 10);
        for (bucket, &idx) in s1.iter().enumerate() {
            assert!(
                idx >= bucket * 10 && idx < (bucket + 1) * 10,
                "stratum {bucket} picked out-of-range index {idx}"
            );
        }
    }
}
