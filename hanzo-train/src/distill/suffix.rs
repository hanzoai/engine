//! Distillation of a model whose lower layers are frozen, over states computed once.

use std::path::Path;
use std::time::Instant;

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use super::{finish, DistillConfig, DistillReport, Trained};
use crate::client::{Aim, SuffixRow, SuffixScore, TrainingClient};
use crate::data::load_examples;
use crate::model::UpperLayers;
use crate::types::AdamParams;

/// Share of the steps that raise the learning rate to its full value.
const WARMUP: f64 = 0.05;
/// Learning rate at the end, relative to the full value.
const FLOOR: f64 = 0.1;
/// Steps that share one draw of the noise on the upper layers.
const DRAW: usize = 10;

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

/// Scores of both sets as the BF16 master gives them and, with `group`, as its 4-bit copy will.
fn scores(
    client: &TrainingClient,
    upper: &UpperLayers,
    group: Option<usize>,
    sets: [&[SuffixRow]; 2],
) -> anyhow::Result<[Vec<SuffixScore>; 2]> {
    let mut out = [Vec::new(), Vec::new()];
    for (scores, rows) in out.iter_mut().zip(sets) {
        scores.push(client.score_suffix(upper, true, rows)?);
    }
    if let Some(g) = group {
        let served = upper.rounded(g)?;
        for (scores, rows) in out.iter_mut().zip(sets) {
            scores.push(client.score_suffix(&served, false, rows)?);
        }
    }
    client.device().synchronize()?;
    Ok(out)
}

pub(super) fn run(
    mut client: TrainingClient,
    dataset: &Path,
    cfg: &DistillConfig,
) -> anyhow::Result<DistillReport> {
    anyhow::ensure!(
        cfg.sample_prompt.is_none(),
        "no sample: the frozen layers are freed"
    );
    let load = |path: &Path| -> anyhow::Result<Vec<SuffixRow>> {
        let data: Vec<_> = load_examples(path, &client)?
            .into_iter()
            .map(|(datum, hold)| (datum, if hold { Aim::Hold } else { Aim::Answer }))
            .collect();
        client.suffix_rows(&data, cfg.round_group)
    };
    let started = Instant::now();
    let rows = load(dataset)?;
    let held = cfg
        .held
        .as_deref()
        .map(load)
        .transpose()?
        .unwrap_or_default();
    let upper = client.upper_layers()?;
    client.drop_frozen_layers()?;
    let sets = [rows.as_slice(), held.as_slice()];
    let before = scores(&client, &upper, cfg.round_group, sets)?;
    tracing::info!(
        rows = rows.len(), held = held.len(), secs = started.elapsed().as_secs_f64(),
        train = ?before[0], held_out = ?before[1], "scores before training"
    );

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut order: Vec<usize> = Vec::new();
    let mut noisy: Option<UpperLayers> = None;
    let mut drawn = 0usize;
    let mut history = Vec::with_capacity(cfg.steps);
    let mut tokens = 0usize;
    let started = Instant::now();
    for step in 1..=cfg.steps {
        let mut batch = Vec::with_capacity(cfg.batch_size);
        while batch.len() < cfg.batch_size {
            if order.is_empty() {
                order.extend(0..rows.len());
                order.shuffle(&mut rng);
            }
            batch.push(&rows[order.pop().expect("just filled")]);
        }
        let group = cfg.round_group.filter(|_| rng.random_bool(0.5));
        if let Some(g) = group {
            if drawn % DRAW == 0 {
                // The old copy goes first, so that two are never alive.
                drop(noisy.take());
                client.device().synchronize()?;
                noisy = Some(upper.noisy(g)?);
            }
            drawn += 1;
        }
        let layers = noisy.as_ref().filter(|_| group.is_some()).unwrap_or(&upper);
        let out = client.forward_backward_suffix(
            layers,
            group.is_none(),
            &batch,
            cfg.ce_weight,
            cfg.kl_beta,
            cfg.kl_temperature,
        )?;
        client.optim_step(AdamParams {
            lr: rate(step, cfg.steps, cfg.lr),
            ..AdamParams::default()
        })?;
        history.push(out.loss);
        tokens += out.num_tokens;
        tracing::info!(
            step,
            loss = out.loss,
            ce = out.metrics["ce"],
            kl = out.metrics["kl"],
            exact = group.is_none(),
            secs = started.elapsed().as_secs_f64(),
            "step"
        );
        if cfg.score_every > 0 && step % cfg.score_every == 0 && step < cfg.steps {
            noisy = None;
            drawn = 0;
            let now = scores(&client, &upper, cfg.round_group, sets)?;
            tracing::info!(step, train = ?now[0], held_out = ?now[1], "scores");
            // Scores do not show what a model says elsewhere, so every scored step can be served.
            let kept = cfg.out.join(format!("step-{step}")).join("adapter");
            client.save_weights_and_get_sampling_client(kept)?;
        }
    }
    drop(noisy);
    client.device().synchronize()?;
    let elapsed_secs = started.elapsed().as_secs_f64();
    let after = scores(&client, &upper, cfg.round_group, sets)?;
    tracing::info!(train = ?after[0], held_out = ?after[1], "scores after training");
    let trained = Trained {
        dataset: dataset.to_path_buf(),
        examples: rows.len(),
        history,
        tokens,
        elapsed_secs,
    };
    let mut report = finish(client, cfg, trained)?;
    let ([train_before, held_before], [train_after, held_after]) = (before, after);
    report.train_scores = vec![train_before, train_after];
    report.held_scores = vec![held_before, held_after];
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::rate;

    #[test]
    fn the_rate_rises_to_full_and_falls_to_a_tenth() {
        let lr = |s| rate(s, 200, 1.0);
        assert!((lr(1) - 0.1).abs() < 1e-9 && (lr(10) - 1.0).abs() < 1e-9);
        assert!((lr(200) - 0.1).abs() < 1e-9);
        assert!((10..200).all(|s| lr(s + 1) < lr(s)));
        assert!((rate(1, 1, 0.5) - 0.5).abs() < 1e-9);
    }
}
