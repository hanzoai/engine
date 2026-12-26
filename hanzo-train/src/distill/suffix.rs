//! Distillation of a model whose lower layers are frozen, over states computed once.

use std::path::Path;
use std::time::Instant;

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use super::{finish, DistillConfig, DistillReport, Trained};
use crate::client::{Aim, SuffixRow, SuffixScore, TrainingClient};
use crate::data::load_examples;
use crate::types::AdamParams;

/// Share of the steps that raise the learning rate to its full value.
const WARMUP: f64 = 0.05;
/// Learning rate at the end, relative to the full value.
const FLOOR: f64 = 0.1;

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

/// Scores on exact states and, if the rows have them, on states from the rounded lower layers.
fn scores(client: &TrainingClient, rows: &[SuffixRow]) -> anyhow::Result<Vec<SuffixScore>> {
    let kinds = rows.first().map_or(0, |r| r.states.len());
    (0..kinds).map(|k| client.score_suffix(rows, k)).collect()
}

pub(super) fn run(
    mut client: TrainingClient,
    dataset: &Path,
    cfg: &DistillConfig,
) -> anyhow::Result<DistillReport> {
    let load = |path: &Path| -> anyhow::Result<Vec<SuffixRow>> {
        let data: Vec<_> = load_examples(path, &client)?
            .into_iter()
            .map(|(datum, hold)| (datum, if hold { Aim::Hold } else { Aim::Answer }))
            .collect();
        client.suffix_rows(&data, cfg.drift_group)
    };
    let started = Instant::now();
    let rows = load(dataset)?;
    let held = cfg
        .held
        .as_deref()
        .map(load)
        .transpose()?
        .unwrap_or_default();
    let before = (scores(&client, &rows)?, scores(&client, &held)?);
    tracing::info!(
        rows = rows.len(), held = held.len(), secs = started.elapsed().as_secs_f64(),
        train = ?before.0, held_scores = ?before.1, "states of the frozen layers are ready"
    );

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut order: Vec<usize> = Vec::new();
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
            let row = &rows[order.pop().expect("just filled")];
            batch.push((row, rng.random_range(0..row.states.len())));
        }
        let out = client.forward_backward_suffix(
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
            secs = started.elapsed().as_secs_f64(),
            "step"
        );
        if cfg.score_every > 0 && step % cfg.score_every == 0 && step < cfg.steps {
            tracing::info!(step, held = ?scores(&client, &held)?, train = ?scores(&client, &rows)?, "scores");
        }
    }
    client.device().synchronize()?;
    let elapsed_secs = started.elapsed().as_secs_f64();
    let after = (scores(&client, &rows)?, scores(&client, &held)?);
    tracing::info!(train = ?after.0, held = ?after.1, "scores after training");
    let mut report = finish(
        client,
        cfg,
        Trained {
            dataset: dataset.to_path_buf(),
            examples: rows.len(),
            history,
            tokens,
            elapsed_secs,
        },
    )?;
    report.train_scores = [before.0, after.0].into();
    report.held_scores = [before.1, after.1].into();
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
