//! Check receipt selection and one-to-one pairing before computing deltas.
use std::collections::HashMap;

use super::{ControlCaseView, ControlScoreView, ReasoningSuiteView};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(super) enum Regime {
    Fixed,
    #[value(alias = "layer_matched", alias = "equal_compute_layer_matched")]
    LayerMatched,
    #[value(alias = "wall_clock", alias = "equal_compute_wall_clock")]
    WallClock,
}

pub(super) fn exact_pass<T>(
    passes: impl IntoIterator<Item = (usize, T)>,
    pass: usize,
) -> Result<T> {
    ensure!(pass > 0, "loop pass must be positive");
    let mut matches = passes.into_iter().filter(|(n, _)| *n == pass);
    let (_, selected) = matches.next().context("requested loop pass is absent")?;
    ensure!(matches.next().is_none(), "requested loop pass is ambiguous");
    Ok(selected)
}

// Matching IDs alone cannot detect the same missing rows in two receipts.
pub(super) fn counts(total: usize, passed: usize, rows: impl Iterator<Item = bool>) -> Result<()> {
    let observed = rows.fold((0, 0), |(n, p), ok| (n + 1, p + usize::from(ok)));
    ensure!(
        observed == (total, passed),
        "sample counts disagree with recorded totals"
    );
    Ok(())
}

pub(super) fn is_gate(c: &ControlCaseView) -> bool {
    matches!(c.kind.as_str(), "neutrality" | "task")
}

pub(super) fn validate(r: &ReasoningSuiteView, controls: Option<&ControlScoreView>) -> Result<()> {
    counts(r.total, r.passed, r.tasks.iter().map(|t| t.passed)).context("reasoning")?;
    if let Some(c) = controls {
        counts(c.total, c.passed, c.cases.iter().map(|row| row.passed)).context("controls")?;
        counts(
            c.gate_total,
            c.gate_passed,
            c.cases
                .iter()
                .filter(|row| is_gate(row))
                .map(|row| row.passed),
        )
        .context("gate")?;
    }
    Ok(())
}

// A paired statistic needs the same complete panel. Keep baseline order for
// deterministic bootstrap sampling and avoid exposing sample IDs in errors.
pub(super) fn align<'a, T>(
    base: impl IntoIterator<Item = (&'a str, T)>,
    cand: impl IntoIterator<Item = (&'a str, T)>,
) -> Result<(Vec<T>, Vec<T>)> {
    let mut remaining = HashMap::new();
    for (id, value) in cand {
        ensure!(!id.trim().is_empty(), "blank candidate sample ID");
        ensure!(
            remaining.insert(id, value).is_none(),
            "duplicate candidate sample ID"
        );
    }
    ensure!(!remaining.is_empty(), "no paired samples");
    let mut a = Vec::with_capacity(remaining.len());
    let mut b = Vec::with_capacity(remaining.len());
    for (id, value) in base {
        a.push(
            remaining
                .remove(id)
                .context("duplicate or unmatched baseline sample ID")?,
        );
        b.push(value);
    }
    ensure!(remaining.is_empty(), "unmatched candidate samples");
    Ok((a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;

    #[test]
    fn selection_needs_exactly_one_pass_and_a_known_regime() {
        assert!(exact_pass([(1, ())], 2).is_err());
        assert!(exact_pass([(2, ()), (2, ())], 2).is_err());
        assert!(exact_pass([(0, ())], 0).is_err());
        assert_eq!(exact_pass([(1, 1), (2, 2)], 2).unwrap(), 2);
        assert!(Regime::from_str("wall-clok", false).is_err());
        for key in ["wall-clock", "wall_clock", "equal_compute_wall_clock"] {
            assert!(matches!(
                Regime::from_str(key, false),
                Ok(Regime::WallClock)
            ));
        }
        for key in [
            "layer-matched",
            "layer_matched",
            "equal_compute_layer_matched",
        ] {
            assert!(matches!(
                Regime::from_str(key, false),
                Ok(Regime::LayerMatched)
            ));
        }
    }

    #[test]
    fn totals_cannot_mask_missing_samples_or_failures() {
        assert!(counts(2, 1, [true].into_iter()).is_err());
        assert!(counts(2, 2, [true, false].into_iter()).is_err());
        assert!(counts(2, 1, [true, false].into_iter()).is_ok());
    }

    #[test]
    fn pairing_preserves_baseline_order_and_rejects_partial_or_ambiguous_panels() {
        let panel = [("task", 0), ("neutrality", 1)];
        assert_eq!(
            align(panel, panel.into_iter().rev()).unwrap(),
            (vec![0, 1], vec![0, 1])
        );
        let duplicate = [panel[0], panel[0]];
        assert!(align(panel, duplicate).is_err());
        assert!(align(duplicate, panel).is_err());
        assert!(align([panel[1]], panel).is_err());
        assert!(align(panel, [panel[1]]).is_err());
        assert!(align([panel[0]], [panel[1]]).is_err());
        assert!(align([(" ", false)], [(" ", false)]).is_err());
        assert!(align::<f64>([], []).is_err());
    }
}
