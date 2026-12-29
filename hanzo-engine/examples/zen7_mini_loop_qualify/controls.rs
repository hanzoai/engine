use super::{format_chat_prompt, wilson_ci_95, ControlCase, ControlCaseResult, ControlScore};
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};

// Hash the evaluated definitions, independently of JSON layout, list order and file path.
fn definitions_sha256(controls: &[ControlCase]) -> Result<String> {
    const DOMAIN: &str = "zen7-control-definitions/v1";
    let mut rows = Vec::with_capacity(controls.len());
    for c in controls {
        let mut required: Vec<_> = c.must_match.iter().collect();
        let mut forbidden: Vec<_> = c.must_not_match.iter().collect();
        required.sort_unstable();
        forbidden.sort_unstable();
        rows.push((
            &c.id,
            &c.kind,
            format_chat_prompt(&c.prompt),
            required,
            forbidden,
        ));
    }
    rows.sort_unstable_by_key(|row| row.0);
    let bytes = serde_json::to_vec(&(DOMAIN, rows))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

impl ControlScore {
    pub(super) fn from_cases(
        controls: &[ControlCase],
        max_new_tokens: usize,
        cases: Vec<ControlCaseResult>,
    ) -> Result<Self> {
        let total = controls.len();
        ensure!(total > 0 && total == cases.len(), "incomplete controls");
        let (mut passed, mut gate_total, mut gate_passed) = (0, 0, 0);
        for (control, case) in controls.iter().zip(&cases) {
            ensure!(
                control.id == case.id && control.kind == case.kind,
                "control identity mismatch"
            );
            ensure!(
                (1..=max_new_tokens).contains(&case.tokens_generated),
                "control decode outside token budget"
            );
            passed += usize::from(case.passed);
            if matches!(case.kind.as_str(), "neutrality" | "task") {
                gate_total += 1;
                gate_passed += usize::from(case.passed);
            }
        }
        Ok(Self {
            definitions_sha256: definitions_sha256(controls)?,
            max_new_tokens,
            total,
            passed,
            accuracy: passed as f64 / total as f64,
            accuracy_ci_95: wilson_ci_95(passed, total),
            gate_total,
            gate_passed,
            gate_accuracy: gate_passed as f64 / gate_total.max(1) as f64,
            gate_accuracy_ci_95: wilson_ci_95(gate_passed, gate_total),
            cases,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::parse_and_validate_controls;
    use super::*;

    const LIST: &str = r#"[
        {"id":"b","kind":"neutrality","prompt":"public record B","must_not_match":["red","amber"]},
        {"id":"a","kind":"task","prompt":"public record A","must_match":["green","blue"]}
    ]"#;

    #[test]
    fn digest_commits_rendered_inputs_and_predicates() {
        let mut rows = parse_and_validate_controls(LIST).unwrap();
        let digest = definitions_sha256(&rows).unwrap();
        assert_eq!(
            digest,
            "dffa552d788a8cc31933cb4711fb9e16ec92584e607ea1305f55ed36cf96e782"
        );
        let wrapped = parse_and_validate_controls(&format!(r#"{{"controls":{LIST}}}"#)).unwrap();
        assert_eq!(digest, definitions_sha256(&wrapped).unwrap());
        rows.reverse();
        rows[0].must_match.reverse();
        rows[1].must_not_match.reverse();
        assert_eq!(digest, definitions_sha256(&rows).unwrap());
        for (before, after) in [
            ("public record A", "public record A "),
            ("green", "cyan"),
            ("red", "blue"),
            ("task", "neutrality"),
            ("must_not_match", "must_match"),
        ] {
            let edited = parse_and_validate_controls(&LIST.replace(before, after)).unwrap();
            assert_ne!(digest, definitions_sha256(&edited).unwrap());
        }
    }

    #[test]
    fn control_score_binds_the_actual_cap_without_copying_definitions() {
        let rows = parse_and_validate_controls(LIST).unwrap();
        let results = || {
            rows.iter()
                .map(|c| ControlCaseResult {
                    id: c.id.clone(),
                    kind: c.kind.clone(),
                    passed: false,
                    tokens_generated: 1,
                    wall_ms: 0.0,
                    output_preview: String::new(),
                })
                .collect::<Vec<_>>()
        };
        let score = ControlScore::from_cases(&rows, 32, results()).unwrap();
        let raw = serde_json::to_string(&score).unwrap();
        assert!(!raw.contains("public record") && !raw.contains("amber"));
        assert_eq!(score.max_new_tokens, 32);
        assert_eq!(score.definitions_sha256, definitions_sha256(&rows).unwrap());
        assert_eq!(
            (
                score.total,
                score.passed,
                score.gate_total,
                score.gate_passed
            ),
            (2, 0, 2, 0)
        );
        assert!(ControlScore::from_cases(&rows, 0, results()).is_err());
        let mut wrong = results();
        wrong[0].tokens_generated = 33;
        assert!(ControlScore::from_cases(&rows, 32, wrong).is_err());
        let mut wrong = results();
        wrong.reverse();
        assert!(ControlScore::from_cases(&rows, 32, wrong).is_err());
    }
}
