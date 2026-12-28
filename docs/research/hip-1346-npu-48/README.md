# Bounty #48 — NPU-native low-bit inference (HIP-1346)

Pre-registered, fail-closed host study findings record for hanzoai/engine#48.

| file | purpose |
|---|---|
| `PREREGISTRATION.md` | hypotheses H1–H5 + H0, workloads, metric definitions, G1–G5 thresholds, decision rule, declared host scope/limitations |
| `EXPORT_PATH_SPEC.md` | export path and partitioning spec: `ExportGraph`, operator taxonomy for Core ML / QNN / ExecuTorch, `avoided_compute > transfer + sync_overhead`, ternary-semantics probe P1–P5 |
| `LICENSING_REVIEW.md` | licensing review of Apple Core ML / coremltools, Qualcomm QNN, ExecuTorch, T-MAN (study-only) and model weights |
| `raw_results.json` | recorded host harness output (deterministic; seed 1348, 5 trials; historical evaluation run `cd56d7f`) |
| `scorecard.md` | host scorecard + verdict + `NOT_MEASURED` device matrix (historical evaluation run `cd56d7f`) |
| `device_runs/` | recorded iPhone 17 Pro Max smoke-run notes/fixtures (no new device claims) |

## Status after 2026-12-28 maintainer review

Per review ("Reduce to the findings documents; drop the harness and app or move
them out of the engine"), this PR was rebased onto current main and reduced to
`docs/research/hip-1346-npu-48/` only. Removed from the engine repo/PR:

- `scripts/npu_export_prereg.py` (host harness)
- `scripts/npu_export_prereg_test.py` (harness tests)
- `scripts/iphone_npu_bench.py` (host orchestrator)
- `scripts/ios/` (Swift driver and app project, prompts, test-model generator)

No Python harness, app, Swift driver, or Rust crate code ships in this PR.
`raw_results.json` and `scorecard.md` are the retained findings record from the
pre-review evaluation commit `cd56d7f`; reproduction scripts are intentionally
not part of the engine after review.

## Current verdict

`NEGATIVE_HOST_GATE_FAILURE_AND_INSUFFICIENT_DEVICE_EVIDENCE` (valid negative result per
issue #48 triage):

- **G1 export coverage — FAIL:** dense/Q4K decoder inventories cover 99.9–100% FLOPs on both
  Core ML and QNN surfaces, but compressed ternary linear (`TQ1_0`/`TQ2_0`/`PTQ1_0`/`PQ2_0`)
  has no documented native ternary dot op and is `host_fallback`; hybrid GDN recurrence is also
  `host_fallback`. Ternary/hybrid FLOP coverage is below 0.95.
- **G2 partitioning — PASS:** strict `avoided_compute > transfer + sync` emits zero
  non-positive boundaries; oracle agreement 1.000; equal-cost probe is not cut.
- **G3 ternary-probe protocol — PASS** on synthetic traces only (40/40); real delegate is
  `NOT_MEASURED`.
- **G4 end-to-end device scorecard — NOT_MEASURED:** no iPhone/Snapdragon/Core ML/QNN/
  ExecuTorch/4B-9B-27B weights on the host.
- **G5 anti-microbenchmark logic — PASS** (self-tests).

## Device follow-up (iPhone 17 Pro Max / Snapdragon)

The device follow-up and operator/partition measurement protocol is specified in
`EXPORT_PATH_SPEC.md` (sections 5-6). The 20-turn coding-agent prompts originate
from `hanzo-cli/examples/zen6_agent_20turn_bench.rs`; the Swift driver, app
project, host orchestrator and prompt export were removed from the engine repo
per the 2026-12-28 review and are not part of this PR. No speedup, memory,
energy or quality claim is made until real device runs satisfy G1-G5.
