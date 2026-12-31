# Bounty #52 — long-context cache selection: retrieval heads vs streaming heads

Pre-registered, reproducible negative-result record for the per-head cache-selection
threshold heuristic (`old_key_fraction >= 0.30` -> Retrieval; `<= 0.10 && avg_distance < 64`
-> Streaming; `min_queries = 128`) evaluated on synthetic access telemetry.
No production classifier or paged-attention integration code is shipped in this PR:
the previously added `hanzo-kv-fabric/src/cache_strategy.rs`,
`hanzo-paged-attn/src/cache_selection.rs` and
`hanzo-paged-attn/src/cache_integration.rs` code was removed per the 2026-12-28
maintainer review to keep only the negative-result record and its harness.

| file | what it is |
|---|---|
| `PREREGISTRATION.md` | hypotheses, workloads, metric definitions, decision rule fixed before the run |
| `raw_results.json` | raw per-workload / per-trial summary data produced by the harness (full per-head trials are reproducible by running the harness) |
| `scorecard.md` | issue #52 five-dimension scorecard + classifier table (generated) |
| `../../../scripts/cache_selection_prereg.py` | stdlib-only reproducible harness (`--write-docs` regenerates the two files above) |

## Result (negative, valid completion per issue #52 triage)

**Decision: `NEGATIVE_NOT_SAFE_AS_UNIVERSAL_TRANSFORMATION`.**

The fixed threshold rule studied in the pre-registration (`AdaptiveSelector` design: (`old_key_fraction ≥ 0.30` →
Retrieval; `old_key_fraction ≤ 0.10 AND avg_distance < 64` → Streaming;
`min_queries = 128`) is **not safe as a universal transformation**:

| workload (synthetic telemetry, 32 heads, 5 trials, seed 1346) | retrieval/streaming truth | retrieval recall | streaming precision | false-streaming | adaptive-on-retrieval |
|---|---|---|---|---|---|
| `needle_in_haystack` | 40 / 120 | 1.000 | 1.000 | 0 | 0 |
| `rare_distant_reference` (1 distant ref in 512 queries) | 40 / 120 | 0.000 | 0.750 | **40 (rate 1.000)** | 0 |
| `diluted_retrieval` (30% distant queries) | 40 / 120 | 0.050 | 1.000 | 0 | 38 |
| `threshold_cliff` (old fraction 0.299 / 0.301) | 80 / 80 | 0.500 | 1.000 | 0 | 40 |
| **pooled** | 200 / 440 | 0.410 | 0.917 | **40 (rate 0.200)** | 78 |

Metric correction after review (2026-12-24): `streaming_precision` is
`TP(streaming) / (TP(streaming) + FP(streaming))`, where false-streaming
retrieval heads classified Streaming are false positives for the Streaming
class. The previous harness omitted the `fp_stream` increment and used the
wrong denominator, reporting `1.000`; the corrected pooled value is `0.917`
(`0.750` on `rare_distant_reference`), and the decision is unchanged.

Mechanism: a retrieval head whose distant reference is **rare** (repository QA,
code edits needing an old line) dilutes its cumulative old-key fraction below
`0.10` while its mean attention distance stays below `64`, so the rule labels it
**streaming** — old KV keys would be dropped for the head that needs them. The
same cliff mislabels `0.299` old-weight retrieval heads as `adaptive` (no
savings) while `0.301` becomes retrieval. This matches the issue's warning:
*offline calibration per model is required; not a safe universal transformation*.

The end-to-end model gate (4B/9B/27B matrix, cold/warm TTFT, p50/p95
inter-token latency, 20-turn coding-agent wall time, peak memory, energy/token,
output correctness, quality regression on a real Zen checkpoint) is
**NOT_MEASURED**: this host has no GPU/NPU and no model weights. It is reported
as `NOT_MEASURED` in `scorecard.md`, not as a pass.

## Reproduce

```bash
python scripts/cache_selection_prereg.py --write-docs
```

The harness is deterministic (seed `1346`), uses only the Python standard
library, mirrors the threshold rule under study, and rewrites
`raw_results.json` and `scorecard.md`. It runs in ~0.1 s on CPU.

## Implementation status after review

Per the 2026-12-28 maintainer review, the classifier and integration Rust code
that this study showed to be unsafe/unused was deleted from this PR:

- removed `hanzo-kv-fabric/src/cache_strategy.rs` (AdaptiveSelector classifier),
- removed `hanzo-paged-attn/src/cache_selection.rs` and `cache_integration.rs`,
- reverted the associated crate exports, `hanzo-paged-attn/Cargo.toml`
  dependency and `Cargo.lock` changes.

This PR therefore carries **only the negative-result record and its Python
harness**; there are no Rust production changes, no eviction path and no
scheduler wiring. The negative result stands as the rationale for not enabling
the heuristic universally: per-model offline calibration on real attention
weights remains required before any future implementation.

## Verification notes

- No Rust crate changes are present in this PR, so no crate build/test is
  needed for the record. The Python harness is the reproducible receipt and
  runs on any host with Python 3:

```bash
python scripts/cache_selection_prereg.py --write-docs
```

The harness is deterministic (seed `1346`) and rewrites `raw_results.json` and
`scorecard.md` in this directory.
