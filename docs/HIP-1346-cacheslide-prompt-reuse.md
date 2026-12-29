# HIP-1346: CacheSlide Position-Shifted Prompt Reuse (#85)

- **Issue:** [hanzoai/engine#85](https://github.com/hanzoai/engine/issues/85)
- **Primary Reference:** CacheSlide (USENIX FAST 2026) — https://www.usenix.org/conference/fast26/presentation/liu-yang
- **License Audit:** Clean-room Python 3.14 stdlib-only simulation (`Apache-2.0 / MIT` compatible with `hanzoai/engine`). No upstream paper code or third-party dependencies were copied or vendored.

## Falsifiable Hypothesis
1. **Pure Position Shift (Regime A):** When an unchanged tool/system prompt segment shifts to a new absolute token offset (due to preceding padding or turn insertion) while its preceding context digest is unchanged, CacheSlide RoPE phase-shifting reuses the cached KV block with `0.0` max absolute KV divergence and lower latency than full recomputation or ordinary prefix caching (which misses completely).
2. **Changed Preceding Context (Regime B — Negative Case):** Naive token-only segment matching silently reuses stale causal states when preceding instructions change (`0.166491` max KV divergence). Binding the cache key to `(tenant_id, segment_hash, preceding_context_digest)` fails closed and falls back to recomputation.
3. **Concurrency & Tenant Isolation (Regime C):** Thread-safe tenant-scoped keys prevent cross-tenant cache leaks (`0` leaks across 16 concurrent threads).

## Reproducible Measurements (CPU Host-Memory Simulation)
> **Scope Note:** All figures are from a deterministic CPU host-memory simulation (`scripts/bench_cacheslide_reuse.py`), not GPU VRAM/CUDA hardware.

| Metric | Full Recompute | Ordinary Prefix Cache | CacheSlide (Strict) |
| --- | --- | --- | --- |
| Regime A p50 (ms) | `2.5254` | `2.7869` (`0/40` hits) | `1.657` (`40/40` hits, `1.52x`) |
| Max KV Divergence (Regime A) | — | — | `0.0` |
| Changed Context (Regime B) | — | — | Fell back (`true`, `0` silent divergence) |

## Reproduction
```bash
python -m unittest -v scripts/bench_cacheslide_reuse_test.py
python scripts/bench_cacheslide_reuse.py --requests 40 --tool-len 256 --out docs/benchmarks/2026-12-29-hip1346-cacheslide-reuse.json
```

## Integration Recommendation
Before integrating into `hanzoai/engine`'s prefix cacher, require both (1) RoPE phase-shift support for shifted segments and (2) strict preceding-context digest binding so causal-attention dependencies never silently diverge.
