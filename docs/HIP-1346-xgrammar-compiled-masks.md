# HIP-1346 Research Report: Compiled Grammar Masks for Constrained Generation (XGrammar)

- **Issue:** hanzoai/engine#89 (HIP-1346, tracked under #63)
- **Date:** 2026-12-28
- **References & License Audit:**
  - `mlc-ai/xgrammar` — Apache-2.0 License (permissive, compatible with Hanzo Engine; zero upstream code imported; clean-room stdlib Python prototype).
  - XGrammar-2 (DOI: `10.1145/3786335.3813124`).
- **Raw Data:** `docs/benchmarks/2026-12-28-hip1346-xgrammar-masks.json`
- **Harness & Tests:** `scripts/bench_xgrammar_masks.py`, `scripts/bench_xgrammar_masks_test.py`

---

## 1. Executive Summary & Falsifiable Hypothesis

**Hypothesis:** Precompiling per-state vocabulary bitmasks and caching them by canonical schema SHA-256 (XGrammar-style context-independent mask table) dramatically increases warm constrained-decode mask throughput on repeated strict tool schemas with `0%` invalid outputs, while cold compilation overhead nearly erases the gain on one-shot unique schemas.

**Verdict:** **Confirmed.**
- **Regime A (Repeated strict tool schema, `V = 4,096`, 40 requests):** Warm compiled masks achieved **`354.33x`** higher mask-application throughput (`455,115.4` vs `1,284.4` tokens/s; p50 `0.0231 ms` vs `9.877 ms`) with **`0.0%`** invalid outputs (vs `100%` unconstrained) and bit-identical outputs to the uncompiled runtime scanner.
- **Regime B (Unique one-shot schemas, 15 requests, 0% cache hits):** Cold compilation cost (`8.160 ms` p50) collapsed the speedup to **`1.22x`** (`1,524.9` vs `1,249.8` tokens/s), confirming that caching across repeated tool schemas is the primary lever.
- **Regime C (Concurrent same-name tools with disjoint enum values, 40 requests across 4 threads):** Keying the cache by canonical full-schema SHA-256 (never tool name alone) produced **`0/40`** validation failures and `2` strictly isolated cache entries.

---

## 2. Reproducible Benchmark Results

Environment: Python `3.13.5`, `Linux-6.12.115+-x86_64-with-glibc2.41`, `vocab_size = 4,096`, `13` tokens/tool call.

```bash
python3 -m unittest -v scripts/bench_xgrammar_masks_test.py
python3 scripts/bench_xgrammar_masks.py --vocab-size 4096 --out docs/benchmarks/2026-12-28-hip1346-xgrammar-masks.json
```

| Regime | Baseline (Uncompiled) | Compiled + Cached | Speedup | Invalid Output Rate |
|---|---:|---:|---:|---:|
| **A: Repeated strict tool schema (warm)** | 9.877 ms p50 (1,284.4 tok/s) | 0.0231 ms p50 (455,115.4 tok/s) | **354.33x** | **0.0%** (vs 100% unconstrained) |
| **A: Cold first request (compile + decode)** | 9.877 ms | 8.345 ms TTFT | 1.18x | **0.0%** |
| **B: Unique one-shot schemas (0% hit)** | 9.869 ms p50 (1,249.8 tok/s) | 8.160 ms p50 (1,524.9 tok/s) | **1.22x** | **0.0%** |
| **C: Concurrent same-name disjoint enums** | — | 0/40 failures, 2 cache entries | — | **0.0%** |

---

## 3. Architecture Fit & Integration Recommendation

- **Canonical Role:** Improves structured text / tool-call generation inside **Zen** without replacing **Kai** (which already emits structured decisions without text generation).
- **Cache Key & Security:** Always key the compiled grammar cache by canonical SHA-256 of the full normalized JSON schema + tokenizer digest (never by tool name), with an LRU bound to prevent unbounded memory growth from adversarial unique-schema traffic.
- **Limitations:** This CPU prototype isolates mask-compilation and mask-lookup overhead on a 4,096-token synthetic vocabulary; full GPU decode benchmarks on Zen's 128k–152k vocabulary and `llguidance` baseline on Hanzo hardware are the next step if promoted to an implementation bounty.
- **Recommendation:** **Proceed to implementation bounty** for repeated tool-call schemas in Zen's decoder, with asynchronous/lazy compilation or fallback to uncompiled masking when schema cache hit rate is low.
