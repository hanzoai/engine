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
- **Regime A (Repeated strict tool schema, `V = 4,096`, 40 requests):** Warm compiled masks achieved **`397.45x`** higher mask-application throughput (`514,451.8` vs `1,294.4` tokens/s; p50 `0.0206 ms` vs `9.846 ms`) with **`0.0%`** invalid outputs (vs `100%` unconstrained) and bit-identical outputs to the uncompiled runtime scanner.
- **Regime A cold first request (request 0, like-for-like):** Comparing total full-decode time, the compiled path (compile + decode) took `8.084 ms` vs `9.9017 ms` uncompiled (**`1.22x`**). Comparing time to first token, the compiled path took `8.080 ms` vs `0.3733 ms` uncompiled (**`0.05x`**), because compilation builds every state's mask before the first token is emitted, while the uncompiled scanner only scans the first state. The earlier `1.18x` figure compared the uncompiled full-decode p50 against the compiled first-token time and is withdrawn.
- **Regime B (Unique one-shot schemas, 15 requests, 0% cache hits):** Cold compilation cost (`8.006 ms` p50 full decode) collapsed the speedup to **`1.23x`** (`1,620.3` vs `1,318.3` tokens/s; `1.22x` on full-decode p50, `9.778 ms` vs `8.006 ms`). On TTFT, the compiled cold path (`8.005 ms` p50) is slower than the uncompiled first-state scan (`0.364 ms` p50, **`0.05x`**), confirming that caching across repeated tool schemas is the primary lever.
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
| **A: Repeated strict tool schema (warm)** | 9.846 ms p50 (1,294.4 tok/s) | 0.0206 ms p50 (514,451.8 tok/s) | **397.45x** | **0.0%** (vs 100% unconstrained) |
| **A: Cold first request, TTFT** | 0.3733 ms | 8.080 ms (incl. compile) | 0.05x | **0.0%** |
| **A: Cold first request, total full decode** | 9.9017 ms | 8.084 ms (incl. compile) | **1.22x** | **0.0%** |
| **B: Unique one-shot schemas (0% hit), total full decode** | 9.778 ms p50 (1,318.3 tok/s) | 8.006 ms p50 (1,620.3 tok/s) | **1.23x** throughput (1.22x p50 latency) | **0.0%** |
| **B: Unique one-shot schemas (0% hit), TTFT** | 0.364 ms p50 | 8.005 ms p50 (incl. compile) | 0.05x | **0.0%** |
| **C: Concurrent same-name disjoint enums** | — | 0/40 failures, 2 cache entries | — | **0.0%** |

Cold-request rows are like-for-like: TTFT is measured from request start to the first emitted token on both paths, and total is measured from request start to the end of the full 13-token decode on both paths. Compiled cold timings include compilation. Speedups below `1x` mean the compiled path is slower on that metric.

---

## 3. Architecture Fit & Integration Recommendation

- **Canonical Role:** Improves structured text / tool-call generation inside **Zen** without replacing **Kai** (which already emits structured decisions without text generation).
- **Cache Key & Security:** Always key the compiled grammar cache by canonical SHA-256 of the full normalized JSON schema + tokenizer digest (never by tool name), with an LRU bound to prevent unbounded memory growth from adversarial unique-schema traffic.
- **Limitations:** This CPU prototype isolates mask-compilation and mask-lookup overhead on a 4,096-token synthetic vocabulary; full GPU decode benchmarks on Zen's 128k–152k vocabulary and `llguidance` baseline on Hanzo hardware are the next step if promoted to an implementation bounty.
- **Recommendation:** **Proceed to implementation bounty** for repeated tool-call schemas in Zen's decoder, with asynchronous/lazy compilation or fallback to uncompiled masking when schema cache hit rate is low.
