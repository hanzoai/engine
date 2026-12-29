# HIP-1350 Research Report: Optimistic AI Execution and Interactive Fraud-Proof Games

- **Issue:** hanzoai/engine#67 (HIP-1350, part of hanzoai/cloud#21)
- **Date:** 2026-12-28
- **Reference & License Audit:** ORA opML (MIT License — permissive, compatible with Apache-2.0/MIT; zero upstream code imported; clean-room Python stdlib implementation in `scripts/bench_optimistic_fraud_proof.py`).
- **Raw Data:** `docs/benchmarks/2026-12-28-hip1350-fraud-proof-game.json`
- **Harness & Tests:** `scripts/bench_optimistic_fraud_proof.py`, `scripts/bench_optimistic_fraud_proof_test.py`

---

## 1. Executive Summary & Falsifiable Hypothesis

**Hypothesis:** Interactive binary-search bisection over chained, Merkle-committed fixed-point execution checkpoints locates any single-step or multi-step injected operator fault in $O(log_2 N)$ rounds and $O(1)$ arbiter single-step re-execution, achieving 100% fault detection under the declared threat model while reducing verification cost versus full re-execution when receipts are batched across $ge 64	ext{--}256$ tokens and dispute rates stay below the gas-amortization threshold.

**Verdict:** **Confirmed with an important batching boundary condition.**
- **Trust & Correctness:** 9/9 adversarial scenarios and 16/16 unit/concurrency tests pass (`100%` fault detection across first/mid/last/multi-step faults; `100%` rejection of malicious false challenges, mid-game prover equivocation, late challenges, and prover/challenger deadline stalls).
- **Critical Design Finding (Chained Checkpoints):** Unchained state hashes can suffer *re-convergence masking* when a 1-ULP fault is truncated by downstream integer division (e.g., `RMS_NORM`), breaking binary-search monotonicity. Chaining `chain_{i+1} = SHA256(chain_i || state_hash_{i+1})` inside each Merkle leaf makes checkpoint agreement strictly monotonic and guarantees exact localization of the earliest divergent step while keeping arbiter work at exactly **1 step**.
- **Cost Boundary Finding:** At `$0.60/M` base inference cost and `$0.02` per on-chain dispute settlement, optimistic verification cuts cost by **49.75%** uncontested (`$0.603/M` vs `$1.20/M` full re-execution) and **43.2%** at `0.1%` challenge rate for 256-token receipts (`$0.682/M`), **but loses to full re-execution** on tiny 1–16 token receipts under nonzero challenge rates unless receipts batch multiple requests or settle on sub-cent L2 rails.

---

## 2. Architecture & Hanzo Integration (Versioned `hip1350/v1`)

To avoid building an isolated AI stack (HIP-1350 Rule 1 & Rule 2), the protocol extends Hanzo Engine's inference response with an optional, versioned `hip1350/v1` commitment receipt (`ExecutionReceipt`):

- **Hanzo Engine (`Zen`):** Emits deterministic fixed-point (Q16.16) step checkpoints when deterministic profile mode is requested and builds a domain-separated SHA-256 Merkle tree over `H_0 .. H_N`.
- **Enso Routing / Visor / VFS:** Routes optimistic receipts and stores full trace checkpoints in content-addressed VFS/S3 only during the challenge window (`challenge_window_s`); any independent verifier can fetch or recompute traces without Hanzo-operated services.
- **Trusted Dispute Terms:** The arbiter reads the admission time, challenge window, and prover bond from its own ProtocolPolicy (defaults: 300 seconds and 25 USD). The corresponding fields copied into a prover's receipt are informational and do not control disputes or settlement.
- **Output Binding:** Receipts carry output_ids_sha256, encoded like Hanzo Engine's response identity digest. Each checkpoint commits to the accumulated output tokens, and the arbiter verifies the returned token IDs against the committed final checkpoint.
- **Independent Arbiter:** Verifies Merkle inclusion proofs during `ceil(log2 N)` bisection rounds with strict per-turn deadlines (`turn_deadline_s`) and executes exactly **one** `step_transition(program, lo, S_lo)` at convergence (`hi - lo == 1`).

---

## 3. Reproducible Benchmark Results

Environment: Python `3.13.5`, `Linux-6.12.115+-x86_64-with-glibc2.41` (5 trials per step count, 64 micro-ops/token).

Command to reproduce:
```bash
python3 -m unittest -v scripts/bench_optimistic_fraud_proof_test.py
python3 scripts/bench_optimistic_fraud_proof.py --trials 5 --out docs/benchmarks/2026-12-28-hip1350-fraud-proof-game.json
```

### 3.1 Scaling & Performance

| Steps ($N$) | Tokens | Bisection Rounds | Arbiter Steps | Arbiter Work Fraction | Trace+Commit p50 (ms) | Throughput (steps/s) | Dispute p50 (ms) | Dispute p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 6 | 1 | 1.5625% | 0.500 | 128,075.6 | 0.120 | 0.161 |
| 256 | 4 | 8 | 1 | 0.3906% | 1.954 | 131,040.7 | 0.175 | 0.183 |
| 1,024 | 16 | 10 | 1 | 0.0977% | 7.729 | 132,487.5 | 0.281 | 0.300 |
| 4,096 | 64 | 12 | 1 | 0.0244% | 31.409 | 130,407.6 | 0.566 | 0.603 |
| 16,384 | 256 | 14 | 1 | 0.0061% | 132.106 | 124,021.8 | 1.691 | 1.893 |

### 3.2 Cost ($/M Useful Tokens) vs. Full Re-Execution

Model assumptions: `base_inference = $0.60 / 1M tokens`, full re-execution = `2.0x` (`$1.20 / 1M tokens`), Merkle commitment overhead = `0.5%`, arbiter settlement gas = `$0.02 / dispute`. Each challenged receipt adds one full challenger replay and one arbiter step: optimistic = base * (1 + 0.005 + p_challenge * (1 + 1/N)) + p_challenge * gas per 1M tokens.

| Receipt Size (Tokens) | Full Re-Exec ($/M) | Optimistic 0.0% ($/M) | Optimistic 0.1% ($/M) | Optimistic 1.0% ($/M) | Optimistic 5.0% ($/M) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.2000 | 0.6030 | 20.6036 | 200.6091 | 1000.6335 |
| 4 | 1.2000 | 0.6030 | 5.6036 | 50.6090 | 250.6331 |
| 16 | 1.2000 | 0.6030 | 1.8536 | 13.1090 | 63.1330 |
| 64 | 1.2000 | 0.6030 | 0.9161 | 3.7340 | 16.2580 |
| 256 | 1.2000 | 0.6030 | 0.6817 | 1.3903 | 4.5393 |

### 3.3 Trust & Adversarial Matrix (N = 1,024)

| Scenario | Expected Step | Detected Step | Outcome Status | Winner | Rounds | Arbiter Steps | Result |
|---|---:|---:|---|---|---:|---:|---|
| `first_step_bitflip` | 0 | 0 | `prover_slashed_fraud` | challenger | 10 | 1 | PASS |
| `mid_step_activation_drift` | 512 | 512 | `prover_slashed_fraud` | challenger | 10 | 1 | PASS |
| `last_step_logit_tamper` | 1023 | 1023 | `prover_slashed_fraud` | challenger | 10 | 1 | PASS |
| `multi_step_fault_locates_earliest` | 200 | 200 | `prover_slashed_fraud` | challenger | 10 | 1 | PASS |
| `malicious_false_challenge` | — | 1023 | `challenger_slashed_false_challenge` | prover | 10 | 1 | PASS |
| `prover_midgame_equivocation` | — | 384 | `prover_slashed_equivocation` | challenger | 3 | 0 | PASS |
| `challenger_stall_timeout` | — | — | `challenger_slashed_timeout` | prover | 2 | 0 | PASS |
| `prover_stall_timeout` | — | — | `prover_slashed_timeout` | challenger | 4 | 0 | PASS |
| `late_challenge_rejected` | — | — | `rejected_late_challenge` | prover | 0 | 0 | PASS |

---

## 4. Five-Axis Evaluation

1. **Cost:** Up to **49.75% cheaper** than full re-execution in the uncontested regime (`$0.603/M` vs `$1.20/M`), provided receipts batch at least `64–256` tokens to amortize dispute gas.
2. **Performance:** Zero TTFT penalty on streaming tokens when Merkle hashing is pipelined asynchronously per chunk; interactive bisection completes in `0.12–1.69 ms` wall time (excluding network/block-time round-trip).
3. **Trust:** `100%` detection of injected single/multi-step faults and prover equivocation under a **1-of-N honest challenger** economic assumption (not cryptographic zero-knowledge proof). Malicious/griefing challengers lose their `$10` bond to the honest prover on false challenges or timeouts.
4. **Decentralization:** `100%` of trace generation, Merkle commitment, bisection, and single-step arbitration execute independently without any Hanzo-operated infrastructure.
5. **Sovereignty:** All `hip1350/v1` receipts, Merkle proofs, and replay inputs are self-contained JSON artifacts exportable and verifiable by any third-party implementation.

---

## 5. Limitations & Integration Recommendation

- **Threat-model clarity:** Optimistic fraud proofs provide *economically incentivized verification* (1-of-N honest watcher + liveness during `challenge_window_s`), not cryptographic ZK validity proofs or TEE hardware attestation.
- **Determinism prerequisite:** Production GPU integration requires pairing HIP-1350 with deterministic execution profiles (#65) or fixed-point/canonical-reduction kernels so honest GPU provers and CPU/GPU challengers produce bit-identical checkpoints.
- **Recommendation:** Adopt `hip1350/v1` receipts for **batched inference epochs (`>= 256` tokens per receipt)** once deterministic execution profiles (#65) land, and require an external smart-contract security audit before staking real funds in an on-chain arbiter.
