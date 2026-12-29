# HIP-1346 Research Report: Incremental GPU Checkpointing for Paused Jobs (GCR)

## 1. Primary Reference and License Audit

- Primary paper: Zeng et al., "GPU Checkpoint/Restore Made Fast and Lightweight" (GCR), USENIX FAST 2026 (`https://www.usenix.org/conference/fast26/presentation/zeng`).
- Upstream artifact: `https://github.com/thustorage/GCR` (`18` stars, last push `2026-03-03`).
- Tracking issue: `hanzoai/engine#91` (HIP-1346, tracked under `#63`).
- **License audit**: GitHub reports `license: null` on `thustorage/GCR` (no root `LICENSE` file or SPDX identifier; the repository also bundles `PhoenixOS-old` and references `ServerlessLLM` and `Neutrino`). Therefore **zero code, PTX, or kernels from `thustorage/GCR` may be imported or vendored**. This deliverable is a strict clean-room Python 3.11 stdlib-only prototype (`MIT OR Apache-2.0`, matching this workspace) with zero third-party dependencies, datasets, or model weights. Published FAST 2026 figures are not cited or claimed as Hanzo Engine results.

## 2. Upstream Baseline

No production Rust crate or backend was modified. Existing Hanzo Engine state-snapshot paths write full payloads without parent-checkpoint page diffing or dirty-page bitmaps:

- `hanzo-engine/src/cluster/hybrid_state.rs:33-47`: `HZHS` v1 binary wire format (`HZHS_MAGIC = b"HZHS"`, 52-byte header with SHA-256, `MAX_HZHS_PAYLOAD_BYTES = 256 MiB`) serializing 7 state planes (`AttentionKvPlane`, `GdnRecurrentPlane` with strict F32 floor, `QsaSparseHistoryPlane`, `Conv1dStatePlane`, `PleOverlayBinding`, `AdapterStateBinding`, `SpeculativeStatePlane`).
- `hanzo-engine/src/paged_attention/disagg_snapshot.rs:38-120`: exports and hydrates allocated physical KV blocks as raw little-endian bytes (`tensor_to_le_bytes` / `tensor_from_le_bytes`) with no parent-manifest delta layer.
- `hanzo-engine/src/prefix_cacher/checkpoints.rs:10-15,43-120`: caps non-paged recurrent prefix checkpoints (`MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ = 16`, `NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES = 256 MiB`) and allocates full owned contiguous copies in `detach_kv_layer`.
- `hanzo-engine/src/disk_kv_cache.rs:11-80`: `KVC` v1 full `.kv` disk snapshot writer (SHA-1 header integrity).
- `hanzo-engine/src/latent_state.rs:1-17`: already uses O(1) copy-on-write `Arc<[f32]>` snapshots in-process for `LatentState` / `FastWeightState`, without persistent incremental delta manifests.

## 3. Falsifiable Hypothesis and Expected Failure Modes

- **Hypothesis**:
  1. **Regime A (`8%` dirty pages — paused inference with immutable weights and small KV/recurrent tail)**: incremental page-delta checkpoints reduce bytes written by `~12x` and cut pause time sharply vs full checkpoints; pre-tracked dirty templates (`incremental_dirty_template`) eliminate clean-page SHA-256 scanning and beat `incremental_scan_delta` by `>2x` on pause `p50`.
  2. **Regime B (`35%` dirty pages — training step updating LoRA/head/optimizer subset)**: dirty templates still beat both full and scan-delta checkpoints on pause `p50` and bytes written (`~0.35x` full) while maintaining `100%` SHA-256 restore parity.
  3. **Regime C (`95%` dirty pages — expected negative case)**: when almost every page changes, delta manifest bookkeeping, contiguous repacking, and base+delta replay make incremental checkpointing **slower** than full checkpointing on both pause and resume, with `~1.95x` restore read amplification.
  4. **Regime D (`8%` dirty pages + corrupted base blob)**: without pinned base-digest verification, delta restore silently corrupts restored state (`0/6` parity); with pinned parent Merkle + base/delta SHA-256 checks, corruption is caught `6/6` times and falls back cleanly to a full checkpoint (`6/6` parity).
- **Additional acceptance dimensions**: steady-state write-tracking overhead under load (`%` vs untracked write pass) and delta-chain restore depth (`depth=5` chained deltas vs compacted full checkpoint).

## 4. Bounded Deliverable (`scripts/`)

- `scripts/bench_gcr_checkpoint.py`: stdlib-only prototype implementing `JobScope` tenant/job binding (`tenant_id`, `job_id`), traversal-safe relative artifact paths, atomic temp-file + `os.replace` writes, full checkpoints, SHA-256 scan deltas, dirty-template deltas, pinned parent-Merkle + base/delta hash verification, fallback recovery, cyclic balanced strategy rotation across trials, delta-chain compaction comparison, and synthetic dirty-tracking overhead measurement.
- `scripts/bench_gcr_checkpoint_test.py`: unit, tenant-isolation, path-traversal, corruption fail-closed, chain-depth compaction, and concurrent multi-job tests.
- `docs/benchmarks/2026-12-29-gcr-checkpoint-windows-cpu.json`: raw per-trial and summary JSON output from this run.

## 5. Correctness, Concurrency, Security, and Regression Evidence

Verified locally via:

```powershell
python -m unittest discover -s scripts -p "bench_gcr_checkpoint_test.py" -v
```

Result: `5/5` tests passed (`0.237s`):
- `test_delta_roundtrip_and_dirty_hint_match_full`: scan-delta and dirty-template produce identical `delta_sha256` and exact full-state parity.
- `test_cross_tenant_and_path_traversal_rejected`: cross-tenant restore/delta creation, `../` artifact paths, and invalid scope characters raise `CheckpointError`.
- `test_corrupted_base_and_delta_fail_closed`: corrupted delta and base blobs raise `CheckpointError` when verified; unguarded base corruption diverges from ground truth.
- `test_chain_depth_compaction_parity`: depth-5 chain replay and compacted full snapshot both pass exact SHA-256 parity.
- `test_concurrent_multi_job_pause_restore`: 8 jobs across 2 tenants run concurrently (`ThreadPoolExecutor(max_workers=4)`) with isolated, distinct SHA-256 parity.

In addition, every benchmark trial checks `actual_sha256 == expected_sha256` directly against live state bytes.

## 6. Measurements, Honesty Boundaries, and Integration Recommendation

Reproduce with:

```powershell
python scripts/bench_gcr_checkpoint.py --pages 256 --page-kib 512 --trials 6 --chain-depth 5 --out docs/benchmarks/2026-12-29-gcr-checkpoint-windows-cpu.json
```

Environment (`docs/benchmarks/2026-12-29-gcr-checkpoint-windows-cpu.json`):
- OS: `Windows-10-10.0.26200-SP0` (`AMD64`)
- CPU: `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (`16` logical cores)
- Python: `3.11.9`
- Fixture: `256` pages × `512 KiB` (`128.0 MiB` state), `6` trials per regime with cyclic balanced strategy rotation, `seed=20261229`.

### 6.1 Summary Scorecard (6 balanced trials per regime)

| Regime | Strategy | Pause `p50` (`ms`) | Pause `p95` (`ms`) | Resume `p50` (`ms`) | Resume `p95` (`ms`) | Written Mean (`B`) | Ratio vs Full | Read Mean (`B`) | Peak Heap (`MiB`) | Fallbacks | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_inference_pause_8pct` | `full_checkpoint` | `238.881` | `239.529` | `296.198` | `327.827` | `134,238,741` | `1.0002x` | `134,217,728` | `256.037` | `0/6` | `6/6` |
| `A_inference_pause_8pct` | `incremental_scan_delta` | `90.514` | `91.810` | `310.851` | `314.184` | `10,504,995` | `0.0783x` | `144,703,488` | `256.069` | `0/6` | `6/6` |
| `A_inference_pause_8pct` | `incremental_dirty_template` | `29.808` | `31.059` | `309.146` | `314.342` | `10,504,994` | `0.0783x` | `144,703,488` | `256.069` | `0/6` | `6/6` |
| `B_training_step_35pct` | `full_checkpoint` | `243.180` | `258.498` | `344.481` | `364.258` | `134,238,741` | `1.0002x` | `134,217,728` | `256.037` | `0/6` | `6/6` |
| `B_training_step_35pct` | `incremental_scan_delta` | `157.852` | `184.761` | `387.127` | `399.321` | `47,205,760` | `0.3517x` | `181,403,648` | `256.070` | `0/6` | `6/6` |
| `B_training_step_35pct` | `incremental_dirty_template` | `113.341` | `125.551` | `373.130` | `394.400` | `47,205,759` | `0.3517x` | `181,403,648` | `256.070` | `0/6` | `6/6` |
| `C_high_churn_95pct` | `full_checkpoint` | `242.118` | `247.661` | `342.291` | `356.721` | `134,238,741` | `1.0002x` | `134,217,728` | `256.037` | `0/6` | `6/6` |
| `C_high_churn_95pct` | `incremental_scan_delta` | `293.473` | `388.502` | `479.089` | `490.227` | `127,423,136` | `0.9494x` | `261,619,712` | `256.071` | `0/6` | `6/6` |
| `C_high_churn_95pct` | `incremental_dirty_template` | `295.163` | `313.370` | `478.579` | `515.090` | `127,423,135` | `0.9494x` | `261,619,712` | `256.071` | `0/6` | `6/6` |
| `D_corrupted_base_8pct` | `full_checkpoint` | `242.840` | `244.195` | `313.730` | `342.519` | `134,238,741` | `1.0002x` | `134,217,728` | `256.037` | `0/6` | `6/6` |
| `D_corrupted_base_8pct` | `stale_base_unguarded` | `31.081` | `31.957` | `139.542` | `157.433` | `10,505,002` | `0.0783x` | `144,703,488` | `384.069` | `0/6` | `0/6` |
| `D_corrupted_base_8pct` | `stale_base_guarded` | `274.469` | `284.160` | `349.715` | `354.260` | `144,743,747` | `1.0784x` | `134,217,728` | `512.107` | `6/6` | `6/6` |

### 6.2 Overhead Under Load & Delta-Chain Compaction

- **Dirty-page tracking overhead** (`35%` dirty writes, `6` alternating pairs): untracked `p50=1.7282 ms` vs tracked `p50=1.7493 ms` (`+1.218%`).
- **Delta-chain depth (`5` steps × `8%` dirty/step)**:
  - Chained depth-5 restore: `699.114 ms`, `186,646,528 B` read (`52,525,036 B` cumulative delta writes), `parity_ok=true`.
  - Compacted full checkpoint restore: `340.316 ms` (**`2.05x` faster**), `134,217,728 B` read (`134,238,750 B` full write), `parity_ok=true`.

Key takeaways (including negative results):
1. At `8%` dirty state, dirty-template incremental checkpoints cut pause latency **`8.01x`** (`29.808 ms` vs `238.881 ms`) and write volume **`12.78x`** (`10.5 MB` vs `134.2 MB`); even full-scan SHA-256 deltas without any runtime tracker cut pause **`2.64x`**.
2. At `35%` dirty state, dirty templates still achieve **`2.15x`** faster pause (`113.341 ms` vs `243.180 ms`) and **`2.84x`** fewer bytes written, with slightly slower resume (`+8.3%`).
3. At `95%` dirty state (**negative result**), incremental checkpointing is strictly worse on pause (`+21–22%`), resume (`+40%`), and read amplification (`1.95x`).
4. Without pinned base-Merkle and blob SHA-256 checks, base corruption causes **`6/6` silent restores**; pinning catches `6/6` and recovers cleanly via fallback full snapshot.
5. Uncompacted depth-5 delta chains double resume latency (`699.114 ms` vs `340.316 ms`).

### 6.3 Honesty Boundaries (What Was NOT Tested or Proved)

- **CPU/host-RAM only**: `gpu_hardware_tested=false`. No CUDA/ROCm/Metal VRAM, NVLink/PCIe DMA, `cudaMemcpyAsync`, or `thustorage/GCR` PTX/kernel instrumentation was exercised; these numbers must NOT be read as A100/H100 GPU checkpoint/restore claims.
- **No OS page-cache purge**: `os_page_cache_purged=false` (unprivileged Windows host). Strategy rotation removes order bias, not warm-cache effects.
- **Synthetic write-tracking overhead**: `+1.218%` measures Python `set[int]` tracking during CPU byte writes, not real GPU kernel dirty-page interception or cuPTI/PTX barrier overhead.
- **Synthetic incompressible-like state**: real models with NVFP4/FP8 quantized tensors, optimizer moments, and mixed KV block sizes should be re-measured on Linux GPU + NVMe hosts.

### 6.4 HIP-1346 Integration Recommendation

1. **Worth prototyping as an opt-in layer behind `HZHS` v1 / `.kv` storage (NOT replacing full snapshots by default)** for long-lived paused inference and LoRA/partial training jobs where dirty state stays below `~40%`.
2. **Mandatory guardrails for any production implementation bounty**:
   - **Auto-cutoff to full snapshot** when dirty fraction exceeds `~60–70%` (avoids the Regime C regression on high-churn steps).
   - **Auto-compaction** when delta chain depth reaches `4–5` or cumulative delta bytes approach `~0.4–0.5x` full (keeps resume latency near baseline instead of `2x` worse).
   - **Fail-closed integrity & scope binding**: bind `(tenant_id, job_id)` + parent Merkle digest + base/delta SHA-256 in the manifest, with atomic temp+rename writes.
   - **Clean-room Rust implementation only** (`MIT OR Apache-2.0`), reusing `hanzo-engine/src/cluster/hybrid_state.rs` (`HZHS` v1) and `hanzo-engine/src/paged_attention/disagg_snapshot.rs`; zero code imported from unlicensed `thustorage/GCR`.
3. **Next qualification step**: reproduce this 4-regime + chain-depth protocol on a real Linux GPU + NVMe host (with `drop_caches` / real H2D+D2H timing and real PagedAttention/LoRA dirty buffers) before promoting incremental checkpoints past opt-in.
