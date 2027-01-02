# HIP-1346 Research Report: Model-Loading IO Templates (MAIO)

## 1. Primary Reference and License Audit

- Primary paper: Yubo Liu et al., "PPC / MAIO" (`https://www.usenix.org/conference/fast26/presentation/liu-yubo`), USENIX FAST 2026.
- Tracking issue: `hanzoai/engine#87` (HIP-1346, tracked under `#63`).
- License audit: Clean-room Python 3.11 stdlib-only prototype (`MIT OR Apache-2.0`, matching the workspace license). Zero external paper source code, third-party packages, datasets, model weights, or new Cargo/Python dependencies were imported. Published FAST 2026 figures are not cited or claimed as Hanzo Engine results.

## 2. Upstream Baseline

- `hanzo-quant/src/safetensors.rs:248-322` (`spawn_mmap_prefetch`):
  - On Unix targets (`#[cfg(unix)]`), spawns a background thread (`safetensors-prefetch`) issuing sequential `64 MiB` `MADV_WILLNEED` calls (`PREFETCH_CHUNK_BYTES = 64 * 1024 * 1024`) over every mapped shard whenever aggregate size reaches `MIN_PREFETCH_BYTES = 4 MiB` (opt-out via `HANZO_NO_MMAP_PREFETCH`).
  - On non-Unix targets (`#[cfg(not(unix))]`, including Windows), `spawn_mmap_prefetch` is a no-op.
  - Because prefetch walks shards linearly from offset `0` to `len`, it has no awareness of selective/subset tensor access orders, host-resident skipped sections (such as PLE n-gram tables described in `AGENTS.md`), or stale shard layouts after re-sharding.
- `hanzo-engine/src/pipeline/measured.rs:78-100` (`hash_files`):
  - Already pins every opened model file via `hanzo_quant::pinned::Pinned` and records SHA-256 identity (`hanzo_ml::resident::FileId` in `hanzo-quant/src/safetensors.rs:329`). An IO template can reuse this exact identity key to fail closed on any shard resize, header edit, or re-shard.

## 3. Falsifiable Hypothesis and Failure Modes

- **Hypothesis**:
  1. In **full sequential loads** (100% of shard bytes consumed), naive sequential read-ahead and a learned IO template both achieve `1.00x` read amplification; parallel template range reads can shorten wall time only when I/O concurrency helps.
  2. In **selective/sparse loads** (35% of shard bytes consumed, modeling skipped host-resident tables or subset loads), naive blind sequential read-ahead will incur `~2.86x` read amplification (`~65%` wasted bytes), whereas a learned IO template restricted to observed tensor spans will hold read amplification at `1.00x` with zero unused bytes.
  3. In **stale re-sharded layouts** (tensor offsets shuffled across shards), an unguarded template will waste bytes (`>1.5x` read amp) and regress wall latency vs demand loading, whereas a digest-pinned template (`(shard_name, file_size, header_sha256)`) will fail closed to demand loading in single-digit milliseconds with `0` unused bytes.
- **Expected failure mode (negative/mixed case)**: On a warm-capable local SSD where prefetch buffers bytes in user space before consumption without overlapping I/O and tensor build, synchronous template prefetch doubles peak buffer memory and can trail direct demand reads on median wall time (`p50`) even when read amplification is `1.00x`.

## 4. Bounded Prototype (`scripts/`)

No production Rust crate, loader path, or backend was modified. Added files:

- `scripts/bench_maio_io_templates.py`: stdlib-only benchmark and template prototype generating valid synthetic `.safetensors` shards (length-prefixed JSON headers + deterministic pseudo-random payloads), coalescing adjacent spans (`coalesce_ranges`), enforcing optional byte budgets (`budget_bytes`), validating relative shard names against path traversal (`_validate_rel_shard`), pinning templates to `(shard_name, file_size, header_sha256)` (`validate_template`), and rotating strategy execution order cyclically across trials so every strategy occupies positions `0`, `1`, and `2` equally.
- `scripts/bench_maio_io_templates_test.py`: unit, security, digest-invalidation, byte-budget, and concurrent replay tests.
- `docs/benchmarks/2026-12-28-maio-io-templates-windows-cpu.json`: raw per-trial and summary JSON output from this study.

## 5. Correctness, Concurrency, Security, and Regression Evidence

Verified locally via:

```powershell
python -m unittest discover -s scripts -p "bench_maio_io_templates_test.py" -v
```

Result: `5/5` tests passed (`0.053s`):
- `test_coalesce_ranges_merges_and_splits`: merges contiguous/within-gap spans per shard without crossing shard boundaries.
- `test_budget_enforcement`: caps total prefetched bytes strictly at `budget_bytes`.
- `test_path_traversal_rejected`: rejects `../` shard paths during both template build and validation.
- `test_digest_pin_catches_stale_layout_and_preserves_hash`: confirms identical SHA-256 across all strategies, non-zero wasted bytes for `sequential_readahead` and unguarded stale replay, and `stale_fallback=True` with `0` unused bytes when pinned digests mismatch.
- `test_concurrent_replay_is_deterministic`: runs 6 concurrent template replays (2 workers each) yielding identical SHA-256 digests.

Additionally, every benchmark trial (`6` trials × `3` regimes × `3` strategies = `54` runs) asserts exact per-tensor SHA-256 parity against the first strategy executed in that trial.

## 6. Measurements, Honesty Boundaries, and Integration Recommendation

Reproduce with:

```powershell
python scripts/bench_maio_io_templates.py --shards 4 --tensors-per-shard 10 --tensor-mib 4 --trials 6 --workers 4 --out docs/benchmarks/2026-12-28-maio-io-templates-windows-cpu.json
```

Environment (`docs/benchmarks/2026-12-28-maio-io-templates-windows-cpu.json`):
- OS: `Windows-10-10.0.26200-SP0` (`AMD64`)
- CPU: `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (`16` logical cores)
- Python: `3.11.9`
- Fixture: `4` shards × `10` tensors × `4 MiB` (`160 MiB` total per trial), `6` trials per regime with cyclic strategy-order rotation, `4` prefetch workers, unbounded byte budget.

### 6.1 Summary Scorecard (6 balanced trials per regime; end-to-end wall includes prefetch/warmup)

| Regime | Strategy | Wall `p50` (`ms`) | Wall `p95` (`ms`) | Prefetch Mean (`ms`) | Consume Mean (`ms`) | Requested (`B`) | Bytes Read Mean (`B`) | Unused Prefetch Mean (`B`) | Read Amp | Peak Python Heap (`MiB`) | Stale Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_full_sequential` | `demand` | `65.489` | `130.949` | `0.000` | `73.843` | `167,772,160` | `167,772,160` | `0` | `1.0000x` | `160.01` | `0/6` |
| `A_full_sequential` | `sequential_readahead` | `89.315` | `108.193` | `60.434` | `28.771` | `167,772,160` | `167,776,102` | `3,942` | `1.0000x` | `320.01` | `0/6` |
| `A_full_sequential` | `template_prefetch` (4 workers) | `48.972` | `81.181` | `30.280` | `27.550` | `167,772,160` | `167,772,160` | `0` | `1.0000x` | `320.12` | `0/6` |
| `B_selective_hot_35pct` | `demand` | `29.236` | `68.766` | `0.000` | `37.956` | `58,720,256` | `58,720,256` | `0` | `1.0000x` | `56.01` | `0/6` |
| `B_selective_hot_35pct` | `sequential_readahead` | `107.285` | `124.250` | `91.929` | `12.817` | `58,720,256` | `167,776,206` | `109,055,950` | `2.8572x` | `216.01` | `0/6` |
| `B_selective_hot_35pct` | `template_prefetch` (4 workers) | `35.528` | `61.220` | `30.906` | `12.371` | `58,720,256` | `58,720,256` | `0` | `1.0000x` | `112.01` | `0/6` |
| `C_stale_resharded_35pct` | `demand` | `28.773` | `111.349` | `0.000` | `46.735` | `58,720,256` | `58,720,256` | `0` | `1.0000x` | `56.01` | `0/6` |
| `C_stale_resharded_35pct` | `stale_template_unguarded` | `44.318` | `64.399` | `21.622` | `28.585` | `58,720,256` | `99,964,245` | `38,447,798` | `1.7024x` | `112.02` | `0/6` |
| `C_stale_resharded_35pct` | `stale_template_guarded` | `29.253` | `61.720` | `3.464` | `36.020` | `58,720,256` | `58,720,256` | `0` | `1.0000x` | `56.01` | `6/6` |

Key observations (including mixed/negative results):
1. **Regime A (full sequential load)**: 4-worker `template_prefetch` beat `demand` (`48.972 ms` vs `65.489 ms`, `1.34x`) and single-threaded `sequential_readahead` (`89.315 ms`, `1.82x`), while doubling user-space peak memory (`320.12 MiB` vs `160.01 MiB`) because the prototype buffers reads in Python heap rather than OS page cache.
2. **Regime B (selective 35% hot load)**: Blind `sequential_readahead` suffered `2.8572x` read amplification (`104.0 MiB` wasted) and was `3.67x` slower than `demand` (`107.285 ms` vs `29.236 ms`). `template_prefetch` eliminated all wasted bytes (`1.0000x` read amp, `3.02x` faster than blind sequential), **but did not beat `demand` on median wall time** (`35.528 ms` vs `29.236 ms`) because prefetch completed synchronously before consume without overlapping compute/load.
3. **Regime C (stale re-sharded layout)**: Without digest pinning, stale template replay wasted `36.7 MiB` (`1.7024x` read amp) and regressed `p50` by `1.54x` vs `demand` (`44.318 ms` vs `28.773 ms`). Digest-pinned fallback caught `6/6` stale layouts in `3.464 ms` mean header verification and matched `demand` (`29.253 ms` vs `28.773 ms`, `0` unused bytes, `56.01 MiB` peak heap).

### 6.2 Honesty Boundaries (What Was NOT Tested or Proved)

- **No OS page-cache purge**: Unprivileged Windows cannot drop the standby page cache between runs; `os_page_cache_purged=false`. Strategy order was cyclically rotated across 6 trials to neutralize systematic ordering bias, but absolute latencies reflect warm-capable local SSD reads rather than cold NVMe DMA.
- **No POSIX `MADV_WILLNEED` syscall**: `spawn_mmap_prefetch` in `hanzo-quant/src/safetensors.rs` uses OS page-cache hints on Unix only; user-space `bytes` reads in this harness double peak heap whereas kernel `MADV_WILLNEED` does not.
- **No GPU / VRAM device-memory H2D transfer**: No CUDA, ROCm, Vulkan, or Metal hardware or Hanzo server NVMe node was tested; these results do not claim end-to-end TTFT or GPU cold-load speedups.
- **No real LLM shard weights**: Synthetic incompressible-like `F32` shards were used; real models with quantized NVFP4/FP8 tensors and uneven shard sizes should be re-measured on Linux NVMe + target GPUs.

### 6.3 HIP-1346 Integration Recommendation

1. **Do NOT replace `spawn_mmap_prefetch` with unguarded or user-space buffered templates yet.** On warm-capable local SSDs, synchronous buffered prefetch fails to beat demand on selective loads and increases peak host memory.
2. **Worth validating next on Linux NVMe + real models (bounded follow-up)**:
   - Key any experimental IO template to the existing `hanzo_quant::pinned` / `FileId` identity (`(shard_name, file_size, header_sha256)`) so stale layouts fail closed in a few milliseconds (`0` wasted bytes).
   - Skip `Role::Host` mmap'd tables (e.g., layer-1 PLE n-gram tables) and unrequested shards inside `spawn_mmap_prefetch` so selective loads avoid `~2.86x` read amplification on tight unified-memory hosts.
   - Re-run this exact 3-regime protocol on a Linux NVMe + GPU host using `POSIX_FADV_DONTNEED` / `drop_caches` and overlapping `MADV_WILLNEED` hints before promoting MAIO templates beyond opt-in.
