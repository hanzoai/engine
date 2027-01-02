#!/usr/bin/env python3
"""Clean-room incremental checkpoint/restore benchmark for HIP-1346 (GCR, #91).

Simulates paused inference/training GPU-state snapshots in host memory and local
SSD using fixed-size pages, content digests, pre-registered dirty-page tracking,
tenant/job namespace binding, atomic manifest writes, and delta-chain replay.

License: MIT OR Apache-2.0. Stdlib-only; zero third-party or GCR code imported.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import tempfile
import time
import tracemalloc
from typing import Any

SCHEMA_VERSION = "hanzo.hip1346.gcr_checkpoint_bench.v1"
MANIFEST_VERSION = 1
DEFAULT_SEED = 20261229
DEFAULT_NUM_PAGES = 256
DEFAULT_PAGE_BYTES = 512 * 1024  # 512 KiB/page -> 128 MiB state
DEFAULT_TRIALS = 6
DEFAULT_CHAIN_DEPTH = 5


class CheckpointError(ValueError):
    """Raised on invalid paths, tenant mismatch, or integrity failure."""


@dataclass(frozen=True)
class JobScope:
    tenant_id: str
    job_id: str

    def validate(self) -> None:
        for label, value in (("tenant_id", self.tenant_id), ("job_id", self.job_id)):
            if not value or "/" in value or "\\" in value or ".." in value or value in {".", ""}:
                raise CheckpointError(f"invalid {label}: {value!r}")


def _validate_rel_file(name: str) -> Path:
    if not name or name.startswith(("/", "\\")) or ":" in name:
        raise CheckpointError(f"absolute or invalid artifact path rejected: {name!r}")
    p = Path(name)
    if p.is_absolute() or any(part in {"..", ""} for part in p.parts):
        raise CheckpointError(f"path traversal rejected: {name!r}")
    return p


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> int:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(path, raw)
    return len(raw)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _page_digest(buf: memoryview, page_idx: int, page_bytes: int) -> str:
    start = page_idx * page_bytes
    return hashlib.sha256(buf[start : start + page_bytes]).hexdigest()


def _state_digest(buf: bytearray) -> str:
    return _sha256_bytes(buf)


def build_initial_state(num_pages: int, page_bytes: int, seed: int) -> bytearray:
    """Create deterministic pseudo-random state buffer representing GPU pages."""
    rng = random.Random(seed)
    # Generate reusable 64 KiB pseudo-random stripe mixed with page index for uniqueness.
    stripe_size = min(page_bytes, 65536)
    base_stripe = rng.randbytes(stripe_size)
    out = bytearray(num_pages * page_bytes)
    mv = memoryview(out)
    for idx in range(num_pages):
        tag = idx.to_bytes(4, "little")
        pos = idx * page_bytes
        written = 0
        while written < page_bytes:
            chunk_len = min(stripe_size, page_bytes - written)
            mv[pos + written : pos + written + chunk_len] = base_stripe[:chunk_len]
            written += chunk_len
        mv[pos : pos + 4] = tag
    return out


def select_dirty_pages(num_pages: int, dirty_fraction: float, seed: int) -> list[int]:
    count = max(0, min(num_pages, int(round(num_pages * dirty_fraction))))
    rng = random.Random(seed)
    return sorted(rng.sample(range(num_pages), count))


def mutate_state(
    state: bytearray,
    dirty_pages: list[int],
    page_bytes: int,
    step_tag: int,
    track_dirty: bool = False,
) -> tuple[float, set[int]]:
    """Apply deterministic page mutations simulating compute writes under load.

    When track_dirty is True, records touched page indices and writes a small
    generation stamp (modeling lightweight write-barrier/dirty-template tracking).
    """
    t0 = time.perf_counter()
    tracker: set[int] = set()
    tag_bytes = (step_tag & 0xFFFFFFFF).to_bytes(4, "little")
    mv = memoryview(state)
    # Deterministic non-trivial write across 4 KiB slices in each dirty page.
    for idx in dirty_pages:
        start = idx * page_bytes
        for off in range(0, page_bytes, 4096):
            mv[start + off : start + off + 4] = tag_bytes
        # Flip one tail byte per page so whole-page hashing always detects edits.
        mv[start + page_bytes - 1] = (mv[start + page_bytes - 1] ^ (step_tag & 0xFF) ^ 0x5A) & 0xFF
        if track_dirty:
            tracker.add(idx)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, tracker


def measure_tracking_overhead(
    num_pages: int,
    page_bytes: int,
    dirty_fraction: float,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    """Compare synthetic write pass without vs with dirty-page bitmask tracking."""
    dirty = select_dirty_pages(num_pages, dirty_fraction, seed)
    untracked_ms: list[float] = []
    tracked_ms: list[float] = []
    for it in range(iterations):
        s_plain = build_initial_state(num_pages, page_bytes, seed)
        s_track = bytearray(s_plain)
        order = (False, True) if it % 2 == 0 else (True, False)
        for flag in order:
            if not flag:
                dt, _ = mutate_state(s_plain, dirty, page_bytes, it + 1, track_dirty=False)
                untracked_ms.append(dt)
            else:
                dt, touched = mutate_state(s_track, dirty, page_bytes, it + 1, track_dirty=True)
                if len(touched) != len(dirty):
                    raise RuntimeError("dirty tracker mismatch")
                tracked_ms.append(dt)
    plain_p50 = statistics.median(untracked_ms)
    track_p50 = statistics.median(tracked_ms)
    overhead_pct = ((track_p50 - plain_p50) / plain_p50 * 100.0) if plain_p50 > 0 else 0.0
    return {
        "dirty_fraction": dirty_fraction,
        "iterations": iterations,
        "untracked_p50_ms": round(plain_p50, 4),
        "tracked_p50_ms": round(track_p50, 4),
        "overhead_pct": round(overhead_pct, 3),
    }


def _scope_digest(scope: JobScope) -> str:
    scope.validate()
    payload = f"hanzo.hip1346.scope.v1|{scope.tenant_id}|{scope.job_id}".encode("utf-8")
    return _sha256_bytes(payload)


def save_full_checkpoint(
    out_dir: Path,
    ckpt_name: str,
    scope: JobScope,
    state: bytearray,
    num_pages: int,
    page_bytes: int,
) -> dict[str, Any]:
    """Write a complete state snapshot + per-page hash index (baseline)."""
    scope.validate()
    _validate_rel_file(ckpt_name)
    t0 = time.perf_counter()
    blob_name = f"{ckpt_name}.bin"
    manifest_name = f"{ckpt_name}.json"
    mv = memoryview(state)
    page_hashes = [_page_digest(mv, i, page_bytes) for i in range(num_pages)]
    full_sha = _state_digest(state)
    _atomic_write_bytes(out_dir / blob_name, state)
    manifest = {
        "version": MANIFEST_VERSION,
        "kind": "full",
        "scope_sha256": _scope_digest(scope),
        "num_pages": num_pages,
        "page_bytes": page_bytes,
        "blob_file": blob_name,
        "parent_manifest": None,
        "parent_state_sha256": None,
        "dirty_indices": list(range(num_pages)),
        "page_hashes": page_hashes,
        "state_sha256": full_sha,
    }
    manifest_bytes = _atomic_write_json(out_dir / manifest_name, manifest)
    pause_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "manifest_file": manifest_name,
        "pause_ms": pause_ms,
        "bytes_written": len(state) + manifest_bytes,
        "dirty_pages_written": num_pages,
        "state_sha256": full_sha,
    }


def save_incremental_checkpoint(
    out_dir: Path,
    ckpt_name: str,
    scope: JobScope,
    state: bytearray,
    parent_manifest_name: str,
    dirty_hint: set[int] | None,
) -> dict[str, Any]:
    """Write an incremental page-delta checkpoint against a pinned parent manifest.

    If dirty_hint is None, scans all pages with SHA-256 to discover changes.
    If dirty_hint is provided (GCR-style dirty template), only hashes and writes
    the hinted pages, updating the parent's page_hashes metadata.
    """
    scope.validate()
    _validate_rel_file(ckpt_name)
    parent_rel = _validate_rel_file(parent_manifest_name)
    t0 = time.perf_counter()
    parent_path = out_dir / parent_rel
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    if parent.get("scope_sha256") != _scope_digest(scope):
        raise CheckpointError("cross-tenant or cross-job parent manifest rejected")

    num_pages = int(parent["num_pages"])
    page_bytes = int(parent["page_bytes"])
    if len(state) != num_pages * page_bytes:
        raise CheckpointError("state size mismatch against parent manifest")

    mv = memoryview(state)
    prev_hashes: list[str] = list(parent["page_hashes"])
    new_hashes = list(prev_hashes)
    dirty_indices: list[int] = []

    if dirty_hint is None:
        for i in range(num_pages):
            digest = _page_digest(mv, i, page_bytes)
            if digest != prev_hashes[i]:
                dirty_indices.append(i)
                new_hashes[i] = digest
    else:
        for i in sorted(dirty_hint):
            if i < 0 or i >= num_pages:
                raise CheckpointError(f"dirty page index out of bounds: {i}")
            digest = _page_digest(mv, i, page_bytes)
            if digest != prev_hashes[i]:
                dirty_indices.append(i)
                new_hashes[i] = digest

    # Pack only dirty pages contiguously in ascending index order.
    delta_buf = bytearray(len(dirty_indices) * page_bytes)
    dmv = memoryview(delta_buf)
    for out_slot, page_idx in enumerate(dirty_indices):
        src_start = page_idx * page_bytes
        dst_start = out_slot * page_bytes
        dmv[dst_start : dst_start + page_bytes] = mv[src_start : src_start + page_bytes]

    blob_name = f"{ckpt_name}.delta"
    manifest_name = f"{ckpt_name}.json"
    _atomic_write_bytes(out_dir / blob_name, delta_buf)

    # Full-state hash derived cleanly from page_hashes + raw state when needed for parity.
    state_sha = _sha256_bytes("|".join(new_hashes).encode("ascii"))
    manifest = {
        "version": MANIFEST_VERSION,
        "kind": "delta",
        "scope_sha256": _scope_digest(scope),
        "num_pages": num_pages,
        "page_bytes": page_bytes,
        "blob_file": blob_name,
        "parent_manifest": str(parent_rel).replace("\\", "/"),
        "parent_state_sha256": parent["state_sha256"],
        "parent_merkle_sha256": _sha256_bytes("|".join(prev_hashes).encode("ascii")),
        "dirty_indices": dirty_indices,
        "page_hashes": new_hashes,
        "delta_sha256": _sha256_bytes(delta_buf),
        "state_sha256": state_sha,
    }
    manifest_bytes = _atomic_write_json(out_dir / manifest_name, manifest)
    pause_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "manifest_file": manifest_name,
        "pause_ms": pause_ms,
        "bytes_written": len(delta_buf) + manifest_bytes,
        "dirty_pages_written": len(dirty_indices),
        "delta_sha256": manifest["delta_sha256"],
        "state_sha256": state_sha,
    }


def restore_checkpoint(
    out_dir: Path,
    manifest_name: str,
    scope: JobScope,
    verify_hashes: bool = True,
) -> tuple[bytearray, dict[str, Any]]:
    """Restore a full or chained delta checkpoint with optional strict verification."""
    scope.validate()
    expected_scope = _scope_digest(scope)
    t0 = time.perf_counter()

    chain: list[dict[str, Any]] = []
    cur_name = manifest_name
    seen: set[str] = set()
    while True:
        rel = _validate_rel_file(cur_name)
        key = str(rel).replace("\\", "/")
        if key in seen:
            raise CheckpointError(f"cycle detected in checkpoint chain: {key}")
        seen.add(key)
        manifest_path = out_dir / rel
        if not manifest_path.is_file():
            raise CheckpointError(f"missing manifest: {key}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if verify_hashes and manifest.get("scope_sha256") != expected_scope:
            raise CheckpointError(f"scope mismatch (cross-tenant/job denied): {key}")
        chain.append(manifest)
        if manifest["kind"] == "full":
            break
        parent_name = manifest.get("parent_manifest")
        if not parent_name:
            raise CheckpointError(f"delta manifest missing parent_manifest: {key}")
        cur_name = str(parent_name)

    chain.reverse()
    base = chain[0]
    num_pages = int(base["num_pages"])
    page_bytes = int(base["page_bytes"])
    base_blob_rel = _validate_rel_file(str(base["blob_file"]))
    buf = bytearray((out_dir / base_blob_rel).read_bytes())
    if len(buf) != num_pages * page_bytes:
        raise CheckpointError("base checkpoint byte length mismatch")

    if verify_hashes and _state_digest(buf) != base["state_sha256"]:
        raise CheckpointError("base checkpoint SHA-256 mismatch")

    mv = memoryview(buf)
    bytes_read = len(buf)
    for delta in chain[1:]:
        if verify_hashes:
            cur_hashes = [_page_digest(mv, i, page_bytes) for i in range(num_pages)]
            cur_merkle = _sha256_bytes("|".join(cur_hashes).encode("ascii"))
            if cur_merkle != delta["parent_merkle_sha256"]:
                raise CheckpointError("parent page merkle mismatch before applying delta")
        blob_rel = _validate_rel_file(str(delta["blob_file"]))
        delta_bytes = (out_dir / blob_rel).read_bytes()
        bytes_read += len(delta_bytes)
        if verify_hashes and _sha256_bytes(delta_bytes) != delta["delta_sha256"]:
            raise CheckpointError("delta blob SHA-256 mismatch")
        indices = delta["dirty_indices"]
        if len(delta_bytes) != len(indices) * page_bytes:
            raise CheckpointError("delta blob length does not match dirty_indices")
        dmv = memoryview(delta_bytes)
        for slot, page_idx in enumerate(indices):
            if page_idx < 0 or page_idx >= num_pages:
                raise CheckpointError(f"out-of-bounds dirty page index: {page_idx}")
            src = slot * page_bytes
            dst = page_idx * page_bytes
            mv[dst : dst + page_bytes] = dmv[src : src + page_bytes]

    if verify_hashes:
        final_hashes = [_page_digest(mv, i, page_bytes) for i in range(num_pages)]
        tip = chain[-1]
        if tip["kind"] == "delta":
            if final_hashes != tip["page_hashes"]:
                raise CheckpointError("restored page hash vector mismatch")
        else:
            if _state_digest(buf) != tip["state_sha256"]:
                raise CheckpointError("restored full checkpoint SHA-256 mismatch")

    resume_ms = (time.perf_counter() - t0) * 1000.0
    return buf, {
        "resume_ms": resume_ms,
        "bytes_read": bytes_read,
        "chain_depth": len(chain) - 1,
    }


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _run_strategy_trial(
    base_dir: Path,
    scope: JobScope,
    base_manifest: str,
    live_state: bytearray,
    dirty_set: set[int],
    num_pages: int,
    page_bytes: int,
    strategy: str,
    trial_idx: int,
    corrupt_base: bool,
) -> dict[str, Any]:
    expected_sha = _state_digest(live_state)
    work_dir = base_dir / f"{strategy}_t{trial_idx}"
    work_dir.mkdir(parents=True, exist_ok=True)
    # Copy base checkpoint into isolated per-trial dir so corruption tests stay local.
    for src in (base_dir / "base").iterdir():
        shutil.copy2(src, work_dir / src.name)

    tracemalloc.start()
    try:
        fallback_used = False
        if strategy == "full_checkpoint":
            save = save_full_checkpoint(work_dir, f"full_{trial_idx}", scope, live_state, num_pages, page_bytes)
            restored, res = restore_checkpoint(work_dir, save["manifest_file"], scope, verify_hashes=True)
        elif strategy == "incremental_scan_delta":
            save = save_incremental_checkpoint(work_dir, f"scan_{trial_idx}", scope, live_state, base_manifest, None)
            restored, res = restore_checkpoint(work_dir, save["manifest_file"], scope, verify_hashes=True)
        elif strategy == "incremental_dirty_template":
            save = save_incremental_checkpoint(work_dir, f"tpl_{trial_idx}", scope, live_state, base_manifest, dirty_set)
            restored, res = restore_checkpoint(work_dir, save["manifest_file"], scope, verify_hashes=True)
        elif strategy == "stale_base_unguarded":
            save = save_incremental_checkpoint(work_dir, f"stale_{trial_idx}", scope, live_state, base_manifest, dirty_set)
            if corrupt_base:
                base_bin = work_dir / "base.bin"
                raw = bytearray(base_bin.read_bytes())
                raw[0] ^= 0xFF
                _atomic_write_bytes(base_bin, raw)
            restored, res = restore_checkpoint(work_dir, save["manifest_file"], scope, verify_hashes=False)
        elif strategy == "stale_base_guarded":
            save = save_incremental_checkpoint(work_dir, f"guard_{trial_idx}", scope, live_state, base_manifest, dirty_set)
            if corrupt_base:
                base_bin = work_dir / "base.bin"
                raw = bytearray(base_bin.read_bytes())
                raw[0] ^= 0xFF
                _atomic_write_bytes(base_bin, raw)
            try:
                restored, res = restore_checkpoint(work_dir, save["manifest_file"], scope, verify_hashes=True)
            except CheckpointError:
                fallback_used = True
                fb = save_full_checkpoint(work_dir, f"fallback_{trial_idx}", scope, live_state, num_pages, page_bytes)
                save["pause_ms"] += fb["pause_ms"]
                save["bytes_written"] += fb["bytes_written"]
                restored, res = restore_checkpoint(work_dir, fb["manifest_file"], scope, verify_hashes=True)
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    actual_sha = _state_digest(restored)
    return {
        "trial": trial_idx,
        "strategy": strategy,
        "pause_ms": round(save["pause_ms"], 3),
        "resume_ms": round(res["resume_ms"], 3),
        "bytes_written": save["bytes_written"],
        "bytes_read": res["bytes_read"],
        "dirty_pages_written": save["dirty_pages_written"],
        "peak_heap_mib": round(peak_bytes / (1024 * 1024), 3),
        "fallback_used": fallback_used,
        "parity_ok": actual_sha == expected_sha,
    }


def _summarize_regime(name: str, rows: list[dict[str, Any]], full_bytes: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["strategy"], []).append(row)
    summary: list[dict[str, Any]] = []
    for strategy, grp in grouped.items():
        pauses = [r["pause_ms"] for r in grp]
        resumes = [r["resume_ms"] for r in grp]
        bytes_w = statistics.mean(r["bytes_written"] for r in grp)
        bytes_r = statistics.mean(r["bytes_read"] for r in grp)
        summary.append(
            {
                "regime": name,
                "strategy": strategy,
                "trials": len(grp),
                "pause_p50_ms": round(_pct(pauses, 0.50), 3),
                "pause_p95_ms": round(_pct(pauses, 0.95), 3),
                "resume_p50_ms": round(_pct(resumes, 0.50), 3),
                "resume_p95_ms": round(_pct(resumes, 0.95), 3),
                "bytes_written_mean": int(round(bytes_w)),
                "write_ratio_vs_full": round(bytes_w / full_bytes, 4) if full_bytes else 1.0,
                "bytes_read_mean": int(round(bytes_r)),
                "peak_heap_mib_mean": round(statistics.mean(r["peak_heap_mib"] for r in grp), 3),
                "fallback_count": sum(1 for r in grp if r["fallback_used"]),
                "parity_pass_count": sum(1 for r in grp if r["parity_ok"]),
            }
        )
    return summary


def run_chain_depth_experiment(
    work_dir: Path,
    scope: JobScope,
    num_pages: int,
    page_bytes: int,
    depth: int,
    dirty_fraction: float,
    seed: int,
) -> dict[str, Any]:
    """Compare depth-N delta chain replay vs compacted full checkpoint."""
    state = build_initial_state(num_pages, page_bytes, seed)
    base = save_full_checkpoint(work_dir, "chain_base", scope, state, num_pages, page_bytes)
    cur_manifest = base["manifest_file"]
    total_delta_bytes = 0
    for step in range(1, depth + 1):
        dirty = select_dirty_pages(num_pages, dirty_fraction, seed + step * 17)
        _, hint = mutate_state(state, dirty, page_bytes, step + 100, track_dirty=True)
        delta = save_incremental_checkpoint(work_dir, f"chain_d{step}", scope, state, cur_manifest, hint)
        cur_manifest = delta["manifest_file"]
        total_delta_bytes += delta["bytes_written"]

    expected = _state_digest(state)
    restored_chain, meta_chain = restore_checkpoint(work_dir, cur_manifest, scope, verify_hashes=True)
    compacted = save_full_checkpoint(work_dir, "chain_compacted", scope, state, num_pages, page_bytes)
    restored_full, meta_full = restore_checkpoint(work_dir, compacted["manifest_file"], scope, verify_hashes=True)
    return {
        "chain_depth": depth,
        "dirty_fraction_per_step": dirty_fraction,
        "chained_delta_bytes_sum": total_delta_bytes,
        "chained_resume_ms": round(meta_chain["resume_ms"], 3),
        "chained_bytes_read": meta_chain["bytes_read"],
        "chained_parity_ok": _state_digest(restored_chain) == expected,
        "compacted_full_bytes": compacted["bytes_written"],
        "compacted_resume_ms": round(meta_full["resume_ms"], 3),
        "compacted_bytes_read": meta_full["bytes_read"],
        "compacted_parity_ok": _state_digest(restored_full) == expected,
    }


def run_benchmark(num_pages: int, page_bytes: int, trials: int, chain_depth: int, seed: int) -> dict[str, Any]:
    scope = JobScope(tenant_id="tenant-alpha", job_id="job-eval-01")
    regimes = [
        ("A_inference_pause_8pct", 0.08, ["full_checkpoint", "incremental_scan_delta", "incremental_dirty_template"], False),
        ("B_training_step_35pct", 0.35, ["full_checkpoint", "incremental_scan_delta", "incremental_dirty_template"], False),
        ("C_high_churn_95pct", 0.95, ["full_checkpoint", "incremental_scan_delta", "incremental_dirty_template"], False),
        ("D_corrupted_base_8pct", 0.08, ["full_checkpoint", "stale_base_unguarded", "stale_base_guarded"], True),
    ]

    all_trials: dict[str, list[dict[str, Any]]] = {}
    all_summaries: list[dict[str, Any]] = []
    full_state_bytes = num_pages * page_bytes

    with tempfile.TemporaryDirectory(prefix="hanzo_gcr_bench_") as tmp:
        root = Path(tmp)
        for r_idx, (name, dirty_frac, strategies, corrupt_base) in enumerate(regimes):
            r_dir = root / name
            base_dir = r_dir / "base"
            base_dir.mkdir(parents=True, exist_ok=True)
            base_state = build_initial_state(num_pages, page_bytes, seed + r_idx * 101)
            base_meta = save_full_checkpoint(base_dir, "base", scope, base_state, num_pages, page_bytes)
            dirty = select_dirty_pages(num_pages, dirty_frac, seed + r_idx * 101 + 7)
            live_state = bytearray(base_state)
            _, dirty_set = mutate_state(live_state, dirty, page_bytes, step_tag=r_idx + 1, track_dirty=True)

            rows: list[dict[str, Any]] = []
            for t in range(trials):
                rotated = strategies[t % len(strategies) :] + strategies[: t % len(strategies)]
                for strat in rotated:
                    row = _run_strategy_trial(
                        r_dir,
                        scope,
                        base_meta["manifest_file"],
                        live_state,
                        dirty_set,
                        num_pages,
                        page_bytes,
                        strat,
                        t,
                        corrupt_base=corrupt_base,
                    )
                    rows.append(row)
            all_trials[name] = rows
            all_summaries.extend(_summarize_regime(name, rows, full_state_bytes))

        chain_dir = root / "chain_depth"
        chain_dir.mkdir(parents=True, exist_ok=True)
        chain_result = run_chain_depth_experiment(
            chain_dir, scope, num_pages, page_bytes, chain_depth, 0.08, seed + 999
        )

    overhead = measure_tracking_overhead(num_pages, page_bytes, 0.35, iterations=max(4, trials), seed=seed + 555)
    return {
        "schema": SCHEMA_VERSION,
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "gpu_hardware_tested": False,
            "os_page_cache_purged": False,
        },
        "config": {
            "seed": seed,
            "num_pages": num_pages,
            "page_bytes": page_bytes,
            "total_state_mib": round(full_state_bytes / (1024 * 1024), 2),
            "trials_per_regime": trials,
            "chain_depth": chain_depth,
            "strategy_order_rotation": "cyclic_balanced",
        },
        "tracking_overhead": overhead,
        "chain_depth_experiment": chain_result,
        "summary": all_summaries,
        "trials": all_trials,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HIP-1346 GCR incremental checkpoint benchmark")
    parser.add_argument("--pages", type=int, default=DEFAULT_NUM_PAGES)
    parser.add_argument("--page-kib", type=int, default=DEFAULT_PAGE_BYTES // 1024)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--chain-depth", type=int, default=DEFAULT_CHAIN_DEPTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = run_benchmark(
        num_pages=args.pages,
        page_bytes=args.page_kib * 1024,
        trials=args.trials,
        chain_depth=args.chain_depth,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(result['summary'])} summary rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
