#!/usr/bin/env python3
"""Reproducible CPU/SSD benchmark comparing demand, sequential, and template-based safetensors loading."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PREFETCH_CHUNK_BYTES = 64 * 1024 * 1024
DEFAULT_READ_CHUNK_BYTES = 1024 * 1024
DEFAULT_GAP_BYTES = 256 * 1024
HEADER_LEN_STRUCT = struct.Struct("<Q")
MAX_HEADER_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class TensorSpan:
    name: str
    shard: str
    offset: int
    length: int
    is_hot: bool


@dataclass(frozen=True)
class ShardDigest:
    name: str
    file_size: int
    header_sha256: str


@dataclass(frozen=True)
class CoalescedRange:
    shard: str
    offset: int
    length: int


@dataclass(frozen=True)
class IoTemplate:
    version: int
    shards: dict[str, ShardDigest]
    ranges: list[CoalescedRange]
    total_bytes: int


@dataclass
class RunMetrics:
    strategy: str
    regime: str
    trial: int
    wall_ms: float
    prefetch_ms: float
    consume_ms: float
    requested_bytes: int
    bytes_read_from_disk: int
    unused_bytes_read: int
    read_amplification: float
    peak_python_bytes: int
    digest_verified_tensors: int
    stale_fallback: bool
    content_sha256: str


def _validate_rel_shard(shard: str) -> None:
    p = Path(shard)
    if not shard or p.is_absolute() or ".." in p.parts or "\\" in shard or "/" in shard:
        raise ValueError(f"invalid shard filename in template: {shard!r}")


def write_synthetic_safetensors_shard(
    path: Path,
    specs: list[tuple[str, int, bool]],
    seed: int,
) -> tuple[list[TensorSpan], ShardDigest]:
    rng = random.Random(seed)
    header_obj: dict[str, Any] = {}
    spans: list[TensorSpan] = []
    payloads: list[bytes] = []
    cursor = 0
    for name, nbytes, is_hot in specs:
        if nbytes <= 0 or nbytes % 4 != 0:
            raise ValueError(f"tensor size must be a positive multiple of 4: {name}={nbytes}")
        # Deterministic pseudo-random block repeated to keep shard generation fast and incompressible-like.
        block = rng.randbytes(min(nbytes, 65536))
        full = (block * ((nbytes + len(block) - 1) // len(block)))[:nbytes]
        header_obj[name] = {
            "dtype": "F32",
            "shape": [nbytes // 4],
            "data_offsets": [cursor, cursor + nbytes],
        }
        spans.append(TensorSpan(name=name, shard=path.name, offset=cursor, length=nbytes, is_hot=is_hot))
        payloads.append(full)
        cursor += nbytes

    header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ValueError("synthetic header exceeds MAX_HEADER_BYTES")
    data_start = HEADER_LEN_STRUCT.size + len(header_bytes)
    with path.open("wb") as fh:
        fh.write(HEADER_LEN_STRUCT.pack(len(header_bytes)))
        fh.write(header_bytes)
        for chunk in payloads:
            fh.write(chunk)

    abs_spans = [
        TensorSpan(name=s.name, shard=s.shard, offset=data_start + s.offset, length=s.length, is_hot=s.is_hot)
        for s in spans
    ]
    digest = ShardDigest(
        name=path.name,
        file_size=data_start + cursor,
        header_sha256=hashlib.sha256(header_bytes).hexdigest(),
    )
    return abs_spans, digest


def read_shard_header(path: Path) -> tuple[ShardDigest, dict[str, tuple[int, int]]]:
    file_size = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(HEADER_LEN_STRUCT.size)
        if len(raw_len) != HEADER_LEN_STRUCT.size:
            raise ValueError(f"truncated safetensors header length in {path.name}")
        header_len = HEADER_LEN_STRUCT.unpack(raw_len)[0]
        if header_len > MAX_HEADER_BYTES or HEADER_LEN_STRUCT.size + header_len > file_size:
            raise ValueError(f"invalid safetensors header length {header_len} in {path.name}")
        header_bytes = fh.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    data_start = HEADER_LEN_STRUCT.size + header_len
    table: dict[str, tuple[int, int]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        if start < 0 or end < start or data_start + end > file_size:
            raise ValueError(f"tensor offset out of bounds for {name} in {path.name}")
        table[name] = (data_start + start, end - start)
    digest = ShardDigest(
        name=path.name,
        file_size=file_size,
        header_sha256=hashlib.sha256(header_bytes).hexdigest(),
    )
    return digest, table


def build_model_fixture(
    root: Path,
    *,
    num_shards: int,
    tensors_per_shard: int,
    tensor_bytes: int,
    hot_fraction: float,
    shuffle_layout: bool = False,
    seed: int = 1346,
) -> tuple[list[Path], list[TensorSpan], dict[str, ShardDigest]]:
    root.mkdir(parents=True, exist_ok=True)
    specs_all: list[tuple[str, int, bool]] = []
    total_tensors = num_shards * tensors_per_shard
    hot_count = max(1, round(total_tensors * hot_fraction))
    for i in range(total_tensors):
        is_hot = i < hot_count if not shuffle_layout else (i >= total_tensors - hot_count)
        role = "attn" if is_hot else "host_ple"
        specs_all.append((f"model.layers.{i}.{role}.weight", tensor_bytes, is_hot))
    if shuffle_layout:
        rng = random.Random(seed + 99)
        rng.shuffle(specs_all)

    shard_paths: list[Path] = []
    all_spans: list[TensorSpan] = []
    digests: dict[str, ShardDigest] = {}
    for s_idx in range(num_shards):
        slice_specs = specs_all[s_idx * tensors_per_shard : (s_idx + 1) * tensors_per_shard]
        sp = root / f"model-{s_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        spans, dg = write_synthetic_safetensors_shard(sp, slice_specs, seed=seed + s_idx)
        shard_paths.append(sp)
        all_spans.extend(spans)
        digests[sp.name] = dg
    return shard_paths, all_spans, digests


def coalesce_ranges(spans: list[TensorSpan], gap_bytes: int = DEFAULT_GAP_BYTES) -> list[CoalescedRange]:
    by_order: list[CoalescedRange] = []
    for sp in spans:
        _validate_rel_shard(sp.shard)
        if sp.offset < 0 or sp.length <= 0:
            raise ValueError(f"invalid span bounds: {sp}")
        if by_order and by_order[-1].shard == sp.shard:
            prev = by_order[-1]
            prev_end = prev.offset + prev.length
            cur_end = sp.offset + sp.length
            if sp.offset >= prev.offset and sp.offset <= prev_end + gap_bytes:
                by_order[-1] = CoalescedRange(
                    shard=prev.shard,
                    offset=prev.offset,
                    length=max(prev_end, cur_end) - prev.offset,
                )
                continue
        by_order.append(CoalescedRange(shard=sp.shard, offset=sp.offset, length=sp.length))
    return by_order


def build_template(
    access_trace: list[TensorSpan],
    digests: dict[str, ShardDigest],
    *,
    gap_bytes: int = DEFAULT_GAP_BYTES,
    budget_bytes: int | None = None,
) -> IoTemplate:
    dedup: list[TensorSpan] = []
    seen: set[tuple[str, int, int]] = set()
    for sp in access_trace:
        key = (sp.shard, sp.offset, sp.length)
        if key not in seen:
            seen.add(key)
            dedup.append(sp)
    ranges = coalesce_ranges(dedup, gap_bytes=gap_bytes)
    bounded: list[CoalescedRange] = []
    used = 0
    for rg in ranges:
        if budget_bytes is not None:
            if used >= budget_bytes:
                break
            rem = budget_bytes - used
            if rg.length > rem:
                bounded.append(CoalescedRange(shard=rg.shard, offset=rg.offset, length=rem))
                used += rem
                break
        bounded.append(rg)
        used += rg.length
    return IoTemplate(version=1, shards=dict(digests), ranges=bounded, total_bytes=used)


def validate_template(template: IoTemplate, model_dir: Path) -> bool:
    for shard_name, expected in template.shards.items():
        _validate_rel_shard(shard_name)
        sp = model_dir / shard_name
        if not sp.is_file():
            return False
        actual, _ = read_shard_header(sp)
        if actual.file_size != expected.file_size or actual.header_sha256 != expected.header_sha256:
            return False
    for rg in template.ranges:
        _validate_rel_shard(rg.shard)
        expected = template.shards.get(rg.shard)
        if expected is None or rg.offset < 0 or rg.length <= 0 or rg.offset + rg.length > expected.file_size:
            raise ValueError(f"template range out of bounds: {rg}")
    return True


def _read_exact_range(path: Path, offset: int, length: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(offset)
        data = fh.read(length)
    if len(data) != length:
        raise ValueError(f"short read on {path.name} at {offset} (got {len(data)}, expected {length})")
    return data


def _build_interval_cache(raw_items: list[tuple[str, int, bytes]]) -> dict[str, list[tuple[int, int, bytes]]]:
    cache: dict[str, list[tuple[int, int, bytes]]] = {}
    for shard, off, buf in raw_items:
        cache.setdefault(shard, []).append((off, off + len(buf), buf))
    return cache


def _lookup_cached(
    cache: dict[str, list[tuple[int, int, bytes]]],
    shard: str,
    offset: int,
    length: int,
) -> bytes | None:
    end = offset + length
    for s, e, buf in cache.get(shard, ()):
        if s <= offset and end <= e:
            rel = offset - s
            return buf[rel : rel + length]
    return None


def _hash_consumed(items: list[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for name, buf in items:
        h.update(name.encode("utf-8"))
        h.update(struct.pack("<Q", len(buf)))
        h.update(hashlib.sha256(buf).digest())
    return h.hexdigest()


def run_strategy(
    model_dir: Path,
    requested: list[TensorSpan],
    *,
    strategy: str,
    regime: str,
    trial: int,
    template: IoTemplate | None = None,
    budget_bytes: int | None = None,
    workers: int = 4,
    check_digest: bool = True,
) -> RunMetrics:
    requested_bytes = sum(s.length for s in requested)
    tracemalloc.start()
    t0 = time.perf_counter()
    prefetch_ms = 0.0
    bytes_read = 0
    unused_bytes = 0
    stale_fallback = False
    cache: dict[str, list[tuple[int, int, bytes]]] = {}

    if strategy == "sequential_readahead":
        p0 = time.perf_counter()
        raw_items: list[tuple[str, int, bytes]] = []
        shard_names = sorted(p.name for p in model_dir.glob("*.safetensors"))
        rem_budget = budget_bytes
        for sname in shard_names:
            sp = model_dir / sname
            size = sp.stat().st_size
            off = 0
            while off < size:
                chunk = min(PREFETCH_CHUNK_BYTES, size - off)
                if rem_budget is not None:
                    if rem_budget <= 0:
                        break
                    chunk = min(chunk, rem_budget)
                    rem_budget -= chunk
                buf = _read_exact_range(sp, off, chunk)
                raw_items.append((sname, off, buf))
                bytes_read += len(buf)
                off += chunk
            if rem_budget is not None and rem_budget <= 0:
                break
        cache = _build_interval_cache(raw_items)
        prefetch_ms = (time.perf_counter() - p0) * 1000.0
    elif strategy in ("template_prefetch", "stale_template_guarded", "stale_template_unguarded"):
        if template is None:
            raise ValueError(f"strategy {strategy} requires a template")
        p0 = time.perf_counter()
        valid = True
        if check_digest:
            valid = validate_template(template, model_dir)
        else:
            # Unguarded negative control still validates path safety.
            for rg in template.ranges:
                _validate_rel_shard(rg.shard)
        if not valid:
            stale_fallback = True
            prefetch_ms = (time.perf_counter() - p0) * 1000.0
        else:
            ranges = list(template.ranges)
            if budget_bytes is not None:
                trimmed: list[CoalescedRange] = []
                acc = 0
                for rg in ranges:
                    if acc >= budget_bytes:
                        break
                    take = min(rg.length, budget_bytes - acc)
                    trimmed.append(CoalescedRange(shard=rg.shard, offset=rg.offset, length=take))
                    acc += take
                ranges = trimmed

            def _fetch(rg: CoalescedRange) -> tuple[str, int, bytes]:
                sp = model_dir / rg.shard
                size = sp.stat().st_size
                actual_len = min(rg.length, max(0, size - rg.offset))
                if actual_len <= 0:
                    return (rg.shard, rg.offset, b"")
                return (rg.shard, rg.offset, _read_exact_range(sp, rg.offset, actual_len))

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                fetched = list(pool.map(_fetch, ranges))
            bytes_read = sum(len(b) for _, _, b in fetched)
            cache = _build_interval_cache(fetched)
            prefetch_ms = (time.perf_counter() - p0) * 1000.0
    elif strategy != "demand":
        raise ValueError(f"unknown strategy: {strategy}")

    c0 = time.perf_counter()
    consumed: list[tuple[str, bytes]] = []
    cached_hits: set[tuple[str, int, int]] = set()
    for sp in requested:
        buf = _lookup_cached(cache, sp.shard, sp.offset, sp.length)
        if buf is None:
            buf = _read_exact_range(model_dir / sp.shard, sp.offset, sp.length)
            bytes_read += len(buf)
        else:
            cached_hits.add((sp.shard, sp.offset, sp.length))
        consumed.append((sp.name, buf))
    consume_ms = (time.perf_counter() - c0) * 1000.0
    wall_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    covered_bytes = 0
    for shard, intervals in cache.items():
        # Count distinct prefetched bytes overlapping requested spans to avoid double counting.
        req_intervals = sorted(
            (sp.offset, sp.offset + sp.length) for sp in requested if sp.shard == shard
        )
        for s, e, _ in intervals:
            for rs, re_ in req_intervals:
                lo = max(s, rs)
                hi = min(e, re_)
                if hi > lo:
                    covered_bytes += hi - lo
    prefetched_total = sum(len(buf) for intervals in cache.values() for _, _, buf in intervals)
    unused_bytes = max(0, prefetched_total - covered_bytes)
    read_amp = (bytes_read / requested_bytes) if requested_bytes else 1.0
    digest = _hash_consumed(consumed)

    return RunMetrics(
        strategy=strategy,
        regime=regime,
        trial=trial,
        wall_ms=round(wall_ms, 3),
        prefetch_ms=round(prefetch_ms, 3),
        consume_ms=round(consume_ms, 3),
        requested_bytes=requested_bytes,
        bytes_read_from_disk=bytes_read,
        unused_bytes_read=unused_bytes,
        read_amplification=round(read_amp, 4),
        peak_python_bytes=peak_py,
        digest_verified_tensors=len(consumed),
        stale_fallback=stale_fallback,
        content_sha256=digest,
    )


def summarize(records: list[RunMetrics]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[RunMetrics]] = {}
    for rec in records:
        grouped.setdefault((rec.regime, rec.strategy), []).append(rec)
    rows: list[dict[str, Any]] = []
    for (regime, strategy), items in sorted(grouped.items()):
        walls = sorted(r.wall_ms for r in items)
        p50 = statistics.median(walls)
        p95 = walls[min(len(walls) - 1, int(round(0.95 * (len(walls) - 1))))]
        rows.append(
            {
                "regime": regime,
                "strategy": strategy,
                "trials": len(items),
                "wall_p50_ms": round(p50, 3),
                "wall_p95_ms": round(p95, 3),
                "prefetch_mean_ms": round(statistics.mean(r.prefetch_ms for r in items), 3),
                "consume_mean_ms": round(statistics.mean(r.consume_ms for r in items), 3),
                "requested_bytes": items[0].requested_bytes,
                "bytes_read_mean": int(round(statistics.mean(r.bytes_read_from_disk for r in items))),
                "unused_bytes_mean": int(round(statistics.mean(r.unused_bytes_read for r in items))),
                "read_amp_mean": round(statistics.mean(r.read_amplification for r in items), 4),
                "peak_python_mib": round(max(r.peak_python_bytes for r in items) / (1024 * 1024), 2),
                "stale_fallback_count": sum(1 for r in items if r.stale_fallback),
                "parity_verified_trials": len(items),
            }
        )
    return rows


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tmp_root = Path(tempfile.mkdtemp(prefix="hanzo-maio-bench-"))
    try:
        regimes = [
            ("A_full_sequential", 1.0, False),
            ("B_selective_hot_35pct", 0.35, False),
            ("C_stale_resharded_35pct", 0.35, True),
        ]
        all_records: list[RunMetrics] = []
        template_lock = threading.Lock()
        saved_template_b: IoTemplate | None = None

        for regime_name, hot_frac, stale_mode in regimes:
            for trial in range(1, args.trials + 1):
                trial_dir = tmp_root / f"{regime_name}_t{trial}"
                # Fresh shard directory per trial reduces intra-benchmark reuse, though OS standby cache is not purged.
                _, spans, digests = build_model_fixture(
                    trial_dir,
                    num_shards=args.shards,
                    tensors_per_shard=args.tensors_per_shard,
                    tensor_bytes=args.tensor_mib * 1024 * 1024,
                    hot_fraction=hot_frac,
                    shuffle_layout=stale_mode,
                    seed=1346 + trial * 17,
                )
                requested = [sp for sp in spans if sp.is_hot]
                if not stale_mode:
                    local_template = build_template(
                        requested, digests, gap_bytes=DEFAULT_GAP_BYTES, budget_bytes=None
                    )
                    if regime_name == "B_selective_hot_35pct":
                        with template_lock:
                            saved_template_b = local_template
                    base_plan = ["demand", "sequential_readahead", "template_prefetch"]
                    shift = (trial - 1) % len(base_plan)
                    strategies = base_plan[shift:] + base_plan[:shift]
                    baseline_hash: str | None = None
                    for st in strategies:
                        rec = run_strategy(
                            trial_dir,
                            requested,
                            strategy=st,
                            regime=regime_name,
                            trial=trial,
                            template=local_template if st == "template_prefetch" else None,
                            budget_bytes=args.budget_mib * 1024 * 1024 if args.budget_mib > 0 else None,
                            workers=args.workers,
                            check_digest=True,
                        )
                        if baseline_hash is None:
                            baseline_hash = rec.content_sha256
                        elif rec.content_sha256 != baseline_hash:
                            raise RuntimeError(f"SHA-256 mismatch in {regime_name}/{st} trial {trial}")
                        all_records.append(rec)
                else:
                    if saved_template_b is None:
                        raise RuntimeError("Regime C requires Regime B template")
                    # Re-shard/rename guard test using Regime B's template against Regime C's shuffled shards.
                    base_c = [
                        ("demand", True),
                        ("stale_template_unguarded", False),
                        ("stale_template_guarded", True),
                    ]
                    shift = (trial - 1) % len(base_c)
                    plan_c = base_c[shift:] + base_c[:shift]
                    baseline_hash = None
                    for st, check in plan_c:
                        rec = run_strategy(
                            trial_dir,
                            requested,
                            strategy=st,
                            regime=regime_name,
                            trial=trial,
                            template=saved_template_b if "template" in st else None,
                            budget_bytes=args.budget_mib * 1024 * 1024 if args.budget_mib > 0 else None,
                            workers=args.workers,
                            check_digest=check,
                        )
                        if baseline_hash is None:
                            baseline_hash = rec.content_sha256
                        elif rec.content_sha256 != baseline_hash:
                            raise RuntimeError(f"SHA-256 mismatch in {regime_name}/{st} trial {trial}")
                        all_records.append(rec)
                shutil.rmtree(trial_dir, ignore_errors=True)

        summary = summarize(all_records)
        return {
            "benchmark": "hip-1346-maio-io-templates",
            "host": {
                "os": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "python": sys.version.split()[0],
            },
            "config": {
                "shards": args.shards,
                "tensors_per_shard": args.tensors_per_shard,
                "tensor_mib": args.tensor_mib,
                "total_model_mib": args.shards * args.tensors_per_shard * args.tensor_mib,
                "trials": args.trials,
                "workers": args.workers,
                "budget_mib": args.budget_mib,
            },
            "limits": {
                "os_page_cache_purged": False,
                "unix_madv_willneed_tested": False,
                "gpu_device_memory_h2d_tested": False,
                "hanzo_server_nvme_tested": False,
                "note": (
                    "Host CPU/SSD/Python-RSS only; unprivileged Windows cannot drop the OS standby page cache "
                    "or invoke POSIX MADV_WILLNEED. Raw numbers reflect warm-OS-capable filesystem reads."
                ),
            },
            "summary": summary,
            "runs": [asdict(r) for r in all_records],
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark MAIO-style IO templates vs demand and sequential read-ahead.")
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--tensors-per-shard", type=int, default=10)
    p.add_argument("--tensor-mib", type=int, default=4)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--budget-mib", type=int, default=0, help="0 means unbounded")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
