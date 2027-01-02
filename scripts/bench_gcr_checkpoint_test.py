"""Unit, integrity, tenant-isolation, and concurrency tests for bench_gcr_checkpoint.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_gcr_checkpoint as bench  # noqa: E402


class TestGcrCheckpointBench(unittest.TestCase):
    def test_delta_roundtrip_and_dirty_hint_match_full(self) -> None:
        scope = bench.JobScope("tenant-a", "job-1")
        num_pages, page_bytes = 32, 4096
        base_state = bench.build_initial_state(num_pages, page_bytes, 42)
        dirty = bench.select_dirty_pages(num_pages, 0.25, 43)
        live = bytearray(base_state)
        _, hint = bench.mutate_state(live, dirty, page_bytes, 7, track_dirty=True)
        expected = bench._state_digest(live)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = bench.save_full_checkpoint(root, "base", scope, base_state, num_pages, page_bytes)
            d_scan = bench.save_incremental_checkpoint(root, "scan", scope, live, base["manifest_file"], None)
            d_hint = bench.save_incremental_checkpoint(root, "hint", scope, live, base["manifest_file"], hint)

            self.assertEqual(d_scan["dirty_pages_written"], len(dirty))
            self.assertEqual(d_hint["dirty_pages_written"], len(dirty))
            self.assertEqual(d_scan["delta_sha256"], d_hint["delta_sha256"])

            r_scan, _ = bench.restore_checkpoint(root, d_scan["manifest_file"], scope, verify_hashes=True)
            r_hint, _ = bench.restore_checkpoint(root, d_hint["manifest_file"], scope, verify_hashes=True)
            self.assertEqual(bench._state_digest(r_scan), expected)
            self.assertEqual(bench._state_digest(r_hint), expected)

    def test_cross_tenant_and_path_traversal_rejected(self) -> None:
        scope_a = bench.JobScope("tenant-a", "job-1")
        scope_b = bench.JobScope("tenant-b", "job-1")
        num_pages, page_bytes = 8, 2048
        state = bench.build_initial_state(num_pages, page_bytes, 99)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = bench.save_full_checkpoint(root, "base", scope_a, state, num_pages, page_bytes)
            with self.assertRaises(bench.CheckpointError):
                bench.restore_checkpoint(root, base["manifest_file"], scope_b, verify_hashes=True)
            with self.assertRaises(bench.CheckpointError):
                bench.save_incremental_checkpoint(root, "delta", scope_b, state, base["manifest_file"], set())
            with self.assertRaises(bench.CheckpointError):
                bench.save_full_checkpoint(root, "../escape", scope_a, state, num_pages, page_bytes)
            with self.assertRaises(bench.CheckpointError):
                bench.JobScope("tenant/a", "job-1").validate()

    def test_corrupted_base_and_delta_fail_closed(self) -> None:
        scope = bench.JobScope("tenant-a", "job-2")
        num_pages, page_bytes = 16, 4096
        base_state = bench.build_initial_state(num_pages, page_bytes, 11)
        dirty = bench.select_dirty_pages(num_pages, 0.125, 12)
        live = bytearray(base_state)
        _, hint = bench.mutate_state(live, dirty, page_bytes, 3, track_dirty=True)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = bench.save_full_checkpoint(root, "base", scope, base_state, num_pages, page_bytes)
            delta = bench.save_incremental_checkpoint(root, "d1", scope, live, base["manifest_file"], hint)

            # Corrupt delta blob first -> must fail closed.
            delta_path = root / "d1.delta"
            d_raw = bytearray(delta_path.read_bytes())
            d_raw[0] ^= 0xFF
            delta_path.write_bytes(d_raw)
            with self.assertRaises(bench.CheckpointError):
                bench.restore_checkpoint(root, delta["manifest_file"], scope, verify_hashes=True)

            # Restore delta, then corrupt base blob -> unguarded returns wrong bytes, guarded raises.
            delta2 = bench.save_incremental_checkpoint(root, "d2", scope, live, base["manifest_file"], hint)
            base_path = root / "base.bin"
            b_raw = bytearray(base_path.read_bytes())
            b_raw[0] ^= 0xFF
            base_path.write_bytes(b_raw)
            with self.assertRaises(bench.CheckpointError):
                bench.restore_checkpoint(root, delta2["manifest_file"], scope, verify_hashes=True)
            corrupt, _ = bench.restore_checkpoint(root, delta2["manifest_file"], scope, verify_hashes=False)
            self.assertNotEqual(bench._state_digest(corrupt), bench._state_digest(live))

    def test_chain_depth_compaction_parity(self) -> None:
        scope = bench.JobScope("tenant-a", "job-chain")
        with tempfile.TemporaryDirectory() as tmp:
            res = bench.run_chain_depth_experiment(Path(tmp), scope, 24, 4096, depth=5, dirty_fraction=0.125, seed=7)
        self.assertTrue(res["chained_parity_ok"])
        self.assertTrue(res["compacted_parity_ok"])
        self.assertEqual(res["chain_depth"], 5)

    def test_concurrent_multi_job_pause_restore(self) -> None:
        def worker(idx: int) -> str:
            scope = bench.JobScope(f"tenant-{idx % 2}", f"job-{idx}")
            base_state = bench.build_initial_state(16, 2048, 200 + idx)
            live = bytearray(base_state)
            _, hint = bench.mutate_state(live, [idx % 16, (idx + 5) % 16], 2048, idx + 1, track_dirty=True)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                b = bench.save_full_checkpoint(root, "base", scope, base_state, 16, 2048)
                d = bench.save_incremental_checkpoint(root, "d1", scope, live, b["manifest_file"], hint)
                restored, _ = bench.restore_checkpoint(root, d["manifest_file"], scope, verify_hashes=True)
                assert bench._state_digest(restored) == bench._state_digest(live)
                return bench._state_digest(restored)

        with ThreadPoolExecutor(max_workers=4) as ex:
            digests = list(ex.map(worker, range(8)))
        self.assertEqual(len(set(digests)), 8)


if __name__ == "__main__":
    unittest.main()
