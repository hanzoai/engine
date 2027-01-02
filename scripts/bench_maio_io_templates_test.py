"""Unit and concurrency tests for scripts/bench_maio_io_templates.py."""

from __future__ import annotations

import concurrent.futures
import shutil
import tempfile
import unittest
from pathlib import Path

import bench_maio_io_templates as maio


class TestMaioIoTemplates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="maio-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_coalesce_ranges_merges_and_splits(self) -> None:
        spans = [
            maio.TensorSpan("a", "s0.safetensors", 100, 100, True),
            maio.TensorSpan("b", "s0.safetensors", 250, 100, True),
            maio.TensorSpan("c", "s0.safetensors", 2000, 100, True),
            maio.TensorSpan("d", "s1.safetensors", 0, 50, True),
        ]
        merged = maio.coalesce_ranges(spans, gap_bytes=100)
        self.assertEqual(
            merged,
            [
                maio.CoalescedRange("s0.safetensors", 100, 250),
                maio.CoalescedRange("s0.safetensors", 2000, 100),
                maio.CoalescedRange("s1.safetensors", 0, 50),
            ],
        )

    def test_budget_enforcement(self) -> None:
        spans = [
            maio.TensorSpan("a", "s0.safetensors", 0, 1024, True),
            maio.TensorSpan("b", "s0.safetensors", 4096, 1024, True),
        ]
        digests = {"s0.safetensors": maio.ShardDigest("s0.safetensors", 8192, "abc")}
        tpl = maio.build_template(spans, digests, gap_bytes=0, budget_bytes=1500)
        self.assertEqual(tpl.total_bytes, 1500)
        self.assertEqual(sum(r.length for r in tpl.ranges), 1500)

    def test_path_traversal_rejected(self) -> None:
        bad = [maio.TensorSpan("x", "../escape.safetensors", 0, 64, True)]
        with self.assertRaises(ValueError):
            maio.coalesce_ranges(bad)
        tpl = maio.IoTemplate(
            version=1,
            shards={"../escape.safetensors": maio.ShardDigest("../escape.safetensors", 64, "deadbeef")},
            ranges=[],
            total_bytes=0,
        )
        with self.assertRaises(ValueError):
            maio.validate_template(tpl, self.tmp)

    def test_digest_pin_catches_stale_layout_and_preserves_hash(self) -> None:
        model_a = self.tmp / "a"
        model_b = self.tmp / "b"
        _, spans_a, digests_a = maio.build_model_fixture(
            model_a, num_shards=2, tensors_per_shard=4, tensor_bytes=16384, hot_fraction=0.5, shuffle_layout=False
        )
        _, spans_b, _ = maio.build_model_fixture(
            model_b, num_shards=2, tensors_per_shard=4, tensor_bytes=16384, hot_fraction=0.5, shuffle_layout=True
        )
        req_a = [s for s in spans_a if s.is_hot]
        req_b = [s for s in spans_b if s.is_hot]
        tpl_a = maio.build_template(req_a, digests_a)

        m_demand_a = maio.run_strategy(model_a, req_a, strategy="demand", regime="t", trial=1)
        m_seq_a = maio.run_strategy(model_a, req_a, strategy="sequential_readahead", regime="t", trial=1)
        m_tpl_a = maio.run_strategy(
            model_a, req_a, strategy="template_prefetch", regime="t", trial=1, template=tpl_a, workers=2
        )
        self.assertEqual(m_demand_a.content_sha256, m_seq_a.content_sha256)
        self.assertEqual(m_demand_a.content_sha256, m_tpl_a.content_sha256)
        self.assertGreater(m_seq_a.unused_bytes_read, 0)
        self.assertEqual(m_tpl_a.unused_bytes_read, 0)

        m_demand_b = maio.run_strategy(model_b, req_b, strategy="demand", regime="c", trial=1)
        m_unguarded = maio.run_strategy(
            model_b, req_b, strategy="stale_template_unguarded", regime="c", trial=1, template=tpl_a, check_digest=False
        )
        m_guarded = maio.run_strategy(
            model_b, req_b, strategy="stale_template_guarded", regime="c", trial=1, template=tpl_a, check_digest=True
        )
        self.assertEqual(m_demand_b.content_sha256, m_unguarded.content_sha256)
        self.assertEqual(m_demand_b.content_sha256, m_guarded.content_sha256)
        self.assertFalse(m_unguarded.stale_fallback)
        self.assertGreater(m_unguarded.unused_bytes_read, 0)
        self.assertTrue(m_guarded.stale_fallback)
        self.assertEqual(m_guarded.unused_bytes_read, 0)

    def test_concurrent_replay_is_deterministic(self) -> None:
        model = self.tmp / "conc"
        _, spans, digests = maio.build_model_fixture(
            model, num_shards=2, tensors_per_shard=4, tensor_bytes=16384, hot_fraction=0.5, shuffle_layout=False
        )
        req = [s for s in spans if s.is_hot]
        tpl = maio.build_template(req, digests)

        def _worker(idx: int) -> str:
            res = maio.run_strategy(
                model, req, strategy="template_prefetch", regime="conc", trial=idx, template=tpl, workers=2
            )
            return res.content_sha256

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            hashes = list(pool.map(_worker, range(6)))
        self.assertEqual(len(set(hashes)), 1)


if __name__ == "__main__":
    unittest.main()
