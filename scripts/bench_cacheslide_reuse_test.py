#!/usr/bin/env python3
"""Unit, equivalence, negative-case, and concurrency tests for CacheSlide (#85)."""

import unittest

from scripts.bench_cacheslide_reuse import (
    CacheSlideCache,
    PrefixCache,
    _compute_kv_block,
    _max_abs_diff,
    _sha256,
    run_benchmark,
)


class TestCacheSlideReuse(unittest.TestCase):
    def test_pure_position_shift_equivalence(self) -> None:
        tokens = [f"tok_{i}" for i in range(64)]
        ctx_digest = _sha256("sys_prompt")
        kv_base = _compute_kv_block(tokens, start_pos=4, preceding_digest=ctx_digest)
        kv_shifted_ref = _compute_kv_block(tokens, start_pos=12, preceding_digest=ctx_digest)

        cache = CacheSlideCache(strict_context_binding=True)
        cache.insert("t1", tokens, start_pos=4, preceding_digest=ctx_digest, kv=kv_base)
        hit = cache.lookup_and_shift("t1", tokens, new_start_pos=12, preceding_digest=ctx_digest)

        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertLess(_max_abs_diff(kv_shifted_ref, hit), 1e-9)

    def test_ordinary_prefix_cache_misses_on_shift(self) -> None:
        tokens = ["a", "b", "c"]
        prefix_a = ["p1"] + tokens
        prefix_b = ["p1", "pad"] + tokens
        pc = PrefixCache()
        pc.insert("t1", prefix_a, [[1.0, 2.0]])
        self.assertIsNotNone(pc.lookup("t1", prefix_a))
        self.assertIsNone(pc.lookup("t1", prefix_b))

    def test_changed_context_fails_closed(self) -> None:
        tokens = ["tool_a", "tool_b"]
        ctx1 = _sha256("allow_read")
        ctx2 = _sha256("deny_all")
        kv1 = _compute_kv_block(tokens, start_pos=2, preceding_digest=ctx1)

        strict_cache = CacheSlideCache(strict_context_binding=True)
        strict_cache.insert("t1", tokens, start_pos=2, preceding_digest=ctx1, kv=kv1)
        self.assertIsNone(strict_cache.lookup_and_shift("t1", tokens, new_start_pos=5, preceding_digest=ctx2))

    def test_tenant_isolation(self) -> None:
        tokens = ["tool_x"]
        ctx = _sha256("ctx")
        kv = _compute_kv_block(tokens, start_pos=0, preceding_digest=ctx)
        cache = CacheSlideCache(strict_context_binding=True)
        cache.insert("tenant_1", tokens, start_pos=0, preceding_digest=ctx, kv=kv)
        self.assertIsNone(cache.lookup_and_shift("tenant_2", tokens, new_start_pos=0, preceding_digest=ctx))

    def test_benchmark_end_to_end(self) -> None:
        res = run_benchmark(num_requests=10, tool_len=64)
        self.assertEqual(res["regime_a_pure_shift"]["ordinary_prefix_hits"], 0)
        self.assertEqual(res["regime_a_pure_shift"]["cacheslide_hits"], 10)
        self.assertLess(res["regime_a_pure_shift"]["max_abs_kv_divergence"], 1e-9)
        self.assertTrue(res["regime_b_changed_context_negative"]["strict_context_bound_fell_back"])
        self.assertEqual(res["regime_c_concurrency_isolation"]["cross_tenant_leaks"], 0)


if __name__ == "__main__":
    unittest.main()
