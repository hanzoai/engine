#!/usr/bin/env python3
"""Unit, validation, cache-isolation, and concurrency tests for HIP-1346 XGrammar masks."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_xgrammar_masks import (
    CompiledGrammarCache,
    ToolSchema,
    UncompiledGrammarMasker,
    build_synthetic_vocabulary,
    decode_with_compiled,
    decode_with_uncompiled,
    run_benchmark,
    validate_tool_output,
)


class TestXGrammarCompiledMasks(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = build_synthetic_vocabulary(2048)
        self.schema = ToolSchema(
            name="order_router",
            allowed_actions=("buy", "sell", "cancel"),
            min_amount=5,
            max_amount=250,
        )

    def test_compiled_and_uncompiled_produce_identical_masks_and_outputs(self) -> None:
        uncomp = UncompiledGrammarMasker(self.vocab)
        cache = CompiledGrammarCache(self.vocab)
        compiled, hit = cache.get_or_compile(self.schema)
        self.assertFalse(hit)
        for state in range(len(compiled.state_masks)):
            self.assertEqual(uncomp.mask_for_state(self.schema, state), compiled.state_masks[state])
        for seed in range(10):
            txt_u, _, _ = decode_with_uncompiled(self.vocab, uncomp, self.schema, seed)
            txt_c, _, _, hit2 = decode_with_compiled(self.vocab, cache, self.schema, seed)
            self.assertTrue(hit2)
            self.assertEqual(txt_u, txt_c)
            ok, reason = validate_tool_output(self.schema, txt_c)
            self.assertTrue(ok, reason)

    def test_cache_isolates_same_tool_name_with_disjoint_enums(self) -> None:
        s1 = ToolSchema(name="wallet_ops", allowed_actions=("deposit", "withdraw"), min_amount=1, max_amount=50)
        s2 = ToolSchema(name="wallet_ops", allowed_actions=("audit", "hold"), min_amount=1, max_amount=50)
        self.assertNotEqual(s1.canonical_digest(), s2.canonical_digest())
        cache = CompiledGrammarCache(self.vocab)

        def worker(i: int) -> tuple[bool, bool]:
            sc = s1 if i % 2 == 0 else s2
            other = s2 if i % 2 == 0 else s1
            txt, _, _, _ = decode_with_compiled(self.vocab, cache, sc, i)
            return validate_tool_output(sc, txt)[0], validate_tool_output(other, txt)[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(32)))
        for ok_own, ok_other in results:
            self.assertTrue(ok_own)
            self.assertFalse(ok_other)

    def test_validator_rejects_malformed_and_out_of_range_outputs(self) -> None:
        self.assertFalse(validate_tool_output(self.schema, "{bad json")[0])
        self.assertFalse(
            validate_tool_output(self.schema, '{"tool":"order_router","action":"audit","amount":10}')[0]
        )
        self.assertFalse(
            validate_tool_output(self.schema, '{"tool":"order_router","action":"buy","amount":999}')[0]
        )

    def test_benchmark_runner_and_json_output(self) -> None:
        res = run_benchmark(vocab_size=1024, repeated_requests=8, unique_requests=4)
        decoded = json.loads(json.dumps(res))
        self.assertEqual(decoded["regime_a_repeated_schema"]["compiled_invalid_rate"], 0.0)
        self.assertGreater(decoded["regime_a_repeated_schema"]["warm_speedup_x"], 10.0)
        self.assertTrue(decoded["regime_c_concurrent_disjoint_enums"]["isolation_passed"])


    def test_cold_first_request_comparison_is_like_for_like(self) -> None:
        res = run_benchmark(vocab_size=1024, repeated_requests=8, unique_requests=4)
        cold = res["regime_a_repeated_schema"]["cold_first_request"]
        for key in (
            "uncompiled_ttft_ms",
            "compiled_ttft_ms",
            "ttft_speedup_x",
            "uncompiled_total_ms",
            "compiled_total_ms",
            "total_speedup_x",
        ):
            self.assertIn(key, cold)
            self.assertGreater(cold[key], 0.0)
        # Both compiled cold timings start before compilation, so each includes compile cost.
        self.assertAlmostEqual(
            cold["compiled_ttft_ms"], res["regime_a_repeated_schema"]["compiled_cold_ttft_ms"], delta=0.001
        )
        # TTFT is a prefix of the full decode on each path.
        self.assertLessEqual(cold["uncompiled_ttft_ms"], cold["uncompiled_total_ms"])
        self.assertLessEqual(cold["compiled_ttft_ms"], cold["compiled_total_ms"])
        # Speedups must be ratios of the same metric on both paths (TTFT/TTFT, total/total).
        self.assertAlmostEqual(
            cold["ttft_speedup_x"], cold["uncompiled_ttft_ms"] / cold["compiled_ttft_ms"], delta=0.01
        )
        self.assertAlmostEqual(
            cold["total_speedup_x"], cold["uncompiled_total_ms"] / cold["compiled_total_ms"], delta=0.01
        )

        b = res["regime_b_unique_schemas"]
        for key in ("uncompiled_ttft_p50_ms", "compiled_cold_ttft_p50_ms", "cold_ttft_speedup_x", "cold_total_speedup_x"):
            self.assertIn(key, b)
            self.assertGreater(b[key], 0.0)
        self.assertLessEqual(b["uncompiled_ttft_p50_ms"], b["uncompiled_p50_ms"])
        self.assertLessEqual(b["compiled_cold_ttft_p50_ms"], b["compiled_cold_p50_ms"])
        self.assertAlmostEqual(
            b["cold_ttft_speedup_x"], b["uncompiled_ttft_p50_ms"] / b["compiled_cold_ttft_p50_ms"], delta=0.01
        )
        self.assertAlmostEqual(
            b["cold_total_speedup_x"], b["uncompiled_p50_ms"] / b["compiled_cold_p50_ms"], delta=0.01
        )


if __name__ == "__main__":
    unittest.main()
