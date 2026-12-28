#!/usr/bin/env python3
"""Unit, adversarial, deadline, and concurrency tests for HIP-1350 fraud-proof game."""

from __future__ import annotations

import concurrent.futures
import json
import unittest
from dataclasses import asdict

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_optimistic_fraud_proof import (
    DisputeGameArbiter,
    FaultSpec,
    MerkleTree,
    TraceProgram,
    execute_trace,
    hash_state,
    run_benchmark,
)


class TestOptimisticFraudProofGame(unittest.TestCase):
    def setUp(self) -> None:
        self.program = TraceProgram(
            model_digest="sha256:test-model-v1",
            prompt_digest="sha256:test-prompt-v1",
            num_steps=256,
            seed=42,
        )
        self.honest = execute_trace(self.program)

    def test_deterministic_replay_identical_merkle_root(self) -> None:
        replay = execute_trace(self.program)
        self.assertEqual(self.honest.tree.root, replay.tree.root)
        self.assertEqual(self.honest.hashes, replay.hashes)

    def test_merkle_proof_roundtrip_and_tamper_rejection(self) -> None:
        for idx in (0, 1, 127, 128, 255, 256):
            proof = self.honest.tree.proof(idx)
            self.assertTrue(MerkleTree.verify(self.honest.tree.root, proof))
        bad_proof = self.honest.tree.proof(10)
        tampered = type(bad_proof)(
            index=bad_proof.index,
            leaf_hash="0" * 64,
            siblings=bad_proof.siblings,
            total_leaves=bad_proof.total_leaves,
        )
        self.assertFalse(MerkleTree.verify(self.honest.tree.root, tampered))

    def test_detects_single_step_faults_at_all_boundaries(self) -> None:
        cases = [
            (0, "matmul_bitflip"),
            (1, "activation_drift"),
            (127, "logit_tamper"),
            (128, "matmul_bitflip"),
            (255, "logit_tamper"),
        ]
        for step, kind in cases:
            with self.subTest(step=step, kind=kind):
                bad = execute_trace(self.program, faults=[FaultSpec(step, kind, 1)])
                receipt = bad.receipt("dishonest-provider")
                outcome = DisputeGameArbiter(self.program, receipt).run_dispute(bad, self.honest)
                self.assertEqual(outcome.status, "prover_slashed_fraud")
                self.assertEqual(outcome.winner, "challenger")
                self.assertEqual(outcome.disputed_step, step)
                self.assertEqual(outcome.rounds, 8)  # log2(256)
                self.assertEqual(outcome.arbiter_steps_executed, 1)
                self.assertLess(outcome.prover_payout_delta_usd, 0.0)

    def test_multi_step_fault_pinpoints_first_divergent_step(self) -> None:
        bad = execute_trace(
            self.program,
            faults=[FaultSpec(37, "matmul_bitflip", 3), FaultSpec(211, "logit_tamper", 9)],
        )
        receipt = bad.receipt("dishonest-multi")
        outcome = DisputeGameArbiter(self.program, receipt).run_dispute(bad, self.honest)
        self.assertEqual(outcome.status, "prover_slashed_fraud")
        self.assertEqual(outcome.disputed_step, 37)
        self.assertEqual(outcome.arbiter_steps_executed, 1)

    def test_malicious_false_challenge_slashes_challenger(self) -> None:
        receipt = self.honest.receipt("honest-provider")
        arbiter = DisputeGameArbiter(self.program, receipt, challenger_bond_usd=10.0)
        outcome = arbiter.run_dispute(self.honest, self.honest)
        self.assertEqual(outcome.status, "challenger_slashed_false_challenge")
        self.assertEqual(outcome.winner, "prover")
        self.assertEqual(outcome.prover_payout_delta_usd, 10.0)
        self.assertEqual(outcome.challenger_payout_delta_usd, -10.0)
        self.assertEqual(outcome.arbiter_steps_executed, 1)

    def test_prover_equivocation_slashed_immediately(self) -> None:
        bad = execute_trace(self.program, faults=[FaultSpec(99, "matmul_bitflip", 1)])
        receipt = bad.receipt("equivocating-provider")
        outcome = DisputeGameArbiter(self.program, receipt).run_dispute(
            bad, self.honest, prover_equivocate_at_round=2
        )
        self.assertEqual(outcome.status, "prover_slashed_equivocation")
        self.assertEqual(outcome.winner, "challenger")
        self.assertEqual(outcome.rounds, 2)
        self.assertEqual(outcome.arbiter_steps_executed, 0)

    def test_deadlines_and_timeouts_for_both_sides(self) -> None:
        receipt = self.honest.receipt("honest-provider", challenge_window_s=300.0)
        arbiter = DisputeGameArbiter(self.program, receipt, turn_deadline_s=30.0)

        # Uncontested settlement fails before window, succeeds at/after window
        with self.assertRaises(ValueError):
            arbiter.settle_uncontested(now_s=299.9)
        settled = arbiter.settle_uncontested(now_s=300.0)
        self.assertEqual(settled.status, "settled_uncontested")
        self.assertEqual(settled.arbiter_steps_executed, 0)

        # Late challenge rejected
        late = arbiter.run_dispute(self.honest, self.honest, challenge_submitted_at_s=300.1)
        self.assertEqual(late.status, "rejected_late_challenge")

        # Challenger stall slashed
        c_stall = arbiter.run_dispute(self.honest, self.honest, challenger_stall_at_round=3)
        self.assertEqual(c_stall.status, "challenger_slashed_timeout")
        self.assertEqual(c_stall.winner, "prover")

        # Prover stall slashed
        p_stall = arbiter.run_dispute(self.honest, self.honest, prover_stall_at_round=3)
        self.assertEqual(p_stall.status, "prover_slashed_timeout")
        self.assertEqual(p_stall.winner, "challenger")

    def test_invalid_initial_state_commitment_rejected(self) -> None:
        receipt = self.honest.receipt("bad-init")
        forged = type(receipt)(**{**asdict(receipt), "initial_state_hash": "f" * 64})
        outcome = DisputeGameArbiter(self.program, forged).run_dispute(self.honest, self.honest)
        self.assertEqual(outcome.status, "prover_slashed_fraud")
        self.assertEqual(outcome.disputed_step, 0)

    def test_concurrent_dispute_games_are_isolated_and_deterministic(self) -> None:
        def run_one(fault_step: int) -> tuple[int, str, int | None]:
            prog = TraceProgram(
                model_digest="sha256:concurrent-model",
                prompt_digest=f"sha256:prompt-{fault_step}",
                num_steps=128,
                seed=fault_step + 1,
            )
            h = execute_trace(prog)
            b = execute_trace(prog, faults=[FaultSpec(fault_step, "activation_drift", 5)])
            out = DisputeGameArbiter(prog, b.receipt("p")).run_dispute(b, h)
            return (fault_step, out.status, out.disputed_step)

        steps = [0, 13, 42, 63, 64, 99, 127]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run_one, steps))
        for expected_step, status, detected_step in results:
            self.assertEqual(status, "prover_slashed_fraud")
            self.assertEqual(detected_step, expected_step)

    def test_benchmark_runner_and_json_serialization(self) -> None:
        report = run_benchmark(step_counts=(64, 256), trials=2)
        encoded = json.dumps(report)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["summary"]["scenarios_passed"], decoded["summary"]["scenarios_total"])
        self.assertEqual(len(decoded["scaling"]), 2)


if __name__ == "__main__":
    unittest.main()
