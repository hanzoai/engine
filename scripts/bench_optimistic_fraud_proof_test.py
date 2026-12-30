#!/usr/bin/env python3
"""Unit, adversarial, deadline, and concurrency tests for HIP-1350 fraud-proof game."""

from __future__ import annotations

import concurrent.futures
import hashlib
import struct
import json
import unittest
from dataclasses import asdict, replace

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_optimistic_fraud_proof import (
    DisputeGameArbiter,
    FaultSpec,
    MerkleTree,
    ProtocolPolicy,
    TraceProgram,
    advance_output_commitment,
    execute_trace,
    hash_checkpoint,
    hash_output_ids,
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


    def test_arbiter_enforces_trusted_protocol_policy(self) -> None:
        bad = execute_trace(self.program, faults=[FaultSpec(40, "matmul_bitflip", 1)])
        forged = bad.receipt("dishonest", created_at_s=0.0, challenge_window_s=0.0, prover_bond_usd=0.0)
        arbiter = DisputeGameArbiter(self.program, forged)
        with self.assertRaises(ValueError):
            arbiter.settle_uncontested(now_s=0.0)
        with self.assertRaises(ValueError):
            arbiter.settle_uncontested(now_s=299.9)
        out = arbiter.run_dispute(bad, self.honest, challenge_submitted_at_s=5.0)
        self.assertEqual(out.status, "prover_slashed_fraud")
        self.assertEqual(out.disputed_step, 40)
        self.assertEqual(out.prover_payout_delta_usd, -25.0)
        self.assertEqual(out.challenger_payout_delta_usd, 25.0)

        timeout = arbiter.run_dispute(bad, self.honest, prover_stall_at_round=1)
        self.assertEqual(timeout.status, "prover_slashed_timeout")
        self.assertEqual(timeout.prover_payout_delta_usd, -25.0)

        extended = replace(
            self.honest.receipt("honest"),
            created_at_s=1000.0,
            challenge_window_s=10000.0,
            prover_bond_usd=1000.0,
        )
        policy = ProtocolPolicy(created_at_s=100.0, challenge_window_s=60.0, prover_bond_usd=40.0)
        custom = DisputeGameArbiter(self.program, extended, policy=policy)
        self.assertEqual(
            custom.run_dispute(self.honest, self.honest, challenge_submitted_at_s=160.1).status,
            "rejected_late_challenge",
        )
        self.assertEqual(custom.settle_uncontested(now_s=160.0).elapsed_virtual_s, 60.0)
        bad_custom = DisputeGameArbiter(self.program, forged, policy=policy)
        out = bad_custom.run_dispute(bad, self.honest, challenge_submitted_at_s=110.0)
        self.assertEqual(out.status, "prover_slashed_fraud")
        self.assertEqual(out.prover_payout_delta_usd, -40.0)

    def test_returned_tokens_are_bound_to_committed_trace(self) -> None:
        for steps in (1, 3, 64, 100, 256):
            with self.subTest(steps=steps):
                program = replace(self.program, num_steps=steps)
                trace = execute_trace(program)
                receipt = trace.receipt("honest")
                tokens = receipt.output_token_ids
                encoded = (
                    b"hanzo/run/output-ids/v1"
                    + b"".join(struct.pack("<I", t) for t in tokens)
                    + struct.pack("<Q", len(tokens))
                )
                self.assertEqual(receipt.output_ids_sha256, hashlib.sha256(encoded).hexdigest())
                honest_out = DisputeGameArbiter(program, receipt).run_dispute(trace, trace)
                self.assertEqual(honest_out.status, "challenger_slashed_false_challenge")

                changed = ((tokens[0] + 1) % 32000,) + tokens[1:]
                tampered_receipts = [
                    replace(receipt, output_token_ids=changed),
                    replace(receipt, output_token_ids=changed, output_ids_sha256=hash_output_ids(changed)),
                    replace(receipt, output_token_ids=(), output_ids_sha256=hash_output_ids(())),
                    replace(receipt, output_token_ids=tokens + (1,), output_ids_sha256=hash_output_ids(tokens + (1,))),
                    replace(receipt, output_ids_sha256=""),
                    replace(receipt, output_token_ids=(-1,) + tokens[1:]),
                ]
                for tampered in tampered_receipts:
                    out = DisputeGameArbiter(program, tampered).run_dispute(trace, trace)
                    self.assertEqual(out.status, "prover_slashed_fraud")
                    self.assertEqual(out.winner, "challenger")
                    self.assertEqual(out.prover_payout_delta_usd, -25.0)

                with self.assertRaises(ValueError):
                    DisputeGameArbiter(program, replace(receipt, output_token_ids=changed)).settle_uncontested(300.0)

    def test_forged_committed_output_is_detected_by_bisection(self) -> None:
        trace = execute_trace(self.program)
        leaves = list(trace.tree.leaves)
        accumulator = self.honest.output_commitments[0]
        tokens = list(trace.receipt("dishonest").output_token_ids)
        tokens[0] = (tokens[0] + 1) % 32000
        for j, token in enumerate(tokens, start=1):
            stop = j * self.program.ops_per_token
            accumulator = advance_output_commitment(accumulator, stop, token)
            for i in range(stop, min(stop + self.program.ops_per_token, self.program.num_steps + 1)):
                trace.output_commitments[i] = accumulator
                leaves[i] = hash_checkpoint(i, trace.chain_hashes[i], trace.state_hashes[i], accumulator)
        trace.tree = MerkleTree(leaves)
        trace.hashes = leaves
        receipt = replace(
            trace.receipt("dishonest"),
            output_token_ids=tuple(tokens),
            output_ids_sha256=hash_output_ids(tuple(tokens)),
        )
        out = DisputeGameArbiter(self.program, receipt).run_dispute(trace, self.honest)
        self.assertEqual(out.status, "prover_slashed_fraud")
        self.assertEqual(out.disputed_step, 63)
        self.assertEqual(out.arbiter_steps_executed, 1)

    def test_merkle_proof_authenticates_index_and_depth(self) -> None:
        for size in range(1, 18):
            leaves = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(size)]
            tree = MerkleTree(leaves)
            for idx in range(size):
                proof = tree.proof(idx)
                self.assertTrue(MerkleTree.verify(tree.root, proof, expected_index=idx, expected_total_leaves=size))
                for other in range(size):
                    if other != idx:
                        self.assertFalse(MerkleTree.verify(tree.root, replace(proof, index=other)))

        root = self.honest.tree.root
        proof = self.honest.tree.proof(10)
        self.assertFalse(MerkleTree.verify(root, replace(proof, index=11)))
        self.assertFalse(MerkleTree.verify(root, proof, expected_index=11))
        self.assertFalse(MerkleTree.verify(root, proof, expected_total_leaves=258))
        self.assertFalse(MerkleTree.verify(root, replace(proof, siblings=proof.siblings[:-1])))
        self.assertFalse(MerkleTree.verify(root, replace(proof, siblings=proof.siblings + ((root, "R"),))))
        self.assertFalse(MerkleTree.verify(root, replace(proof, total_leaves=1025)))
        first = proof.siblings[0]
        flipped = (first[0], "R" if first[1] == "L" else "L")
        self.assertFalse(MerkleTree.verify(root, replace(proof, siblings=(flipped,) + proof.siblings[1:])))

    def test_arbiter_rejects_merkle_proof_for_another_checkpoint(self) -> None:
        trace = self.honest
        original_proof = trace.tree.proof

        def wrong_index(index: int):
            if index == self.program.num_steps:
                return original_proof(index)
            return original_proof(index ^ 1)

        trace.tree.proof = wrong_index
        out = DisputeGameArbiter(self.program, trace.receipt("dishonest")).run_dispute(
            trace, execute_trace(self.program)
        )
        self.assertEqual(out.status, "prover_slashed_equivocation")
        self.assertEqual(out.prover_payout_delta_usd, -25.0)

    def test_cost_includes_challenger_replay(self) -> None:
        report = run_benchmark(step_counts=(256, 16384), trials=1)
        for row in report["scaling"]:
            n = row["num_steps"]
            costs = row["optimistic_usd_per_m_tokens_by_challenge_rate"]
            for rate in (0.0, 0.001, 0.01, 0.05):
                expected = 0.60 * (1.0 + 0.005 + rate * (1.0 + 1.0 / n))
                expected += rate * (0.02 / row["tokens"]) * 1_000_000
                self.assertAlmostEqual(costs[f"{rate*100:.1f}%"], expected, places=4)


if __name__ == "__main__":
    unittest.main()
