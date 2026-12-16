"""Replay a local proof, then require rejection for independent negative cases."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import time

from proof import HERE, MAX_INPUT, MAX_PROOF, bounded, prepare, require, verify


def rejection(name, operation, reason=None):
    try:
        operation()
    except ValueError as exc:
        require(reason is None or reason in str(exc), "unexpected failure in " + name)
        print(f"rejected {name}")
        return
    raise RuntimeError("accepted " + name)


def replay(file):
    raw = bounded(file, MAX_PROOF)
    trusted = bounded(HERE / "decision.json", MAX_INPUT)
    start = time.monotonic_ns()
    reference = prepare(trusted)
    verify(raw, reference)
    print(f"accepted {reference['selected']} {(time.monotonic_ns() - start) // 1000} us")
    doc = json.loads(trusted)
    for field, change in (
        ("weights", lambda d: d["w"].__setitem__(1, 1)),
        ("features", lambda d: d["x"].__setitem__(5, 1)),
        ("arm profile", lambda d: d["arms"][0]["feat"].__setitem__(11, 1)),
        ("arm identity", lambda d: d["arms"][0].update(model="other")),
        ("arm order", lambda d: d["arms"].reverse()),
        ("penalty", lambda d: d.update(lambda_cost=63)),
    ):
        altered = copy.deepcopy(doc)
        change(altered)
        expected = prepare(json.dumps(altered).encode())
        rejection(field, lambda: verify(raw, expected), "public statement")
    for field, change in (("output", {"selected": "high-quality"}), ("schema", {"schema": "v2"})):
        rejection(field, lambda: prepare(json.dumps({**doc, **change}).encode()), "native selector")

    proof = json.loads(raw)
    memory = proof["claim"]["public_data"]["public_memory"]
    stark = proof["stark_proof"]
    for field, row, reason in (
        ("bootloader", memory["program"][0][1], "bootloader"),
        ("program hash", memory["output"][2][1], "public statement"),
        ("domain", memory["output"][3][1], "public statement"),
        ("selected arm", memory["output"][-1][1], "public statement"),
        ("trace commitment", stark["commitments"][1], "Stwo verification"),
    ):
        row[0] ^= 1
        changed = json.dumps(proof, separators=(",", ":")).encode()
        rejection(field, lambda: verify(changed, reference), reason)
        row[0] ^= 1
    span = memory["public_segments"]["output"]["stop_ptr"]
    span["value"] += 1
    rejection("output span", lambda: verify(json.dumps(proof).encode(), reference), "output span")
    span["value"] -= 1
    commitment = stark["commitments"].pop(0)
    stark["commitments"].insert(0, 7)
    rejection("digest type", lambda: verify(json.dumps(proof).encode(), reference), "preprocessed")
    stark["commitments"][0] = commitment
    stark["config"]["fri_config"]["n_queries"] -= 1
    rejection("parameters", lambda: verify(json.dumps(proof).encode(), reference), "prover parameters")
    rejection("truncated", lambda: verify(raw[:100], reference))
    rejection("duplicate", lambda: verify(b'{"a":1,"a":2}', reference), "duplicate JSON")
    with tempfile.TemporaryDirectory() as work:
        large = Path(work) / "oversize"
        with large.open("wb") as stream:
            stream.truncate(MAX_PROOF + 1)
        rejection("oversize", lambda: bounded(large, MAX_PROOF), "file size")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path)
    replay(parser.parse_args().proof)
