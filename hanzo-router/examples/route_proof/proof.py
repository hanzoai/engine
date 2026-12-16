"""Prepare Cairo arguments or verify an existing proof against a local routing statement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", HERE.parents[2] / "target"))
NATIVE = TARGET.resolve() / "debug" / "examples" / "route_proof"
MAX_PROOF = 16 * 1024 * 1024
MAX_INPUT = 16 * 1024
TIMEOUT = 15
MEMORY = 512 * 1024 * 1024
DOMAIN = int.from_bytes(b"hanzo.router.pick/1", "big")

# Scarb 2.18.0, bootloader target. These pins belong to the verifier.
BOOT = "6aab03d490ed524277588fef316248e20262f1181ab4a570ac74037d1d0ddae9"
PROGRAM = 0x29F4DB663B6EDB157806F5B697A1D661D29FCAA5C32C5356992EADF07B5E343
PREPROCESSED = "a98e22423bf5d235981f0b36d939ae56ef3be2751c58b032b2831e6e24ba0364"
CONFIG = {
    "pow_bits": 26,
    "fri_config": {"log_blowup_factor": 1, "log_last_layer_degree_bound": 0,
                   "n_queries": 70, "fold_step": 1},
    "lifting_log_size": None,
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bounded(file, cap):
    with file.open("rb") as stream:
        raw = stream.read(cap + 1)
    require(0 < len(raw) <= cap, "file size")
    return raw


def prepare(statement):
    native = subprocess.run([NATIVE], input=statement, capture_output=True, timeout=TIMEOUT)
    require(native.returncode == 0, "native selector rejected the statement")
    return json.loads(native.stdout)


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "duplicate JSON field")
    return obj


def cell_bytes(cell):
    require(isinstance(cell, list) and len(cell) == 2, "malformed cell")
    ident, limbs = cell
    require(type(ident) is int and isinstance(limbs, list) and len(limbs) == 8
            and all(type(v) is int and 0 <= v < (1 << 32) for v in limbs), "malformed cell")
    return struct.pack("<8I", *limbs)


def check_statement(proof, expected):
    stark = proof["stark_proof"]
    require(proof["channel_salt"] == 0 and proof["preprocessed_trace_variant"] == "canonical"
            and stark["config"] == CONFIG, "prover parameters")
    digest = stark["commitments"][0]
    require(isinstance(digest, list) and len(digest) == 32
            and all(type(v) is int and 0 <= v < 256 for v in digest)
            and bytes(digest).hex() == PREPROCESSED, "preprocessed commitment")
    memory = proof["claim"]["public_data"]["public_memory"]
    boot = hashlib.sha256()
    for cell in memory["program"]:
        boot.update(cell_bytes(cell))
    require(boot.hexdigest() == BOOT, "bootloader")
    words = expected["words"]
    # One task, inclusive task length, program hash, then the Cairo return tuple.
    output = [1, len(words) + 5, PROGRAM, DOMAIN, len(words), *words, expected["index"]]
    cells = memory["output"]
    require(len(cells) == len(output), "output length")
    segment = memory["public_segments"]["output"]
    start, stop = segment["start_ptr"]["value"], segment["stop_ptr"]["value"]
    require(type(start) is int and type(stop) is int and stop - start == len(cells), "output span")
    for cell, value in zip(cells, output):
        require(int.from_bytes(cell_bytes(cell), "little") == value, "public statement")


def limit_child():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT, TIMEOUT))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def verify(raw, expected):
    require(0 < len(raw) <= MAX_PROOF, "proof size")
    check_statement(json.loads(raw, object_pairs_hook=unique), expected)
    verifier = shutil.which("scarb-verify")
    require(verifier is not None, "scarb-verify missing")
    # Give Stwo exactly the checked bytes in a fresh directory, even if the source changes.
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "proof.json"
        path.write_bytes(raw)
        result = subprocess.run(
            [str(Path(verifier).resolve()), "--proof-file", str(path)],
            cwd=work, preexec_fn=limit_child, timeout=TIMEOUT, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        require(result.returncode == 0, "Stwo verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statement", type=Path)
    parser.add_argument("--proof", type=Path, help="Omit to print arguments for scarb execute")
    args = parser.parse_args()
    start = time.monotonic_ns()
    reference = prepare(bounded(args.statement, MAX_INPUT))
    if args.proof is None:
        words = reference["words"]
        print(json.dumps([hex(n) for n in [len(words), *words]]))
        return
    raw = bounded(args.proof, MAX_PROOF)
    verify(raw, reference)
    print(json.dumps({"selected": reference["selected"], "index": reference["index"],
                      "proof_bytes": len(raw), "elapsed_us": (time.monotonic_ns() - start) // 1000}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, LookupError, OverflowError, RecursionError,
            struct.error, subprocess.SubprocessError) as error:
        print(f"rejected: {type(error).__name__}", file=sys.stderr)
        sys.exit(1)
