"""Run adapter commands against one immutable token workload.

Adapter contract: read JSON on stdin; emit JSON with prompt_tokens,
generated_tokens, prefill_seconds, decode_seconds. Timings exclude load/warmup.
Adapters must disable speculative decoding unless all implement the same policy.
"""
import argparse
import hashlib
import json
import math
import pathlib
import shlex
import statistics
import subprocess


def run(adapter, request):
    result = json.loads(subprocess.run(
        shlex.split(adapter), input=json.dumps(request), text=True,
        capture_output=True, check=True, timeout=600).stdout)
    for name, expected in (("prompt_tokens", len(request["input_ids"])),
                           ("generated_tokens", request["n_gen"])):
        if result[name] != expected:
            raise ValueError(f"{name}: {result[name]} != {expected}")
    for key in ("prefill_seconds", "decode_seconds"):
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"invalid {key}")
    if result.get("input_sha256") != request["input_sha256"]:
        raise ValueError("adapter did not acknowledge identical token input")
    if result.get("model_sha256") != request["model_sha256"]:
        raise ValueError("adapter did not acknowledge identical model")
    return {"prefill_tps": result["prompt_tokens"] / result["prefill_seconds"],
            "decode_tps": result["generated_tokens"] / result["decode_seconds"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", type=pathlib.Path, required=True)
    p.add_argument("--model-sha256", required=True)
    p.add_argument("--adapter", action="append", required=True, help="name=command")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--n-gen", type=int, default=128)
    a = p.parse_args()
    ids = json.loads(a.ids.read_text())
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        p.error("ids must be a nonempty array of nonnegative integers")
    if a.reps < 3 or a.n_gen < 1 or len(a.adapter) < 2:
        p.error("require >=3 repeats, positive generation length and >=2 adapters")
    if len(a.model_sha256) != 64 or any(c not in "0123456789abcdef" for c in a.model_sha256):
        p.error("model hash must be lowercase SHA-256")
    request = {"input_ids": ids, "n_gen": a.n_gen,
               "input_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
               "model_sha256": a.model_sha256, "sampling": "greedy"}
    adapters = dict(x.split("=", 1) for x in a.adapter)
    if len(adapters) != len(a.adapter):
        p.error("adapter names must be unique")
    samples = {name: [] for name in adapters}
    for i in range(a.reps):
        order = list(adapters)
        order = order[i % len(order):] + order[:i % len(order)]
        for name in order:
            samples[name].append(run(adapters[name], request))
    print(json.dumps({"request": request, "samples": samples, "median": {
        name: {key: statistics.median(s[key] for s in rows) for key in rows[0]}
        for name, rows in samples.items()}}, indent=2))


if __name__ == "__main__":
    main()
