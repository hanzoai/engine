"""Summarize normalized JSONL decode traces without assuming a CUDA profiler format.

Each row: request (str), token (int), event ("submit", "host_sync",
"graph_rebuild", "token_done"), phase ("decode" or "prefill").
A producer must emit one token_done per completed token and all relevant events.
"""
import argparse
from collections import Counter, defaultdict
import json
import statistics
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--max-submits", type=int, default=1)
    p.add_argument("--max-host-syncs", type=int, default=1)
    a = p.parse_args()
    tokens = defaultdict(Counter)
    for line in a.trace.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event["phase"] != "decode":
            continue
        kind = event["event"]
        if kind not in {"submit", "host_sync", "graph_rebuild", "token_done"}:
            raise ValueError(f"unknown event: {kind}")
        tokens[(event["request"], event["token"])][kind] += 1
    if not tokens or any(c["token_done"] != 1 or c["submit"] < 1 for c in tokens.values()):
        raise ValueError("incomplete or duplicate decode trace")
    steady = [c for c in tokens.values() if not c["graph_rebuild"]]
    if not steady:
        raise ValueError("no steady-state tokens")
    violations = sum(c["submit"] > a.max_submits or c["host_sync"] > a.max_host_syncs for c in steady)
    print(json.dumps({"tokens": len(tokens), "steady_tokens": len(steady),
                      "graph_rebuild_tokens": len(tokens)-len(steady),
                      "median_submits": statistics.median(c["submit"] for c in steady),
                      "max_submits": max(c["submit"] for c in steady),
                      "max_host_syncs": max(c["host_sync"] for c in steady),
                      "violations": violations}, indent=2))
    return int(violations > 0)


if __name__ == "__main__":
    raise SystemExit(main())
