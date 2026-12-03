"""Compare complete logit vectors from independently captured matching inputs."""
import argparse
import json
import math
from pathlib import Path


def compare(ref, got):
    if len(ref) != len(got) or not ref:
        raise ValueError("logit vector shape mismatch")
    if not all(math.isfinite(x) for x in ref + got):
        raise ValueError("nonfinite logits")
    rn = math.hypot(*ref)
    gn = math.hypot(*got)
    if not rn or not gn:
        raise ValueError("zero logit norm")
    return {"cosine": math.fsum((x / rn) * (y / gn) for x, y in zip(ref, got)),
            "max_abs": max(abs(x-y) for x, y in zip(ref, got)),
            "argmax_equal": max(range(len(ref)), key=ref.__getitem__) ==
                            max(range(len(got)), key=got.__getitem__)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--min-cosine", type=float, default=0.998)
    a = p.parse_args()
    ref, got = [json.loads(f.read_text()) for f in (a.reference, a.candidate)]
    if not 0 <= a.min_cosine <= 1:
        p.error("invalid cosine threshold")
    required = {"raw128", "raw512", "formatted128", "formatted512"}
    if set(ref) != set(got) or not required <= set(ref):
        p.error("matching captures must include raw and formatted 128/512 cases")
    results = {}
    for name in sorted(ref):
        x, y = ref[name], got[name]
        if x["input_ids"] != y["input_ids"] or not x["input_ids"]:
            p.error(f"{name}: mismatched input tokens")
        if name in required and len(x["input_ids"]) != int(name[-3:]):
            p.error(f"{name}: incorrect token count")
        if x["model_sha256"] != y["model_sha256"]:
            p.error(f"{name}: different model bytes")
        results[name] = compare(x["logits"], y["logits"])
    print(json.dumps(results, indent=2))
    return int(any(v["cosine"] < a.min_cosine or not v["argmax_equal"] for v in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
