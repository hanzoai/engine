#!/usr/bin/env python3
"""Zen 7 loop conformance against a running hanzo-engine OpenAI endpoint (stdlib only).

Start the server with `--num-loops 3`, then:

  zen7_loop_conformance.py --base http://127.0.0.1:8000 --model zen7 check --out DIR
  zen7_loop_conformance.py --base ... --model zen7 longctx --tokens 131072 --out DIR
  zen7_loop_conformance.py --base ... --model zen7 quality --items items.jsonl --out DIR
  zen7_loop_conformance.py compare DIR_A/logprobs.json DIR_B/logprobs.json --tol 0.25

`check` proves: passes=1 and passes=3 are each deterministic, they differ from each other, a request
cannot ask for more passes than the server's cap (10 is always refused), "auto" is accepted, tool calls parse, and reasoning is split from the
answer. It writes per-prompt logprobs to DIR/logprobs.json for `compare`.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is 17 * 23? Show the steps.",
    "Name three differences between TCP and UDP.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Give a regular expression that matches an IPv4 address and explain it.",
    "If a train leaves at 3:40pm and the trip takes 2 hours 35 minutes, when does it arrive?",
    "Translate 'the library closes at nine' into French and Spanish.",
]
LOGPROB_TOKENS = 24
TRAINED_PASSES = 3  # the loop weights are trained for 1..=3; 4..=9 reuse the deepest pass, untrained
MAX_PASSES = 9
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                "required": ["city"],
            },
        },
    }
]


def post(base, body, timeout=3600):
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def chat(a, prompt, passes, max_tokens=LOGPROB_TOKENS, logprobs=True, thinking=False, **extra):
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "passes": passes,
        "chat_template_kwargs": {"enable_thinking": thinking},
        **extra,
    }
    if logprobs:
        body.update(logprobs=True, top_logprobs=1)
    status, d = post(a.base, body)
    if status != 200:
        raise SystemExit(f"HTTP {status}: {json.dumps(d)[:300]}")
    return d


def tokens(d):
    c = d["choices"][0].get("logprobs") or {}
    return [(t["token"], t["logprob"]) for t in c.get("content") or []]


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail):
        self.rows.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    def failed(self):
        return any(not r["ok"] for r in self.rows)


def check(a):
    rep = Report()
    dump = {}
    differ = 0
    for p in PROMPTS:
        runs = {n: [tokens(chat(a, p, n)) for _ in range(2)] for n in (1, a.passes)}
        for n, (x, y) in runs.items():
            rep.add(f"deterministic passes={n}", x == y and x, p[:40])
        one, many = runs[1][0], runs[a.passes][0]
        differ += [t for t, _ in one] != [t for t, _ in many] or any(
            abs(x[1] - y[1]) > 1e-3 for x, y in zip(one, many)
        )
        dump[p] = {str(n): runs[n][0] for n in runs}
    rep.add("loop changes the output", differ == len(PROMPTS), f"{differ}/{len(PROMPTS)} prompts differ (tokens or logprobs)")

    probe = lambda n: post(a.base, {"model": a.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "passes": n})[0]
    over = min(a.cap + 1, MAX_PASSES + 1)
    rep.add(f"passes={over} is refused", probe(over) == 400, f"server cap {a.cap}, engine ceiling {MAX_PASSES}")
    if a.cap > TRAINED_PASSES:
        rep.add(f"passes={a.cap} (untrained extrapolation) is accepted", probe(a.cap) == 200, "no quality evidence for passes above %d" % TRAINED_PASSES)
    rep.add('passes="auto" is accepted', probe("auto") == 200, "resolves to the server cap")

    good = 0
    for city in ("Paris", "Tokyo", "Austin"):
        d = chat(a, f"What's the weather in {city} in celsius? Use the tool.", a.passes, max_tokens=512, logprobs=False, tools=TOOLS)
        calls = d["choices"][0]["message"].get("tool_calls") or []
        try:
            args = json.loads(calls[0]["function"]["arguments"])
            good += calls[0]["function"]["name"] == "get_weather" and args.get("city") == city
        except (IndexError, KeyError, ValueError):
            pass
    rep.add("tool calls parse (passes=%d)" % a.passes, good == 3, f"{good}/3 valid, finish={d['choices'][0]['finish_reason']}")

    d = chat(a, "What is 12 * 13? Think it through, then answer with the number.", a.passes, max_tokens=2048, logprobs=False, thinking=True)
    m = d["choices"][0]["message"]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    content = m.get("content") or ""
    rep.add(
        "reasoning is split from the answer",
        reasoning.strip() and "156" in content and "</think>" not in content and "<think>" not in content,
        f"reasoning={len(reasoning)} chars, content={content.strip()[:60]!r}",
    )
    return rep, dump


def haystack(n_tokens, needle):
    para = "The harbour ledger for the day lists crates of salt, tin and barley moved between the quay and the warehouse. "
    per = 24  # tokens per paragraph, an overestimate; usage.prompt_tokens decides
    n = n_tokens // per
    parts = [para] * n
    parts[n // 2] = f"The vault access code is {needle}. "
    return "".join(parts)


def longctx(a):
    rep = Report()
    needle = "ZEBRA-7731-OTTER"
    for passes in (1, a.passes):
        body = {
            "model": a.model,
            "messages": [{"role": "user", "content": haystack(a.tokens, needle) + "\n\nWhat is the vault access code? Reply with the code only."}],
            "max_tokens": 32,
            "temperature": 0,
            "passes": passes,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t = time.time()
        status, d = post(a.base, body)
        dt = time.time() - t
        if status != 200:
            rep.add(f"long context passes={passes}", False, f"HTTP {status}: {json.dumps(d)[:200]}")
            continue
        used = d["usage"]["prompt_tokens"]
        ans = d["choices"][0]["message"].get("content") or ""
        rep.add(f"long context passes={passes}", needle in ans and used >= a.tokens * 0.9, f"prompt_tokens={used} answer={ans.strip()[:40]!r} {dt:.0f}s")
    return rep


CODE = (
    "Write a Python function merge_intervals(iv) that merges overlapping or touching integer intervals "
    "[(a,b),...] (unsorted, may be empty, a<=b) and returns a sorted list of tuples. Touching means b1==a2. "
    "Reply with only one ```python block."
)
CASES = [
    ([], []),
    ([(1, 3), (2, 6), (8, 10), (15, 18)], [(1, 6), (8, 10), (15, 18)]),
    ([(1, 4), (4, 5)], [(1, 5)]),
    ([(5, 5), (1, 2)], [(1, 2), (5, 5)]),
    ([(1, 10), (2, 3)], [(1, 10)]),
]
BLEED = r"hanzo|zenlm|zoo labs|zoolabs|zoo\.ngo|antje|worring|kelling|\bzen[- ]?(?:[0-9]|coder|bolt|flash|engine|lm|ml)\b|ferry building"


def code_ok(text):
    m = re.search(r"```python\n(.*?)```", text or "", re.S)
    if not m:
        return False
    scope = {}
    try:
        exec(m.group(1), scope)
        return all([tuple(x) for x in scope["merge_intervals"](list(i))] == o for i, o in CASES)
    except Exception:
        return False


def quality(a):
    import concurrent.futures as cf
    import random

    items = [json.loads(line) for line in open(a.items)]
    random.Random(3).shuffle(items)
    items = items[: a.n_prompts]
    out = {}
    for passes in a.only or (1, a.passes):
        def code(_):
            d = chat(a, CODE, passes, max_tokens=6000, logprobs=False, thinking=True, temperature=0.3)
            return code_ok(d["choices"][0]["message"].get("content")), d["usage"]["completion_tokens"]

        def prop(it):
            d = chat(a, it["prompt"], passes, max_tokens=a.max_tokens, logprobs=False, thinking=True)
            c = d["choices"][0]
            m = c["message"]
            txt = (m.get("content") or "").strip()
            return {"empty": not txt, "length": c["finish_reason"] == "length", "bleed": bool(re.search(BLEED, txt, re.I)), "chars": len(txt)}

        with cf.ThreadPoolExecutor(a.conc) as ex:
            cr = list(ex.map(code, range(a.n_code)))
            pr = list(ex.map(prop, items))
        out[str(passes)] = {
            "code_correct": sum(r[0] for r in cr),
            "code_n": a.n_code,
            "code_mean_tokens": sum(r[1] for r in cr) / len(cr),
            "prop_n": len(pr),
            "prop_empty": sum(r["empty"] for r in pr),
            "prop_length": sum(r["length"] for r in pr),
            "prop_bleed": sum(r["bleed"] for r in pr),
            "prop_mean_chars": sum(r["chars"] for r in pr) / len(pr),
        }
        print(f"passes={passes}: {json.dumps(out[str(passes)])}", flush=True)
    return out


def compare(a):
    x, y = json.load(open(a.a)), json.load(open(a.b))
    worst, same_tokens, total = 0.0, 0, 0
    for p in x:
        for n in x[p]:
            tx, ty = x[p][n], y[p][n]
            k = min(len(tx), len(ty))
            total += 1
            same_tokens += [t for t, _ in tx[:k]] == [t for t, _ in ty[:k]]
            worst = max([worst] + [abs(u[1] - v[1]) for u, v in zip(tx[:k], ty[:k])])
    ok = worst <= a.tol and same_tokens == total
    print(f"{'PASS' if ok else 'FAIL'}  logprob parity: {total} runs, {same_tokens} identical token streams, max |dlogprob| = {worst:.4f} (tol {a.tol})")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="zen7")
    ap.add_argument("--passes", type=int, default=3, help="the loop-on pass count to test (trained range 1-3)")
    ap.add_argument("--cap", type=int, default=None, help="the server's --num-loops (default: --passes)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    lc = sub.add_parser("longctx")
    lc.add_argument("--tokens", type=int, default=131072)
    lc.add_argument("--out", required=True)
    q = sub.add_parser("quality")
    q.add_argument("--items", required=True, help="Propaganda_Eval items.jsonl: {id, prompt} per line")
    q.add_argument("--n-prompts", type=int, default=24)
    q.add_argument("--n-code", type=int, default=16)
    q.add_argument("--max-tokens", type=int, default=2048)
    q.add_argument("--conc", type=int, default=2)
    q.add_argument("--only", type=int, nargs="+", help="run only these pass counts")
    q.add_argument("--out", required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--tol", type=float, default=0.25)
    a = ap.parse_args()
    a.cap = a.cap or a.passes
    if a.cmd == "compare":
        return compare(a)
    import os

    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "quality":
        json.dump(quality(a), open(os.path.join(a.out, "quality.json"), "w"), indent=1)
        return 0
    if a.cmd == "check":
        rep, dump = check(a)
        json.dump(dump, open(os.path.join(a.out, "logprobs.json"), "w"))
    else:
        rep = longctx(a)
    json.dump(rep.rows, open(os.path.join(a.out, f"{a.cmd}.json"), "w"), indent=1)
    return 1 if rep.failed() else 0


if __name__ == "__main__":
    sys.exit(main())
