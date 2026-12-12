#!/usr/bin/env python3
"""Structured-output and parallel-tool-call corpus against any OpenAI-compatible /v1/chat/completions.

usage: structured_corpus.py BASE MODEL [--key-env VAR] [--reps N] [--json OUT]
HTTP 200 is never a pass: every case is judged on the body it returns.
"""
import argparse, json, os, statistics, sys, time, urllib.request, urllib.error

def call(base, key, body, stream):
    body = dict(body, stream=stream)
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json", **({"authorization": "Bearer " + key} if key else {})})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:
        return {"error": f"http {e.code}: {e.read()[:300].decode('utf8','replace')}", "ms": (time.time()-t0)*1000}
    if not stream:
        d = json.load(r)
        ch = d["choices"][0]; m = ch["message"]
        return {"content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
                "calls": [{"id": c.get("id"), "index": c.get("index"), "name": c["function"]["name"], "args": c["function"]["arguments"]} for c in (m.get("tool_calls") or [])],
                "finish": ch.get("finish_reason"), "ms": (time.time()-t0)*1000}
    content, reasoning, calls, finish, error = "", "", {}, None, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"): continue
        data = line[5:].strip()
        if data == "[DONE]": break
        d = json.loads(data)
        if "error" in d and "choices" not in d: error = d["error"].get("message", str(d["error"])); continue
        if not d.get("choices"): continue
        ch = d["choices"][0]; dl = ch.get("delta", {})
        content += dl.get("content") or ""
        reasoning += dl.get("reasoning_content") or dl.get("reasoning") or ""
        for tc in dl.get("tool_calls") or []:
            i = tc.get("index", 0)
            slot = calls.setdefault(i, {"ids": [], "name": "", "args": ""})
            if tc.get("id") and tc["id"] not in slot["ids"]: slot["ids"].append(tc["id"])
            f = tc.get("function") or {}
            slot["name"] += f.get("name") or ""; slot["args"] += f.get("arguments") or ""
        finish = ch.get("finish_reason") or finish
    out = {"content": content or None, "reasoning": reasoning or None, "finish": finish, "ms": (time.time()-t0)*1000,
           "calls": [{"id": ",".join(s["ids"]), "index": i, "name": s["name"], "args": s["args"], "collided": len(s["ids"]) > 1} for i, s in sorted(calls.items())]}
    if error: out["error"] = error
    return out

def validate(v, s):
    t = s.get("type")
    if "enum" in s and v not in s["enum"]: return False
    if t == "object":
        if not isinstance(v, dict): return False
        for k in s.get("required", []):
            if k not in v: return False
        props = s.get("properties", {})
        if s.get("additionalProperties") is False and any(k not in props for k in v): return False
        return all(validate(v[k], p) for k, p in props.items() if k in v)
    if t == "array":
        if not isinstance(v, list): return False
        if len(v) < s.get("minItems", 0) or ("maxItems" in s and len(v) > s["maxItems"]): return False
        return all(validate(x, s.get("items", {})) for x in v)
    if t == "string": return isinstance(v, str)
    if t == "integer": return isinstance(v, int) and not isinstance(v, bool) and s.get("minimum", v) <= v <= s.get("maximum", v)
    if t == "number": return isinstance(v, (int, float)) and not isinstance(v, bool) and s.get("minimum", v) <= v <= s.get("maximum", v)
    if t == "boolean": return isinstance(v, bool)
    return True

def obj(props, req=None):
    return {"type": "object", "properties": props, "required": req or list(props), "additionalProperties": False}
S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
STRUCT = [
 ("person", "Extract: Alice Chen is 30 and lives in Paris.", obj({"name": S, "age": I, "city": S})),
 ("sentiment", "Classify the sentiment of: 'The battery died in an hour, awful.'", obj({"label": {"type": "string", "enum": ["positive", "negative", "neutral"]}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}})),
 ("invoice", "Invoice 1042 from Acme for 3 widgets at 4.50 each and 2 gadgets at 10 each.", obj({"id": I, "vendor": S, "lines": {"type": "array", "minItems": 1, "items": obj({"item": S, "qty": I, "unit_price": N})}})),
 ("flags", "Is the sky blue? Is fire cold? Answer as booleans.", obj({"sky_blue": B, "fire_cold": B})),
 ("nested", "Describe a cat named Tom, 4 years old, owner Sam in Oslo.", obj({"pet": obj({"name": S, "age": I}), "owner": obj({"name": S, "city": S})})),
 ("list", "List three primary colors.", obj({"colors": {"type": "array", "minItems": 3, "maxItems": 3, "items": S}})),
 ("event", "Meeting with Dana on 2026-03-14 at 15:30 in room B2.", obj({"with": S, "date": S, "time": S, "room": S})),
 ("math", "What is 17 * 23? Give the answer and one-line reasoning.", obj({"answer": I, "reasoning": S})),
 ("optional", "Book: Dune by Frank Herbert. Year unknown.", obj({"title": S, "author": S, "year": I}, ["title", "author"])),
 ("enum", "Priority of 'server is down in production': low, medium, high or critical?", obj({"priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]}})),
 ("coords", "Eiffel Tower coordinates.", obj({"lat": N, "lon": N})),
 ("tags", "Give 2 tags and a score 1-10 for a post about hiking.", obj({"tags": {"type": "array", "minItems": 2, "maxItems": 2, "items": S}, "score": {"type": "integer", "minimum": 1, "maximum": 10}})),
]
def tool(name, desc, props, req=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": obj(props, req)}}
W = tool("get_weather", "Get current weather for a city", {"city": S})
T = tool("get_time", "Get current time in an IANA timezone", {"timezone": S})
C = tool("convert_currency", "Convert an amount between currencies", {"amount": N, "from": S, "to": S})
STK = tool("get_stock_price", "Get the latest price for a ticker", {"symbol": S})
TOOLS = [
 ("weather+time", "What is the weather in Paris and what time is it in Asia/Tokyo?", [W, T], [("get_weather", {"city": "Paris"}), ("get_time", {"timezone": "Asia/Tokyo"})]),
 ("two weathers", "Compare the weather in Oslo and in Cairo.", [W, T], [("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Cairo"})]),
 ("two times", "What time is it in Europe/London and in America/New_York?", [W, T], [("get_time", {"timezone": "Europe/London"}), ("get_time", {"timezone": "America/New_York"})]),
 ("currency+stock", "Convert 100 USD to EUR, and get the price of AAPL.", [C, STK], [("convert_currency", {"amount": 100, "from": "USD", "to": "EUR"}), ("get_stock_price", {"symbol": "AAPL"})]),
 ("two stocks", "Price of MSFT and of NVDA please.", [STK, C], [("get_stock_price", {"symbol": "MSFT"}), ("get_stock_price", {"symbol": "NVDA"})]),
 ("two currencies", "Convert 50 GBP to JPY and 20 CAD to CHF.", [C, STK], [("convert_currency", {"amount": 50, "from": "GBP", "to": "JPY"}), ("convert_currency", {"amount": 20, "from": "CAD", "to": "CHF"})]),
 ("weather+stock", "Weather in Berlin, and the TSLA price.", [W, STK], [("get_weather", {"city": "Berlin"}), ("get_stock_price", {"symbol": "TSLA"})]),
 ("time+weather", "Time in Australia/Sydney and weather in Lima.", [T, W], [("get_time", {"timezone": "Australia/Sydney"}), ("get_weather", {"city": "Lima"})]),
]
SUFFIX = " Call all the tools you need at once; they are independent."

def norm(a):
    try: return json.loads(a)
    except Exception: return None

def pct(n, d): return round(100 * n / d, 1) if d else None

def rounds(base, key, model):
    """Multi-round, out-of-order, mixed-outcome replays, malformed replay arguments, and a cancelled stream."""
    out = []
    calls = [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}},
             {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": json.dumps({"timezone": "Asia/Tokyo"})}}]
    base_msgs = [{"role": "user", "content": "What is the weather in Paris and the time in Asia/Tokyo?"},
                 {"role": "assistant", "content": None, "tool_calls": calls}]
    ra = {"role": "tool", "tool_call_id": "call_a", "content": "Sunny, 21C"}
    rb_ok = {"role": "tool", "tool_call_id": "call_b", "content": "2026-12-12 03:04 JST"}
    rb_err = {"role": "tool", "tool_call_id": "call_b", "content": "error: tool unavailable"}
    cases = [("results in order", [ra, rb_ok], ["21", "3:04"]),
             ("results out of order", [rb_ok, ra], ["21", "3:04"]),
             ("mixed success and failure", [ra, rb_err], ["21", "unavailable|error|unable|could not|couldn"])]
    import re
    for name, results, want in cases:
        body = {"model": model, "temperature": 0, "max_tokens": 1500, "messages": base_msgs + results, "tools": [W, T]}
        for mode in ("body", "stream"):
            r = call(base, key, body, mode == "stream")
            text = (r.get("content") or "")
            ok = "error" not in r and not r.get("calls") and all(re.search(w, text, re.I) for w in want)
            out.append({"case": name, "mode": mode, "ok": ok, "ms": round(r["ms"]), "answer": text[:200], "error": r.get("error")})
    # malformed arguments in a replayed call: an explicit error or a sane answer, never a hang or a silent empty 200
    bad = [dict(calls[0], function={"name": "get_weather", "arguments": "{not json"})]
    body = {"model": model, "temperature": 0, "max_tokens": 300, "tools": [W, T],
            "messages": [base_msgs[0], {"role": "assistant", "content": None, "tool_calls": bad}, {"role": "tool", "tool_call_id": "call_a", "content": "Sunny, 21C"}]}
    r = call(base, key, body, False)
    out.append({"case": "malformed replay arguments", "mode": "body", "ok": "error" in r or bool(r.get("content") or r.get("calls")), "explicit_error": "error" in r, "ms": round(r["ms"]), "answer": (r.get("error") or r.get("content") or "")[:200]})
    # cancellation: read one chunk, hang up; the server must still answer the next request
    t0 = time.time()
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps({"model": model, "stream": True, "max_tokens": 1500, "messages": [{"role": "user", "content": "Count from 1 to 400, one number per line."}]}).encode(),
                                 {"content-type": "application/json", **({"authorization": "Bearer " + key} if key else {})})
    resp = urllib.request.urlopen(req, timeout=60)
    for raw in resp:
        if raw.startswith(b"data:") and b"[DONE]" not in raw: break
    resp.close()
    after = call(base, key, {"model": model, "temperature": 0, "max_tokens": 20, "messages": [{"role": "user", "content": "Say ok."}]}, False)
    out.append({"case": "client cancels a stream", "mode": "stream", "ok": "error" not in after and bool(after.get("content") or after.get("reasoning")), "ms": round((time.time() - t0) * 1000)})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("model"); ap.add_argument("--key-env"); ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--thinking", action="store_true", help="ask for reasoning_effort high on every request"); ap.add_argument("--json"); ap.add_argument("--raw", action="store_true")
    a = ap.parse_args()
    key = os.environ.get(a.key_env) if a.key_env else None
    rows = {"struct": [], "tools": []}; lat = []
    for rep in range(a.reps):
        for name, prompt, schema in STRUCT:
            body = {"model": a.model, "temperature": 0, "max_tokens": 1500, "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}, **({"reasoning_effort": "high"} if a.thinking else {})}
            res = {m: call(a.base, key, body, m == "stream") for m in ("body", "stream")}
            row = {"case": name}
            for m, r in res.items():
                lat.append(r["ms"])
                parsed = None
                if "error" not in r and r.get("content"):
                    try: parsed = json.loads(r["content"])
                    except Exception: pass
                ok = parsed is not None and validate(parsed, schema)
                same = parsed is not None and r.get("reasoning") is not None and (lambda x: x == parsed)(norm(r["reasoning"]))
                row[m] = {"channel": ok and not same, "valid": ok, "explicit_error": "error" in r, "in_reasoning": bool(r.get("reasoning")) and not r.get("content"), "finish": r.get("finish"), "ms": round(r["ms"])}
                if a.raw or not ok: row[m]["raw"] = {k: r.get(k) for k in ("content", "reasoning", "error")}
                row[m]["parsed"] = parsed
            row["parity"] = row["body"]["parsed"] == row["stream"]["parsed"] and row["body"]["valid"] == row["stream"]["valid"]
            rows["struct"].append(row)
        for name, prompt, tools, want in TOOLS:
            body = {"model": a.model, "temperature": 0, "max_tokens": 1500, "messages": [{"role": "user", "content": prompt + SUFFIX}],
                    "tools": tools, "parallel_tool_calls": True, **({"reasoning_effort": "high"} if a.thinking else {})}
            res = {m: call(a.base, key, body, m == "stream") for m in ("body", "stream")}
            row = {"case": name, "want": len(want)}
            schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
            for m, r in res.items():
                lat.append(r["ms"])
                calls = r.get("calls", [])
                got = [(c["name"], norm(c["args"])) for c in calls]
                matched = sum(1 for w in want if any(g[0] == w[0] and g[1] == w[1] for g in got))
                argsok = sum(1 for c in calls if c["name"] in schemas and norm(c["args"]) is not None and validate(norm(c["args"]), schemas[c["name"]]))
                ids = [c["id"] for c in calls]
                leaked = "<tool_call>" in ((r.get("content") or "") + (r.get("reasoning") or ""))
                row[m] = {"channel": bool(calls) and not leaked and r.get("finish") == "tool_calls", "calls": len(calls), "matched": matched, "args_valid": argsok, "ids": len(set(ids)) == len(ids) and all(ids),
                          "indexes": [c.get("index") for c in calls], "finish": r.get("finish"), "explicit_error": "error" in r, "ms": round(r["ms"])}
                if matched < len(want): row[m]["raw"] = {"calls": calls, "content": r.get("content"), "reasoning": (r.get("reasoning") or "")[:300], "error": r.get("error")}
            cont = None
            if res["body"].get("calls") and len(res["body"]["calls"]) >= 2:
                cs = res["body"]["calls"]
                msgs = body["messages"] + [{"role": "assistant", "content": None, "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"]}} for c in cs]}] \
                       + [{"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"result": "ok-%d" % i, "tool": c["name"]})} for i, c in reversed(list(enumerate(cs)))]
                cr = {m: call(a.base, key, dict(body, messages=msgs), m == "stream") for m in ("body", "stream")}
                cont = all("error" not in x and not x.get("calls") and bool((x.get("content") or "").strip()) for x in cr.values())
                for x in cr.values(): lat.append(x["ms"])
            row["continuation"] = cont
            key_of = lambda m: sorted((c["name"], json.dumps(norm(c["args"]), sort_keys=True)) for c in res[m].get("calls", []))
            row["parity"] = key_of("body") == key_of("stream")
            rows["tools"].append(row)
    out = {"label": a.base, "reps": a.reps}
    sv = [(m, r[m]) for r in rows["struct"] for m in ("body", "stream")]
    out["structured"] = {"cases": len(rows["struct"]) , **{m: {"schema_valid_pct": pct(sum(x["valid"] for mm, x in sv if mm == m), sum(1 for mm, _ in sv if mm == m)),
                         "channel_pct": pct(sum(x["channel"] for mm, x in sv if mm == m), sum(1 for mm, _ in sv if mm == m)),
                         "in_reasoning_pct": pct(sum(x["in_reasoning"] for mm, x in sv if mm == m), sum(1 for mm, _ in sv if mm == m)),
                         "explicit_error_pct": pct(sum(x["explicit_error"] for mm, x in sv if mm == m), sum(1 for mm, _ in sv if mm == m))} for m in ("body", "stream")},
                         "parity_pct": pct(sum(r["parity"] for r in rows["struct"]), len(rows["struct"]))}
    tv = [(m, r[m], r["want"]) for r in rows["tools"] for m in ("body", "stream")]
    def tsum(m):
        sel = [(x, w) for mm, x, w in tv if mm == m]
        want = sum(w for _, w in sel); calls = sum(x["calls"] for x, _ in sel)
        return {"recall_pct": pct(sum(x["matched"] for x, _ in sel), want), "args_valid_pct": pct(sum(x["args_valid"] for x, _ in sel), calls),
                "unique_id_pct": pct(sum(x["ids"] for x, _ in sel), len(sel)), "two_calls_pct": pct(sum(x["calls"] >= w for x, w in sel), len(sel)), "channel_pct": pct(sum(x["channel"] for x, _ in sel), len(sel))}
    out["tools"] = {"cases": len(rows["tools"]), "body": tsum("body"), "stream": tsum("stream"), "parity_pct": pct(sum(r["parity"] for r in rows["tools"]), len(rows["tools"])),
                    "continuation_pct": pct(sum(1 for r in rows["tools"] if r["continuation"]), sum(1 for r in rows["tools"] if r["continuation"] is not None))}
    lat.sort()
    out["latency_ms"] = {"p50": round(statistics.median(lat)), "p95": round(lat[int(0.95 * (len(lat) - 1))]), "n": len(lat)}
    out["rounds"] = {"ok_pct": None, "rows": None}
    rr = rounds(a.base, key, a.model)
    out["rounds"] = {"ok_pct": pct(sum(x["ok"] for x in rr), len(rr)), "rows": [{k: v for k, v in x.items() if k != "answer"} | ({"answer": x["answer"]} if not x["ok"] else {}) for x in rr]}
    out["failures"] = [dict(kind=k, **{kk: vv for kk, vv in r.items()}) for k in rows for r in rows[k]
                       if (k == "struct" and not (r["body"]["valid"] and r["stream"]["valid"] and r["parity"])) or (k == "tools" and not (r["body"]["matched"] == r["want"] and r["stream"]["matched"] == r["want"] and r["parity"]))]
    print(json.dumps(out, indent=1))
    if a.json: json.dump({"summary": out, "rows": rows}, open(a.json, "w"), indent=1)
if __name__ == "__main__":
    main()
