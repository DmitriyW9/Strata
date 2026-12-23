#!/usr/bin/env python3
"""Measure Strata decode + prefill tok/s over the OpenAI-compatible API.

decode: stream a long generation, time tokens AFTER the first (prompt is done by
then) -> tokens / decode_seconds.
prefill: stream a long prompt with max_tokens=1, time to the first token.
"""
import argparse, json, sys, time, urllib.request

def post(url, body, stream):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)

def one_decode(base, model, prompt, max_tokens, temperature=0.0):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}}
    r = post(base + "/v1/chat/completions", body, True)
    t0 = time.perf_counter()
    first = None
    ntok = 0
    usage = None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            d = ch.get("delta") or {}
            c = d.get("content") or d.get("reasoning_content")
            if c:
                now = time.perf_counter()
                if first is None:
                    first = now
                else:
                    ntok += 1
    t1 = time.perf_counter()
    # ntok counts tokens after the first; decode window = t1 - first
    decode_s = (t1 - first) if first else 0.0
    dtok = ntok
    if usage and usage.get("completion_tokens") and first:
        # prefer usage count minus the first token over the decode window
        dtok = usage["completion_tokens"] - 1
    d_rate = dtok / decode_s if decode_s > 0 else 0.0
    return {"decode_tok_s": round(d_rate, 2), "decode_tokens": dtok,
            "decode_s": round(decode_s, 2),
            "ttft_s": round(first - t0, 2) if first else None}

def one_prefill(base, model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    r = post(base + "/v1/chat/completions", body, True)
    first = None
    usage = None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    first = time.perf_counter()
                    break
        if first:
            break
    ttft = (first - t0) if first else 0.0
    ptok = usage.get("prompt_tokens") if usage else None
    if not ptok:
        ptok = max(1, len(prompt) // 4)   # rough fallback
    return {"prefill_tok_s": round(ptok / ttft, 1) if ttft > 0 else 0.0,
            "prompt_tokens": ptok, "ttft_s": round(ttft, 2)}

def one_combined(base, model, prompt, max_tokens, temperature=0.0):
    """One request with a LONG prompt: ttft = prefill over the real context, then
    decode measured from the first token onward (KV is full, streaming active)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    r = post(base + "/v1/chat/completions", body, True)
    first = None
    last = None
    ntok = 0
    usage = None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            d = ch.get("delta") or {}
            c = d.get("content") or d.get("reasoning_content")
            if c:
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                ntok += 1
    ttft = (first - t0) if first else 0.0
    decode_s = (last - first) if (first and last and last > first) else 0.0
    dtok = ntok - 1 if ntok > 1 else 0
    ptok = usage.get("prompt_tokens") if usage else None
    d_rate = dtok / decode_s if decode_s > 0 else 0.0
    p_rate = ptok / ttft if (ptok and ttft > 0) else 0.0
    return {"decode_tok_s": round(d_rate, 2), "prefill_tok_s": round(p_rate, 1),
            "prompt_tokens": ptok, "decode_tokens": dtok,
            "ttft_s": round(ttft, 2), "decode_s": round(decode_s, 2)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen3.8-flash-next-ud-q4_k_xl")
    ap.add_argument("--context", type=int, default=131072)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    # a prompt sized to fill ~80% of the requested context window
    filler = "Объясни устройство трансформерных моделей с разреженным вниманием. "
    reps = max(1, int(args.context * 0.8) // (len(filler) // 4))
    long_prompt = (filler * reps)

    # warmup (loads experts, JIT)
    one_combined(args.base, args.model, "Привет.", 8)

    dec, pre = [], []
    for i in range(args.reps):
        r = one_combined(args.base, args.model, long_prompt, args.max_tokens)
        dec.append(r["decode_tok_s"]); pre.append(r["prefill_tok_s"])
        print(f"[{args.label}] rep {i+1}: decode={r['decode_tok_s']} tok/s "
              f"(after {r['ttft_s']}s prefill, {r['prompt_tokens']} tok prompt), "
              f"prefill={r['prefill_tok_s']} tok/s", flush=True)
    def med(xs):
        xs = sorted(xs); n = len(xs)
        return xs[n//2] if n % 2 else round((xs[n//2-1]+xs[n//2])/2, 2)
    out = {"label": args.label, "context": args.context, "reps": args.reps,
           "decode_med": med(dec), "decode_all": dec,
           "prefill_med": med(pre), "prefill_all": pre}
    print("RESULT " + json.dumps(out))

if __name__ == "__main__":
    main()
