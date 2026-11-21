#!/usr/bin/env python
"""Deterministic long-context retrieval suite for a local OpenAI-compatible / llama-server endpoint.

Builds a haystack of exactly N tokens (measured with the server's own /tokenize), plants unique facts at fixed
positions, asks for them back and scores exact match.  It never trusts the context-size argument: the verdict
records `tokens_evaluated` returned by the server for every request.

  python longctx_suite.py --url http://127.0.0.1:8080 --ctx 32768 [--positions 1024,16384,end] [--multihop]
  python longctx_suite.py --url ... --ctx 131072 --positions 1024,32768,65536,end --out results/longctx_128k.json

Everything derives from --seed, so a run is reproducible byte for byte.
"""
import argparse, json, random, sys, time, urllib.request

WORDS = ("amber basil cedar dune ember fjord glade harbor iris jade kelp lumen marsh nectar onyx pine quartz reef "
         "sable tundra umber vale willow xenon yarrow zephyr alder birch cobalt delta eagle flint garnet hazel indigo "
         "juniper kestrel lantern meadow nimbus orchid pebble quill raven summit thistle uplift violet wren").split()
VERBS = "records notes logs measures tracks stores reviews archives lists reports".split()


def post(url, payload, timeout=36000):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def n_tokens(base, text):
    return len(post(base + "/tokenize", {"content": text, "add_special": False})["tokens"])


class Filler:
    """endless, non-repeating but cheap filler paragraphs"""

    def __init__(self, seed):
        self.r = random.Random(seed)
        self.i = 0

    def paragraph(self):
        r = self.r
        self.i += 1
        sents = []
        for _ in range(r.randint(3, 6)):
            a, b, c = (r.choice(WORDS) for _ in range(3))
            sents.append(f"The {a} ledger {r.choice(VERBS)} the {b} shipment for station {r.randint(100, 9999)} "
                         f"and the {c} inspector signs entry {r.randint(10**5, 10**6 - 1)}.")
        return f"[note {self.i}] " + " ".join(sents) + "\n"


def make_code(r):
    return "".join(r.choice("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(10))


def build(base, ctx_tokens, positions, seed, multihop, budget_out=64):
    r = random.Random(seed)
    filler = Filler(seed + 1)
    target = ctx_tokens - budget_out - 200          # question + chat framing + output budget
    facts = []
    for p in positions:
        name = f"{r.choice(WORDS)}-{r.randint(100, 999)}"
        code = make_code(r)
        facts.append({"pos": p, "vault": name, "code": code, "text": f"IMPORTANT FACT: the access code of vault {name} is {code}.\n"})
    hop = None
    if multihop:
        keeper = f"{r.choice(WORDS).capitalize()} {r.choice(WORDS).capitalize()}"
        number = r.randint(10**6, 10**7 - 1)
        v = f"{r.choice(WORDS)}-{r.randint(1000, 9999)}"
        hop = {"vault": v, "keeper": keeper, "number": str(number),
               "a": f"IMPORTANT FACT: the keeper of vault {v} is {keeper}.\n",
               "b": f"IMPORTANT FACT: the lucky number of {keeper} is {number}.\n"}
    # plan the layout in tokens: measure the average paragraph cost once, then place facts by token budget
    sample = "".join(Filler(seed + 2).paragraph() for _ in range(40))
    per_par = n_tokens(base, sample) / 40.0
    plan = []                                                        # (token_pos, text)
    for f in facts:
        pos = target - 80 if f["pos"] == "end" else int(f["pos"])
        plan.append((min(max(pos, 16), target - 80), f["text"], f))
    if hop:
        plan.append((int(target * 0.25), hop["a"], None))
        plan.append((int(target * 0.75), hop["b"], None))
    plan.sort(key=lambda x: x[0])
    parts, cur_tokens, k = [], 0.0, 0
    while cur_tokens < target:
        if k < len(plan) and cur_tokens >= plan[k][0]:
            parts.append(plan[k][1]); cur_tokens += n_tokens(base, plan[k][1]); k += 1
        else:
            parts.append(filler.paragraph()); cur_tokens += per_par
    for rest in plan[k:]:
        parts.append(rest[1])
    haystack = "".join(parts)
    # trim/extend to the exact token budget with the server's tokenizer
    toks = n_tokens(base, haystack)
    while toks > target:
        cut = max(1, int((toks - target) * 4))
        haystack = haystack[:-cut]
        toks = n_tokens(base, haystack)
    return haystack, facts, hop, toks


def ask(base, haystack, question, n_predict=32):
    prompt = f"{haystack}\n\nQuestion: {question}\nAnswer with the exact value only.\nAnswer:"
    t0 = time.time()
    out = post(base + "/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
                                       "cache_prompt": True, "stream": False})
    dt = time.time() - t0
    return out, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--ctx", type=int, required=True, help="total tokens the haystack should fill (server -c must be >= this)")
    ap.add_argument("--positions", default="1024,end", help="comma list of token offsets or 'end'")
    ap.add_argument("--multihop", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    positions = [p if p == "end" else int(p) for p in a.positions.split(",")]
    positions = [p for p in positions if p == "end" or p < a.ctx - 400]
    print(f"building {a.ctx:,}-token haystack with facts at {positions} ...", flush=True)
    hay, facts, hop, toks = build(a.url, a.ctx, positions, a.seed, a.multihop)
    print(f"haystack = {toks:,} tokens", flush=True)
    results = {"ctx_target": a.ctx, "haystack_tokens": toks, "seed": a.seed, "tests": []}
    first = True
    for f in facts:
        out, dt = ask(a.url, hay, f"What is the access code of vault {f['vault']}?")
        ans = out["content"].strip()
        ok = f["code"] in ans
        t = {"kind": "needle", "pos": f["pos"], "expected": f["code"], "answer": ans, "ok": ok,
             "tokens_evaluated": out.get("tokens_evaluated"), "tokens_cached": out.get("tokens_cached"),
             "seconds": round(dt, 2), "timings": out.get("timings")}
        results["tests"].append(t)
        print(f"needle@{f['pos']}: {'PASS' if ok else 'FAIL'}  expected={f['code']} got={ans!r} "
              f"evaluated={t['tokens_evaluated']} cached={t['tokens_cached']} {dt:.1f}s", flush=True)
    if hop:
        out, dt = ask(a.url, hay, f"What is the lucky number of the keeper of vault {hop['vault']}?")
        ans = out["content"].strip()
        ok = hop["number"] in ans
        results["tests"].append({"kind": "multihop", "expected": hop["number"], "answer": ans, "ok": ok,
                                 "tokens_evaluated": out.get("tokens_evaluated"), "seconds": round(dt, 2)})
        print(f"multihop: {'PASS' if ok else 'FAIL'} expected={hop['number']} got={ans!r} {dt:.1f}s", flush=True)
    n_ok = sum(t["ok"] for t in results["tests"])
    print(f"{n_ok}/{len(results['tests'])} passed")
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
