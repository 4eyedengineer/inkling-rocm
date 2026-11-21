#!/usr/bin/env python
"""Long-context retrieval test for the Strata Inkling engine (strata-ink2 --serve), exact-match scored.

  python -I ink2_longctx.py --ctx 131072 --positions 1024,32768,65536,end --multihop --out results/longctx_128k.json
        [--chunk 2048] [--kv i8r] [--reserve 0] [--exe build-ink2/strata-ink2.exe] [--seed 1234]

* The haystack is deterministic filler plus unique planted facts; it is tokenized with llama-tokenize (test tooling
  only, the engine never links llama.cpp) and sized to exactly --ctx - output budget tokens.
* One engine process prefills the haystack once; questions are chained (each prompt extends the previous prompt + its
  answer), so the engine's prefix reuse means only the new question tokens are prefilled.
* Every request records the engine's own prompt-token count and prefill progress; correctness is exact match of the
  decoded answer.  Nothing here trusts the --ctx argument.
"""
import argparse, json, os, random, re, struct, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GGUF = os.path.join(ROOT, 'models', 'Inkling-2-Mini-UD-Q8_K_XL.gguf')
ENV = os.path.join(ROOT, 'inkling-rocm', 'scripts', 'env_rocm.bat')
TOKENIZE = os.path.join(ROOT, 'build-hip', 'bin', 'llama-tokenize.exe')

WORDS = ("amber basil cedar dune ember fjord glade harbor iris jade kelp lumen marsh nectar onyx pine quartz reef "
         "sable tundra umber vale willow xenon yarrow zephyr alder birch cobalt delta eagle flint garnet hazel indigo "
         "juniper kestrel lantern meadow nimbus orchid pebble quill raven summit thistle uplift violet wren").split()
VERBS = "records notes logs measures tracks stores reviews archives lists reports".split()


# ---- tokenizer helpers (reference tokenizer for test data, GGUF vocabulary for decoding) -------------------------------
def tokenize(text):
    path = os.path.join(os.environ.get('TEMP', '.'), f'ink2_tok_{os.getpid()}.txt')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    cmd = f'call "{ENV}" >nul && "{TOKENIZE}" -m "{GGUF}" -f "{path}" --ids --no-bos --no-parse-special --log-disable'
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
    os.remove(path)
    m = re.search(r'\[([\d,\s]*)\]', out)
    return [int(x) for x in re.findall(r'\d+', m.group(1))] if m else []


def load_vocab():
    """token strings from the GGUF header (byte-level BPE: each char of a token string stands for one byte)"""
    with open(GGUF, 'rb') as f:
        buf = f.read(64 * 1024 * 1024)
    o = [4]

    def rd(fmt):
        v = struct.unpack_from('<' + fmt, buf, o[0]); o[0] += struct.calcsize('<' + fmt); return v[0]

    def rstr():
        n = rd('Q'); s = buf[o[0]:o[0] + n]; o[0] += n; return s

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t == 8: rstr(); return
        if t == 9:
            et, n = rd('I'), rd('Q')
            for _ in range(n): skip(et)
            return
        o[0] += sizes[t]
    rd('I'); nt, nkv = rd('Q'), rd('Q')
    for _ in range(nkv):
        k = rstr().decode()
        t = rd('I')
        if k == 'tokenizer.ggml.tokens':
            et, n = rd('I'), rd('Q')
            return [rstr().decode('utf-8', 'replace') for _ in range(n)]
        skip(t)
    raise SystemExit('no tokens in GGUF')


def byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def detok(ids, vocab, bd):
    raw = bytearray()
    for i in ids:
        if 0 <= i < len(vocab):
            raw += bytes(bd.get(ch, ord('?')) for ch in vocab[i])
    return raw.decode('utf-8', 'replace')


# ---- haystack ------------------------------------------------------------------------------------------------------------
class Filler:
    def __init__(self, seed):
        self.r = random.Random(seed); self.i = 0

    def paragraph(self):
        r = self.r; self.i += 1
        s = []
        for _ in range(r.randint(3, 6)):
            a, b, c = (r.choice(WORDS) for _ in range(3))
            s.append(f"The {a} ledger {r.choice(VERBS)} the {b} shipment for station {r.randint(100, 9999)} and the {c} inspector signs entry {r.randint(10**5, 10**6 - 1)}.")
        return f"[note {self.i}] " + " ".join(s) + "\n"


def make_code(r):
    return "".join(r.choice("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(10))


def build(args):
    r = random.Random(args.seed)
    filler = Filler(args.seed + 1)
    n_q = len(args.positions.split(',')) + (1 if args.multihop else 0)
    target = args.ctx - (96 + 64 * n_q)                        # questions + chained answers must fit inside the context
    positions = [p if p == 'end' else int(p) for p in args.positions.split(',')]
    facts = []
    for p in positions:
        if p != 'end' and int(p) > target - 400:
            continue
        v = f"{r.choice(WORDS)}-{r.randint(100, 999)}"
        facts.append({'pos': p, 'vault': v, 'code': make_code(r)})
    hop = None
    if args.multihop:
        hop = {'vault': f"{r.choice(WORDS)}-{r.randint(1000, 9999)}", 'keeper': f"{r.choice(WORDS).capitalize()} {r.choice(WORDS).capitalize()}",
               'number': str(r.randint(10**6, 10**7 - 1))}
    sample = [Filler(args.seed + 9).paragraph() for _ in range(1)]
    fl_s = Filler(args.seed + 9)
    sample = [fl_s.paragraph() for _ in range(200)]
    per_par = len(tokenize("".join(sample))) / 200.0

    def make(per_par, n_par):
        fl = Filler(args.seed + 1)                             # the same filler stream on every pass
        inserts = []                                           # (paragraph index, text)
        for f in facts:
            tp = target - 100 if f['pos'] == 'end' else int(f['pos'])
            inserts.append((int(tp / per_par), f"IMPORTANT FACT: the access code of vault {f['vault']} is {f['code']}.\n"))
        if hop:
            inserts.append((int(target * 0.25 / per_par), f"IMPORTANT FACT: the keeper of vault {hop['vault']} is {hop['keeper']}.\n"))
            inserts.append((int(target * 0.75 / per_par), f"IMPORTANT FACT: the lucky number of {hop['keeper']} is {hop['number']}.\n"))
        inserts.sort()
        parts, k = [], 0
        for i in range(n_par):
            while k < len(inserts) and inserts[k][0] <= i:
                parts.append(inserts[k][1]); k += 1
            parts.append(fl.paragraph())
        for rest in inserts[k:]:
            parts.append(rest[1])
        return "".join(parts), len(inserts)

    for it in range(4):                                        # calibrate tokens per paragraph on the real text
        n_par = int(target / per_par) + 24
        text, n_ins = make(per_par, n_par)
        ids = tokenize(text)
        real = (len(ids) - 40 * n_ins) / n_par
        print(f'  calibration {it}: {len(ids):,} tokens for {n_par:,} paragraphs ({real:.2f}/paragraph)', flush=True)
        positions_ok = True
        for f in facts:
            needle = f"IMPORTANT FACT: the access code of vault {f['vault']} is {f['code']}.\n"
            f['token_pos'] = len(tokenize(text[:text.index(needle)]))
            positions_ok &= f['token_pos'] < target - 40
        if len(ids) >= target + 8 and positions_ok and abs(real - per_par) / per_par < 0.02:
            break
        per_par = real
    ids = ids[:target]
    return ids, facts, hop, per_par


# ---- engine driver ------------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, args):
        extra = f'--kv-host-slots {args.host_slots}' if args.host_slots else ''
        cmd = (f'call "{ENV}" >nul && "{args.exe}" --serve --model "{args.model}" --ctx {args.ctx} --chunk {args.chunk} --tc 1 '
               f'--kv {args.kv} --vram-reserve-mib {args.reserve} {extra}')
        self.log = open(args.engine_log, 'w')
        self.p = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        line = self.p.stdout.readline()
        while line and not line.startswith('READY'):
            line = self.p.stdout.readline()
        if not line:
            raise SystemExit('engine did not start, see ' + args.engine_log)
        print('engine:', line.strip(), flush=True)

    def gen(self, ids, max_new, progress_every=64):
        self.p.stdin.write(f"GEN {max_new} temperature=0 {','.join(map(str, ids))}\n"); self.p.stdin.flush()
        out, last_pp = [], None
        t0 = time.time(); n_pp = 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise SystemExit('engine exited')
            if line.startswith('PP '):
                f = line.split(); last_pp = (int(f[1]), int(f[2]), float(f[3]), float(f[4])); n_pp += 1
                if n_pp % progress_every == 0:
                    print(f'  prefill {last_pp[0]:,}/{last_pp[1]:,} tokens  {last_pp[3]:.0f} tok/s (running avg)  {last_pp[2] / 1000:.0f}s', flush=True)
            elif line.startswith('T '):
                out.append(int(line.split()[1]))
            elif line.startswith('DONE'):
                f = line.split()
                return out, {'generated': int(f[1]), 'prompt_tokens': int(f[2]), 'prefill_ms': float(f[3]), 'decode_ms': float(f[4]), 'finish': f[5]}
            elif line.startswith('ERR'):
                raise SystemExit(line)

    def close(self):
        try:
            self.p.stdin.write('QUIT\n'); self.p.stdin.flush(); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, required=True)
    ap.add_argument('--positions', default='1024,end')
    ap.add_argument('--multihop', action='store_true')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--kv', default='i8r')
    ap.add_argument('--reserve', type=int, default=0)
    ap.add_argument('--host-slots', type=int, default=0)
    ap.add_argument('--exe', default=os.path.join(ROOT, 'build-ink2', 'strata-ink2.exe'))
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'inkling-q8kxl-official-layout'))
    ap.add_argument('--engine-log', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    args.engine_log = args.engine_log or os.path.join(ROOT, 'logs', f'engine_longctx_{args.ctx}.log')
    t0 = time.time()
    print(f'building a {args.ctx:,}-token haystack ...', flush=True)
    hay, facts, hop, per_par = build(args)
    print(f'haystack: {len(hay):,} tokens ({time.time() - t0:.0f}s); facts at token positions {[f["token_pos"] for f in facts]}', flush=True)
    vocab, bd = load_vocab(), byte_decoder()
    eng = Engine(args)
    results = {'ctx': args.ctx, 'haystack_tokens': len(hay), 'kv': args.kv, 'chunk': args.chunk, 'tests': []}
    prompt = list(hay)
    qs = [(f"What is the access code of vault {f['vault']}?", f['code'], 'needle', f['token_pos']) for f in facts]
    if hop:
        qs.append((f"What is the lucky number of the keeper of vault {hop['vault']}?", hop['number'], 'multihop', None))
    for question, expected, kind, tpos in qs:
        q_ids = tokenize(f"\n\nQuestion: {question}\nAnswer with the exact value only.\nAnswer:")
        prompt = prompt + q_ids
        t1 = time.time()
        gen, info = eng.gen(prompt, 14)
        ans = detok(gen, vocab, bd).strip()
        ok = expected in ans
        rec = {'kind': kind, 'token_pos': tpos, 'expected': expected, 'answer': ans, 'ok': ok, 'engine': info, 'seconds': round(time.time() - t1, 1)}
        results['tests'].append(rec)
        print(f"{kind}@{tpos}: {'PASS' if ok else 'FAIL'} expected={expected} got={ans!r} prompt_tokens={info['prompt_tokens']:,} "
              f"prefill={info['prefill_ms'] / 1000:.0f}s decode={info['decode_ms']:.0f}ms", flush=True)
        prompt = prompt + gen                                # chain: the next prompt extends this one, so the prefix is reused
    eng.close()
    n_ok = sum(t['ok'] for t in results['tests'])
    results['passed'], results['total'], results['wall_seconds'] = n_ok, len(results['tests']), round(time.time() - t0)
    print(f'{n_ok}/{len(results["tests"])} passed in {results["wall_seconds"]}s')
    if args.out:
        json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
