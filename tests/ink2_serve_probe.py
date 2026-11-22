#!/usr/bin/env python
"""Serve-mode decode probe for the Strata Inkling engine: one prefill of a long prompt, then chained short requests (each prompt is the
previous prompt + its answer + a few new tokens, as in ink2_longctx.py), logging the engine's own timings per request.

  python -I ink2_serve_probe.py --ctx 262144 --base-tokens 261000 --requests 20 [--gen 14] [--extra 41] [--sleep 0]
         [--ids logs/ids_262000.txt] [--exe build-ink2/strata-ink2.exe] [--tag NAME] [--kv i8r] [--chunk 2048]

Engine stderr (with INK2_SERVE_STATS=1: expert bytes fetched, free VRAM per request) goes to logs/serve_probe_<tag>.err; the result table
and per-request wall-clock times (time.time(), for aligning with scripts/sample_gpu_mem.ps1) to logs/serve_probe_<tag>.json.
"""
import argparse, json, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ENV = os.path.join(ROOT, 'inkling-rocm', 'scripts', 'env_rocm.bat')


def read_ids(path):
    return [int(x) for x in re.findall(r'\d+', open(path).read())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, default=262144)
    ap.add_argument('--base-tokens', type=int, default=261000)
    ap.add_argument('--requests', type=int, default=20)
    ap.add_argument('--gen', type=int, default=14)
    ap.add_argument('--extra', type=int, default=41, help='new prompt tokens per request')
    ap.add_argument('--sleep', type=float, default=0.0, help='seconds between requests')
    ap.add_argument('--ids', default=os.path.join(ROOT, 'logs', 'ids_262000.txt'))
    ap.add_argument('--extra-ids', default=os.path.join(ROOT, 'logs', 'ids_16384.txt'))
    ap.add_argument('--exe', default=os.environ.get('INK2_EXE') or os.path.join(ROOT, 'build-ink2', 'strata-ink2.exe'))
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'inkling-q8kxl-official-layout'))
    ap.add_argument('--kv', default='i8r')
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--reserve', type=int, default=0)
    ap.add_argument('--tag', default='run')
    ap.add_argument('--hog-gib', type=float, default=0.0, help='WARNING: stress test, can crash the engine and exhaust RAM (docs 11.8); VRAM held by tests/vram_hog.cpp from request --hog-start to --hog-stop')
    ap.add_argument('--hog-start', type=int, default=5)
    ap.add_argument('--hog-stop', type=int, default=11)
    ap.add_argument('--audit-every', type=int, default=0)
    ap.add_argument('--tail-short', type=int, default=0, help='after the chained requests: two requests at this short context in the same engine process (a context-dependence check of a slow state)')
    a = ap.parse_args()
    base = read_ids(a.ids)[:a.base_tokens]
    extra_src = read_ids(a.extra_ids)
    assert len(base) == a.base_tokens, (len(base), a.base_tokens)
    env = dict(os.environ, INK2_SERVE_STATS='1')
    if a.audit_every:
        env['INK2_SERVE_AUDIT_EVERY'] = str(a.audit_every)
    errf = open(os.path.join(ROOT, 'logs', f'serve_probe_{a.tag}.err'), 'w')
    cmd = (f'call "{ENV}" >nul && "{a.exe}" --serve --model "{a.model}" --ctx {a.ctx} --chunk {a.chunk} --tc 1 --kv {a.kv} '
           f'--vram-reserve-mib {a.reserve}')
    p = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, bufsize=1, env=env)
    line = p.stdout.readline()
    while line and not line.startswith('READY'):
        line = p.stdout.readline()
    if not line:
        sys.exit('engine failed to start')
    print('engine ready', line.strip(), flush=True)

    def gen_request(ids):
        w0 = time.time()
        p.stdin.write(f"GEN {a.gen} temperature=0 {','.join(map(str, ids))}\n"); p.stdin.flush()
        toks, done = [], None
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine exited')
            if line.startswith('T '):
                toks.append(int(line.split()[1]))
            elif line.startswith('DONE'):
                f = line.split()
                done = {'generated': int(f[1]), 'prompt': int(f[2]), 'prefill_ms': float(f[3]), 'decode_ms': float(f[4]), 'finish': f[5]}
                break
            elif line.startswith('ERR'):
                raise RuntimeError(line.strip())
        return toks, done, w0, time.time()

    hog_exe = os.path.join(ROOT, 'build-card-bench', 'vram_hog.exe')
    hog_stop = os.path.join(ROOT, 'logs', 'hog.stop')
    hog = None
    rows, prompt, k = [], list(base), 0
    for i in range(a.requests + 1):
        if a.hog_gib > 0 and i == a.hog_start and hog is None:
            if os.path.exists(hog_stop):
                os.remove(hog_stop)
            hog = subprocess.Popen(f'call "{ENV}" >nul && "{hog_exe}" {a.hog_gib} "{hog_stop}"', shell=True, stdout=subprocess.PIPE, text=True, bufsize=1)
            print('hog:', hog.stdout.readline().strip(), flush=True)
            time.sleep(3)
        if hog is not None and i == a.hog_stop:
            open(hog_stop, 'w').close()
            hog.wait(timeout=60)
            print('hog released', flush=True)
            hog = None
            time.sleep(3)
        toks, done, w0, w1 = gen_request(prompt)
        done.update({'i': i, 'wall_start': w0, 'wall_end': w1, 'hog': hog is not None})
        rows.append(done)
        print(f"req {i:2d}: prompt {done['prompt']:7d} prefill {done['prefill_ms']:9.0f} ms  decode {done['decode_ms']:6.0f} ms for {done['generated']} tokens "
              f"({done['decode_ms'] / max(done['generated'], 1):5.1f} ms/token){'  [hog]' if hog is not None else ''}", flush=True)
        prompt = prompt + toks + extra_src[k:k + a.extra]
        k = (k + a.extra) % max(1, len(extra_src) - a.extra)
        if a.sleep > 0:
            time.sleep(a.sleep)
    if hog is not None:
        open(hog_stop, 'w').close(); hog.wait(timeout=60)
    if a.tail_short > 0:   # same process, short context: a fresh prefill of the first --tail-short tokens, then one chained request
        prompt = list(base[:a.tail_short])
        for j in range(2):
            toks, done, w0, w1 = gen_request(prompt)
            done.update({'i': f'tail{j}', 'wall_start': w0, 'wall_end': w1, 'hog': False})
            rows.append(done)
            print(f"tail {j}: prompt {done['prompt']:7d} prefill {done['prefill_ms']:9.0f} ms  decode {done['decode_ms']:6.0f} ms for {done['generated']} tokens "
                  f"({done['decode_ms'] / max(done['generated'], 1):5.1f} ms/token)", flush=True)
            prompt = prompt + toks + extra_src[:a.extra]
    p.stdin.write('QUIT\n'); p.stdin.flush()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    json.dump({'args': vars(a), 'requests': rows}, open(os.path.join(ROOT, 'logs', f'serve_probe_{a.tag}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
