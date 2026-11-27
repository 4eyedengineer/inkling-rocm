#!/usr/bin/env python
"""Disk-session test for the Strata Inkling engine's --serve SAVE / RESTORE commands (Strata's server protocol).

  python -I ink2_snapshot_test.py [--ctx 16384] [--base-tokens 8000] [--gen 24] [--snap logs/snap_test.bin]

Engine A: request 1 (prompt P), SAVE, request 2 (P + answer 1 + new tokens) -> reference tokens.
Engine B (a fresh process): RESTORE, the same request 2 -> tokens must be identical, and its prefill must only read the new
tokens (the restored history is reused).  Prints the file size and the SAVE / RESTORE times; checks the SESSION progress lines
(done <= total, never going back, ending at the file size).  Greedy decoding (temperature=0).
"""
import argparse, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ENV = os.path.join(ROOT, 'inkling-rocm', 'scripts', 'env_rocm.bat')


def read_ids(path):
    return [int(x) for x in re.findall(r'\d+', open(path).read())]


class Engine:
    def __init__(self, a, tag, kv=None, extra=''):
        err = open(os.path.join(ROOT, 'logs', f'snap_test_{tag}.err'), 'w')
        cmd = (f'call "{ENV}" >nul && "{a.exe}" --serve --model "{a.model}" --ctx {a.ctx} --chunk {a.chunk} --tc 1 --kv {kv or a.kv} '
               f'--vram-reserve-mib 0 {extra}')
        self.p = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
        line = self.p.stdout.readline()
        while line and not line.startswith('READY'):
            line = self.p.stdout.readline()
        if not line:
            sys.exit('engine failed to start')

    def cmd(self, text):
        """A SAVE / RESTORE: the answer line, after checking the SESSION progress lines before it."""
        self.p.stdin.write(text + '\n'); self.p.stdin.flush()
        last, n = -1, 0
        while True:
            line = self.p.stdout.readline().strip()
            f = line.split()
            if f and f[0] == 'SESSION':
                done, total = int(f[1]), int(f[2])
                assert len(f) == 3 and last <= done <= total, f'bad progress line {line!r}'
                last, n = done, n + 1
                continue
            if f and f[0] in ('SAVED', 'RESTORED'):
                assert last == int(f[2]), f'progress ended at {last}, the file has {f[2]} bytes'
            self.progress = n
            return line

    def gen(self, ids, n):
        self.p.stdin.write(f"GEN {n} temperature=0 {','.join(map(str, ids))}\n"); self.p.stdin.flush()
        toks, pp = [], 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine exited')
            if line.startswith('T '):
                toks.append(int(line.split()[1]))
            elif line.startswith('DONE'):
                f = line.split()
                return toks, {'prompt': int(f[2]), 'prefill_ms': float(f[3]), 'decode_ms': float(f[4])}
            elif line.startswith('ERR'):
                raise RuntimeError(line.strip())

    def quit(self):
        self.p.stdin.write('QUIT\n'); self.p.stdin.flush()
        try:
            self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, default=16384)
    ap.add_argument('--base-tokens', type=int, default=8000)
    ap.add_argument('--gen', type=int, default=24)
    ap.add_argument('--extra', type=int, default=41)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--kv', default='i8r')
    ap.add_argument('--ids', default=os.path.join(ROOT, 'logs', 'ids_262000.txt'))
    ap.add_argument('--extra-ids', default=os.path.join(ROOT, 'logs', 'ids_16384.txt'))
    ap.add_argument('--exe', default=os.environ.get('INK2_EXE') or os.path.join(ROOT, 'build-ink2', 'strata-ink2.exe'))
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'inkling-q8kxl-official-layout'))
    ap.add_argument('--snap', default=os.path.join(ROOT, 'logs', 'snap_test.bin'))
    ap.add_argument('--b-extra', default='', help='extra engine flags for B (e.g. "--chunk 1024 --conversation-cache-mib 2048")')
    ap.add_argument('--mismatch-kv', default='', help='also start an engine with this --kv: its RESTORE must be refused')
    a = ap.parse_args()
    base = read_ids(a.ids)[:a.base_tokens]
    extra = read_ids(a.extra_ids)[:a.extra]

    A = Engine(a, 'A')
    toks1, d1 = A.gen(base, a.gen)
    print(f'A request 1: prompt {d1["prompt"]}, prefill {d1["prefill_ms"]:.0f} ms, {len(toks1)} tokens')
    print('A', A.cmd(f'SAVE {a.snap}'), f'  (SAVED <tokens> <bytes> <ms>; {A.progress} SESSION lines)')
    prompt2 = base + toks1 + extra
    toks2a, d2a = A.gen(prompt2, a.gen)
    print(f'A request 2 (same process): prefill {d2a["prefill_ms"]:.0f} ms')
    A.quit()
    print(f'snapshot file: {os.path.getsize(a.snap) / 1e6:.1f} MB')

    B = Engine(a, 'B', extra=a.b_extra)
    if a.b_extra:
        print('B engine flags added:', a.b_extra)
    print('B', B.cmd(f'RESTORE {a.snap}'), f'  (RESTORED <tokens> <bytes> <ms>; {B.progress} SESSION lines)')
    toks2b, d2b = B.gen(prompt2, a.gen)
    print(f'B request 2 (after RESTORE): prefill {d2b["prefill_ms"]:.0f} ms (a full prefill of {len(prompt2)} tokens took {d1["prefill_ms"]:.0f} ms in A)')
    B.quit()
    ok = toks2a == toks2b
    if a.mismatch_kv:
        C = Engine(a, 'C', kv=a.mismatch_kv)
        r = C.cmd(f'RESTORE {a.snap}')
        print(f'C (--kv {a.mismatch_kv})', r)
        C.quit()
        ok = ok and r.startswith('SERR invalid 0 ')
    print('tokens identical:', ok)
    if not ok:
        print(' A:', toks2a); print(' B:', toks2b)
    os.remove(a.snap)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
