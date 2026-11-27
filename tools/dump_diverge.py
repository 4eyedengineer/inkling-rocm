#!/usr/bin/env python
"""Where two --dump-logits files ([positions][VOCAB] float32) part: per position max |diff|, KL, argmax, non-finite count.

  python -I dump_diverge.py REF.f32 TEST.f32 [--vocab 200058]
"""
import argparse, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref'); ap.add_argument('test')
    ap.add_argument('--vocab', type=int, default=200058)
    a = ap.parse_args()
    n = os.path.getsize(a.ref) // (4 * a.vocab)
    x = np.fromfile(a.ref, np.float32).reshape(n, a.vocab).astype(np.float64)
    y = np.fromfile(a.test, np.float32).reshape(-1, a.vocab).astype(np.float64)
    first = None
    rows = []
    for t in range(n):
        d = np.abs(x[t] - y[t])
        nf = int((~np.isfinite(y[t])).sum())
        same = bool((x[t] == y[t]).all())
        if not same and first is None:
            first = t
        lx = x[t] - x[t].max(); lx -= np.log(np.exp(lx).sum())
        yy = np.where(np.isfinite(y[t]), y[t], -1e30)
        ly = yy - yy.max(); ly -= np.log(np.exp(ly).sum())
        kl = float((np.exp(lx) * (lx - ly)).sum())
        rows.append((t, same, float(np.nanmax(d)) if not same else 0.0, kl, int(x[t].argmax()), int(y[t].argmax()), nf))
    print(f'positions {n}; first differing position: {first}')
    for t, same, dm, kl, ax, ay, nf in rows:
        if first is not None and first - 2 <= t <= first + 8 or (t % 10 == 9 and not same):
            print(f'  pos {t:3d}: {"same" if same else "diff"} max|d| {dm:.3e} KL {kl:.3e} argmax {ax}/{ay} non-finite {nf}')
    nd = sum(1 for r in rows if not r[1])
    print(f'differing positions: {nd}; top-1 agreement {100.0 * sum(1 for r in rows if r[4] == r[5]) / n:.1f}%')


if __name__ == '__main__':
    main()
