#!/usr/bin/env python
"""Compare two --dump-logits files of strata-ink2 ([positions][VOCAB] float32, same prompt).

  python -I dump_kl.py BASE.f32 TEST.f32 [--vocab 200058]

Prints whether the files are byte-identical, and otherwise per position: KL(base || test) of the softmax (mean, max),
the top-1 agreement and the largest absolute logit difference.  Reads 64 positions at a time (a 1100-token dump is 880 MB).
"""
import argparse, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('test')
    ap.add_argument('--vocab', type=int, default=200058)
    a = ap.parse_args()
    nb, nt = os.path.getsize(a.base), os.path.getsize(a.test)
    row = a.vocab * 4
    if nb != nt or nb % row:
        sys.exit(f'size mismatch: {nb} vs {nt} bytes (rows of {row})')
    n = nb // row
    same = True
    kl_sum = kl_max = dmax = 0.0
    top1 = 0
    with open(a.base, 'rb') as fb, open(a.test, 'rb') as ft:
        for p0 in range(0, n, 64):
            m = min(64, n - p0)
            bb, tb = fb.read(m * row), ft.read(m * row)
            if bb != tb:
                same = False
            x = np.frombuffer(bb, np.float32).reshape(m, a.vocab).astype(np.float64)
            y = np.frombuffer(tb, np.float32).reshape(m, a.vocab).astype(np.float64)
            dmax = max(dmax, float(np.abs(x - y).max()))
            lx = x - x.max(1, keepdims=True); lx -= np.log(np.exp(lx).sum(1, keepdims=True))
            ly = y - y.max(1, keepdims=True); ly -= np.log(np.exp(ly).sum(1, keepdims=True))
            kl = (np.exp(lx) * (lx - ly)).sum(1)
            kl_sum += float(kl.sum()); kl_max = max(kl_max, float(kl.max()))
            top1 += int((x.argmax(1) == y.argmax(1)).sum())
    print(f'positions {n}: byte-identical {"yes" if same else "no"}; mean KL {kl_sum / n:.3e}, max KL {kl_max:.3e}, '
          f'top-1 {100.0 * top1 / n:.2f}%, max |logit diff| {dmax:.3e}')


if __name__ == '__main__':
    main()
