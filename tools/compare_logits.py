#!/usr/bin/env python
"""Compare per-position logits of the Strata Inkling engine with a llama.cpp `llama-perplexity --kl-divergence-base` file.

  # 1. cut chunk C out of the reference file as an engine prompt
  python -I compare_logits.py tokens BASE.bin 0 chunk0.txt
  # 2. run:  strata-ink2 --model DIR --tokens-file chunk0.txt --n 0 --chunk 512 --dump-logits chunk0.f32
  # 3. compare (positions n_ctx/2 .. n_ctx-2, the ones the reference stored)
  python -I compare_logits.py compare BASE.bin 0 chunk0.f32 [--vocab 200058] [--stride 201024]

Reports mean KL(reference || engine), top-1 agreement and both cross-entropies, using the same quantised reference
distribution (and the same -16 logit floor) as llama-perplexity's own KL statistics, so the numbers are comparable with
the HIP-vs-CPU figures in results/.
"""
import argparse, struct, sys
import numpy as np


def read_header(f):
    assert f.read(8) == b'_logits_'
    n_ctx, n_vocab, n_chunk = struct.unpack('<iii', f.read(12))
    toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx)
    return n_ctx, n_vocab, n_chunk, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['tokens', 'compare'])
    ap.add_argument('base')
    ap.add_argument('chunk', type=int)
    ap.add_argument('out')
    ap.add_argument('--vocab', type=int, default=None, help='logits per row used from the engine dump (default: the base vocab)')
    ap.add_argument('--stride', type=int, default=None, help='floats per row in the engine dump (default: --vocab)')
    a = ap.parse_args()
    with open(a.base, 'rb') as f:
        n_ctx, n_vocab, n_chunk, toks = read_header(f)
        if a.mode == 'tokens':
            open(a.out, 'w').write(' '.join(str(int(t)) for t in toks[a.chunk]) + '\n')
            print(f'chunk {a.chunk}: {n_ctx} tokens -> {a.out}')
            return
        first = n_ctx // 2
        n_tok = n_ctx - 1 - first
        nv = 2 * ((n_vocab + 1) // 2) + 4
        f.seek(len(b'_logits_') + 12 + 4 * n_ctx * n_chunk + a.chunk * n_tok * nv * 2)
        raw = np.frombuffer(f.read(n_tok * nv * 2), dtype=np.uint16).reshape(n_tok, nv)
    vocab = a.vocab or n_vocab
    stride = a.stride or vocab
    eng = np.fromfile(a.out, dtype=np.float32)
    rows = eng.size // stride
    eng = eng.reshape(rows, stride)[:, :vocab].astype(np.float64)
    print(f'engine dump: {rows} rows x {stride}; reference: {n_tok} tokens x {n_vocab}')
    kl, agree, nll_e, nll_b = [], 0, 0.0, 0.0
    toks_c = toks[a.chunk]
    for j in range(n_tok):
        i = first + j                                            # position whose logits predict toks[i + 1]
        hdr = raw[j, :4].copy().view(np.float32)
        scale, minlp = float(hdr[0]), float(hdr[1])
        base_lp = scale * raw[j, 4:4 + n_vocab].astype(np.float64) + minlp
        e = eng[i, :n_vocab]
        e_lp = e - (e.max() + np.log(np.exp(e - e.max()).sum()))
        p = np.exp(base_lp)
        keep = base_lp > -16.0                                   # llama-perplexity only sums entries above this floor
        kl.append(float((p[keep] * (base_lp[keep] - e_lp[keep])).sum()))
        agree += int(np.argmax(base_lp) == np.argmax(e_lp))
        t = int(toks_c[i + 1])
        nll_e -= e_lp[t]
        nll_b -= base_lp[t]
    kl = np.array(kl)
    print(f'positions compared      : {n_tok}')
    print(f'mean KL(ref || engine)  : {kl.mean():.6f}   median {np.median(kl):.6f}   99% {np.percentile(kl, 99):.5f}   max {kl.max():.5f}')
    print(f'top-1 agreement         : {100.0 * agree / n_tok:.2f} %')
    print(f'cross-entropy ref/engine: {nll_b / n_tok:.5f} / {nll_e / n_tok:.5f}   (PPL {np.exp(nll_b / n_tok):.4f} / {np.exp(nll_e / n_tok):.4f})')


if __name__ == '__main__':
    main()
