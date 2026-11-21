#!/usr/bin/env python
"""Diff two llama-eval-callback logs (e.g. CPU vs HIP) node by node and report where they first diverge.

  python -I diff_evalcb.py cpu.log hip.log [--tol 5e-3] [--only l_out,attn_out,ffn_out]

Each node block is "common_debug_cb_eval: <name> = (type) OP(...) = {dims}" ... "sum = <float>"; nodes are matched by
occurrence order of the same name, so repeated graphs in one log stay aligned.
"""
import re, sys, argparse, collections

HDR = re.compile(r'common_debug_cb_eval:\s+(\S+)(?: \(reshaped\)| \(permuted\)| \(transposed\)| \(view\)| \(copy\))?\s+= \((\w+)\)\s+(\w+)\(.*\{([\d, ]+)\}$')
SUM = re.compile(r'^\s+sum = ([-\d.eE+naninf]+)')


def parse(path):
    nodes = []          # (name, op, dims, sum) in order
    cur = None
    with open(path, errors='replace') as f:
        for line in f:
            if line.startswith('common_debug_cb_eval:'):
                m = HDR.match(line.rstrip('\n'))
                if m and '(reshaped)' not in line and '(permuted)' not in line and '(transposed)' not in line:
                    cur = [m.group(1), m.group(3), m.group(4).strip(), None]
                    nodes.append(cur)
                else:
                    cur = None
            elif cur is not None:
                m = SUM.match(line)
                if m:
                    try:
                        cur[3] = float(m.group(1))
                    except ValueError:
                        cur[3] = float('nan')
                    cur = None
    return nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--tol', type=float, default=5e-3)
    ap.add_argument('--only', default='')
    ap.add_argument('--limit', type=int, default=40)
    a = ap.parse_args()
    na, nb = parse(a.a), parse(a.b)
    print(f'{a.a}: {len(na)} nodes; {a.b}: {len(nb)} nodes')
    seen_a, seen_b = collections.defaultdict(list), collections.defaultdict(list)
    for n in na: seen_a[n[0]].append(n)
    for n in nb: seen_b[n[0]].append(n)
    only = [s for s in a.only.split(',') if s]
    rows = []
    for idx, n in enumerate(na):
        name = n[0]
        k = sum(1 for x in na[:idx] if x[0] == name)
        if k >= len(seen_b.get(name, [])):
            continue
        m = seen_b[name][k]
        if n[3] is None or m[3] is None:
            continue
        denom = max(abs(n[3]), abs(m[3]), 1e-9)
        rel = abs(n[3] - m[3]) / denom
        rows.append((idx, name, n[1], n[2], n[3], m[3], rel))
    shown = 0
    print(f'{"idx":>6} {"node":<28} {"op":<14} {"dims":<22} {"A sum":>14} {"B sum":>14} {"rel":>9}')
    for r in rows:
        if only and not any(r[1].startswith(s) for s in only):
            continue
        if r[6] > a.tol:
            print(f'{r[0]:6d} {r[1]:<28} {r[2]:<14} {r[3]:<22} {r[4]:14.4f} {r[5]:14.4f} {r[6]:9.2e}')
            shown += 1
            if shown >= a.limit:
                break
    if shown == 0:
        print('no node differs by more than tol')


if __name__ == '__main__':
    main()
