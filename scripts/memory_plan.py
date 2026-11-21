#!/usr/bin/env python
"""Memory planner for Inkling-2-Mini (inkling2_loop) on a 24 GB GPU + 32 GB host.

Reads the GGUF header (first ~25 MB are enough, a full file works too) and prints where every byte goes for a given
context length: global KV, sliding-window KV, conv state, dense weights, experts, and what is left for compute
buffers and an expert cache.  Everything is derived from the file, nothing is hard-coded to this model.

  python memory_plan.py MODEL.gguf [--ctx 1048576] [--kv q8_0] [--ubatch 2048] [--vram-gib 23.0] [--ram-gib 28.0]
"""
import argparse, struct, sys, collections

GGUF_T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
KV_BYTES_PER_ELEM = {'f16': 2.0, 'bf16': 2.0, 'q8_0': 34 / 32, 'q4_0': 18 / 32, 'q5_0': 22 / 32}
GiB = 2 ** 30


class Reader:
    def __init__(self, buf):
        self.b, self.o = buf, 0

    def rd(self, fmt):
        v = struct.unpack_from('<' + fmt, self.b, self.o)
        self.o += struct.calcsize('<' + fmt)
        return v[0]

    def rstr(self):
        n = self.rd('Q')
        s = self.b[self.o:self.o + n].decode('utf-8', 'replace')
        self.o += n
        return s

    def val(self, t, keep):
        if t == 8:
            return self.rstr()
        if t == 9:
            et, n = self.rd('I'), self.rd('Q')
            out = []
            for _ in range(n):
                v = self.val(et, keep)
                if keep and len(out) < 256:
                    out.append(v)
            return out if keep else None
        return self.rd(GGUF_T[t])


def read_header(path):
    with open(path, 'rb') as f:
        buf = f.read(48 * 1024 * 1024)
    r = Reader(buf)
    assert buf[:4] == b'GGUF', 'not a GGUF file'
    r.o = 4
    r.rd('I')
    nt, nkv = r.rd('Q'), r.rd('Q')
    kv = {}
    for _ in range(nkv):
        k = r.rstr()
        t = r.rd('I')
        keep = not (k.startswith('tokenizer.') and 'chat_template' not in k)
        v = r.val(t, keep)
        kv[k] = v
    tensors = []
    for _ in range(nt):
        n = r.rstr()
        nd = r.rd('I')
        dims = [r.rd('Q') for _ in range(nd)]
        t = r.rd('I')
        off = r.rd('Q')
        tensors.append((n, dims, t, off))
    return kv, tensors


BYTES_PER_ELEM = {0: 4.0, 1: 2.0, 30: 2.0, 8: 34 / 32, 40: 36 / 64, 39: 17 / 32, 24: 1.0, 26: 4.0}


def tensor_sizes(tensors, file_size):
    """size from type and shape (works on a truncated header); offset deltas only for types without a known layout"""
    order = sorted(tensors, key=lambda x: x[3])
    sizes = {}
    for i, (n, d, t, off) in enumerate(order):
        if t in BYTES_PER_ELEM:
            elems = 1
            for x in d:
                elems *= x
            sizes[n] = int(elems * BYTES_PER_ELEM[t])
        else:
            nxt = order[i + 1][3] if i + 1 < len(order) else file_size
            sizes[n] = nxt - off
    return sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--ctx', type=int, default=1048576)
    ap.add_argument('--kv', default='q8_0', choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument('--ubatch', type=int, default=2048)
    ap.add_argument('--vram-gib', type=float, default=23.0, help='usable VRAM after the desktop/driver reserve')
    ap.add_argument('--ram-gib', type=float, default=28.0, help='usable host RAM after OS and other processes')
    a = ap.parse_args()

    import os
    fsize = os.path.getsize(a.model)
    kv, tensors = read_header(a.model)
    arch = kv['general.architecture']
    g = lambda k, d=None: kv.get(f'{arch}.{k}', d)
    n_layer = g('block_count')
    n_head_kv = g('attention.head_count_kv')[0]
    hd = g('attention.key_length')
    pattern = g('attention.sliding_window_pattern')
    n_swa = g('attention.sliding_window')
    n_conv = g('shortconv.l_cache')
    passes, core_s, core_e = g('loop.count', 1), g('loop.start', 0), g('loop.end', 0)
    slots = []                      # one entry per executed layer application: (phys layer, is_swa)
    for il in range(n_layer):
        slots.append((il, bool(pattern[il])))
    for p in range(1, passes):
        for il in range(core_s, core_e):
            slots.append((il, bool(pattern[il])))
    n_glob = sum(1 for _, s in slots if not s)
    n_swa_slots = sum(1 for _, s in slots if s)

    bpe = KV_BYTES_PER_ELEM[a.kv]
    cell = 2 * n_head_kv * hd * bpe                      # K + V of one cell of one slot
    kv_glob = n_glob * a.ctx * cell
    swa_cells = ((n_swa + a.ubatch) + 255) // 256 * 256
    kv_swa = n_swa_slots * swa_cells * cell
    n_ch = 2 * n_head_kv * hd + 2 * g('embedding_length')
    conv = len(slots) * (n_conv - 1) * n_ch * 4

    sizes = tensor_sizes(tensors, fsize)
    exps = {n: s for n, s in sizes.items() if '_exps' in n}
    exp_layers = collections.defaultdict(int)
    for n, s in exps.items():
        exp_layers[int(n.split('.')[1])] += s
    emb = sum(s for n, s in sizes.items() if n in ('token_embd.weight', 'output.weight'))
    dense = sum(s for n, s in sizes.items() if '_exps' not in n) - emb
    total_exp = sum(exps.values())

    print(f'model            : {os.path.basename(a.model)}  ({fsize / GiB:.2f} GiB, arch {arch})')
    print(f'layers           : {n_layer} physical, {len(slots)} applications (loop {core_s}..{core_e} x{passes}); '
          f'{n_glob} global + {n_swa_slots} sliding-window KV slots')
    print(f'context          : {a.ctx:,} tokens, KV {a.kv} ({cell:.0f} B per cell per slot)')
    print()
    print(f'GPU-resident (always)')
    print(f'  global KV      : {kv_glob / GiB:8.2f} GiB   ({n_glob} slots x {a.ctx:,} cells)')
    print(f'  SWA KV         : {kv_swa / GiB:8.3f} GiB   ({n_swa_slots} slots x {swa_cells} cells)')
    print(f'  conv state     : {conv / GiB:8.4f} GiB')
    print(f'  dense weights  : {dense / GiB:8.2f} GiB   (attention, routers, controllers)')
    print(f'  embd + output  : {emb / GiB:8.2f} GiB')
    fixed = kv_glob + kv_swa + conv + dense + emb
    print(f'  ---- subtotal  : {fixed / GiB:8.2f} GiB of {a.vram_gib:.1f} GiB usable')
    left = a.vram_gib * GiB - fixed
    print(f'  left for compute buffers + expert cache + HIP context: {left / GiB:6.2f} GiB')
    print()
    print(f'experts          : {total_exp / GiB:.2f} GiB total')
    for il in sorted(exp_layers):
        t = [t for n, d, t, o in tensors if n == f'blk.{il}.ffn_down_exps.weight'][0]
        print(f'  layer {il:2d} ({"loop x%d" % passes if core_s <= il < core_e else "once  "}) : {exp_layers[il] / GiB:6.3f} GiB  type {t}')
    print()
    ok_host = total_exp <= a.ram_gib * GiB
    print(f'host RAM         : all experts host-resident need {total_exp / GiB:.2f} GiB of {a.ram_gib:.1f} GiB usable -> '
          f'{"fits" if ok_host else "DOES NOT FIT"}')
    if left < 0:
        print('RESULT           : global KV + dense weights alone exceed VRAM at this context -> not GPU-resident feasible')
    else:
        print(f'RESULT           : GPU-resident KV is feasible with {left / GiB:.2f} GiB of slack '
              f'(expert cache size must come out of this slack)')

    # decode traffic per token (what every generated token has to read)
    act = 0
    for il, _ in slots:
        act += exp_layers[il] * g('expert_used_count') / g('expert_count')
    print()
    print(f'per decoded token (at full context): expert bytes touched <= {act / GiB:.2f} GiB, '
          f'global KV read {kv_glob / GiB:.2f} GiB')


if __name__ == '__main__':
    main()
