#!/usr/bin/env python
"""Convert the Unsloth Inkling-2-Mini UD-Q8_K_XL GGUF (Mainline_Support layout) into the official-checkpoint tensor layout
that the Strata Inkling engine (strata-ink2) loads, so one file serves both: the GGUF stays the model of record.

  python -I gguf_to_official.py MODEL.gguf OUT_DIR [--only-layers 0,5] [--check]

Mapping (inverse of llama.cpp conversion/inkling2.py):
  * dense BF16/F32 tensors: renamed; conv `static_w` = flip(GGUF.T, axis 0), `rel_logits_proj.proj` = GGUF.T,
    sconv weights get a unit middle dim, cross-pass queries are re-split from the four per-layer loop_msg_query rows.
  * NVFP4 experts (layers 0-19): ggml block_nvfp4 (4 x UE4M3 scale bytes + 32 nibble bytes per 64 values, nibble j / j+8
    paired) -> official (E4M3 scale byte per 16 values, nibble 2i / 2i+1 paired). The UE4M3 scale byte equals the E4M3
    byte (ggml halves the decoded value to match its doubled E2M1 table), and the per-expert F32 `.scale` becomes `_amax`
    with `_outer_scale_denominator` = 1, so every decoded weight is bit-identical to ggml's.
  * BF16 experts (layers 20-23, MXFP8 widened by the converter): re-encoded to E4M3 + E8M0 per 32 values; every block is
    checked for exact reconstruction and the count of inexact blocks is reported (the search keeps the largest exact scale).
  * gate_up rows: GGUF stores [gate rows ; up rows], the official layout interleaves them (row 2i = gate i, 2i+1 = up i).
"""
import argparse, json, os, struct, sys, time
import numpy as np

GGUF_T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
TYPE_F32, TYPE_F16, TYPE_BF16, TYPE_NVFP4 = 0, 1, 30, 40
NL, NE, HID, INTER = 24, 128, 2304, 1152
LOOP_BEGIN, LOOP_END, MXFP8_FIRST = 6, 18, 20
FULL = {5, 11, 17, 23}


# ---------------------------------------------------------------------------------------------------------------------
class Gguf:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            buf = f.read(64 * 1024 * 1024)
        self.o = 4
        self.b = buf
        assert buf[:4] == b'GGUF'
        self.rd('I')
        nt, nkv = self.rd('Q'), self.rd('Q')
        self.kv = {}
        for _ in range(nkv):
            k = self.rstr()
            t = self.rd('I')
            self.kv[k] = self.val(t)
        self.tensors = {}
        for _ in range(nt):
            n = self.rstr()
            nd = self.rd('I')
            dims = [self.rd('Q') for _ in range(nd)]
            t = self.rd('I')
            off = self.rd('Q')
            self.tensors[n] = (dims, t, off)
        align = self.kv.get('general.alignment', 32)
        self.data0 = (self.o + align - 1) // align * align
        self.mm = np.memmap(path, mode='r', dtype=np.uint8)

    def rd(self, fmt):
        v = struct.unpack_from('<' + fmt, self.b, self.o)
        self.o += struct.calcsize('<' + fmt)
        return v[0]

    def rstr(self):
        n = self.rd('Q')
        s = self.b[self.o:self.o + n].decode('utf-8', 'replace')
        self.o += n
        return s

    def val(self, t):
        if t == 8:
            return self.rstr()
        if t == 9:
            et, n = self.rd('I'), self.rd('Q')
            if et == 8 or n > 4096:
                for _ in range(n):
                    self.val(et)
                return None
            return [self.val(et) for _ in range(n)]
        return self.rd(GGUF_T[t])

    def raw(self, name):
        dims, t, off = self.tensors[name]
        return dims, t, self.data0 + off

    def array(self, name):
        """numpy view with the logical row-major shape (reverse of ggml ne) for F32/F16/BF16, as float32 for BF16/F16"""
        dims, t, o = self.raw(name)
        shape = tuple(reversed(dims))
        n = int(np.prod(shape))
        if t == TYPE_F32:
            return np.frombuffer(self.mm[o:o + 4 * n], dtype=np.float32).reshape(shape)
        if t == TYPE_BF16:
            u = np.frombuffer(self.mm[o:o + 2 * n], dtype=np.uint16).reshape(shape)
            return (u.astype(np.uint32) << 16).view(np.float32)
        if t == TYPE_F16:
            return np.frombuffer(self.mm[o:o + 2 * n], dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f'{name}: unsupported type {t}')


def to_bf16_bits(x):
    """float32 -> bf16 bit pattern (round to nearest even); returns (uint16 array, count of inexact values)"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    r = r.astype(np.uint16)
    inexact = int(np.count_nonzero((r.astype(np.uint32) << 16) != u))
    return r, inexact


# ---------------------------------------------------------------------------------------------------------------------
def e4m3_table():
    codes = np.arange(256, dtype=np.uint8)
    exp = ((codes & 0x7F) >> 3).astype(np.int32)
    man = (codes & 7).astype(np.float32)
    v = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1 + man / 8, exp - 7))
    v = np.where(codes & 0x80, -v, v)
    v[(codes & 0x7F) == 0x7F] = np.nan
    return v.astype(np.float32)


E4M3 = e4m3_table()
_POS_CODES = np.arange(0x7F, dtype=np.uint8)               # 0 .. 0x7E, ascending positive values
_POS_VALS = E4M3[_POS_CODES]


def encode_e4m3(x):
    """nearest E4M3FN code of float32 array x (ties by searchsorted midpoint), saturating at +-448"""
    a = np.minimum(np.abs(x), 448.0)
    idx = np.searchsorted(_POS_VALS, a)
    idx = np.clip(idx, 1, len(_POS_VALS) - 1)
    lo, hi = _POS_VALS[idx - 1], _POS_VALS[idx]
    pick_hi = (a - lo) > (hi - a)
    code = np.where(pick_hi, idx, idx - 1).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def nvfp4_to_official(blocks, rows, cols):
    """blocks: uint8 [E, rows, cols/64, 36] ggml block_nvfp4 -> (packed [E, rows, cols/2], scale bytes [E, rows, cols/16])"""
    E = blocks.shape[0]
    d = blocks[..., :4]                                          # [E, rows, nb, 4] UE4M3 scale bytes
    qs = blocks[..., 4:].reshape(E, rows, -1, 4, 8)               # [E, rows, nb, 4 subblocks, 8 bytes]
    lo, hi = qs & 0x0F, qs >> 4                                  # element j and j+8 of each 16-subblock
    x = np.concatenate([lo, hi], axis=-1)                        # [..., 16] elements in order
    packed = (x[..., 0::2] | (x[..., 1::2] << 4)).astype(np.uint8)
    return packed.reshape(E, rows, cols // 2), d.reshape(E, rows, cols // 16)


def interleave_gate_up(a):
    """GGUF [E, 2*I, ...] = [gate ; up] -> official rows 2i = gate i, 2i+1 = up i"""
    E, R = a.shape[0], a.shape[1]
    return a.reshape(E, 2, R // 2, *a.shape[2:]).swapaxes(1, 2).reshape(a.shape)


def encode_mxfp8(w):
    """w float32 [rows, cols] -> (E4M3 codes [rows, cols] uint8, E8M0 bytes [rows, cols/32] uint8, inexact block count)"""
    rows, cols = w.shape
    blk = w.reshape(rows, cols // 32, 32)
    amax = np.abs(blk).max(axis=2)
    with np.errstate(divide='ignore'):
        k0 = np.ceil(np.log2(np.maximum(amax, 1e-38) / 448.0)).astype(np.int32)     # smallest scale with amax/scale <= 448
    best_codes = None
    chosen_k = k0.copy()
    done = np.zeros(amax.shape, dtype=bool)
    out = np.zeros(blk.shape, dtype=np.uint8)
    for delta in (0, -1, -2, -3, 1):
        k = k0 + delta
        scale = np.ldexp(np.ones_like(amax), k)[..., None]
        codes = encode_e4m3(blk / scale)
        recon = E4M3[codes & 0xFF] * scale
        exact = np.all(recon == blk, axis=2)
        take = exact & ~done
        out[take] = codes[take]
        chosen_k[take] = k[take]
        done |= exact
        if done.all():
            break
    # blocks never exact: fall back to the delta = 0 encoding
    rest = ~done
    if rest.any():
        scale = np.ldexp(np.ones_like(amax), k0)[..., None]
        codes = encode_e4m3(blk / scale)
        out[rest] = codes[rest]
        chosen_k[rest] = k0[rest]
    e8 = np.clip(chosen_k + 127, 0, 254).astype(np.uint8)
    e8[amax == 0] = 127
    return out.reshape(rows, cols), e8, int(rest.sum())


# ---------------------------------------------------------------------------------------------------------------------
class Writer:
    """streams a safetensors file: all tensors are declared first (header), data is appended in declaration order"""

    def __init__(self, path):
        self.path = path
        self.items = []              # (name, dtype, shape, nbytes)
        self.off = 0

    def declare(self, name, dtype, shape, nbytes):
        self.items.append((name, dtype, list(shape), nbytes, self.off))
        self.off += nbytes

    def header(self):
        h = {'__metadata__': {'format': 'pt', 'converted_from': 'Inkling-2-Mini-UD-Q8_K_XL.gguf'}}
        for name, dt, shape, nb, o in self.items:
            h[name] = {'dtype': dt, 'shape': shape, 'data_offsets': [o, o + nb]}
        s = json.dumps(h, separators=(',', ':')).encode()
        s += b' ' * ((8 - len(s) % 8) % 8)
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    ap.add_argument('out_dir')
    ap.add_argument('--only-layers', default='', help='comma list; convert only these layers (tests); tensors outside layers are kept')
    a = ap.parse_args()
    t0 = time.time()
    g = Gguf(a.gguf)
    layers = [int(x) for x in a.only_layers.split(',') if x] or list(range(NL))
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, 'model-00001-of-00001.safetensors')
    P = 'model.llm.'

    # ------------------------------------------------ plan: (name, dtype, shape, producer) in file order
    plan = []

    def bf16(name, shape, fn):
        plan.append((name, 'BF16', shape, 2 * int(np.prod(shape)), fn))

    def f32(name, shape, fn):
        plan.append((name, 'F32', shape, 4 * int(np.prod(shape)), fn))

    def raw(name, dt, shape, nbytes, fn):
        plan.append((name, dt, shape, nbytes, fn))

    stats = {'bf16_inexact_tensors': [], 'mxfp8_inexact_blocks': 0}

    def dense_bf16(gname, fix=None):
        def fn():
            x = g.array(gname)
            if fix:
                x = fix(x)
            bits, bad = to_bf16_bits(x)
            if bad:
                stats['bf16_inexact_tensors'].append((gname, bad))
            return bits.tobytes()
        return fn

    def dense_f32(gname, fix=None):
        def fn():
            x = g.array(gname)
            if fix:
                x = fix(x)
            return np.ascontiguousarray(x, dtype=np.float32).tobytes()
        return fn

    shapes = lambda gname: tuple(reversed(g.tensors[gname][0]))
    bf16(P + 'embed.weight', shapes('token_embd.weight'), dense_bf16('token_embd.weight'))
    bf16(P + 'embed_norm.weight', (HID,), dense_bf16('token_embd_norm.weight'))
    bf16(P + 'norm.weight', (HID,), dense_bf16('output_norm.weight'))
    bf16(P + 'unembed.weight', shapes('output.weight'), dense_bf16('output.weight'))
    f32(P + 'attn_res.output_query', (HID,), dense_f32('output_res_query.weight'))

    def msg(kind):
        def fn():
            rows = []
            for i in range(LOOP_END - LOOP_BEGIN):
                q = g.array(f'blk.{LOOP_BEGIN + i}.loop_msg_query.weight')       # [4, HID]: q[2i], kv[2i], kv[2i+1], q[2i+1]
                rows += [q[0], q[3]] if kind == 'q' else [q[1], q[2]]
            return np.stack(rows).astype(np.float32).tobytes()
        return fn
    n_loop = LOOP_END - LOOP_BEGIN
    f32(P + 'middle_cycle_cross_pass_queries', (2 * n_loop, HID), msg('q'))
    f32(P + 'middle_cycle_cross_pass_kv_queries', (2 * n_loop, HID), msg('kv'))

    for l in range(NL):
        if l not in layers:
            continue
        q = f'{P}layers.{l}.'
        b = f'blk.{l}.'
        full = l in FULL
        if l > 0:
            gname = b + 'attn_res_query.weight'
            f32(f'{P}attn_res.attn_queries.{l - 1}', shapes(gname) if full else (HID,), dense_f32(gname))
        f32(f'{P}attn_res.mlp_queries.{l}', (HID,), dense_f32(b + 'ffn_res_query.weight'))
        for hf, gg in (('attn.attn_sink_proj.weight', 'attn_sink_proj'), ('attn.gate_attn.weight', 'attn_gate'), ('attn.wk_dv.weight', 'attn_k'),
                       ('attn.wo_ud.weight', 'attn_output'), ('attn.wq_du.weight', 'attn_q'), ('attn.wr_du.weight', 'attn_rel'),
                       ('attn.wv_dv.weight', 'attn_v'), ('mlp.gate.weight', 'ffn_gate_inp')):
            bf16(q + hf, shapes(b + gg + '.weight'), dense_bf16(b + gg + '.weight'))
        f32(q + 'mlp.gate.bias', (NE,), dense_f32(b + 'exp_probs_b.bias'))
        bf16(q + 'attn.q_l2_clip.scale', (24, 128), dense_bf16(b + 'attn_q_clip.weight'))
        bf16(q + 'attn.rel_l2_clip.scale', (24, 16), dense_bf16(b + 'attn_rel_clip.weight'))
        bf16(q + 'attn.rel_logits_proj.proj', (16, 1024), dense_bf16(b + 'attn_rel_bias.weight', lambda x: np.ascontiguousarray(x.T)))
        bf16(q + 'mlp_norm.weight', (HID,), dense_bf16(b + 'ffn_norm.weight'))
        bf16(q + 'attn_sconv.weight', (HID, 1, 4), dense_bf16(b + 'attn_post_conv.weight', lambda x: x[:, None, :]))
        bf16(q + 'mlp_sconv.weight', (HID, 1, 4), dense_bf16(b + 'ffn_post_conv.weight', lambda x: x[:, None, :]))
        if full:
            for kv in ('k', 'v'):
                bf16(q + f'attn.{kv}_sconv.static_w', (4, 1024), dense_bf16(b + f'attn_{kv}_conv.weight', lambda x: np.ascontiguousarray(x.T[::-1])))
                bf16(q + f'attn.{kv}_sconv.weight_proj', (32, HID), dense_bf16(b + f'attn_{kv}_conv_proj.weight'))
            for nm, gg in (('q_input_norm', 'attn_q_inp_norm'), ('k_input_norm', 'attn_k_inp_norm'), ('v_input_norm', 'attn_v_inp_norm')):
                bf16(q + nm + '.weight', (HID,), dense_bf16(b + gg + '.weight'))
        else:
            for kv in ('k', 'v'):
                bf16(q + f'attn.{kv}_sconv.weight', (1024, 1, 4), dense_bf16(b + f'attn_{kv}_conv.weight', lambda x: x[:, None, :]))
            bf16(q + 'attn_norm.weight', (HID,), dense_bf16(b + 'attn_norm.weight'))
        if LOOP_BEGIN <= l < LOOP_END:
            for hf, gg in (('attn', 'q'), ('k', 'k'), ('v', 'v'), ('mlp', 'ffn')):
                bf16(q + f'controllers.{hf}.down_weight', (64, 2 * HID), dense_bf16(b + f'loop_{gg}_ctrl_down.weight'))
                bf16(q + f'controllers.{hf}.forget_weight', (HID, 64), dense_bf16(b + f'loop_{gg}_ctrl_forget.weight'))
                bf16(q + f'controllers.{hf}.gain_weight', (HID, 64), dense_bf16(b + f'loop_{gg}_ctrl_gain.weight'))
        # ---- experts
        for tag, gg, rows, cols, inter in (('w13', 'ffn_gate_up_exps', 2 * INTER, HID, True), ('w2', 'ffn_down_exps', HID, INTER, False)):
            name = f'{q}mlp.experts.{tag}_weight'
            dims, t, off = g.raw(f'{b}{gg}.weight')
            if l < MXFP8_FIRST:
                assert t == TYPE_NVFP4, (l, t)
                def nv(gg=gg, tag=tag, rows=rows, cols=cols, inter=inter, b=b, dims=dims, off=off):
                    cache = {}
                    def build():
                        if 'p' in cache:
                            return
                        nb = cols // 64
                        blocks = np.frombuffer(g.mm[off:off + NE * rows * nb * 36], dtype=np.uint8).reshape(NE, rows, nb, 36)
                        packed, sc = nvfp4_to_official(blocks, rows, cols)
                        if inter:
                            packed, sc = interleave_gate_up(packed), interleave_gate_up(sc)
                        cache['p'], cache['s'] = np.ascontiguousarray(packed), np.ascontiguousarray(sc)
                    return build, cache
                build, cache = nv()
                def prod_w(build=build, cache=cache):
                    build(); return cache['p'].tobytes()
                def prod_s(build=build, cache=cache):
                    build(); r = cache['s'].tobytes(); cache.clear(); return r
                raw(name, 'U8', (NE, rows, cols // 2), NE * rows * (cols // 2), prod_w)
                raw(name + '_scale', 'F8_E4M3', (NE, rows, cols // 16), NE * rows * (cols // 16), prod_s)
                f32(name + '_amax', (NE,), dense_f32(f'{b}{gg}.scale'))
                f32(name + '_outer_scale_denominator', (1,), lambda: np.ones(1, dtype=np.float32).tobytes())
            else:
                assert t == TYPE_BF16, (l, t)
                def mx(gg=gg, rows=rows, cols=cols, inter=inter, off=off):
                    cache = {}
                    def build():
                        if 'c' in cache:
                            return
                        codes = np.zeros((NE, rows, cols), dtype=np.uint8)
                        sc = np.zeros((NE, rows, cols // 32), dtype=np.uint8)
                        for e in range(NE):
                            u = np.frombuffer(g.mm[off + e * rows * cols * 2: off + (e + 1) * rows * cols * 2], dtype=np.uint16).reshape(rows, cols)
                            w = (u.astype(np.uint32) << 16).view(np.float32)
                            if inter:
                                w = w.reshape(2, rows // 2, cols).swapaxes(0, 1).reshape(rows, cols)
                            c, s, bad = encode_mxfp8(w)
                            codes[e], sc[e] = c, s
                            stats['mxfp8_inexact_blocks'] += bad
                        cache['c'], cache['s'] = codes, sc
                    return build, cache
                build, cache = mx()
                def prod_w(build=build, cache=cache):
                    build(); return cache['c'].tobytes()
                def prod_s(build=build, cache=cache):
                    build(); r = cache['s'].tobytes(); cache.clear(); return r
                raw(name, 'F8_E4M3', (NE, rows, cols), NE * rows * cols, prod_w)
                raw(name + '_scale', 'U8', (NE, rows, cols // 32), NE * rows * (cols // 32), prod_s)

    wr = Writer(out_path)
    for name, dt, shape, nb, _ in plan:
        wr.declare(name, dt, shape, nb)
    hdr = wr.header()
    print(f'{len(plan)} tensors, {wr.off / 1e9:.2f} GB of data -> {out_path}', flush=True)
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<Q', len(hdr)))
        f.write(hdr)
        for i, (name, dt, shape, nb, fn) in enumerate(plan):
            data = fn()
            if len(data) != nb:
                raise SystemExit(f'{name}: produced {len(data)} bytes, declared {nb}')
            f.write(data)
            if i % 40 == 0 or nb > 10_000_000:
                print(f'  [{i + 1}/{len(plan)}] {name} {dt}{shape}  {time.time() - t0:.0f}s', flush=True)
    print(f'done in {time.time() - t0:.0f}s')
    print('bf16 conversions that were not exact (value changed):', stats['bf16_inexact_tensors'] or 'none')
    print('MXFP8 blocks without an exact E4M3/E8M0 encoding:', stats['mxfp8_inexact_blocks'])


if __name__ == '__main__':
    main()
