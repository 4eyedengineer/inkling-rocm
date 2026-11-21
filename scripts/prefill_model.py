#!/usr/bin/env python
"""Prefill cost model for Inkling-2-Mini on the Strata engine, calculated from model dimensions and fitted to measured stages.

  python prefill_model.py [N=1048576] [chunk=1024] [pcie_gbs=28]

1. Calculated from the architecture: FLOPs per token, attention pair counts, KV bytes, expert bytes streamed over PCIe.
2. Fitted: t(N) = a*N + b*N^2 on the measured stage times (b is the attention term, a the per-token term).
3. Compared with the measurements, including the live 1M run's progress lines.
"""
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1048576
CH = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
PCIE = float(sys.argv[3]) if len(sys.argv) > 3 else 28.0          # GB/s achieved host->device, pinned

# --- architecture (strata ink2_engine.cu constants / GGUF) -------------------------------------------------------------------
H, NQ, NKV, HD, FF, NE, TOPK = 2304, 24, 8, 128, 1152, 128, 8
QD, KVD, REL, RANK, WINDOW, KVG = NQ * HD, NKV * HD, 16 * NQ, 64, 1024, 64
APPS, LOOP_APPS = 48, 36                    # 24 layers; layers 6..17 run 3 passes -> 48 applications, 24 of them with controllers
N_GLOBAL, N_SWA = 8, 40                     # KV slots
NV_BYTES, MX_BYTES = 4478976, 8211456       # one expert slot: NVFP4 (layers 0-19) / MXFP8 (layers 20-23), weights + block scales
GiB = 2**30

print(f'== 1. Calculated from the model, N = {N:,} tokens, chunk = {CH}')
attn_params = 3 * QD * H + 2 * KVD * H + REL * H + NQ * H               # q, gate, o, k, v, rel, sink projections
moe_params = TOPK * (2 * FF * H + H * FF) + NE * H                       # 8 routed experts (gate_up + down) + router
ctrl_params = 4 * (2 * H * RANK + 2 * RANK * H)                          # four message controllers, passes 2 and 3 only
flop_tok = 2 * (APPS * (attn_params + moe_params) + 24 * ctrl_params)    # 24 controller applications
print(f'   per application: attention proj {attn_params / 1e6:.1f} M params, MoE {moe_params / 1e6:.1f} M, controllers {ctrl_params / 1e6:.2f} M')
print(f'   dense + MoE FLOPs per token (48 applications): {flop_tok / 1e9:.2f} GFLOP  -> {flop_tok * N / 1e15:.2f} PFLOP for {N:,} tokens')
pair_flop = 4 * HD * NQ                                                  # QK + PV per (query, key) pair and slot, all heads
att_glob = pair_flop * N_GLOBAL * N * N / 2
att_swa = pair_flop * N_SWA * N * WINDOW
print(f'   attention: {pair_flop:,} FLOP per query-key pair per slot; global ({N_GLOBAL} slots, causal N^2/2): {att_glob / 1e15:.1f} PFLOP; '
      f'sliding-window ({N_SWA} slots x {WINDOW}): {att_swa / 1e15:.2f} PFLOP')
kv_tok_slot = 2 * (KVD + 2 * KVD // KVG)                                 # K and V: int8 + fp16 scale per 64 values
print(f'   KV (int8 + fp16 scale/{KVG}): {kv_tok_slot} B per token per slot; global slots at N: {kv_tok_slot * N_GLOBAL * N / GiB:.2f} GiB; '
      f'sliding rings: {N_SWA * (WINDOW + 64) * kv_tok_slot / GiB:.2f} GiB')
nv_apps, mx_apps = 44, 4                                                  # layers 0-19 (12 of them looped x3) / layers 20-23
exp_chunk = nv_apps * NV_BYTES * NE + mx_apps * MX_BYTES * NE
print(f'   experts streamed over PCIe per chunk with an empty cache (every application re-streams its layer): '
      f'{exp_chunk / 1e9:.1f} GB = {exp_chunk / CH / 1e6:.1f} MB/token at chunk {CH}')
n_chunks = -(-N // CH)
t_pcie = n_chunks * exp_chunk / (PCIE * 1e9)
print(f'   PCIe time at {PCIE:.0f} GB/s: {t_pcie / 60:.1f} min  (floor of the per-token term; larger chunks divide it)')
print(f'   at chunk 2048: {-(-N // 2048) * exp_chunk / (PCIE * 1e9) / 60:.1f} min;  at chunk 512: {-(-N // 512) * exp_chunk / (PCIE * 1e9) / 60:.1f} min')
print(f'   token preprocessing (measured): tokenizer 622k tok/s -> {N / 622e3:.1f} s; prompt line {N * 7 / 1e6:.1f} MB built in 0.12 s; '
      f'embedding gather from host: {N * H * 2 / 1e9:.1f} GB read once = {N * H * 2 / 40e9:.2f} s at memory speed')
print(f'   chat template / sampling / detokenisation: negligible (< 1 s)')

print('\n== 2. Fit to measured stages (chunk 2048, automatic expert-cache sizing)')
data = [(130683, 101.0), (261755, 272.0), (523835, 814.0)]
import itertools
# least squares for t/N = a + b*N
xs = [n for n, _ in data]; ys = [t / n for n, t in data]
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
a = my - b * mx
print(f'   t(N) = {a * 1e3:.4f} ms * N + {b * 1e9:.3f} ns * N^2   (per-token term = {1 / a:.0f} tok/s; attention term)')
for n, t in data + [(785979, 1640.0)]:
    print(f'   N = {n:>9,}: measured {t:7.0f} s, model {a * n + b * n * n:7.0f} s ({100 * (a * n + b * n * n - t) / t:+.1f} %)')
att_eff = att_glob / (b * N * N) if N else 0
print(f'   attention term at N = {N:,}: {b * N * N / 60:.1f} min  -> effective {att_glob / (b * N * N) / 1e12:.1f} TFLOP/s on the global-attention FLOPs')

print('\n== 3. The 1M configuration (chunk 1024, 3 % expert cache), fitted with the same attention term')
live = [(131072, 164.0), (196608, 271.0), (262144, 395.0), (524288, 1051.0), (655360, 1477.0)]
a2 = (live[3][1] - b * live[3][0] ** 2) / live[3][0]
print(f'   per-token term a\' = {a2 * 1e3:.3f} ms ({1 / a2:.0f} tok/s) = {a2 * CH:.2f} s per chunk vs PCIe floor {exp_chunk / (PCIE * 1e9):.2f} s -> streaming-bound')
for n, t in live:
    print(f'   N = {n:>9,}: measured {t:7.0f} s, model {a2 * n + b * n * n:7.0f} s ({100 * (a2 * n + b * n * n - t) / t:+.1f} %)')
tot = a2 * N + b * N * N
print(f'   predicted prefill for N = {N:,}: {tot:.0f} s = {tot / 60:.1f} min  (per-token part {a2 * N / 60:.1f} min + attention {b * N * N / 60:.1f} min)')
print(f'   average rate {N / tot:.0f} tok/s; last chunk alone: {CH / (a2 * CH + b * (N * N - (N - CH) ** 2)):.0f} tok/s')
print('\n== 4. What a faster attention kernel / DSG-style overlap can and cannot buy at 1M')
for tf in (24.6, 45.0):
    print(f'   attention at {tf:>4.1f} TFLOP/s: {att_glob / (tf * 1e12) / 60:5.1f} min')
print(f'   overlap of expert streaming with compute is already double-buffered inside a layer; the per-token term is PCIe-bound '
      f'({t_pcie / 60:.1f} min of the {a2 * N / 60:.1f} min), so only a larger chunk or a larger expert cache shortens it')
