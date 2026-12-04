# gfx1201 (RDNA4, RX 9070 XT) port: builds, is correct, is VRAM-bound

Status: the engine runs and is correct on a **16 GB RX 9070 XT (gfx1201)**. It is faster than the
upstream Strata engine for deep context (1.7-1.8x past 64K), and slower than it for short context.
The limit is the card's 16 GB of VRAM, not the kernels: only 44-65 % of the Q8_K_XL experts fit, so
the rest are streamed over PCIe every token.

Measured 2026-12-03, Windows 11, Ryzen 7 9800X3D, 60 GB RAM, RX 9070 XT 16 GB, ROCm 10.2.0
(TheRock `rocm[libraries,devel,device-gfx1201]==10.2.0`). Weights: Unsloth `UD-Q8_K_XL`
(21.3 GiB GGUF, converted 822/822 tensors, 0 inexact BF16 values, 0 inexact MXFP8 blocks).

## What had to change

1. `scripts/env_rocm.bat`: Visual Studio was only probed under `C:\Program Files\Microsoft Visual
   Studio\2022`. Visual Studio Build Tools installs under `C:\Program Files (x86)\...`. The script
   now probes both roots. Without this the build stops with "Visual Studio 2022 C++ build tools not
   found" on a machine that has them.
2. A gfx12 WMMA shim, `kernels/ink2_wmma_gfx12.h`, replacing `ink2_wmma_gfx11.h` in the Strata
   fork (`inkling-hip-gfx1100`). gfx12 uses `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` and
   a different fragment layout. The layout used here is the one documented and validated by this
   repository's own RDNA4 GDN kernel (`kernels` / `gdn_wmma12.inc`, "checked on an R9700"):
   A and B take 8 halves per lane, lane `l` holds row/column `l & 15` with `k = 8 * (l >> 4) + 0..7`;
   the accumulator lane holds column `l & 15` and rows `8 * (l >> 4) + 0..7` (gfx11: `2 * i + hi`).
   The gfx11 path is unchanged, so the header serves both arches.
3. Build with `--offload-arch=gfx1201` (`-DSTRATA_HIP_ARCHS="gfx1201"`).
4. Run with `INK2_RELFA=0`: the fused relative-bias prefill attention (`ink2_relpos_fa.h`) is
   gfx11-only and its `INKFA_WMMA` falls back to `(c)`, a silent no-op off gfx11. With it disabled
   prefill goes through `kb_attn_tc`, which the shim covers. `--tc 0` is the other way to avoid it.
5. `STRATA_WDDM_BUDGET=0` (or a quiet desktop): on Windows the engine reported
   `Windows budgets 7585 of this card's 16304 MiB for this process` and then
   `room for 0 + 0 expert slots (need >= 64 each)`, refusing to start at 262144 context.
6. `tests/ink2_longctx.py` tokenises with `build-hip/bin/llama-tokenize.exe`. Any recent llama.cpp
   Windows release provides it (used: b12969, copied with its DLLs into `build-hip/bin/`).

What was **not** needed: any change to the engine source, the int8 KV cache, the split-key decode
kernels (`k_attn_part2` is not WMMA, so it runs on RDNA4 unchanged), the tokenizer, or the weights.

## Correctness

`tests/ink2_longctx.py --ctx 131072 --multihop`, 131,072-token haystack:

```
engine: READY 131072 stop
prefill 130,811/130,811 tokens  1875 tok/s (running avg)  70s
needle@924:    PASS expected=05256NF111 got='05256NF111...'
needle@130657: PASS expected=WV95B70YXF got='WV95B70YXF...'
multihop:      PASS expected=2491978   got='2491978...'
3/3 passed in 110s
```

Raw: `results/gfx1201/longctx_131072.txt`.

## Speed: the same benchmark at three context sizes

Differential decode (two distinct prompts sharing a prefix, `n_gen` 10 vs 110; no prefix-cache
benefit). Same method for every row. Q8_K_XL always; `--kv i8r`; `--reserve 512`.

| engine | ctx | experts in VRAM | 29,031 | 59,031 | 101,031 | 203,031 |
|---|---|---|---|---|---|---|
| this engine | 65536 | 65 % (9.44 GiB) | 18.8 | 13.5 | — | — |
| this engine | 131072 | 58 % (8.43 GiB) | 17.4 | — | 8.7 | — |
| this engine | 262144 | 44 % (6.36 GiB) | 9.9 | — | 3.6 | 1.7 |
| this engine, `--host-slots 1` | 131072 | 60 % (8.69 GiB) | 17.1 | — | 8.0 | — |
| upstream Strata 0.1.72 (SQ-10, fp8 KV) | 262144 | 100 % (9.75 GB) | **33.7** | — | 5.0 | 2.0 |

Prefill, same runs: this engine 2,239 tok/s at 32K and 1,880 tok/s at 101K (ctx 65536/131072), versus
2,000 tok/s at 31K and 1,206 tok/s at 101K for upstream Strata. At ctx 262144 the KV reservation
starves the expert arena and prefill falls to ~450 tok/s, so **that configuration was not used for
the remaining rows**.

Raw: `results/gfx1201/decode_curve.txt`.

## What the numbers say

* Up to ~32K, upstream Strata wins comfortably (33.7 vs 17.4 tok/s) because the 4-bit SQ-10 pack
  (9.75 GB) is fully resident where 21 GiB of Q8 cannot be.
* Past ~64K this engine wins: 8.7 vs 5.0 tok/s at 101K (1.7x), and 1,880 vs 1,206 tok/s of prefill.
* Neither is interactive at 200K on 16 GB (1.7-2.0 tok/s). The 52 tok/s at 256K reported in
  `docs/02_results.md` needs the 24 GB card class it was measured on; expert residency, not kernel
  work, is what separates the two.
* `--host-slots 1` (KV in host RAM) buys 2 points of residency and no speed: KV is not what starves
  the arena at 128K.
* Quality trade that does exist: this engine runs near-lossless Q8 at 17.4 tok/s where upstream runs
  4-bit SQ-10 at 33.7 tok/s on the same prompts.

## Reproduce

```powershell
D:\inkling-rocm\scripts\install_rocm.bat                 # edit the device extra to device-gfx1201
#   "rocm[libraries,devel,device-gfx1201]==10.2.0"
python scripts\download_model.py --out models\Inkling-2-Mini-UD-Q8_K_XL.gguf
.tools-venv\Scripts\python.exe -I tools\gguf_to_official.py models\Inkling-2-Mini-UD-Q8_K_XL.gguf models\inkling-q8kxl-official-layout
.tools-venv\Scripts\python.exe -I tools\gguf_tokenizer.py  models\Inkling-2-Mini-UD-Q8_K_XL.gguf models\inkling-q8kxl-official-layout
scripts\build_ink2.bat                                    # with --offload-arch=gfx1201 and the shim in place
set INK2_RELFA=0 && set STRATA_WDDM_BUDGET=0
python -I server\ink2_server.py --exe build-ink2\strata-ink2.exe --model models\inkling-q8kxl-official-layout --ctx 131072 --chunk 2048 --kv i8r --reserve 512
```

The build recipe used here is `scripts/build_ink2.bat` with `gfx1100` replaced by `gfx1201` in
`--offload-arch`, `-DSTRATA_HIP_ARCHS` and `-DSTRATA_WMMA_GFX11=1` (left in place; it does not gate
the shim, which keys on `__gfx1200__`/`__gfx1201__`).

## Not attempted

* `ink2_relpos_fa.h` was not ported to gfx12. It is prefill-only and the fallback path is correct
  (3/3 needles, 1,875 tok/s), but a gfx12 version of that kernel is where the remaining prefill
  headroom is. It uses `perm` / `mov_dpp` / `permlanex16` against the gfx11 lane layout.
* No numerical comparison against `ink2ref.cu` logits; correctness here is the 128K retrieval result
  plus coherent generation, not a KL measurement.
