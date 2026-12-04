# Inkling-2-Mini on an RX 7900 XTX - Strata-native engine, 1M context

Native Windows / ROCm (HIP, gfx1100) inference of **Inkling-2-Mini** (looped 26.4B MoE) with a Strata-style,
model-specific engine. Weights: the **Unsloth UD-Q8_K_XL** GGUF, converted losslessly to the layout the engine loads.
KV cache: int8 (Strata `kv_q8` family, 8.25 bits/value, optional Walsh-Hadamard rotation `i8r`). No context is truncated,
summarised or evicted; no layer or loop pass is skipped.

llama.cpp is kept **only as an optional correctness reference** (CPU backend logits, tokenizer parity); it is not in the
inference path.

## Status (2026-11-23)

Everything below was measured on one machine (RX 7900 XTX 24 GB, 32 GB RAM, Windows 11, ROCm 10.2.0 wheels). Nothing is claimed beyond `results/` and `docs/02_results.md`.

* 1M context: exact-match retrieval 9/9 (8 planted facts and a multihop question), prefill of 1,047,931 tokens in 2,199 s on an idle machine (a second run with other programs on the card took 2,639 s before it was stopped), decode about 10.5 tok/s (`docs/02_results.md`, section 11.10).
* The newer transposed fused prefill attention (section 11.11) is checked at 128K and 256K (5/5 each, 256K prefill in 119 s). It has **not** been run at 1M: the 1M result above used the previous kernel.
* Open: at 256K the decode is sometimes twice as slow in a fresh engine process (about 1 start in 6); the cause is not found (section 11.8).
* Speculative decoding (`--spec 1`) runs but is slower than plain decoding here, so it stays off (section 11.9).
* The weights are not in this repository (see "Reproduce").
* **RDNA4 (gfx1201, RX 9070 XT 16 GB), 2026-12-03:** the engine builds and is correct on a 16 GB RDNA4 card with a gfx12 WMMA shim: 128K retrieval 3/3, prefill 1,875 tok/s, 8.7 tok/s decode at 101K (upstream Strata on the same card: 5.0). Below 32K upstream Strata is 2x faster, because only 44-65 % of the Q8 experts fit in 16 GB and the rest stream over PCIe. `docs/03_gfx1201_port.md`, `results/gfx1201/`.

## How it compares (same machine, RX 7900 XTX 24 GB, 32 GB RAM, Windows 11)

| | llama.cpp | this engine, first HIP port (before the speed work) | this engine now |
|---|---|---|---|
| Prefill, 32K prompt | 452 tok/s | 1,677 tok/s | ~3,090 tok/s |
| Prefill, 256K prompt | not measured | 272 s | **119 s** |
| Prefill, 1M prompt | not tried (see below) | 52 min | **37 min** |
| Decode, 16K context | ~1 tok/s (1.04-1.08 at 8K-32K) | 73 tok/s | **81 tok/s** |
| Decode, 256K context | not measured | 18 tok/s | **~52 tok/s** (fast state) |
| Decode, 1M context | not tried | ~7 tok/s | **~10.5 tok/s** |
| Mean KL against the CPU reference (4 x 512 tokens) | 0.0030 - 0.0033 | 0.0023 - 0.0030 | ~0.0023 |

* **llama.cpp column:** `llama-batched-bench` from this project's HIP build, flash attention on, experts kept on the CPU (the 18 GB of experts do not fit next to the rest in 24 GB), 6 CPU threads.
  Raw output: `results/llamacpp_batched_bench_cpumoe.log`. This is one configuration, not a tuned optimum of llama.cpp's own expert cache. KL: `docs/02_results.md`, section 3.
* **1M with llama.cpp:** not tried. It builds the relative attention bias as a dense `n_head x n_kv x n_tokens` tensor: about 51 GB per layer at 1M with a 512-token micro-batch (smaller micro-batches shrink it, at a cost in speed), which is why I did not expect it to work there (`docs/01_audit_and_route.md`, sections 2 and 3).
* **"First HIP port":** this engine as it ran right after the HIP port, before the optimisation work of `docs/02_results.md` section 11 (section 4 has those numbers). Upstream Strata itself was **not** measured on this machine.
* **"Now":** 32K prefill is the figure before the newest attention kernel; 256K prefill and decode are from the 256K retrieval run with it; the 1M row used the previous attention kernel (the newest one is checked up to 256K, not at 1M). Decode at 256K is sometimes about twice as slow in a fresh process (section 11.8).

## What runs

| Piece | Where | Status |
|---|---|---|
| Engine | `strata-ink2/` = https://github.com/Canahmetozguven/Strata, branch `inkling-hip-gfx1100` (Strata's `src/inkling2/ink2_engine.cu`; upstream: baptisterajaut/Strata) | builds with ROCm clang for gfx1100, runs on the 7900 XTX |
| Weights | `models/Inkling-2-Mini-UD-Q8_K_XL.gguf` -> `models/inkling-q8kxl-official-layout/` | converted by `tools/gguf_to_official.py`: 822/822 tensors match the official names/dtypes/shapes; 0 inexact BF16 values, 0 inexact MXFP8 blocks |
| Tokenizer + chat template | built from the GGUF by `tools/gguf_tokenizer.py` | parity checked against the reference tokenizer (see `docs/02_results.md`) |
| OpenAI endpoint | `server/ink2_server.py` | `/v1/chat/completions` (+ streaming), `/v1/models`, `/health` |
| Correctness | `tools/compare_logits.py` vs llama.cpp pure-CPU logits | KL 1.4e-3 .. 3.0e-3, top-1 96.5-98.8 % (4 x 512 tokens) |
| Long-context tests | `tests/ink2_longctx.py` | exact-match needles + multihop through the engine's own prefix-reusing serve protocol |

## Reproduce (Windows 11, RX 7900 XTX, Adrenalin driver)

```powershell
# 0. toolchain (isolated, no admin): ROCm 10.2.0 wheels from AMD's TheRock index + Visual Studio 2022 C++ build tools
inkling-rocm\scripts\install_rocm.bat
# 1. model (22.9 GB, resumable, SHA-256 verified against Hugging Face)
python inkling-rocm\scripts\download_model.py --out models\Inkling-2-Mini-UD-Q8_K_XL.gguf
# 2. convert to the engine's layout (5 min) and build the tokenizer
uv venv .tools-venv --python 3.12; uv pip install --python .tools-venv\Scripts\python.exe numpy tokenizers jinja2
.tools-venv\Scripts\python.exe -I inkling-rocm\tools\gguf_to_official.py models\Inkling-2-Mini-UD-Q8_K_XL.gguf models\inkling-q8kxl-official-layout
.tools-venv\Scripts\python.exe -I inkling-rocm\tools\gguf_tokenizer.py models\Inkling-2-Mini-UD-Q8_K_XL.gguf models\inkling-q8kxl-official-layout
# 3. build the engine (about 20 s); the 1M build keeps only 16 expert-fetch slots so it fits next to a 16.5 GiB KV cache
inkling-rocm\scripts\build_ink2.bat -DINK2_FETCH_MAX=16
# 4. serve
.tools-venv\Scripts\python.exe -I inkling-rocm\server\ink2_server.py --ctx 1048576 --chunk 512
```

Before a 1M run close GPU-heavy apps (browser, OBS, games): the Windows display compositor already holds 3-5 GiB of VRAM
and the 1M KV cache leaves only a few hundred MiB for experts. Close large RAM users too: the 14.8 GiB of experts must stay
pinned in host memory (Windows caps pinned memory at about half of the RAM).

## Layout

```
kernels/relpos_fa.cuh      fused relative-bias flash attention, Q8 K/V, WMMA gfx11 (45 TFLOP/s, standalone-verified)
tools/                     gguf_to_official, gguf_tokenizer, compare_logits, check_layout, check_tokenizer, ...
tests/                     relpos_fa_test (kernel vs double CPU ref), ink2_longctx (retrieval), diff_evalcb (backend diff),
                           card_bench (memory bandwidth, WMMA rate, hipBLAS GEMM variants, launch cost),
                           ink2_serve_probe (chained serve requests with the engine's decode accounting), ink2_snapshot_test (SAVE / LOAD)
scripts/                   toolchain, build, memory planner, staged runs
server/ink2_server.py      OpenAI-compatible endpoint
docs/                      01 audit and route, 02 results and limits
results/                   raw logs and JSON of every measurement quoted in docs/
```

## License

Copyright 2026 Can Ahmet Ozguven. Apache License 2.0 (`LICENSE`). The engine in the Strata fork keeps Strata's own license (MIT); `patches/` apply to llama.cpp (MIT); the model, thinkingmachines/Inkling-2-Mini, is Apache-2.0.
