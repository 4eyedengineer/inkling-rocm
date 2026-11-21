# Results, measurements and known limits (RX 7900 XTX 24 GB, 32 GB DDR5-4800, Windows 11, ROCm 10.2.0 / gfx1100)

Everything below was measured on this machine in this session; raw logs and JSON are in `results/`. Final status: the full
1,048,576-token acceptance run passed (section 5).

## 1. Environment

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX, gfx1100, 24,560 MiB, wave32, PCIe 4.0 x16 |
| CPU / RAM | Ryzen 5 7500F (6C/12T), 2 x 16 GB DDR5-4800 |
| OS | Windows 11 Pro for Workstations 10.0.26200, Adrenalin driver 32.0.32029.2010 |
| ROCm | TheRock 10.2.0 (pip wheels in `.rocm-win`, no admin), AMD clang 24.0.0git, HIP runtime detects gfx1100 |
| Engine | Strata `ink2_engine.cu` (branch `inkling-hip-gfx1100`) built with `-O3 --offload-arch=gfx1100`, 20 s compile |

## 2. Model fidelity

* `Inkling-2-Mini-UD-Q8_K_XL.gguf`: layers 0-19 experts NVFP4 (the official 4-bit experts), layers 20-23 experts BF16
  (the official MXFP8 widened), attention/routers/controllers/embeddings BF16. SHA-256 verified against the Hub.
* `tools/gguf_to_official.py` converts it to the engine's tensor layout **without changing a weight**: the NVFP4 scale
  bytes carry over bit-for-bit (ggml's UE4M3 byte equals the E4M3 byte), the per-expert scale becomes `_amax`; the BF16
  experts are re-encoded to E4M3 + E8M0 and every block is checked for exact reconstruction. Result: 822/822 tensors match
  the official header (`tools/check_layout.py`), 0 inexact BF16 conversions, 0 inexact MXFP8 blocks.
* KV cache: int8 with an fp16 scale per 64 values (8.25 bits/value; llama.cpp's q8_0 is 8.5), optionally Hadamard-rotated
  (`i8r`). It is in the Q8 class and used for every retrieval result below.

## 3. Numerical correctness against a reference

Reference: llama.cpp `llama-perplexity --kl-divergence-base` on the **CPU backend with the dense mask path**
(`--no-op-offload`, deterministic), 4 chunks x 512 tokens of technical English. Engine: `--tc 1 --kv f16`, per-position
logits over the 255 stored positions of each chunk, same KL definition as llama-perplexity (entries above -16 log-prob).

| chunk | mean KL | median KL | top-1 agreement | PPL ref / engine |
|---|---|---|---|---|
| 0 | 0.00144 | 0.00048 | 98.04 % | 7.445 / 7.455 |
| 1 | 0.00165 | 0.00044 | 98.04 % | 5.709 / 5.716 |
| 2 | 0.00198 | 0.00058 | 98.82 % | 3.888 / 3.854 |
| 3 | 0.00301 | 0.00142 | 96.47 % | 10.314 / 10.320 |

For comparison, llama.cpp's own HIP backend vs the same reference: KL 0.0030 (fused kernel) / 0.0033 (mainline dense
path). Any wrong tensor in the conversion would have produced KL > 0.1, so this also validates the converter.

## 4. Throughput (engine, `--tc 1`, KV `i8r`, 2048-token prefill chunks unless noted)

| Context in use | Prefill | Decode | Expert cache in VRAM |
|---|---|---|---|
| 512 tokens (cold, ctx 1,024) | 309 tok/s | 69 tok/s | 95 % |
| 8,192 (reserve 3000 MiB) | 1,701 tok/s | 72 tok/s | 94 % |
| 32,768 (reserve 5000 MiB) | 1,677 tok/s | 62 tok/s | 89 % |
| 65,536 (reserve 6000 MiB) | 1,519 tok/s | 48 tok/s | 79 % |
| 131,072 (reserve 8000 MiB, larger than needed) | 1,257 tok/s (104 s) | 34 tok/s | 58 % |
| 130,852 (retrieval run, automatic sizing) | 1,299 tok/s (101 s) | 47 tok/s (14 tokens in 0.29 s) | 95 % |
| 261,924 (retrieval run, automatic sizing) | 963 tok/s average (272 s) | 18 tok/s (14 tokens in 0.78 s) | 93 % |
| 1,048,576 allocated, 4,096-token prompt, 512-token chunks | 206 tok/s | 5.5 tok/s | 2 % (0.25 GiB) |
| 1,047,931 (full 1M retrieval run, chunk 1024) | 334 tok/s average (3,135 s) | about 7 tok/s (14 tokens in 1.95 s) | 3 % (0.47 GiB) |

llama.cpp for contrast (same hardware, experts in host RAM): prefill 450 tok/s at 32K, decode about 1 tok/s.

## 5. Context ladder (exact-match retrieval, deterministic haystack, engine-reported token counts)

Planted fact `the access code of vault X is <10 random chars>` at the listed token offsets, plus a two-hop question
(keeper of a vault -> that person's lucky number). One prefill, questions chained so the prefix is reused. The `tokens`
column is the engine's own `prompt_tokens`, not the `--ctx` argument.

| Stage | Prompt tokens processed | Needle offsets (tokens) | Result | Prefill time |
|---|---|---|---|---|
| 8K | 7,995 | 408, 4,046, 7,790 | 4/4 (incl. multihop) | 5 s |
| 32K | 32,571 | 924, 16,403, 32,380 | 4/4 | 19 s |
| 128K | 130,852 | 924, 32,909, 65,997, 130,596 | 5/5 | 101 s |
| 256K | 261,924 | 924, 32,715, 130,550, 261,606 | 5/5 | 272 s |
| 512K | 524,045 | 924, 32,542, 130,022, 261,060, 523,775 | 6/6 (incl. multihop) | 814 s (644 tok/s avg) |
| 768K | 786,189 | 924, 129,885, 260,769, 523,905, 785,540 | 6/6 (incl. multihop) | 1,640 s (479 tok/s avg; 26 % of experts cached) |
| **1,048,576 (1M)** | **1,048,264** | 924, 32,542, 129,999, 261,205, 524,796, 787,521, 922,107, 1,047,828 | **9/9 (incl. multihop)** | 3,135 s (334 tok/s avg; 3 % of experts cached, chunk 1024); cost model predicted 3,192 s (-1.8 %) |

A synthetic exact-copy retrieval says nothing about general 1M recall quality; it checks that attention reaches the planted
position at every depth. It is not evidence of perfect long-context behaviour.

## 6. Memory budget at 1,048,576 tokens (measured)

| Item | GiB |
|---|---|
| Global KV, 8 slots x 1,048,576 cells x 2,112 B (int8 + fp16 scales; calculated, `scripts/prefill_model.py`) | 16.5 |
| Dense weights on GPU (attention, routers, controllers, unembedding) | 2.1 |
| Prefill buffers (chunk 512) / decode state / workspaces (remainder of the measured 19.87) | ~1.0 |
| Expert cache | 0.25 |
| **Allocated by the engine (`load` line: 19.87 GiB)**; the whole adapter was 23.7 of 24.0 GiB in use incl. the desktop | **19.9** |
| Pinned host RAM: all routed experts (NVFP4 + MXFP8) | 14.8 |

The Windows display compositor (`dwm.exe`) held 3.3-4.7 GiB of VRAM during the runs and the DXGI per-process budget moved
between 20.9 and 23.7 GiB. Windows also caps pinned host memory at roughly half the RAM (about 15.8 GiB here), which is why
extra KV could not be placed in pinned host memory (`--kv-host-slots` works but only for small amounts). The 1M run is
therefore at the edge of this machine: close GPU-heavy applications and large RAM users first.

## 7. The attention kernel (`kernels/relpos_fa.cuh`)

The Inkling global-layer attention adds a learned relative-position bias and a per-query sink. A dense
`n_head x n_kv x n_tokens` bias (the llama.cpp formulation) is 51 GB per layer at 1M context, so a 1M prefill is impossible
with it. The kernel computes the bias and causal mask in-kernel, dequantises Q8 K/V straight into LDS and uses gfx11 WMMA.
It passes 9 correctness cases against a double-precision CPU reference (relative RMS 1.7e-4), replays real model inputs
bit-identically, and sustains 43-46 TFLOP/s (a 2.1x optimisation of the dequantisation found by ablation). The Strata
engine's own tensor-core attention already sustains about 28 TFLOP/s and handles the bias through a per-chunk table, so the
kernel is kept as a verified, reusable component (it was integrated and validated in llama.cpp, see below) rather than
wired into the engine in this pass.

## 8. Findings about llama.cpp (kept as reference only)

* Mainline (`b019be0`) builds a dense relative bias, so it cannot prefill at 1M; the fused kernel fixes that
  (KL 3.0e-3 vs 3.3e-3 for the dense path against the CPU reference).
* Mainline returned wrong results when experts were host-resident and the loop passes shared weights (KLD 0.23 against
  0.003): the scheduler copies a host weight to the GPU once and later graph uses read that copy. Per-slot tensor views fix
  it (`ext/llama.cpp`, branch `inkling-1m-rocm`, commit 6c4d70d). Worth upstreaming.
* A "CPU" reference run with `-ngl 0` still offloads big batches to the GPU; `--no-op-offload` is needed for a true CPU
  reference.

## 9. Known limitations / remaining work

* 1M: passes exact-match retrieval at every planted depth; it runs at the edge of this machine's memory (section 6) and decodes at
  about 7 tok/s because only 3 % of the experts fit in VRAM next to the KV cache.
* Decode at 1M is bound by expert fetches from host RAM (about 1.8 GB per token with a 0.25 GiB cache); a time-multiplexed
  VRAM plan (prefill buffers freed for a larger expert cache after prefill) and loop-aware cache policy are the next changes.
* The OpenAI endpoint (`server/ink2_server.py`) was smoke-tested at 16K context: non-streaming and SSE streaming chat completions, `reasoning_effort`, and
  HTTP 400 `context_length_exceeded` for a prompt that does not fit (nothing is truncated). It does not parse tool calls or reasoning blocks: the model's
  visible reasoning text comes back inside `content`, with control tokens removed. It has not been run at the full 1M context.
* The GGUF-derived tokenizer uses `ignore_merges` like the official tokenizer; it differs from llama.cpp's tokenizer on rare
  inputs (1 position in the first 19,000 tokens of the test text).
* Quality beyond exact-copy retrieval (multi-document reasoning, code-base analysis) at long context is not measured.

## 10. Prefill cost model (calculated, then fitted; `scripts/prefill_model.py`, output in `results/prefill_cost_model.txt`)

Calculated from the architecture at N = 1,048,576: dense + MoE compute 8.84 GFLOP/token (9.3 PFLOP total); global attention
54.0 PFLOP (12,288 FLOP per query-key pair per slot, 8 slots, causal N^2/2); sliding-window attention 0.53 PFLOP; global KV
16.50 GiB; experts re-streamed over PCIe by each of the 48 layer applications, 29.4 GB per chunk with an empty cache
(28.7 MB/token at chunk 1024, matching the 57.1 MB/token the engine measured at chunk 512). Token preprocessing is negligible:
tokenizer 622k tok/s (1.7 s for 1M tokens), prompt line 0.12 s, embedding gather 0.12 s.

Fitted to the measured stages, `t(N) = 0.516 ms*N + 1.983 ns*N^2` (chunk 2048): within 0.5 % at 131K, 262K, 524K and 786K.
The quadratic term is the attention at an effective 24.8 TFLOP/s. For the 1M configuration (chunk 1024, 3 % expert cache)
the per-token term is 0.965 ms, i.e. PCIe-bound (0.99 s per chunk against a 1.05 s floor at 28 GB/s), and the model predicted
the live run's 655,360-token mark to 0.5 %. Predicted full 1M prefill: **53.2 min** (16.9 min per-token + 36.3 min attention),
average 328 tok/s. Levers: a larger chunk or expert cache shortens the PCIe part (chunk 2048: about 9 min instead of 18);
a 45 TFLOP/s attention kernel would cut the attention part from 36 to 20 min.
