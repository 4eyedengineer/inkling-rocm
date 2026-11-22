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

llama.cpp for contrast (same hardware, experts in host RAM): prefill 450 tok/s at 32K, decode about 1 tok/s (raw output: `results/llamacpp_batched_bench_cpumoe.log`; README, "How it compares").

The decode figures in this table and in section 5 were measured with the previous decode attention kernel; the split-key kernel of
section 11.3 raises decode to 62.8 tok/s at 128K and 35-55 tok/s at 256K (measured), and the fp16-output projection GEMMs of 11.6
raise prefill to 2,421 tok/s at 16K, 1,673 tok/s at 128K and 1,190 tok/s average at 256K (220 s).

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
`n_head x n_kv x n_tokens` bias (the llama.cpp formulation) is 51 GB per layer at 1M context with a 512-token micro-batch (smaller micro-batches shrink it, at a cost in speed), so a 1M prefill with it was not attempted and does not look practical
with it. The kernel computes the bias and causal mask in-kernel, dequantises Q8 K/V straight into LDS and uses gfx11 WMMA.
It passes 9 correctness cases against a double-precision CPU reference (relative RMS 1.7e-4), replays real model inputs
bit-identically, and sustains 43-46 TFLOP/s (a 2.1x optimisation of the dequantisation found by ablation). The Strata
engine's own tensor-core attention already sustains about 28 TFLOP/s and handles the bias through a per-chunk table, so the
kernel was kept as a verified, reusable component (it was integrated and validated in llama.cpp, see below) in the first pass; it
has since been adapted to the engine's int8 KV layout and wired into the prefill (section 11.7).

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
  about 7 tok/s because only 3 % of the experts fit in VRAM next to the KV cache. That run used the previous decode attention
  kernel; the new one (section 11.3) has been checked against it up to 256K and with the multi-chunk loop forced, but the 512K - 1M
  ladder has not been rerun with it.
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

## 11. Profiling, card ceilings and the split-key decode attention (measured on this machine, 2026-11-21)

Raw outputs: `results/prefill_sections_16k.txt`, `results/decode_ablation_16k_old_kernel.txt`, `results/card_bench.txt`,
`results/attn_numerics.txt`, `results/decode_128k_new_vs_old.txt`, `results/decode_curve_fakepos.txt`,
`results/longctx_262144_att2.json`. Tools: `INK2_PROF`, `INK2_ABL`, `INK2_FAKE_POS`, `INK2_ATTN_CMP`, `INK2_ATTN_NOISE`,
`INK2_ATTN_OLD`, `INK2_ATTN_GY` in the engine (measurement hooks, off by default); `scripts/run_ink2.bat`,
`decode_matrix.sh`, `decode_long.sh`, `decode_curve.sh`; `tests/card_bench.cpp` (`scripts/build_card_bench.bat`).

### 11.1 Where the time goes (before the new decode kernel)

Prefill of 16,384 tokens (chunk 2048, `--tc 1`, `i8r`), section times measured with a stream synchronisation at each probe
(shares, not totals; the probed run took 9,749 ms against 9,760 ms for an unprobed one). FLOP counts are calculated from the model
dimensions, the rates are those FLOPs over the measured time.

| Section | Time | Share | Rate (calculated FLOPs / measured time) |
|---|---|---|---|
| q/k/v/gate/rel projection GEMMs (hipBLAS GemmEx, f16 in, f32 out) | 3,386 ms | 34.7 % | 9.3 TFLOP/s |
| MoE (router, grouped expert GEMMs, streaming) | 2,549 ms | 26.1 % | 39 TFLOP/s |
| attention kernel `kb_attn_tc` | 1,383 ms | 14.2 % | 15 TFLOP/s |
| WHT, gate multiply, output projection | 1,095 ms | 11.2 % | 10 TFLOP/s |
| attnres / loop gates before attention | 608 ms | 6.2 % | |
| clip, WHT, short convs, KV store, rel logits | 281 ms | 2.9 % | |
| residual + attnres before MoE | 278 ms | 2.8 % | |
| conv + residual after MoE, other | 169 ms | 1.7 % | |

The dense attention projections, not the MoE, dominate a short-context prefill (46 % of the time in two GEMM calls).
At 16K the attention kernel runs at 15 TFLOP/s; the 24.8 TFLOP/s of section 10 is the fit at 1M.

Decode, 16K context, one token (graph path), 14.25 ms/token. Each part was skipped in turn (wrong output, timing only; the
parts overlap, so the differences do not add up):

| Part | ms per token | Share |
|---|---|---|
| attention kernels (48 applications) | 2.9 | 20 % |
| expert products | 3.7 | 26 % |
| wo product | 1.5 | 11 % |
| unembedding | 1.7 | 12 % |
| everything else (q/k/v GEMV, router, attnres, loop gates, norms, convs, ...) | 5.7 (all four above skipped) | 40 % |

The attention kernel read 363 MB of KV in 2.9 ms (about 125 GB/s counted once); the unembedding reads 0.92 GB in 1.66 ms
(554 GB/s).

### 11.2 What the card delivers (`tests/card_bench.cpp`)

| Measurement | Result |
|---|---|
| Read-only streaming, 512 MiB - 2 GiB | 922-933 GB/s (96 % of the 960 GB/s specification) |
| Copy 1 GiB -> 1 GiB | 741 GB/s of read + write traffic |
| Read-only, 32-64 MiB (Infinity Cache) | 2.2-3.1 TB/s |
| Raw WMMA f16 -> f32, no memory traffic | 117-123 TFLOP/s |
| Empty kernel, plain stream / HIP graph (Windows) | 1.65 us / 0.97 us per kernel; graph capture works |
| hipBLAS GemmEx, q/k/v shape (n 8664, K 2304, T 2048): f16 -> **f32** (the engine's call) | 11.1 TFLOP/s |
| same, f16 -> **f16**, f32 accumulate | 92.5 TFLOP/s (T 4096: 86.8, T 8192: 88.6) |
| same, bf16 -> f32 | 10.7 TFLOP/s |
| wo shape (n 2304, K 3072, T 2048): f32 out / f16 out | 12.2 / 32.1 TFLOP/s (T 8192: 11.8 / 59.1) |

Consequences: the bandwidth ceiling for decode is about 925 GB/s, not the 600-650 GB/s derived from public benchmarks; the
projection GEMMs of the prefill are slow because of the f32-output GemmEx path, not because of the hardware (not yet
changed: it needs an accuracy check, see 11.5); the 5.7 ms "everything else" part of decode is not launch latency (about
1000 kernels x 1-1.7 us is 1-1.7 ms), it is the run time of small, low-parallelism kernels.

### 11.3 Split-key decode attention (`k_attn_part2`, `k_attn_merge2`, `--kv i8` / `i8r`)

One block serves one KV head and its 3 query heads, so every K / V byte is read once (the previous kernel read it once per
query head), with 16-byte loads and up to 8 key rows in flight per lane. The work follows the current length (read from
`d_pos`, so the captured graph keeps working): a block walks the chunks `y, y + gridDim.y, ...` below `ceil(span / 512)` (128 keys for
the sliding-window layers); the merge runs 4 chunk strides per head in parallel and visits only the valid chunks. The
previous kernels remain for `--kv f32 / f16` and as `INK2_ATTN_OLD=1`.

Numerics (`results/attn_numerics.txt`): run on the same inputs on every call of 1,800 positions x 48 layer applications, the
two kernels differ by a mean relative 3.0e-7 / 3.1e-7 (global / sliding layers), maximum absolute difference 7.2e-6 against
values up to 10. The multi-chunk loop (needed only beyond 256K with the default grid) was forced on a 16K prompt with 4 and
with 1 block per KV head: mean relative difference 4.0e-7 / 3.2e-7.

Speed, decode (greedy, `i8r`, graph path):

| Context | Previous kernel | New kernel | How |
|---|---|---|---|
| 16K | 72.9 tok/s | 81.4 tok/s | real prefill, 200 tokens |
| 128K | 47.4 tok/s | 62.8 tok/s | real 131,072-token prefill, 100 tokens, 95 % of experts cached |
| 256K | 17.9 tok/s (784 ms per 14 tokens, 93 % of experts cached) | 55 tok/s (255 ms per 14 tokens, 93 % of experts cached) | retrieval run, real prefill, 5/5 passed, answers identical to the earlier run; this run also had the fp16-output prefill GEMMs of 11.6, the decode code is the same as in the next row |
| 256K, an earlier run | | 35 tok/s (about 400 ms per 14 tokens) | same decode code, 5/5 passed; its expert-cache size was not logged (the engine log was overwritten), so the difference to the row above is unexplained |

Decode time per token against the position, without a long prefill (`INK2_FAKE_POS`: the generation starts at position N over a
zeroed cache, so routing is constant and expert-cache misses are not included; at 131K it reproduces the real runs):

| Position | Previous | New | Gain |
|---|---|---|---|
| 65,536 | 16.9 ms | 13.8 ms | 1.22x |
| 131,072 | 21.0 ms | 15.9 ms | 1.32x |
| 262,144 | 29.1 ms | 20.9 ms | 1.39x |
| 524,288 | 47.2 ms | 29.1 ms | 1.62x |

The slope (about 2.1 ms per 65,536 positions for 1.1 GB of KV) is 527 GB/s for the new kernel against 250-270 GB/s for the
previous one, and against 925 GB/s measured streaming. Two real 256K runs with the same decode code gave 28.6 ms and 18.2 ms per
token (the fake-position figure is 20.9 ms); the 18.2 ms run had 93 % of the experts cached, the cache size of the 28.6 ms run is
unknown. A smaller expert cache is not the explanation (the cache was 93 % in the slow runs too and the expert bytes fetched were identical to
the fast runs); section 11.8 finds, for one of the slow runs, a buffer moved out of the full card instead, and a second slow state with no eviction; decode speed at long
context varies between engine processes for reasons that are only partly understood. The 1M configuration has not been run with the new kernel: extrapolating the slope and the measured 1.8 GB of
expert fetch per token gives roughly 10 tok/s (calculated, not measured).

### 11.4 The engine amplifies rounding-sized noise to KL 1e-3

The logits of 1,800 positions (per-token path) with the previous and the new kernel differ by a mean KL of 1.05e-3 (top-1
agreement 98.56 %, 14 % of the (layer application, position) expert sets differ). The control: the previous kernel with
random relative noise of mean 3e-7 injected into its attention output (`INK2_ATTN_NOISE`) gives 1.00e-3, 99.00 % and 13.7 %
against itself. The runs are otherwise bit-for-bit repeatable (old vs old and new vs new: identical logits). So a change of
fp32-rounding size already moves the expert routing and the logits by about the size of the engine's KL against the
llama.cpp CPU reference (1.4e-3 .. 3.0e-3, section 3): logit-level comparisons cannot tell kernels apart below roughly
1e-3 KL, and the per-call comparison above is the sharper check for a kernel change.

### 11.5 Open items from these measurements

* Prefill projection GEMMs (46 % of a 16K prefill): applied with fp16 output and checked, see 11.6.
* Prefill attention kernel (20 % of a 16K prefill, 15 TFLOP/s): replaced by the fused relative-bias kernel for the int8 KV caches, see 11.7.
* Decode: the new attention kernel streams at 527 GB/s, the weight GEMVs at 440-554 GB/s, against 925 GB/s; the 5.7 ms of small
  kernels is the largest remaining part at short context.
* 1M with the new decode kernel, and the 512K / 768K / 1M retrieval ladder, have not been rerun.
* Slow 256K decode state: one cause identified as probable (the unembedding matrix evicted from the full card; guard built, tested on a simulated eviction only); a second slow state (e2, +19 ms per token, no eviction visible) is unexplained, see 11.8.

### 11.6 Prefill projection GEMMs with fp16 output (`hgemm`, `--tc 1`)

The q/k/v/gate/rel projection and the output projection of the prefill call hipBLAS `GemmEx` with fp16 inputs, fp32
accumulation and, until now, fp32 output; that call runs at 9-12 TFLOP/s on gfx1100 (11.2). The product is now written as fp16 (fp32
accumulation unchanged) and widened to the engine's fp32 buffers by a small kernel; the inputs of this path were already rounded to
fp16. `INK2_GEMM_F32OUT=1` selects the previous call. The path is on by default.

Speed (`results/prefill_sections_16k_f16out.txt`, same procedure as 11.1):

| | fp32 output | fp16 output |
|---|---|---|
| 16K prefill (chunk 2048) | 9,694 ms, 1,690 tok/s | 6,768 ms, 2,421 tok/s (+43 %) |
| q/k/v projection section | 3,318 ms | 1,034 ms |
| WHT, gate multiply, output projection section | 1,083 ms | 384 ms |
| 128K prefill | 100.5 s, 1,305 tok/s | 78.3 s, 1,673 tok/s (+28 %) |
| 256K prefill (retrieval run) | 266-272 s | 220 s |
| decode (any context) | unchanged | unchanged |

The sections gain less than the 8x of the stand-alone GEMM because they also contain the weight and input conversions and the
widening of the output. After this change a 16K prefill spends 37 % in the MoE, 20 % in the attention kernel (15 TFLOP/s),
15 % in the q/k/v GEMMs, 10 % in the loop gates (fp32 products), 6 % in the output projection.

Accuracy (`scripts/kld_engine.sh`, `results/kld_engine_*.txt`): the engine's logits against the llama.cpp pure-CPU reference on the four
512-token chunks of section 3 (`--tc 1 --kv f16`); the "before" column reproduces section 3 exactly.

| Chunk | mean KL before | mean KL fp16 output | top-1 before | top-1 fp16 output |
|---|---|---|---|---|
| 0 | 0.001437 | 0.001639 | 98.04 % | 98.04 % |
| 1 | 0.001653 | 0.001201 | 98.04 % | 98.43 % |
| 2 | 0.001977 | 0.002241 | 98.82 % | 98.43 % |
| 3 | 0.003014 | 0.002496 | 96.47 % | 96.08 % |
| mean | 0.00202 | 0.00189 | 97.84 % | 97.75 % |

Two chunks rose, two fell, by 13-27 %: inside the noise floor of 11.4, so no degradation is visible, but this test cannot show an
improvement or rule out an effect much below KL 1e-3. Overflow headroom (`INK2_H16_CHECK=1`, 128K prefill): the largest fp16 product
is 29.7 against the limit 65,504, no value above 60,000 or not finite. The 256K retrieval run with this path passed 5/5
(`results/longctx_262144_gemm16.json`, answers identical to the earlier runs). This is a change of intermediate rounding only (weights, KV
cache, layers and loop passes are untouched), but it is a precision change relative to the fp32-output call. At 1M the per-token
term of the prefill is PCIe-bound (section 10), so a shorter 1M prefill is not expected from this change (not measured).

### 11.7 Fused relative-bias flash attention in the prefill (`ink2_relpos_fa.h`, int8 KV)

The prefill attention (`kb_attn_tc`: 64 queries x one KV head, 32-key tiles, K / V widened through fp32, scores through shared memory,
the bias read per score from a dense `[T][NQ][1024]` table that `kb_rel_logits` writes at every call, 200 MB at T = 2048) is replaced,
for `--kv i8 / i8r` and prefill rows (T > 8), by the kernel of `kernels/relpos_fa.cuh` adapted to the engine: it reads the engine's int8
codes and per-64 fp16 scales directly (same fp16 operands: the dequantisation is the fp32 product rounded once to fp16, bit-identical to
`kb_attn_tc`), computes `bias = sum_r rs[t][h][r] * rel_proj[r][dist]` inside the kernel from a transposed copy of `rel_proj`
(no table), starts the softmax at the per-query sink logit as before, and handles the sliding-window layers (window mask, ring rows
`position % cap`). `kb_attn_tc` stays for the speculative verify blocks and for `--kv f32 / f16`; `INK2_RELFA=0` selects it for
the prefill too; `INK2_RELFA_CMP=1` runs both on every call and compares.

Numerics (`results/relfa_numerics.txt`, 16,384-token prefill, same inputs on every call, chunks of 2048 and of 1000 so that T is not a
multiple of 32 and the last chunk is 384): mean relative difference 5.1e-6 (global layers) and 6.7e-6 / 8.7e-6 (sliding layers), largest
absolute difference 7.5e-4 against values up to 4.9, no non-finite value; that is the size of an fp16 rounding of the probabilities with a different
tile partition. Against the llama.cpp pure-CPU reference with the deployed `i8r` cache (`results/kld_engine_i8r_relfa.txt`):

| Chunk | mean KL `kb_attn_tc` | mean KL fused | top-1 `kb_attn_tc` | top-1 fused |
|---|---|---|---|---|
| 0 | 0.001797 | 0.001777 | 99.22 % | 98.82 % |
| 1 | 0.002101 | 0.001822 | 98.43 % | 97.65 % |
| 2 | 0.003474 | 0.002518 | 98.04 % | 100.00 % |
| 3 | 0.003267 | 0.003156 | 97.65 % | 97.25 % |
| mean | 0.00266 | 0.00232 | 98.34 % | 98.43 % |

All four chunks are equal or lower, inside the noise floor of 11.4: no degradation is visible, an improvement cannot be claimed. (The `i8r`
cache itself costs about 0.0007 of KL against the reference compared with the fp16 cache: 0.00189 in 11.6 against 0.00266 here.)

Speed (`results/prefill_sections_16k_relfa.txt`, retrieval JSONs in `results/`):

| | `kb_attn_tc` | fused |
|---|---|---|
| 16K prefill | 6,758 ms, 2,425 tok/s | 5,950 ms, 2,753 tok/s (+14 %) |
| attention kernel section, 16K | 1,430 ms (15 TFLOP/s) | 789 ms (27 TFLOP/s) |
| clip / WHT / convs / KV store / rel-logits section, 16K | 306 ms | 169 ms |
| 128K prefill | 78.3 s, 1,673 tok/s | 58.1 s, 2,255 tok/s (+35 %) |
| 128K retrieval run (harness): prefill / question prefill / 14-token decode | 100.6 s / 285 ms / 292 ms (before 11.6) | 56.8 s / 180 ms / 201 ms, 5/5 |
| 256K retrieval run: prefill | 220 s | 158 s (1,658 tok/s average), 5/5, answers identical |

Together with 11.6, a 256K prefill went from 272 s to 158 s (963 -> 1,658 tok/s average) and a 128K prefill from 100.6 s to 56.8-58.1 s.

Decode at 256K after this change, with decode code identical to 11.3: the harness gave 927 ms per 14 tokens (15 tok/s) in this
run, against 255 ms in the run before and 400 / 784 ms in earlier ones; a standalone real 262,000-token run (not the harness) gave 50.2 tok/s
(100 tokens, 13.0 MB of experts fetched per token, 93 % of the experts cached, VRAM use 23.98 of 23.98 GiB), the fake-position
measurement 19.7 ms per token (50.7 tok/s), and the harness at 128K is normal (201 ms per 14 tokens). The spread of the 256K harness
runs is therefore not caused by the decode kernel; section 11.8 traces it to a buffer (probably the unembedding matrix) that Windows moved out of
the full card during the prefill (one cause of the spread; a second slow state without an eviction was seen later). `dwm.exe` showed 7.2 GiB allocated when checked afterwards
(3.3-4.7 GiB in earlier sessions); that per-process figure is not all resident in VRAM (11.8).

Not done: the kernel reaches 27 TFLOP/s at 16K against 43-46 TFLOP/s stand-alone on long global layers (the sliding layers pay the
16-FMA bias for every score and have not been optimised); the 1M configuration and the 512K - 1M ladder have not been run with it, and a
1M prefill is not expected to shrink by the same factor because its per-token term is PCIe-bound (section 10). The stand-alone
`kernels/relpos_fa.cuh` keeps the llama.cpp q8_0 layout; the engine copy is `strata-ink2/engine/src/inkling2/ink2_relpos_fa.h`.

### 11.8 The 256K decode spread: a buffer moved out of a full card (investigated 2026-11-22)

Raw records: `results/slow_state/`. Tools (engine, off by default): `INK2_SERVE_STATS=1` (one stderr line per `--serve` request: expert
bytes fetched, free VRAM; plus a read-speed audit of every allocation of 32 MiB or more and a timing of the decode unembedding product),
`INK2_SERVE_AUDIT_EVERY=N`, `INK2_UNEMBED_HOST=1` (puts the unembedding matrix into pinned host memory on purpose),
`INK2_UNEMBED_GUARD` / `INK2_UNEMBED_SLOW_MS` (the guard below); `tests/ink2_serve_probe.py` (one prefill, then chained 14-token requests, as the
retrieval harness does), `scripts/sample_gpu_mem.ps1` (Windows GPU memory counters every 2 s).

**What was observed (measured).** Decode at 256K comes in states chosen per engine process: fast (about 19 ms per token) or slow (38-66 ms per
token; more than one cause, see the follow-up below). Within a process the speed is constant: 21 requests of probe a all took 917-934 ms per 14 tokens. It does not come from expert-cache misses: the
expert bytes fetched per request are identical in the slow runs (a, c) and in the fast run (b) (500.9, 427.0, 271.0, 188.9, ... MB), and slow
requests that fetched 0 MB took as long as the others. The 256K harness runs of earlier sections with the same decode code (400, 255 and 927 ms per 14 tokens)
are the same effect (the 784 ms run had the previous decode kernel, a different cause); the fast state was also seen in a standalone run and in the harness at 128K.

**What happened in a natural slow run (probe c, before any stress was applied).** The memory sampler shows, about 81-85 s into the engine's life (during the
prefill), the engine's dedicated VRAM falling from 22.34 to 21.41 GiB and its shared (system) GPU memory rising from 14.69 to 15.62 GiB: 0.93 GiB moved out of
VRAM, at the time other processes' VRAM use grew from 1.1 to 1.3-2.1 GiB on a card that was already 23.8 of 24 GiB full. It never moved back. The allocation audit
that followed found one 883 MiB buffer reading at **29 GB/s** (PCIe speed), at every audit after request 0, while before the engine was ready it read at VRAM speed.
In the fast run (b) nothing moved: engine VRAM stayed at 22.34 GiB, all eight global KV buffers read at 726-1217 GB/s and no buffer was below 400 GB/s (the
smallest windows, 37-144 MiB, gave unusable timings in every run, some of them negative: the audit is only reliable for 256 MiB windows and larger).

**Cost, measured directly.** 883 MiB is exactly the size of the unembedding matrix (201,024 x 2,304 x 2 bytes), which every decoded token reads (0.92 GB).
Placing it in pinned host memory on purpose (`INK2_UNEMBED_HOST=1`, `--vram-reserve-mib -1` so that no pinned expert memory competes for Windows' ~15.8 GiB
pinned limit; `results/slow_state/guard_test_standalone.txt`) makes its product take 32.1 ms instead of 1.05 ms and decode drop from 82.1 to 23.0 tok/s
(+31 ms per token); in serve mode every request takes 40.1 ms per token against 11.2 ms. The extra of the natural slow runs (+39 ms in c, +46 ms in a, at 256K)
is of that size and shows the same constant-over-requests pattern.

**Probable, not proven.** That the buffer Windows moved in the natural runs was the unembedding matrix: it matches in size and in speed, but the audit's
pointer label was added after probe c, and a later attempt to catch a natural slow run with the label and the direct timing was cut short (below). That the
trigger was a growing neighbour program: other processes' VRAM use grew from 1.1 to 1.3-2.1 GiB around the event, but the compositor's figure for that run is unknown
(a sampler bug, see the follow-up below). Why the least recently used big buffer is the unembedding: during a
prefill it is used only by the last row of the last chunk (an explanation of the choice, not a measured one).

**Side findings.** (1) With another process holding 3 GiB of VRAM the engine crashed at its first request twice (`CUDA unspecified launch failure`: during probe c
once the hog started, and in the next attempt where the hog was already present); in that second attempt the audit found the tail of the 10.9 GiB NVFP4 expert pool
reading at 36 GB/s before the engine was even ready, i.e. part of one allocation already in system memory: the engine does not cope with that. (2) That experiment (a
3 GiB test process that I started without asking) drove the machine's free RAM to 0.0 GiB for about 45 s, and because the driver crashed before its cleanup the process stayed
alive for ~16 minutes and made the next retry loop fail; it was stopped and the machine checked clean. Such stress tests are not part of the procedure any more
(`tests/vram_hog.cpp` is kept only because this section describes it; do not run it on a machine in use).

**Mitigation: the unembedding guard (`unembed_guard`, on by default, `INK2_UNEMBED_GUARD=0` disables; not used with `--spec`).** After each prefill (and once
after a standalone prefill) the decode unembedding product is timed (best of 2, about 2 ms when healthy). When it takes more than 8 ms (`INK2_UNEMBED_SLOW_MS`) the matrix
is copied into a new VRAM allocation; if the product with the new copy is less than half as slow and below the threshold the old buffer is released and the captured
decode graph (it holds the pointer) is rebuilt, otherwise the old matrix is kept and a message says so. Tested with the matrix in pinned host memory (the same
PCIe path as an evicted buffer; `results/slow_state/guard_test_standalone.txt`, `guard_test_serve.txt`):

| 16K prompt, matrix in system memory | product | decode |
|---|---|---|
| guard off, standalone | 32.1 ms | 23.0 tok/s |
| guard on, standalone | 32.1 -> 1.03 ms after the repair | 81.0 tok/s (normal: 82.1), 200 generated tokens identical to the normal run |
| guard off, serve mode, 5 requests | | 40.1-40.3 ms per token every request |
| guard on, serve mode, 5 requests | 32.1 -> 1.05 ms after request 0's prefill | 11.1-11.5 ms per token every request |
| normal, guard on | 1.05 ms (no action) | 82.1 tok/s |

Limits: the test simulates the evicted state with pinned host memory, not a real Windows eviction; a real one has not been repaired yet because no natural slow state
was caught after the guard existed. The repair needs 883 MiB of VRAM that is actually free (on a full card the new allocation can itself end up in system memory; then the guard
keeps the old matrix). The guard watches only the unembedding: if Windows moves another buffer (a KV slot, an expert pool tail) the audit (`INK2_SERVE_STATS=1`) shows it but nothing
repairs it. Not changed: the default `--vram-reserve-mib` (0 in the server). A reserve of 1-2 GiB would leave room for a growing neighbour at 256K at the cost of expert cache, but
at 1M the pools already hold only 0.25 GiB and there is no room to give. Closing GPU-heavy programs before a long run (README) remains the first measure.

**Follow-up: three clean attempts after the guard existed (`results/slow_state/probe_e1..e3`, `catch_eviction_summary.txt`; no stress of any kind).** The aim was to
catch a natural eviction and see the guard repair it. None happened, and one attempt was slow for a different reason:

| Attempt | Decode per token | Expert cache / bytes fetched | Audit | Unembedding product | Guard |
|---|---|---|---|---|---|
| e1 | 19.5-21.4 ms (fast) | backed off to 85 % (pools did not fit physically), twice the bytes of e3 (990 MB in request 0) | clean | 1.04 ms | silent |
| e2 | **37.4-38.4 ms (slow)** | normal, 93 %, bytes identical to e3 | clean (all KV buffers 816-1370 GB/s, expert pools and unembedding healthy) | 1.04 ms | silent (correctly) |
| e3 | 18.6-19.4 ms (fast) | normal, 93 % | clean | 1.05 ms | silent |

So the slow state has more than one cause. The unembedding being moved out of VRAM explains probe c (audit showed the buffer at 29 GB/s) and accounts for +31 ms per token when it
happens; e2 is a second state of about +19 ms per token (a factor 2.0 over e3 in all four requests) that this investigation does not explain: it was constant while the bytes fetched per
request fell from 35.8 to 13.5 MB per token (so it is not the host fetches), the engine's dedicated VRAM never moved in the sampler (22.34 GiB throughout), no audited buffer of 32 MiB or more was
slow, and the CPU load during decode was similar to the fast attempts. Not excluded: a buffer under 32 MiB (the audit does not cover the 24 output-projection matrices of 14 MiB,
the sliding-window rings, small weights) placed in system memory; a lower GPU clock during the token-by-token decode (the audit and guard measure with back-to-back kernels, which
may raise the clocks); host-side per-token delays. Probe a's extra of 46 ms is larger than the unembedding's 31 ms alone, so a second component probably overlapped there too.

Corrections to the explanation above. (1) The memory sampler of probes b and c had a bug (a process listed under two adapter IDs, as `dwm.exe` is, got its value overwritten by the second, empty
instance): the `dwm` column of those CSVs is 0 and the `other` column leaves the compositor out. The statement that the trigger of probe c's eviction was "other processes' VRAM growing" therefore rests on the
non-compositor processes only (1.1 to 1.3-2.1 GiB around the event); the compositor's figure is unknown for that run, and the adapter totals leave room for only about 0.3 GiB of it. The fixed sampler shows
`dwm.exe` at 7.2-7.7 GiB allocated in every e* run while the adapter total stayed at 22.9-23.9 GiB with the engine at 21-22.3 GiB: the per-process figure counts memory that is not all resident in VRAM, so
it must not be read as VRAM taken from the engine. (2) The "growth of another program" trigger is therefore a hypothesis consistent with the timing, not an established cause.

What would settle the open part: sample GPU engine utilisation during a long continuous decode (busy GPU = clock or memory, idle gaps = host side), extend the audit to buffers of 1 MiB and more with batched
timing (windows below 256 MiB give unusable single-launch timings), and keep the guard and statistics on in the long-running server so that the next natural slow state is recorded with all of this.

**Second follow-up: per-token accounting, four more clean attempts (`results/slow_state/probe_f1..f4`; no stress).** The engine now prints, with `INK2_SERVE_STATS=1`, one `[serve-tok]` line per request:
the GPU time of each decode-graph launch (events), the host time of the rest of a decode step, the sampling time, and the shader clock (a one-thread probe kernel after the graph reads `clock64`,
a 20-bit counter, over about 10 us against the 100 MHz wall counter). Calibration of the probe (stand-alone test, not kept in the repository): 1.2 GHz for a lone wave on an idle card, 2.5-2.9 GHz
under full load, so it is a relative indicator of the power state, not an exact frequency. Its purpose is to tell the three open candidates apart the next time a slow state shows up:
GPU busy and slow (clock or memory), GPU fine and the host adds time, or a buffer in the wrong place.

All four attempts were fast, so there is nothing to compare yet; this is the reference for the fast state at 261K (four attempts, four requests each):

| Quantity per decode step | f1-f4 (fast state) |
|---|---|
| Decode time per token as the engine reports it | 18.6-20.2 ms |
| Whole step on the host (launch, copies, wait) | 20.0-21.6 ms |
| Decode graph on the GPU (events) | 18.3-19.5 ms on average, single steps 17.7-21.6 ms |
| Rest of the step (host side: position and embedding upload, graph launch, logits copy) | 1.5-2.1 ms |
| Sampling and printing the token | 0.02-0.05 ms |
| Shader clock after the graph | 2870-2970 MHz on average (single reads 2757-3220) |
| Unembedding product | 1.03-1.07 ms in all 16 requests |
| Prefill of 261,000 tokens | 155.8-156.5 s in all four attempts |

Counting both series, 7 natural attempts since the guard existed: 1 slow (e2), 0 evictions. The slow state is therefore rare (about one in seven here) and a hunt for it costs about 6.5 minutes of GPU time per attempt.
A by-product: the host part of a step is 1.5-2.1 ms (8-9 % of a 256K step; 1.65 ms of 12.1 ms, 14 %, at 16K). The graph itself is not the only cost; keeping the position, the embedding and the argmax on the
device might remove part of it (not tried; this accounting does not split the 1.5-2.1 ms into its pieces).

**Third follow-up: the second slow state caught with per-token accounting (`results/slow_state/probe_g1..g4`, `catch_eviction_summary_g.txt`).** Three fast attempts (g1-g3), then g4 was slow:
37.4-38.3 ms per token, the same figures as e2 (37.4-38.4 ms), in all four requests. Fast and slow side by side (request 1-3 averages, 13 steps each):

| | g1-g3 and f1-f4 (fast) | g4 (slow) |
|---|---|---|
| Decode graph on the GPU | 18.3-19.5 ms | **38.5-39.4 ms** (2.0x) |
| Host side of the step (uploads, launch, copy) | 1.5-2.1 ms | 1.7-1.9 ms |
| Sampling and printing | 0.02-0.05 ms | 0.03-0.04 ms |
| Shader clock after the graph | 2.7-2.95 GHz mean, 2.58-3.22 single reads | **3.14-3.16 GHz**, 3.14-3.17 single reads (very steady) |
| Unembedding product | 1.03-1.07 ms | 1.04-1.06 ms |
| Audit, all allocations of 32 MiB or more, KV slots | 816-1370 GB/s, healthy | 849-919 GB/s, healthy |
| Startup (expert slots, VRAM in use, offload line), bytes fetched per request | identical | identical |
| Engine dedicated VRAM in the sampler | 22.34 GiB at most | 22.34 GiB at most |
| Prefill of 261,000 tokens | 155.8-157.1 s (e series 158.0-159.8 s) | 160.5 s (inside the e series' range: not a clear difference) |

What this settles, and what it does not. The host is not the cause (its part is the same) and a low shader clock is not the cause (the clock is higher and steadier than in the fast runs). The whole difference
is inside the GPU time of the decode graph, a factor of 2.0 in two independent occurrences (e2 and g4). A shader clock at its maximum together with half the speed fits a memory-bound slowdown (less
power drawn, so the core boosts), but that is a reading of one number, not a measurement; the card's memory clock cannot be read from inside a kernel, and the streaming audit (900 GB/s on every audited buffer) does
not show the slowdown, so whatever is slow is something the audit does not exercise (short, scattered reads; a buffer under 32 MiB; the memory clock during the graph's many short kernels; page size of the allocations).
Not measured: which kernels of the graph are slower, and whether the slowdown depends on the context length. A context-length check inside a slow process (`--tail-short`, added to the probe and to
`catch_eviction.sh` but not yet run) and per-section device timestamps inside the decode graph are the two ways to find out.

### 11.9 Second round of speed work (2026-11-22): measured, kept and dropped (short contexts only; raw outputs in `results/round3/`)

Every number below is from a run on the RX 7900 XTX at 8K to 32K context. No 128K or longer run was made in this round.

**Decode: where a step goes (`INK2_DEC_SECTIONS=1`, one-thread stamp kernels inside the decode graph, 8K prompt, device ms per token).** The stamps cost about 3.5 us each
(about 0.17 ms per section over 48 layer applications, 1.9 ms in all), so the sections are slightly too long and the total is not a speed figure.

| Section | ms per token | Bytes it must read | Speed it reached (calculated) |
|---|---|---|---|
| q/k/v projection | 2.5-2.8 | 40 MB per application | about 700 GB/s |
| expert products (NVFP4 + MXFP8) | 3.0 | 36 MB per application | about 600 GB/s |
| wo | 1.3 | 14 MB per application | about 590 GB/s |
| unembedding | 1.03 | 0.92 GB | 890 GB/s (the card's streaming limit is about 925) |
| gates, router, expert cache, tails, copies (about 12 small kernels per application) | about 3.2 (about 2 without the stamps) | little | launch-bound |
| attention at 8K | 1.0 (0.42 on the 8 global applications, 0.57 on the 40 sliding ones) | | |

Between two decode graphs the GPU idles 0.9-1.0 ms (8% of a 12.2 ms step); the graph launch call takes 0.5-0.75 ms on the host (about 1,300 graph nodes).

| Change | Result |
|---|---|
| Host side of a step: pinned staging for the embedding row, position and logits, event poll instead of a blocking copy (`INK2_DECODE_SYNC=1` is the old path) | step 12.36 -> 12.19 ms (-1.4%); logits identical to the old path for 100 decode steps; kept |
| Weight loads issued before the block stages x, U = 1, 2, 3, 4, 6 chunks in flight, in the bf16, NVFP4 and MXFP8 GEMVs (bit-identical results) | device total 12.27-12.58 ms against 12.30 for the old kernels; no gain, reverted |
| `INK2_GEMV_MINB`, `INK2_RPW`, `INK2_SEL_RPW` sweeps | the defaults are the best of the sweep; unchanged |
| `hipGraphUpload` after instantiating the decode graph | launch call 0.51 -> 0.59 ms; dropped |

What would still help the decode is fewer, fused small kernels (about 1 ms, never tried) and a lower graph launch cost with it; the weight kernels are at 600-700 GB/s, and the load issue order is not what limits them.

**Prefill (32K prompt, 2048-token chunks).**

| Change | Result |
|---|---|
| Fused attention: next tile's int8 codes fetched into registers during the arithmetic | the kernel needs 256 VGPRs and spills 87: 2233 -> 2885 ms, reverted |
| Fused attention: 1, 2, 3 query tiles of 16 per block | 3674 ms, 2144 ms, and 3 does not fit the 64 KB of LDS (65.8 KB); 2 stays |
| Gate "down" product (64 outputs, K = 4608, one SGEMM at 1.7 TFLOP/s) as 18 strided-batched split-K SGEMMs plus a fixed-order sum (`INK2_GATE_SPLITK`, default 18) | that step 1115 -> 344 ms of the profile; clean A/B of the whole prefill: 11,038 and 11,141 ms -> 10,591 and 10,612 ms, i.e. +4.5% (2,955 -> 3,090 tok/s). KL against the CPU reference over 4 chunks of 512: 0.00227 (one SGEMM) and 0.00230 (split), the same noise floor as section 11.7. Kept. |
| Prefill chunk size 1024, 2048, 4096, 8192 | 2,814, 3,024, 2,921 tok/s; 8192 printed no result (not investigated); 2048 stays |

Correction: the message of commit `56785b8` in strata-ink2 says "+9.7%". That number compared a profiled run (every probe synchronises) with an unprofiled one; the clean figure is the +4.5% above.

Prefill profile at 32K after the change (INK2_PROF=1, shares not totals): expert GEMM gate/up 23.5%, expert GEMM down 12.3%, attention kernel 18.3%, q/k/v GEMMs 12.7%, wo and gate multiply 6.6%,
message gates 9.2% (rms2 2.0, down 2.9, fg 1.8, mix 2.6), router + plan 2.9%, SwiGLU 2.1%, combine 2.0%, expert-input gather 1.0%. The expert GEMMs do about 47 TFLOP/s of useful work
(about 60 with the 25% padding of 64-row tiles at 128 rows per expert). Not done: fusing SwiGLU into the first expert GEMM, smaller remainder tiles, a faster attention kernel for the far tiles.

**State snapshots (`SAVE <path>` / `LOAD <path>` in `--serve`, `tests/ink2_snapshot_test.py`).** Saves the KV rows of the global slots, the rings of the sliding slots, the conv histories, the token list and the last logits.
Test at 8,000 tokens: 416 MB written in 172 ms (2.4 GB/s), read in 123 ms (3.4 GB/s); a fresh engine process after `LOAD` produced the same 24 greedy tokens as the engine that had made the snapshot, and its request
prefilled only the 42 new tokens (599 ms including the first-call set-up of that process; the full prefill of the 8,065 tokens took 2,711 ms). A snapshot of a 1M-token state is about 18 GB; at these rates that is 7 s to write and 5 s to read
(calculated, not measured at that size; it needs 18 GB of disk). A snapshot made with another KV format or chunk size is refused and the engine then prefills from scratch. Not supported with `--spec`.

**The 1M memory regime, without a long run.** (a) Expert cache policy on real text: routing of 3,500 diverse tokens (repository docs, `--record-routing` through the decode path) replayed against caches, MB fetched per decoded token
(nothing cached would be 1,840 MB: NVFP4 1,577 + MXFP8 263):

| Cache size (share of all experts) | LRU (the engine's) | LFU | Belady (offline optimum) |
|---|---|---|---|
| 2% | 1,839 | 1,557 | 1,173 |
| 5% | 1,334 | 1,301 | 707 |
| 10% | 740 | 1,027 | 429 |
| 20% | 448 | 685 | 227 |
| 28% | 318 | 508 | 148 |
| 50% | 122 | 210 | 47 |

At 2 % no policy gets below 64 % of the uncached traffic, even with knowledge of the future; at 5 % LRU needs 73 % and the offline optimum 38 %, at 10 % 40 % and 23 %. The 1M runs had 5-9 % of the experts cached. LFU is worse than LRU from 10 % up and I did not find an online policy between LRU and the optimum, so the cache policy is not changed.
(b) Streaming speed with `--vram-reserve-mib` (the engine refuses pools under 64 slots each, so 13-18% of the experts is the smallest I could emulate): at 32K with 18% cached, 11.1 MB/token streamed in the prefill and 547 MB/token in the decode;
prefill 2,067 tok/s against 3,090 with 98% cached, decode 31 against 76 tok/s. The prefill moved 396 GB in 15.9 s, 25 GB/s, which is the PCIe rate: the streaming is not badly hidden, it is at the line rate,
and the host's wait for the table copies (14.8 s of that run) is the host waiting for the GPU. So at 1M the decode is bound by about 1.84 GB of expert bytes per token over PCIe (calculated from the replay: about 63 ms at 29 GB/s) plus about 19 ms of attention over the 17.7 GB KV.

**Speculative decoding.** Downloaded `mtp.safetensors` (635,801,416 bytes, sha256 7c3b6513...a10a1d2, matches the Hugging Face listing) from thinkingmachines/Inkling-2-Mini into the model directory; `--spec 1` runs on HIP.

| Prompt | Plain decode | `--spec 1` | Drafts accepted per verify |
|---|---|---|---|
| 3,500 tokens of real text, 96 generated | 84.5 tok/s | 70.5 tok/s (29 verifies, 27 plain tokens) | 1.34 |
| 16,384 tokens of repeated text, 160 generated | 81.3 tok/s | 73.6 tok/s (13 verifies, 132 plain tokens) | 1.08 |

A verify costs about 36 ms (3x a plain step), so it needs more than 3 tokens per verify to win; the drafter delivers 2.1-2.3. The adaptive switch to plain limits the loss, but there is no gain. The greedy output also differs from plain decoding
after some dozens of tokens (the verify block uses the batched arithmetic: near-ties flip), so it is not an exact replacement. At 1M a verify of 8 tokens would read about 6 times the experts of one token over PCIe
(64 draws from 128 experts per layer, calculated), which makes it worse there. The drafter here runs in fp32 with bf16 weights, while its reference rounds to bf16 after each op; whether that closes the acceptance gap is not known.
Decision: `--spec` stays off.

**Unembedding guard coverage.** Not extended. The unembedding matrix is the only large buffer that no prefill touches; the KV slots, expert pools and dense weights are read in every chunk, and the audit found them healthy in both slow runs.

### 11.10 The full 1M run with every kernel of sections 11.3-11.9 (2026-11-22)

`ink2_longctx.py --ctx 1048576 --positions 924,32542,129999,261205,524796,787521,922107,end --multihop --chunk 1024 --kv i8r`, engine built with `-DINK2_FETCH_MAX=16` (decode attention, fp16 GEMMs, fused prefill attention, host decode path, gate split-K, unembedding guard),
`INK2_SERVE_STATS=1`. Result files: `results/longctx_1048576_round3.json`, `results/round3/engine_1m_round3.log`. Nothing else was running on the machine.

| | 1M run of section 4 (older build) | This run | Change |
|---|---|---|---|
| Retrieval, 8 planted facts + multihop | 9/9 | **9/9** (depths 924 ... 1,047,828, each answer exact) | same |
| Prefill of 1,047,931 tokens | 3,135 s (334 tok/s) | **2,199 s (476 tok/s)** | 1.43x faster |
| Expert cache (VRAM pools) | 3 % of the experts (0.47 GiB) | 9 % of the experts (1.38 GiB: 264 NVFP4 + 36 MXFP8 slots) | not investigated why the pool is larger |
| Decode of 14 tokens at 1,048,000 positions | 1.95 s (about 7 tok/s) | 1.21-1.30 s (92-99 ms per token, **10.2-11.1 tok/s**); GPU time of the graph 90-98 ms, host part 1.6-2.7 ms | about 1.5x faster |
| Expert bytes fetched per decoded token | about 1.8 GB estimated | 660-850 MB measured | |
| Unembedding product after the prefill | | 1.04-1.19 ms (guard silent) | |

Part of the decode and prefill gain at 1M comes from the larger expert cache (9 % against 3 %), so it is not all kernel speed; the cause of the larger pool was not investigated (a hypothesis: the fused prefill attention no longer builds the
`[T][NQ][EXTENT]` bias tensor). The prefill rate falls with the position as the attention grows: 901 tok/s average at 196K, 665 at 524K, 556 at 786K, 476 at 1.05M. The synthetic retrieval says nothing about general recall
quality at 1M (section 4). The server's default engine file `build-ink2/strata-ink2-fm16.exe` is now this build; the previous one is kept as `strata-ink2-fm16.old_build.exe`.

### 11.11 Transposed fused prefill attention (`relpos_fa_i8t`, 2026-11-22)

At long contexts the prefill is the attention kernel, so that is where the last big lever was. The new kernel (`ink2_relpos_fa.h`, default; `INK2_FA_T=0` restores `relpos_fa_i8`) computes S^T = K Q^T and O^T = V^T P^T instead of S = Q K^T and O = P V.
A WMMA result tile then holds one query per lane (the 8 registers are 8 keys), so the softmax state is one scalar per lane instead of 8 rows, the row maximum needs one cross-row exchange instead of four shuffle steps, the bias row of the query
sits in 16 registers, and P goes from the result layout into the B operand of the next product through a register exchange with lane (lane ^ 16) instead of an LDS round trip with a block barrier (V^T is stored with the matching key order inside every 16-key slab).
Same operands and fp16 roundings per score; only the order of the sums differs. LDS per block 18.9 KB instead of 56 KB.

| Kernel | VGPRs | Spilled | 32K prefill, attention kernel (profiled) |
|---|---|---|---|
| `relpos_fa_i8`, 64-key tiles, 2 query tiles (the previous default) | 256 | 18 | 2,131 ms |
| transposed, 64-key tiles, 2 query tiles | 248 | 0 | 1,753 ms |
| transposed, 32-key tiles, 2 / 3 / 4 / 5 / 6 / 8 query tiles | 219-241 | 0 | 1,622 / 1,584 / **1,389** / 1,816 / 1,692 / 1,548 ms |
| transposed, 32-key tiles, 4 query tiles, plus a register prefetch of the next tile's int8 codes | 229 | 0 | 1,415 ms (no gain, dropped; with 64-key tiles it spills again) |

Default: 32-key tiles, 4 query tiles of 16 per block (`INK2_FA_TK`, `INK2_FA_NQT`; 5 and 6 do not divide the 2,048-token chunk evenly).

| Measured | Before | After |
|---|---|---|
| attention kernel, 64K prefill (profiled) | 6,693 ms (about 36 TFLOP/s) | 4,610 ms (about 53 TFLOP/s, calculated 243 TFLOP / 4.61 s) |
| whole 64K prefill, clean A/B, two runs each | 24,857 and 23,918 ms (2,688 tok/s) | 21,865 and 21,777 ms (3,003 tok/s): -10.7% |
| 128K prefill (retrieval run) | 58 s in section 11.7 (before the gate change of 11.9 as well) | 50 s |

Checks: against `kb_attn_tc` (`INK2_RELFA_CMP=1`, 8K prompt, 2,048-token chunks, and a 9,001-token prompt whose last chunk has 809 rows): mean relative difference 5.9e-7 (global layers) and 2.7e-6 (sliding), largest difference 4.8e-4 and 6.7e-4 (previous kernel: 5.3e-6, 6.9e-6, 7.1e-4),
no non-finite value. KL against the CPU reference over 4 chunks of 512: 0.00180, 0.00163, 0.00283, 0.00346 (mean 0.00243; the previous kernel 0.00230, section 11.9): the same noise floor. Retrieval at 128K with chunk 2048: 5/5.

**Chunk size with a 1M-sized expert pool (64K prompt, `--vram-reserve-mib 16800`, short run).**

| Chunk | Expert pool | Prefill | Expert bytes streamed per token |
|---|---|---|---|
| 1024 | 271 + 64 slots (11% of the experts) | 63.9 s (1,026 tok/s) | 25.2 MB |
| 2048 | 92 + 64 slots (6%) | 36.4 s (1,801 tok/s) | 13.6 MB |
| 4096 | does not fit | | |

Streaming per token halves with the chunk size, so a small-pool prefill is PCIe-bound while the attention is still cheap: this is the early part of the 1M run of section 11.10 (about 900 tok/s, one 1,024-token chunk per 1.1 s, the PCIe rate), and the later part is attention-bound.
The 1M configuration keeps chunk 1024 because a larger chunk takes VRAM from the expert pool, which the decode needs (not tested at 1M; a chunk of 2,048 would shorten the early, PCIe-bound third of the prefill and shrink the pool by an amount I did not measure there).

**1M with the transposed attention: interrupted, not validated (2026-11-22).** A second full 1M run (`results/round3/longctx_1m_round4_interrupted.out`, `engine_1m_round4_interrupted.log`) was cut off when the session ended, after the prefill (2,639 s, 397 tok/s average, no retrieval answers). It is not a result:
the machine was in use (the user stopped the test because it holds the RAM for too long), only 1.14 GiB were free after the weights (5 % of the experts cached, against 9 % in section 11.10), the prefill was slower than the run of 11.10 (483 tok/s average at 524K against 665), and at its end Windows had moved the unembedding matrix out of the full card
(guard line: the product took 32.4 ms; the outcome of the repair was not recorded). So the transposed kernel is checked to 128K only; the server's default 1M engine file stays the build validated in 11.10.

**256K check of the transposed attention (2026-11-23, `results/longctx_262144_fat.json`).** `ink2_longctx.py --ctx 262144 --positions 1024,32768,131072,end --multihop --chunk 2048 --kv i8r`, development build (`strata-ink2.exe`, transposed kernel by default), the machine otherwise idle
(21.4 GiB free before the run; the lowest memory available to Windows during the run was 4,982 MiB, watched by a script that would have stopped the test below 1,200 MiB). Result: **5/5** (needles at 924, 32,715, 130,550, 261,606 and the multihop question, every answer exact);
prefill of 261,755 tokens **119.4 s** (section 4: 272 s at the start of the speed work, 158 s with the previous fused kernel); the 14-token answers took 253-275 ms (18-20 ms per token, the fast state of section 11.8). With sections 11.10 and 11.11 the transposed kernel is now checked at 128K and 256K and the
1M run of 11.10 used the previous kernel; the server's default 1M engine file is unchanged.

### 11.12 Merge with the current upstream `feat/inkling2` (2026-11-23; branch `port-upstream-feat-inkling2` of the Strata fork, https://github.com/Canahmetozguven/Strata)

The engine branch was based on a 354-commit-old upstream snapshot. Merging the current `feat/inkling2` gave one conflicted file, `ink2_engine.cu` (23 hunks), resolved by hand: upstream's gfx11 WMMA header replaces our `ink2_wmma_gfx11.h`;
upstream's `--kv-grow` (growable K/V mapped as the context grows, with the expert pools giving memory back), its CPU expert ring, conversation cache and picture input come in; ours carried over: the transposed fused attention and the other kernels of 11.3-11.11, the physical-fit
back-off for the fixed expert pools, the tight-budget slot minimum, host-resident KV slots, the snapshots (now mapping the K/V rows first under `--kv-grow`), the unembedding guard, the serve statistics and the in-graph stamps.
The POSIX-only GGUF mapping is switched off on Windows (the converted safetensors layout is unaffected), and `build_ink2.bat` now also compiles the two extra upstream sources (`ink2_cpu.cpp`, `ink2_image.cpp`).

Short checks of the merged build (RX 7900 XTX, machine otherwise idle, lowest memory available to Windows 4,470 MiB): KL against the CPU reference over 4 chunks of 512 tokens is **identical to the digit** to the run before the merge (0.001804, 0.001634, 0.002827, 0.003458);
16K serve run: decode 11.6-11.8 ms per token (11.9-12.1 before the merge), graph 10.33 ms, unembedding product 1.04 ms, expert pool 98 %; snapshot of 8,000 tokens: saved in 162 ms, loaded in 129 ms, 24 greedy tokens identical after a restart.
Not checked on the merged build: 128K / 256K / 1M retrieval, `--kv-grow`, the upstream defaults that changed (the expert margin is 128 MiB upstream, 384 MiB in the 1M run of 11.10), the CUDA and SYCL builds.
