# Phase 1 - Architecture audit, compatibility matrix and route decision

Audit date 2026-11-21. Every statement below was read from source or measured on this machine; nothing is assumed.
Checkouts used: `ext/llama.cpp` (mainline `b019be0`, includes the merged Inkling PRs #32694 and #32704),
`ext/strata` (Niko1221/Strata `main` `3142b66`), `strata-ink2` (baptisterajaut/Strata branch `feat/inkling2`),
`xolotl` (Indras-Mirror/Xolotl `789627f`).

## 1. The model (from `config.json` and the Unsloth GGUF header)

| Item | Value | Source |
|---|---|---|
| Physical layers | 24 (hidden 2304, 24 q-heads, 8 kv-heads, head_dim 128) | GGUF `inkling2_loop.*` |
| Executed layer applications | **48**: layers 6..17 run **3 passes** with shared weights (`loop.start=6, end=18, count=3`) | GGUF, `src/models/inkling2-loop.cpp` |
| Loop coupling | per-pass low-rank controllers (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`, rank 64) and a message query mixing the previous pass | `inkling2-loop.cpp` |
| Attention | 20 sliding-window layers (window 1024) + 4 global layers (5, 11, 17, 23) | `sliding_window_pattern` |
| KV slots | each of the 48 applications keeps its own K/V: **8 global slots** (5, 11x3, 17x3, 23) and 40 SWA slots | `inkling2-loop.cpp` `post_arch_tensors` |
| Positional scheme | no RoPE. Learned relative bias: `d_rel=16`, `extent=1024`, per-query sink, log-n scaling of Q and R on global layers (`floor 8192, alpha 0.1`) | `src/models/inkling2.cpp` |
| Other per-layer ops | QK L2 clip (22.63), value RMS-norm without gamma, short causal convs (k=4, dynamic taps on global K/V), attention-residual blocks (size 6), SiTU MLP softcaps (4/25), final logit softcap 30 | `inkling2.cpp` |
| MoE | 128 routed experts, top-8, no shared expert, sigmoid router, scale 8, expert FFN 1152 | GGUF |
| Context | `model_max_length = 1,048,576` | `config.json` |
| Drafter | MTP/DSpark block drafter (block 8) shipped separately (`dspark-*.gguf`) | HF repo |

### Checkpoint representations (not interchangeable)

| Representation | Layout | Notes |
|---|---|---|
| Official (HF safetensors) | NVFP4 experts for layers 0-19, MXFP8 experts for layers 20-23, 19.5 GB | HF `quantization_config` |
| Unsloth root GGUF | Unsloth "looped" layout, needs Unsloth's fork | `HOW_TO_RUN.md` |
| `Mainline_Support/*.gguf_file` | byte-identical tensors in the layout mainline reads; rename to `.gguf` | Unsloth README |
| **UD-Q8_K_XL (selected)** | measured from the header: layers 0-19 experts **NVFP4** (0.534 GiB/layer, per-expert F32 `.scale`), layers 20-23 experts **BF16** (1.898 GiB/layer), attention/routers/controllers **BF16**, embd/output **BF16** (883 MiB each) | `scripts/memory_plan.py` on the file header |

So "Q8_K_XL" is not Q8 everywhere: the NVFP4 experts are the checkpoint's own native 4-bit experts kept bit-exact,
and the MXFP8 layers were widened to BF16. This *is* the highest-fidelity published GGUF (it is the official weights
widened, not re-quantised), which is why it meets the "no Q4 substitution" rule: nothing is quantised below the official
checkpoint. Mainline needed #32704 (merged 2026-11-21 11:10Z) to apply the per-expert NVFP4 scale on passes 2 and 3 of
the loop; without it perplexity is ~130 instead of 7.65 (Unsloth README).

## 2. Compatibility matrix

| Capability | llama.cpp mainline `b019be0` | Strata main | strata-ink2 (WIP) | Xolotl |
|---|---|---|---|---|
| Inkling graph (loop, relpos, convs, MoE) | **Yes, merged**: `src/models/inkling2.cpp`, `inkling2-loop.cpp` | No | Yes, own CUDA engine `engine/src/inkling2/ink2_engine.cu` (2834 lines) | Yes, ggml hand-port `src/program/inkling_main.cpp` (2034 lines) |
| Loads UD-Q8_K_XL GGUF | **Yes** (Mainline_Support layout) | n/a | No (official safetensors only) | Its own "exact-parent" GGUF, not the Unsloth one |
| AMD HIP backend | **Yes** `ggml/src/ggml-hip` (CUDA sources via vendor macros), gfx1100 supported | **Yes** (CUDA source through a macro shim, `engine/cmake/hip_backend.cmake`, Windows script `terminal/tools/hip/build_windows.bat` using TheRock) | **No**: targets guarded by `if(STRATA_ENABLE_CUDA)` (`cmake/strata_gpu_engine.cmake:556`); `nvcuda::wmma`, cuBLAS, 83 KB LDS tile (> 64 KB on gfx1100) | **No**: CUDA only, POSIX-only code (`unistd.h`, `fseeko`, 32-bit `off_t` on MSVC) |
| Windows build | Yes (this project builds it, see build log) | Yes | untested | does not build as written |
| Expert offload / cache | **Yes**: `--n-cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, ClassLRU+CRF policy in `src/llama-moe-cache.cpp` | Yes: frequency tier, pinned RAM, `src/core/expert_source.cpp` | LRU + zero-copy fetch, relies on a 14.6 GiB mapped pinned alloc (risky on Windows ROCm) | static only (`--cpu-exps L`) |
| Quantised KV | q8_0 (and others) | fp16/int8/q4_0/k8v4, host-RAM KV streaming | f32/f16/i8/i8r | f16/q8_0/k8v4 on global slots |
| 1M-context evidence | none for Inkling | 1,048,576 measured for Qwen3.8 only | none (`--ctx` default 8192) | none (design notes only) |
| Long-context attention for Inkling | **dense `n_head x n_kv x n_tokens` bias, does not fit at 1M** (see section 3) | n/a | fp32 dense paths | non-flash chunked softmax |
| Reference tests | `tests/test-llama-archs.cpp`, perplexity 7.653 (Unsloth) | - | HF-oracle scripts (hard-coded Linux paths) | parity vs llama.cpp PR #32694 |

## 3. Route decision

**Route: mainline llama.cpp (`ext/llama.cpp`, branch `inkling-1m-rocm`) with its HIP backend, plus new work where
mainline cannot reach 1M.** Reasons, each tied to a measurement above:

1. The task says to improve a merged native implementation rather than fork a redundant one: the Inkling graph,
   the GGUF loader, the tokenizer/chat template and the expert cache are merged in mainline and tested upstream.
2. strata-ink2 and Xolotl are CUDA-only and assume full weight residency or have no expert tiering; neither has any
   long-context measurement. Porting either to HIP on Windows is days of work *before* reaching the 1M problem, and
   strata-ink2's all-weights-resident design cannot fit 17 GiB of global KV next to 18 GiB of experts in 24 GB.
3. The 1M blocker is the same in every route and is real: see below. It needs a new attention kernel, which is
   independent of the engine around it.

### The 1M blockers found in mainline (code read, then measured)

* **Dense relative bias.** `src/models/inkling2.cpp` builds `kq_b` as `ggml_get_rows(table, rel_pos)` with shape
  `[n_head, n_kv, n_tokens]` in F32, then adds it to a dense F16 mask. At `n_kv = 1,048,576`, 24 heads, a 512-token
  ubatch that is **51.5 GB per layer** (and `rel_pos`/mask inputs are another 2-4 GB at ubatch 512 and ~8 GB at 4096).
  Even ubatch = 8 needs 0.8 GB per global layer plus a CPU loop over every KV cell per token.
* **F16 copies of quantised KV.** On RDNA3 the stock FA path picks the MMA/tile kernel which first converts K and V
  to F16 (`ggml_cuda_flash_attn_ext_get_f16_extra_data`): 4 GB of scratch per global layer at 1M, on top of 17 GiB of KV.

Beyond distance 1024 the bias is the constant `-sink[h,t]` (the padded table row is zero), so the dense tensor is
almost entirely redundant. The new kernel (`inkling-rocm/kernels/relpos_fa.cuh`, wired in as
`ggml_flash_attn_ext_relpos`) computes bias and causal mask in-kernel and dequantises Q8_0 K/V straight into LDS.

### Memory plan at 1,048,576 tokens (`scripts/memory_plan.py`, from the real GGUF tensor table)

| Item | GiB |
|---|---|
| Global KV, Q8_0, 8 slots x 1,048,576 cells x 2176 B | 17.00 |
| SWA KV, 40 slots x 3072 cells | 0.25 |
| Conv state | 0.004 |
| Attention/router/controller weights (BF16) | 1.29 |
| Embedding + output (BF16) | 1.73 |
| **GPU-resident subtotal** | **20.27** |
| Experts (all host RAM) | 18.27 |

With ~23.0 GiB usable VRAM that leaves ~2.7 GiB for compute buffers, expert staging and any expert cache - tight but
feasible. Host RAM: 18.27 GiB of experts must fit in the 32 GB machine (about 9.5 GB were free before closing other
programs, so the browsers etc. must be closed for the 1M run).

### Cost model (to be confirmed by measurement)

* Attention FLOPs for a full 1,048,576-token prefill: per global slot, query `t` attends to `t` keys with
  `2*D` MACs for QK and `2*D` for PV per head, i.e. `4*128*24 = 12,288` FLOP per (query, key) pair; summed over a causal
  prefill that is `12,288 * N^2/2 = 6.76 PFLOP` per slot, times **8 global slots = 54 PFLOP**. At the ~20 TFLOP/s the
  kernel sustains (measured, `docs/02_results.md`) that is ~45 min of pure attention; every 2x kernel speed-up halves it.
* Experts stream over PCIe 4.0 x16 for prefill; ~35 GB of uploads per 4096-token ubatch worst case.
