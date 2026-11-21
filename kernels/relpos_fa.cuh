// Fused relative-position-bias flash attention for Inkling-2-Mini global layers (prefill path).
//
// Why this exists
//   Inkling adds, to every attention logit, a learned relative-position bias plus a per-query "sink" term:
//       s(h,t,j) = scale * q_t . k_j + bias(h,t,dist) - sink(h,t),   dist = pos_t - pos_j
//       bias(h,t,dist) = sum_r rb[dist][r] * R[t][h][r]   for dist < extent, else 0
//   mainline llama.cpp materialises this as a dense [n_head, n_kv, n_tokens] F32 tensor (then a dense F16 mask) per
//   layer.  At n_kv = 1,048,576 and a 512-token ubatch that is ~51 GB, so a 1M context cannot be prefilled with it.
//   This kernel computes the bias on the fly: beyond `extent` it is the constant -sink, so only the last
//   `extent` + ubatch keys need a lookup.  K and V stay in Q8_0 and are dequantised straight into LDS, so no F16 copy
//   of the whole KV cache is made either (the stock RDNA3 path converts K and V to F16 first).
//
// Semantics matched to src/models/inkling2.cpp (llama.cpp b019be0):
//   * the sink logit is a zero key with zero value, so softmax starts from (m = 0, l = 1),
//   * causal: key j (cell index == position, single sequence) is visible to query t iff j <= qpos[t],
//   * Q and the dequantised K and V are F16 operands with F32 accumulation (same as the ggml MMA kernels).
//
// Layout contract (D = 128, GQA ratio NG = 3 for the real model):
//   q    f32  q[t * q_s1 + h * q_s2 + d]       (strides in floats)
//   k, v q8_0 cell j of KV head g starts at base + j * nb1 + g * nb2   (4 blocks of 34 B per head per cell)
//   R    f32  [T][H][16]      rb f32 [extent][16]      sink f32 [T][H]      qpos i32 [T]
//   out  f32  [T][H][128]
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#if defined(__GFX11__)
#define INKREL_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))
#else
#define INKREL_WMMA(a, b, c) (c)   // only gfx11 (RDNA3) has this WMMA shape; supports_op() rejects other targets
#endif

// INKREL_ABL (benchmark ablations only, results are wrong): 1 = skip K/V dequant+LDS fill, 2 = skip softmax math, 3 = both
#ifndef INKREL_ABL
#define INKREL_ABL 0
#endif

namespace inkrel {

constexpr int D          = 128;
constexpr int D_REL      = 16;
constexpr int TILE_K     = 64;           // keys per LDS tile
constexpr int QT         = 16;           // query tokens per wave (one WMMA M tile)
constexpr int Q8_BLOCK   = 32;
constexpr int Q8_BYTES   = 34;
constexpr int BLOCKS_HD  = D / Q8_BLOCK; // q8_0 blocks per head per cell
constexpr int K_STR      = D + 8;        // LDS row strides in halves (padding avoids bank conflicts)
constexpr int V_STR      = TILE_K + 8;
constexpr int P_STR      = TILE_K + 8;

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float    v8f  __attribute__((ext_vector_type(8)));
// LDS rows are only 16-byte aligned (padded strides), so tell the compiler
typedef _Float16 v16h_a16 __attribute__((ext_vector_type(16), aligned(16)));

struct Params {
    const float *   q;      int64_t q_s1, q_s2;                 // floats
    const char *    k;      int64_t k_nb1, k_nb2;               // bytes
    const char *    v;      int64_t v_nb1, v_nb2;
    const float *   R;
    const float *   rb;
    const float *   sink;
    const int32_t * qpos;
    float *         out;
    int             T, n_kv, H, Hkv, extent;
    float           scale;
    int             emu_f16;   // debug: round (bias - sink) to F16 like the dense reference path does
};

__device__ __forceinline__ float half_bits_to_float(uint16_t b) {
    return __half2float(__ushort_as_half(b));
}


// ---- Q8_0 -> F16 dequantisation helpers --------------------------------------------------------------------------
// int8 q in a byte u8: (u8 ^ 0x80) | 0x6400 is the F16 number 1024 + 128 + q (ulp 1 in [1024, 2048)), so one packed
// subtract of 1152 gives q exactly and one packed multiply gives q*d with a single rounding - bit-identical to the
// F32 product rounded to F16 that ggml's own K/V conversion produces.
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void deq4(uint32_t w, half2_t d2, uint32_t & o0, uint32_t & o1) {
    const uint32_t x = w ^ 0x80808080u;
    const uint32_t a = __builtin_amdgcn_perm(0x64646464u, x, 0x04010400u);   // bytes {x0, 0x64, x1, 0x64}
    const uint32_t b = __builtin_amdgcn_perm(0x64646464u, x, 0x04030402u);   // bytes {x2, 0x64, x3, 0x64}
    const half2_t c = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    const half2_t ha = (__builtin_bit_cast(half2_t, a) - c) * d2;
    const half2_t hb = (__builtin_bit_cast(half2_t, b) - c) * d2;
    o0 = __builtin_bit_cast(uint32_t, ha);
    o1 = __builtin_bit_cast(uint32_t, hb);
}

// one 34-byte q8_0 block at byte address `a` (2-byte aligned): returns the scale as half2 {d, d} and the 8 dwords of
// int8 quants q[0..31] in order. Reads 9 aligned dwords, never past the end of the block's row.
__device__ __forceinline__ void load_q8_block(const char * a, bool valid, half2_t & d2, uint32_t (&q)[8]) {
    uint32_t r[9];
    const uintptr_t ua = (uintptr_t) a;
    const uint32_t * pw = (const uint32_t *) (ua & ~(uintptr_t) 3);
    const bool odd = (ua & 2) != 0;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 9; ++i) r[i] = pw[i];
    } else {
#pragma unroll
        for (int i = 0; i < 9; ++i) r[i] = 0;
    }
    uint32_t dbits;
    if (odd) {   // block starts at byte 2 of r[0]: scale = r[0].hi, quants start dword-aligned at r[1]
        dbits = r[0] >> 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = r[j + 1];
    } else {     // block starts at byte 0 of r[0]: scale = r[0].lo, quants start at byte 2
        dbits = r[0] & 0xffffu;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = __builtin_amdgcn_alignbyte(r[j + 1], r[j], 2);
    }
    d2 = __builtin_bit_cast(half2_t, dbits * 0x00010001u);
}

__device__ __forceinline__ uint32_t dpp_swap_adjacent(uint32_t x) {   // value of lane (lane ^ 1)
    return (uint32_t) __builtin_amdgcn_mov_dpp((int) x, 0xB1, 0xF, 0xF, true);
}

template <int NG, int NQT>   // NG q-heads per KV head, NQT query tiles of 16 per block
__global__ void __launch_bounds__(32 * NG * NQT)
relpos_fa_q8(const Params p) {
    constexpr int NWAVE = NG * NQT;
    constexpr int NTHR  = 32 * NWAVE;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    _Float16 * Klds = (_Float16 *) smem_raw;                       // [TILE_K][K_STR]
    _Float16 * Vt   = Klds + TILE_K * K_STR;                       // [D][V_STR]  (transposed: dim-major)
    _Float16 * Plds = Vt + D * V_STR;                              // [NWAVE][QT][P_STR]
    float *    Rlds = (float *) (Plds + NWAVE * QT * P_STR);       // [NWAVE][QT][D_REL]

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lc   = lane & 15;   // column within a 16-wide WMMA tile
    const int lh   = lane >> 4;   // half-wave: selects odd/even rows of the C layout
    const int g    = wave % NG;   // q head inside the GQA group
    const int tq   = wave / NG;   // query tile inside the block
    const int hkv  = blockIdx.y;
    const int h    = hkv * NG + g;
    const int q0   = (blockIdx.x * NQT + tq) * QT;

    _Float16 * Pw = Plds + wave * QT * P_STR;
    float *    Rw = Rlds + wave * QT * D_REL;

    // ---- per-wave query data ----------------------------------------------------------------------------------
    // A-operand fragments: lane holds query row lc, 16 consecutive dims per WMMA k-step
    v16h qf[D / 16];
    {
        const int t = q0 + lc;
#pragma unroll
        for (int dk = 0; dk < D / 16; ++dk) {
            v16h f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                f[e] = (t < p.T) ? (_Float16) p.q[(int64_t) t * p.q_s1 + (int64_t) h * p.q_s2 + dk * 16 + e] : (_Float16) 0;
            }
            qf[dk] = f;
        }
    }
    // C-layout rows of this lane: r = 2*v + lh
    int   qpos_r[8];
    float sink_r[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = q0 + 2 * v + lh;
        qpos_r[v] = (t < p.T) ? p.qpos[t] : -1;
        sink_r[v] = (t < p.T) ? p.sink[(int64_t) t * p.H + h] : 0.0f;
    }
    // R rows of this wave into LDS (broadcast reads in the near-diagonal tiles)
    for (int i = lane; i < QT * D_REL; i += 32) {
        const int r = i / D_REL, c = i % D_REL;
        const int t = q0 + r;
        Rw[i] = (t < p.T) ? p.R[((int64_t) t * p.H + h) * D_REL + c] : 0.0f;
    }

    // block-wide key range: causal upper bound of the last query of the block
    const int blk_q0   = blockIdx.x * NQT * QT;
    const int blk_qlast = min(blk_q0 + NQT * QT - 1, p.T - 1);
    const int kv_end   = min(p.n_kv, p.qpos[blk_qlast] + 1);
    const int n_tiles  = (kv_end + TILE_K - 1) / TILE_K;

    // wave-level causal bound (queries are ascending within a ubatch)
    const int qmin_w = (q0 < p.T) ? p.qpos[q0] : 0x3fffffff;

    v8f   o[D / 16];
#pragma unroll
    for (int db = 0; db < D / 16; ++db) o[db] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    float m_r[8], l_r[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) { m_r[v] = 0.0f; l_r[v] = (lc == 0) ? 1.0f : 0.0f; }   // zero-valued sink key

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int key0 = kt * TILE_K;
        __syncthreads();   // previous tile fully consumed before LDS is overwritten

        // ---- cooperative Q8_0 -> F16 tile load -------------------------------------------------------------------
        // unit = (tensor T, q8_0 block b, key): 2 * 4 * 64 units over the block's threads. Lanes of a wave are 32
        // consecutive keys of the same (T, b), so the branches below are wave-uniform. K rows are written as 16-byte
        // vectors; V is written transposed (dim-major) as dwords holding two adjacent keys, assembled with a lane swap.
#if INKREL_ABL == 1 || INKREL_ABL == 3
        for (int u = tid; u < 0; u += NTHR) {
#else
        for (int u = tid; u < 2 * BLOCKS_HD * TILE_K; u += NTHR) {
#endif
            const int grp = u / TILE_K;
            const int jj  = u - grp * TILE_K;
            const int T   = grp / BLOCKS_HD;
            const int b   = grp - T * BLOCKS_HD;
            const int key = key0 + jj;
            const bool valid = key < p.n_kv;
            const char * src = (T == 0 ? p.k + (int64_t) key * p.k_nb1 + (int64_t) hkv * p.k_nb2
                                       : p.v + (int64_t) key * p.v_nb1 + (int64_t) hkv * p.v_nb2) + b * Q8_BYTES;
            half2_t d2;
            uint32_t q[8];
            load_q8_block(src, valid, d2, q);
            uint32_t o[16];   // dims 4j..4j+3 of this key: o[2j] = (4j, 4j+1), o[2j+1] = (4j+2, 4j+3)
#pragma unroll
            for (int j = 0; j < 8; ++j) deq4(q[j], d2, o[2 * j], o[2 * j + 1]);

            if (T == 0) {
                uint4 * dst = (uint4 *) (Klds + jj * K_STR + b * Q8_BLOCK);
#pragma unroll
                for (int k = 0; k < 4; ++k) dst[k] = make_uint4(o[4 * k], o[4 * k + 1], o[4 * k + 2], o[4 * k + 3]);
            } else {
                // lane pair (even key, odd key) jointly writes dword = {key even, key odd} for every dim:
                // the even lane owns the dim groups j = 0,2,4,6, the odd lane j = 1,3,5,7
                const int par = lane & 1;
                uint32_t keep[8], send[8];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t ev = o[2 * (2 * m) + e], od = o[2 * (2 * m + 1) + e];
                        keep[2 * m + e] = par ? od : ev;
                        send[2 * m + e] = par ? ev : od;
                    }
                }
                uint32_t recv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) recv[i] = dpp_swap_adjacent(send[i]);
                const uint32_t sel_lo = par ? 0x01000504u : 0x05040100u;
                const uint32_t sel_hi = par ? 0x03020706u : 0x07060302u;
                _Float16 * vcol = Vt + (jj & ~1);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int j = 2 * m + par;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int dim = b * Q8_BLOCK + 4 * j + 2 * e;
                        *(uint32_t *) (vcol + (dim + 0) * V_STR) = __builtin_amdgcn_perm(recv[2 * m + e], keep[2 * m + e], sel_lo);
                        *(uint32_t *) (vcol + (dim + 1) * V_STR) = __builtin_amdgcn_perm(recv[2 * m + e], keep[2 * m + e], sel_hi);
                    }
                }
            }
        }
        __syncthreads();

        // note: no early-out for waves whose queries all precede this tile: a block barrier follows the P exchange and
        // the masked tile just yields p = 0, at the cost of at most one extra tile per block
        // ---- S = Q K^T ------------------------------------------------------------------------------------------
        v8f s[TILE_K / 16];
#pragma unroll
        for (int kb = 0; kb < TILE_K / 16; ++kb) s[kb] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int dk = 0; dk < D / 16; ++dk) {
#pragma unroll
            for (int kb = 0; kb < TILE_K / 16; ++kb) {
                const v16h bk = *(const v16h_a16 *) (Klds + (kb * 16 + lc) * K_STR + dk * 16);
                s[kb] = INKREL_WMMA(qf[dk], bk, s[kb]);
            }
        }

        // ---- scale, bias, mask ------------------------------------------------------------------------------------
        const bool partial = key0 + TILE_K > p.n_kv;
        const bool masked  = (key0 + TILE_K - 1 > qmin_w) || partial;
        const bool near    = (key0 + TILE_K - 1 > qmin_w - p.extent);
#pragma unroll
        for (int kb = 0; kb < TILE_K / 16; ++kb) {
            const int key = key0 + kb * 16 + lc;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                float bt  = -sink_r[v];       // bias - sink; beyond `extent` the bias is zero
                bool  inf = false;
                if (near || masked) {
                    const int dist = qpos_r[v] - key;
                    if (dist < 0 || key >= p.n_kv) {
                        inf = true;
                    } else if (dist < p.extent) {
                        const float * rbp = p.rb + (int64_t) dist * D_REL;
                        const float * rr  = Rw + (2 * v + lh) * D_REL;
                        float b = 0.0f;
#pragma unroll
                        for (int r = 0; r < D_REL; ++r) b = fmaf(rbp[r], rr[r], b);
                        bt += b;
                    }
                }
                // emu_f16: mainline's dense path folds (bias - sink) into an F16 mask, so it is rounded to F16
                if (p.emu_f16) bt = (float) (_Float16) bt;
                s[kb][v] = inf ? -INFINITY : s[kb][v] * p.scale + bt;
            }
        }

        // ---- online softmax (rows spread over the 16 lanes of a half-wave) ------------------------------------------
        float alpha[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float mx = fmaxf(fmaxf(s[0][v], s[1][v]), fmaxf(s[2][v], s[3][v]));
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            const float m_new = fmaxf(m_r[v], mx);
            alpha[v] = __expf(m_r[v] - m_new);
            m_r[v]   = m_new;
            float sum = 0.0f;
#pragma unroll
            for (int kb = 0; kb < TILE_K / 16; ++kb) {
#if INKREL_ABL == 2 || INKREL_ABL == 3
                const float pv = s[kb][v] - m_new;
#else
                const float pv = __expf(s[kb][v] - m_new);
#endif
                sum += pv;
                Pw[(2 * v + lh) * P_STR + kb * 16 + lc] = (_Float16) pv;
            }
            l_r[v] = l_r[v] * alpha[v] + sum;
        }
#pragma unroll
        for (int db = 0; db < D / 16; ++db)
#pragma unroll
            for (int v = 0; v < 8; ++v) o[db][v] *= alpha[v];

        __syncthreads();   // P visible to the whole wave (block barrier: simple and correct)

        // ---- O += P V ---------------------------------------------------------------------------------------------
#pragma unroll
        for (int kk = 0; kk < TILE_K / 16; ++kk) {
            const v16h pa = *(const v16h_a16 *) (Pw + lc * P_STR + kk * 16);
#pragma unroll
            for (int db = 0; db < D / 16; ++db) {
                const v16h vb = *(const v16h_a16 *) (Vt + (db * 16 + lc) * V_STR + kk * 16);
                o[db] = INKREL_WMMA(pa, vb, o[db]);
            }
        }
    }

    // ---- finalise ---------------------------------------------------------------------------------------------------
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        float l = l_r[v];
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) l += __shfl_xor(l, off, 32);
        const int t = q0 + 2 * v + lh;
        if (t < p.T) {
            const float inv = 1.0f / l;
            float * dst = p.out + ((int64_t) t * p.H + h) * D;
#pragma unroll
            for (int db = 0; db < D / 16; ++db) dst[db * 16 + lc] = o[db][v] * inv;
        }
    }
}

template <int NG, int NQT>
constexpr size_t relpos_fa_smem_bytes() {
    return (size_t) (TILE_K * K_STR + D * V_STR + NG * NQT * QT * P_STR) * sizeof(_Float16) +
           (size_t) NG * NQT * QT * D_REL * sizeof(float);
}

template <int NG, int NQT>
inline hipError_t launch_relpos_fa_q8(const Params & p, hipStream_t stream) {
    const dim3 grid((p.T + NQT * QT - 1) / (NQT * QT), p.Hkv);
    const dim3 block(32 * NG * NQT);
    relpos_fa_q8<NG, NQT><<<grid, block, relpos_fa_smem_bytes<NG, NQT>(), stream>>>(p);
    return hipGetLastError();
}

} // namespace inkrel
