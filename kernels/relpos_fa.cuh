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
};

__device__ __forceinline__ float half_bits_to_float(uint16_t b) {
    return __half2float(__ushort_as_half(b));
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
        // one u16 word per thread-iteration: 17 words per q8_0 block (1 scale + 16 pairs of int8)
        constexpr int WORDS_PER_ROW = BLOCKS_HD * 17;   // 68
        for (int i = tid; i < TILE_K * WORDS_PER_ROW; i += NTHR) {
            const int jj = i / WORDS_PER_ROW;
            const int w  = i - jj * WORDS_PER_ROW;
            const int b  = w / 17;
            const int wi = w - b * 17;
            if (wi == 0) continue;
            const int key = key0 + jj;
            float2 kv2 = make_float2(0.f, 0.f), vv2 = make_float2(0.f, 0.f);
            if (key < p.n_kv) {
                const char * kb = p.k + (int64_t) key * p.k_nb1 + (int64_t) hkv * p.k_nb2 + b * Q8_BYTES;
                const char * vb = p.v + (int64_t) key * p.v_nb1 + (int64_t) hkv * p.v_nb2 + b * Q8_BYTES;
                const float kd = half_bits_to_float(*(const uint16_t *) kb);
                const float vd = half_bits_to_float(*(const uint16_t *) vb);
                const uint16_t kq = *(const uint16_t *) (kb + 2 * wi);
                const uint16_t vq = *(const uint16_t *) (vb + 2 * wi);
                kv2 = make_float2(kd * (float) (int8_t) (kq & 0xff), kd * (float) (int8_t) (kq >> 8));
                vv2 = make_float2(vd * (float) (int8_t) (vq & 0xff), vd * (float) (int8_t) (vq >> 8));
            }
            const int dim = b * Q8_BLOCK + 2 * (wi - 1);
            _Float16 * kd2 = Klds + jj * K_STR + dim;
            kd2[0] = (_Float16) kv2.x;
            kd2[1] = (_Float16) kv2.y;
            Vt[(dim + 0) * V_STR + jj] = (_Float16) vv2.x;
            Vt[(dim + 1) * V_STR + jj] = (_Float16) vv2.y;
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
                float val = s[kb][v] * p.scale - sink_r[v];
                if (near || masked) {
                    const int dist = qpos_r[v] - key;
                    if (dist < 0 || key >= p.n_kv) {
                        val = -INFINITY;
                    } else if (dist < p.extent) {
                        const float * rbp = p.rb + (int64_t) dist * D_REL;
                        const float * rr  = Rw + (2 * v + lh) * D_REL;
                        float b = 0.0f;
#pragma unroll
                        for (int r = 0; r < D_REL; ++r) b = fmaf(rbp[r], rr[r], b);
                        val += b;
                    }
                }
                s[kb][v] = val;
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
                const float pv = __expf(s[kb][v] - m_new);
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
