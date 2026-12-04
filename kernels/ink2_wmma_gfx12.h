// nvcuda::wmma subset for RDNA3 (gfx11) and RDNA4 (gfx12), wave32.
//
// gfx11: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32       (A/B: 16 halves/lane, k = 0..15)
// gfx12: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 (A/B:  8 halves/lane, k = 8*(l>>4)+0..7)
//
// Layout of one 16x16x16 f16 -> f32 WMMA:
//   gfx11 A (row m, col k): lane l holds m = l % 16, k = 0..15
//         B (row k, col n): lane l holds n = l % 16, k = 0..15
//         C/D (16x16 f32):  lane l holds n = l % 16, rows m = 2 * i + (l / 16), i = 0..7
//   gfx12 A (row m, col k): lane l holds m = l & 15, k = 8 * (l >> 4) + 0..7
//         B (row k, col n): lane l holds n = l & 15, k = 8 * (l >> 4) + 0..7
//         C/D (16x16 f32):  lane l holds n = l & 15, rows m = 8 * (l >> 4) + 0..7
//   (gfx12 layout as documented and validated in Strata's prefill/gdn_wmma12.inc,
//    results/gdn/GDN-A/micro/wmma12.cpp on an R9700 = gfx1201.)
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#if defined(__gfx1200__) || defined(__gfx1201__)
#define INK2_WMMA_GFX12 1
#endif

namespace wmma {

struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };
struct matrix_a {};
struct matrix_b {};
struct accumulator {};

#if defined(INK2_WMMA_GFX12)
typedef _Float16 f16ab __attribute__((ext_vector_type(8)));
typedef _Float16 f16ab_a16 __attribute__((ext_vector_type(8), aligned(16)));    // 8 halves = 16 B
#define INK2_AB_ELEMS 8
#else
typedef _Float16 f16ab __attribute__((ext_vector_type(16)));
typedef _Float16 f16ab_a16 __attribute__((ext_vector_type(16), aligned(16)));
#define INK2_AB_ELEMS 16
#endif
typedef float f32x8 __attribute__((ext_vector_type(8)));

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment;

// A operand, row-major source: lane = row, INK2_AB_ELEMS consecutive k
template <class Layout>
struct fragment<matrix_a, 16, 16, 16, __half, Layout> {
    static constexpr int num_elements = INK2_AB_ELEMS;
    f16ab x;
};

// B operand: lane = column n, INK2_AB_ELEMS values along k
template <class Layout>
struct fragment<matrix_b, 16, 16, 16, __half, Layout> {
    static constexpr int num_elements = INK2_AB_ELEMS;
    f16ab x;
};

template <>
struct fragment<accumulator, 16, 16, 16, float, void> {
    static constexpr int num_elements = 8;
    f32x8 x;
};

__device__ __forceinline__ void fill_fragment(fragment<accumulator, 16, 16, 16, float> & f, float v) {
#pragma unroll
    for (int i = 0; i < 8; ++i) f.x[i] = v;
}

// ---- loads -----------------------------------------------------------------------------------------------------------
// A row-major: element (m, k) at p[m * ld + k]
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __half, row_major> & f, const __half * p, unsigned ld) {
    const int lane = threadIdx.x & 31;
    f.x = *(const f16ab_a16 *) (p + (size_t) (lane & 15) * ld + (size_t) (INK2_AB_ELEMS * (lane >> 4)));
}
// B column-major: element (k, n) at p[k + n * ld]  (k contiguous: same access as A row-major)
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, col_major> & f, const __half * p, unsigned ld) {
    const int lane = threadIdx.x & 31;
    f.x = *(const f16ab_a16 *) (p + (size_t) (lane & 15) * ld + (size_t) (INK2_AB_ELEMS * (lane >> 4)));
}
// B row-major: element (k, n) at p[k * ld + n]  (strided gather along k)
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, row_major> & f, const __half * p, unsigned ld) {
    const int lane = threadIdx.x & 31, n = lane & 15, k0 = INK2_AB_ELEMS * (lane >> 4);
#pragma unroll
    for (int k = 0; k < INK2_AB_ELEMS; ++k) f.x[k] = *(const _Float16 *) (p + (size_t) (k0 + k) * ld + n);
}

// ---- store ----------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void store_matrix_sync(float * p, const fragment<accumulator, 16, 16, 16, float> & f, unsigned ld, layout_t) {
    const int lane = threadIdx.x & 31, col = lane & 15, hi = lane >> 4;
#if defined(INK2_WMMA_GFX12)
#pragma unroll
    for (int i = 0; i < 8; ++i) p[(size_t) (8 * hi + i) * ld + col] = f.x[i];
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) p[(size_t) (2 * i + hi) * ld + col] = f.x[i];
#endif
}

// ---- MMA -----------------------------------------------------------------------------------------------------------
template <class LA, class LB>
__device__ __forceinline__ void mma_sync(fragment<accumulator, 16, 16, 16, float> & d,
                                         const fragment<matrix_a, 16, 16, 16, __half, LA> & a,
                                         const fragment<matrix_b, 16, 16, 16, __half, LB> & b,
                                         const fragment<accumulator, 16, 16, 16, float> & c) {
#if defined(INK2_WMMA_GFX12)
    d.x = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.x, b.x, c.x);
#elif defined(__GFX11__)
    d.x = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.x, b.x, c.x);
#else
    d = c;   // device pass of another target: never launched
#endif
}

}  // namespace wmma
