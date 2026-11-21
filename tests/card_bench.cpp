// What this RX 7900 XTX actually delivers: memory bandwidth, raw WMMA rate, rocBLAS GEMM variants at the engine's shapes,
// kernel launch cost with and without a graph.  Standalone (hipBLAS only); output is plain text.
//   card_bench.exe [bw] [wmma] [gemm] [launch]      (default: all)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %s at line %d\n", hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F> static float time_ms(F f, int reps) {   // average over reps, after one warm-up
    hipEvent_t a, b;
    HK(hipEventCreate(&a)); HK(hipEventCreate(&b));
    f(); HK(hipDeviceSynchronize());
    HK(hipEventRecord(a));
    for (int i = 0; i < reps; ++i) f();
    HK(hipEventRecord(b)); HK(hipEventSynchronize(b));
    float ms; HK(hipEventElapsedTime(&ms, a, b));
    HK(hipEventDestroy(a)); HK(hipEventDestroy(b));
    return ms / reps;
}

// ---- 1. memory bandwidth -------------------------------------------------------------------------------------------------
__global__ void k_read(const float4* __restrict__ p, size_t n, float* out) {
    float acc = 0.f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) out[blockIdx.x] = acc;
}
__global__ void k_copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = a[i];
}
static void bench_bw() {
    std::printf("== memory bandwidth (GB/s, 1 GB = 1e9 B)\n");
    float* out; HK(hipMalloc(&out, 1 << 20));
    for (size_t mib : {32, 64, 128, 512, 2048}) {
        const size_t bytes = mib << 20, n = bytes / 16;
        void* p; HK(hipMalloc(&p, bytes)); HK(hipMemset(p, 1, bytes));
        for (int blocks : {1024, 4096}) {
            const float ms = time_ms([&] { k_read<<<blocks, 256>>>((const float4*) p, n, out); }, mib >= 512 ? 10 : 100);
            std::printf("   read-only %5zu MiB, %4d blocks: %7.1f GB/s\n", mib, blocks, bytes / 1e6 / ms);
        }
        HK(hipFree(p));
    }
    for (size_t mib : {1024}) {
        const size_t bytes = mib << 20, n = bytes / 16;
        void *a, *b; HK(hipMalloc(&a, bytes)); HK(hipMalloc(&b, bytes)); HK(hipMemset(a, 1, bytes));
        const float ms = time_ms([&] { k_copy<<<4096, 256>>>((const float4*) a, (float4*) b, n); }, 10);
        std::printf("   copy %zu MiB -> %zu MiB: %7.1f GB/s of read+write traffic\n", mib, mib, 2.0 * bytes / 1e6 / ms);
        HK(hipFree(a)); HK(hipFree(b));
    }
    HK(hipFree(out));
}

// ---- 2. raw WMMA rate ----------------------------------------------------------------------------------------------------
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
__global__ void k_wmma(float* out, int iters, float seed) {
    v16h a, b;
    for (int i = 0; i < 16; ++i) { a[i] = (_Float16) (seed + threadIdx.x * 0.001f + i); b[i] = (_Float16) (seed - i * 0.002f); }
    v8f c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
    for (int i = 0; i < iters; ++i) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c0); c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c2); c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c3);
        c4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c4); c5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c5);
        c6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c6); c7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c7);
    }
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += c0[i] + c1[i] + c2[i] + c3[i] + c4[i] + c5[i] + c6[i] + c7[i];
    if (s == 1234.5f) out[0] = s;
}
static void bench_wmma() {
    std::printf("== raw WMMA f16 -> f32 (no memory traffic, 8 independent accumulator chains per wave)\n");
    int cus = 0; HK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0));
    int clk = 0; HK(hipDeviceGetAttribute(&clk, hipDeviceAttributeClockRate, 0));
    std::printf("   %d compute units, reported clock %.0f MHz\n", cus, clk / 1000.0);
    float* out; HK(hipMalloc(&out, 64));
    const int iters = 20000;
    for (int per_cu : {4, 8, 16}) {
        const int blocks = cus * per_cu;   // 4 waves (128 threads) per block
        const float ms = time_ms([&] { k_wmma<<<blocks, 128>>>(out, iters, 0.5f); }, 3);
        const double flop = (double) blocks * 4 * iters * 8 * 8192.0;
        std::printf("   %2d blocks of 4 waves per CU: %6.1f TFLOP/s (%.1f ms)\n", per_cu, flop / ms / 1e9, ms);
    }
    HK(hipFree(out));
}

// ---- 3. rocBLAS / hipBLAS GEMM at the engine's shapes --------------------------------------------------------------------
__global__ void k_fill16(__half* p, size_t n) { for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = __float2half(0.001f * (float) (i % 97) - 0.04f); }
static void bench_gemm() {
    std::printf("== hipBLAS GemmEx: C[n x T] = W^T[n x K] . X[K x T], column-major, op(A)=T (the engine's call)\n");
    hipblasHandle_t h; hipblasCreate(&h);
    struct Shape { const char* name; int n, K; } shapes[] = {{"q/k/v proj (n=8664 K=2304)", 8664, 2304}, {"wo (n=2304 K=3072)", 2304, 3072},
                                                            {"gate down (n=64 K=4608), small", 64, 4608}};
    for (const Shape& s : shapes) {
        for (int T : {512, 2048, 4096, 8192}) {
            const size_t na = (size_t) s.n * s.K, nb = (size_t) s.K * T, nc = (size_t) s.n * T;
            __half *A, *B, *C16; float* C32;
            HK(hipMalloc(&A, na * 2)); HK(hipMalloc(&B, nb * 2)); HK(hipMalloc(&C16, nc * 2)); HK(hipMalloc(&C32, nc * 4));
            k_fill16<<<1024, 256>>>(A, na); k_fill16<<<1024, 256>>>(B, nb); HK(hipDeviceSynchronize());
            const double flop = 2.0 * s.n * s.K * T;
            const float one = 1.f, zero = 0.f;
            const __half one_h = __float2half(1.f), zero_h = __float2half(0.f);
            auto run = [&](const char* label, auto call) {
                const float ms = time_ms(call, 10);
                std::printf("   %-28s T=%5d  %-34s %7.2f ms  %6.1f TFLOP/s\n", s.name, T, label, ms, flop / ms / 1e9);
            };
            run("f16 x f16 -> f32, compute f32", [&] { hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, s.n, T, s.K, &one, A, HIP_R_16F, s.K, B, HIP_R_16F, s.K, &zero, C32, HIP_R_32F, s.n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT); });
            run("f16 x f16 -> f16, compute f32", [&] { hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, s.n, T, s.K, &one, A, HIP_R_16F, s.K, B, HIP_R_16F, s.K, &zero, C16, HIP_R_16F, s.n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT); });
            run("f16 x f16 -> f16, compute f16", [&] { hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, s.n, T, s.K, &one_h, A, HIP_R_16F, s.K, B, HIP_R_16F, s.K, &zero_h, C16, HIP_R_16F, s.n, HIPBLAS_COMPUTE_16F, HIPBLAS_GEMM_DEFAULT); });
            run("bf16 x bf16 -> f32, compute f32", [&] { hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, s.n, T, s.K, &one, A, HIP_R_16BF, s.K, B, HIP_R_16BF, s.K, &zero, C32, HIP_R_32F, s.n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT); });
            HK(hipFree(A)); HK(hipFree(B)); HK(hipFree(C16)); HK(hipFree(C32));
        }
    }
    hipblasDestroy(h);
}

// ---- 4. launch cost ------------------------------------------------------------------------------------------------------
__global__ void k_empty(int* p) { if (threadIdx.x == 999999) p[0] = 1; }
static void bench_launch() {
    std::printf("== kernel launch cost (empty 1-block kernels)\n");
    int* p; HK(hipMalloc(&p, 4));
    hipStream_t st; HK(hipStreamCreate(&st));
    for (int i = 0; i < 100; ++i) k_empty<<<1, 32, 0, st>>>(p);
    HK(hipStreamSynchronize(st));
    const int N = 5000;
    double t0 = now_s();
    for (int i = 0; i < N; ++i) k_empty<<<1, 32, 0, st>>>(p);
    const double t_enq = now_s() - t0;
    HK(hipStreamSynchronize(st));
    const double t_all = now_s() - t0;
    std::printf("   plain stream: enqueue %.2f us/kernel, enqueue+execute %.2f us/kernel\n", t_enq / N * 1e6, t_all / N * 1e6);
    const int K = 200;
    hipGraph_t g; hipGraphExec_t ex;
    HK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
    for (int i = 0; i < K; ++i) k_empty<<<1, 32, 0, st>>>(p);
    HK(hipStreamEndCapture(st, &g));
    HK(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    for (int i = 0; i < 5; ++i) HK(hipGraphLaunch(ex, st));
    HK(hipStreamSynchronize(st));
    const int R = 100;
    t0 = now_s();
    for (int i = 0; i < R; ++i) HK(hipGraphLaunch(ex, st));
    HK(hipStreamSynchronize(st));
    const double tg = now_s() - t0;
    std::printf("   graph of %d kernels: %.2f us/kernel (%.1f us per graph launch+run)\n", K, tg / (R * K) * 1e6, tg / R * 1e6);
}

int main(int argc, char** argv) {
    hipDeviceProp_t pr; HK(hipGetDeviceProperties(&pr, 0));
    std::printf("device: %s (%s), %.1f GiB, L2 %d KiB, memory clock %d MHz, bus %d bit\n", pr.name, pr.gcnArchName, pr.totalGlobalMem / 1073741824.0,
                pr.l2CacheSize / 1024, pr.memoryClockRate / 1000, pr.memoryBusWidth);
    std::vector<std::string> want(argv + 1, argv + argc);
    auto on = [&](const char* s) { return want.empty() || std::find(want.begin(), want.end(), s) != want.end(); };
    if (on("launch")) bench_launch();
    if (on("bw")) bench_bw();
    if (on("wmma")) bench_wmma();
    if (on("gemm")) bench_gemm();
    return 0;
}
