// Standalone correctness + throughput test for kernels/relpos_fa.cuh against a double-precision CPU reference.
//   hipcc/clang -x hip --offload-arch=gfx1100 -O3 relpos_fa_test.cpp -o relpos_fa_test
//   relpos_fa_test            -> correctness cases + a short benchmark
//   relpos_fa_test bench T n_kv [iters]
#include "../kernels/relpos_fa.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>

#define CK(...) do { hipError_t e_ = (__VA_ARGS__); if (e_ != hipSuccess) { fprintf(stderr, "HIP error %s at %s:%d: %s\n", #__VA_ARGS__, __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

using namespace inkrel;

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static inline uint64_t rng_u64() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return rng_state; }
static inline float rng_uniform() { return (rng_u64() >> 40) * (1.0f / 16777216.0f); }
static inline float rng_normal() {
    const float u1 = std::max(rng_uniform(), 1e-7f), u2 = rng_uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

static uint16_t f2h_bits(float f) { _Float16 h = (_Float16) f; uint16_t b; memcpy(&b, &h, 2); return b; }
static float h_bits2f(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (float) h; }

// one cell = Hkv heads * 4 q8_0 blocks of 34 B (matches the llama.cpp K/V cache row for a 1024-wide head group)
struct Q8Cache {
    std::vector<uint8_t> bytes;
    int64_t nb1, nb2;
    int n_kv, Hkv;
    void init(int n, int hkv) {
        n_kv = n; Hkv = hkv;
        nb2 = BLOCKS_HD * Q8_BYTES;
        nb1 = nb2 * hkv;
        bytes.assign((size_t) nb1 * n, 0);
    }
    // quantise a 128-float vector for (cell, head); returns the dequantised (half-rounded) values used by the reference
    void put(int cell, int g, const float * x, float * deq) {
        for (int b = 0; b < BLOCKS_HD; ++b) {
            float amax = 0.f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
            const float d = amax / 127.0f;
            const uint16_t db = f2h_bits(d);
            const float dr = h_bits2f(db);
            const float id = d ? 1.0f / d : 0.0f;
            uint8_t * blk = bytes.data() + (size_t) cell * nb1 + (size_t) g * nb2 + b * Q8_BYTES;
            memcpy(blk, &db, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = (int) std::lround(x[b * 32 + i] * id);
                blk[2 + i] = (uint8_t) (int8_t) q;
                deq[b * 32 + i] = (float) (_Float16) (dr * (float) q);   // exactly what the kernel does
            }
        }
    }
};

struct Problem {
    int T, n_kv, H, Hkv, extent;
    float scale;
    std::vector<float> q, R, rb, sink;
    std::vector<int32_t> qpos;
    Q8Cache kc, vc;
    std::vector<float> kdeq, vdeq;   // [n_kv][Hkv][128], only filled when check_ref
    bool have_deq = false;
};

static void make_problem(Problem & P, int T, int n_past, int H, int Hkv, int extent, bool keep_deq) {
    P.T = T; P.n_kv = n_past + T; P.H = H; P.Hkv = Hkv; P.extent = extent; P.scale = 1.0f / std::sqrt((float) D);
    P.q.resize((size_t) T * H * D);
    for (auto & x : P.q) x = (float) (_Float16) rng_normal();
    P.R.resize((size_t) T * H * D_REL);   for (auto & x : P.R) x = 0.7f * rng_normal();
    P.rb.resize((size_t) extent * D_REL); for (auto & x : P.rb) x = 0.3f * rng_normal();
    P.sink.resize((size_t) T * H);        for (auto & x : P.sink) x = rng_normal();
    P.qpos.resize(T);                     for (int t = 0; t < T; ++t) P.qpos[t] = n_past + t;
    P.kc.init(P.n_kv, Hkv); P.vc.init(P.n_kv, Hkv);
    P.have_deq = keep_deq;
    if (keep_deq) { P.kdeq.resize((size_t) P.n_kv * Hkv * D); P.vdeq.resize((size_t) P.n_kv * Hkv * D); }
    std::vector<float> tmp(D), deq(D);
    for (int j = 0; j < P.n_kv; ++j) {
        for (int g = 0; g < Hkv; ++g) {
            for (int i = 0; i < D; ++i) tmp[i] = 0.9f * rng_normal();
            P.kc.put(j, g, tmp.data(), deq.data());
            if (keep_deq) memcpy(&P.kdeq[((size_t) j * Hkv + g) * D], deq.data(), D * 4);
            for (int i = 0; i < D; ++i) tmp[i] = rng_normal();
            P.vc.put(j, g, tmp.data(), deq.data());
            if (keep_deq) memcpy(&P.vdeq[((size_t) j * Hkv + g) * D], deq.data(), D * 4);
        }
    }
}

// double reference for one (t, h)
static void ref_row(const Problem & P, int t, int h, double * out) {
    const int g = h / (P.H / P.Hkv);
    const int pos = P.qpos[t];
    std::vector<double> s(pos + 1);
    double M = 0.0;   // zero-valued sink key
    float qh[D];
    for (int i = 0; i < D; ++i) qh[i] = (float) (_Float16) P.q[((size_t) t * P.H + h) * D + i];
    for (int j = 0; j <= pos; ++j) {
        double dot = 0;
        const float * k = &P.kdeq[((size_t) j * P.Hkv + g) * D];
        for (int i = 0; i < D; ++i) dot += (double) qh[i] * k[i];
        double b = 0;
        const int dist = pos - j;
        if (dist < P.extent) for (int r = 0; r < D_REL; ++r) b += (double) P.rb[(size_t) dist * D_REL + r] * P.R[((size_t) t * P.H + h) * D_REL + r];
        s[j] = dot * P.scale + b - P.sink[(size_t) t * P.H + h];
        M = std::max(M, s[j]);
    }
    double l = std::exp(0.0 - M);
    for (int i = 0; i < D; ++i) out[i] = 0;
    for (int j = 0; j <= pos; ++j) {
        const double w = std::exp(s[j] - M);
        l += w;
        const float * v = &P.vdeq[((size_t) j * P.Hkv + g) * D];
        for (int i = 0; i < D; ++i) out[i] += w * v[i];
    }
    for (int i = 0; i < D; ++i) out[i] /= l;
}

struct Dev {
    float *q, *R, *rb, *sink, *out; int32_t * qpos; char *k, *v;
    void alloc(const Problem & P) {
        CK(hipMalloc(&q, P.q.size() * 4));       CK(hipMemcpy(q, P.q.data(), P.q.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&R, P.R.size() * 4));       CK(hipMemcpy(R, P.R.data(), P.R.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&rb, P.rb.size() * 4));     CK(hipMemcpy(rb, P.rb.data(), P.rb.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&sink, P.sink.size() * 4)); CK(hipMemcpy(sink, P.sink.data(), P.sink.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&qpos, P.qpos.size() * 4)); CK(hipMemcpy(qpos, P.qpos.data(), P.qpos.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&k, P.kc.bytes.size()));    CK(hipMemcpy(k, P.kc.bytes.data(), P.kc.bytes.size(), hipMemcpyHostToDevice));
        CK(hipMalloc(&v, P.vc.bytes.size()));    CK(hipMemcpy(v, P.vc.bytes.data(), P.vc.bytes.size(), hipMemcpyHostToDevice));
        CK(hipMalloc(&out, (size_t) P.T * P.H * D * 4));
    }
    void free_all() { (void) hipFree(q); (void) hipFree(R); (void) hipFree(rb); (void) hipFree(sink); (void) hipFree(qpos); (void) hipFree(k); (void) hipFree(v); (void) hipFree(out); }
    Params params(const Problem & P) const {
        Params p{};
        p.q = q; p.q_s1 = (int64_t) P.H * D; p.q_s2 = D;
        p.k = k; p.k_nb1 = P.kc.nb1; p.k_nb2 = P.kc.nb2;
        p.v = v; p.v_nb1 = P.vc.nb1; p.v_nb2 = P.vc.nb2;
        p.R = R; p.rb = rb; p.sink = sink; p.qpos = qpos; p.out = out;
        p.T = P.T; p.n_kv = P.n_kv; p.H = P.H; p.Hkv = P.Hkv; p.extent = P.extent; p.scale = P.scale;
        return p;
    }
};

static int run_case(const char * name, int T, int n_past, int extent, int nsample) {
    Problem P;
    make_problem(P, T, n_past, 24, 8, extent, true);
    Dev d; d.alloc(P);
    CK(hipMemset(d.out, 0xff, (size_t) T * P.H * D * 4));   // NaN canary
    CK(launch_relpos_fa_q8<3, 2>(d.params(P), 0));
    CK(hipDeviceSynchronize());
    std::vector<float> out((size_t) T * P.H * D);
    CK(hipMemcpy(out.data(), d.out, out.size() * 4, hipMemcpyDeviceToHost));

    double max_abs = 0, sum_sq_diff = 0, sum_sq_ref = 0; int bad_nan = 0; int checked = 0;
    std::vector<double> ref(D);
    for (int i = 0; i < nsample; ++i) {
        const int t = (nsample >= T * P.H) ? (i / P.H) : (int) (rng_u64() % T);
        const int h = (nsample >= T * P.H) ? (i % P.H) : (int) (rng_u64() % P.H);
        ref_row(P, t, h, ref.data());
        for (int c = 0; c < D; ++c) {
            const double o = out[((size_t) t * P.H + h) * D + c];
            if (!std::isfinite(o)) { ++bad_nan; continue; }
            const double df = o - ref[c];
            max_abs = std::max(max_abs, std::fabs(df));
            sum_sq_diff += df * df; sum_sq_ref += ref[c] * ref[c];
        }
        ++checked;
    }
    const double rel_rms = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
    const bool ok = bad_nan == 0 && rel_rms < 2e-3 && max_abs < 1e-2;
    printf("[%s] T=%d n_past=%d extent=%d rows=%d : max_abs=%.3e rel_rms=%.3e nonfinite=%d -> %s\n",
           name, T, n_past, extent, checked, max_abs, rel_rms, bad_nan, ok ? "PASS" : "FAIL");
    d.free_all();
    return ok ? 0 : 1;
}

static void bench(int T, int n_kv, int iters) {
    Problem P;
    printf("building %d tokens at n_kv=%d ...\n", T, n_kv); fflush(stdout);
    make_problem(P, T, n_kv - T, 24, 8, 1024, false);
    Dev d; d.alloc(P);
    Params p = d.params(P);
    CK(launch_relpos_fa_q8<3, 2>(p, 0)); CK(hipDeviceSynchronize());
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a));
    for (int i = 0; i < iters; ++i) CK(launch_relpos_fa_q8<3, 2>(p, 0));
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b)); ms /= iters;
    const double visible = (double) T * n_kv - 0.5 * (double) T * T;           // causal pairs per head
    const double flop = 4.0 * D * P.H * visible;
    printf("bench T=%d n_kv=%d : %.2f ms/call, %.2f TFLOP/s (attention FLOPs only)\n", T, n_kv, ms, flop / (ms * 1e-3) / 1e12);
    d.free_all();
}

int main(int argc, char ** argv) {
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 0));
    printf("device: %s (%s), %.1f GiB, LDS/block %zu B, CUs %d\n", prop.name, prop.gcnArchName, prop.totalGlobalMem / 1073741824.0, prop.sharedMemPerBlock, prop.multiProcessorCount);
    const size_t smem = relpos_fa_smem_bytes<3, 2>();
    printf("kernel dynamic LDS: %zu B\n", smem);
    CK(hipFuncSetAttribute((const void *) relpos_fa_q8<3, 2>, hipFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    if (argc >= 4 && !strcmp(argv[1], "bench")) { bench(atoi(argv[2]), atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 3); return 0; }

    int fails = 0;
    fails += run_case("fresh-prefill-short", 48, 0, 1024, 48 * 24);       // all rows, diagonal tiles, T not a multiple of 32
    fails += run_case("tile-edge", 64, 63, 1024, 64 * 24);               // n_kv = 127: partial last tile
    fails += run_case("near-window", 40, 1500, 1024, 400);               // dist crosses extent inside the tile
    fails += run_case("far-tiles", 64, 5000, 1024, 300);                 // mostly far (constant-bias) tiles
    fails += run_case("small-extent", 32, 700, 64, 300);                 // stresses the far fast path
    printf(fails ? "SOME CASES FAILED\n" : "ALL CASES PASSED\n");
    if (!fails) { bench(2048, 32768, 5); bench(2048, 131072, 3); }
    return fails ? 1 : 0;
}
