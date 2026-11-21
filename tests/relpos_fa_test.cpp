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


// ---- replay of a dump written by the llama.cpp glue (LLAMA_INKLING_RELPOS_DUMP) -----------------------------------------
static int dump_check(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    int32_t hdr[8]; float scale; int64_t str[6];
    if (fread(hdr, sizeof(hdr), 1, f) != 1 || fread(&scale, 4, 1, f) != 1 || fread(str, sizeof(str), 1, f) != 1) return 2;
    auto rd = [&](std::vector<char> & v) { size_t n; if (fread(&n, sizeof(n), 1, f) != 1) exit(2); v.resize(n); if (fread(v.data(), 1, n, f) != n) exit(2); };
    std::vector<char> Qb, Kb, Vb, Rb, RBb, Sb, Pb, Ob;
    rd(Qb); rd(Kb); rd(Vb); rd(Rb); rd(RBb); rd(Sb); rd(Pb); rd(Ob);
    fclose(f);
    const int T = hdr[0], n_kv = hdr[1], H = hdr[2], Hkv = hdr[3], extent = hdr[4];
    const int64_t q_s1 = str[0], q_s2 = str[1], k_nb1 = str[2], k_nb2 = str[3], v_nb1 = str[4], v_nb2 = str[5];
    printf("dump: T=%d n_kv=%d H=%d Hkv=%d extent=%d scale=%g strides q(%lld,%lld) k(%lld,%lld) v(%lld,%lld)\n",
           T, n_kv, H, Hkv, extent, scale, (long long) q_s1, (long long) q_s2, (long long) k_nb1, (long long) k_nb2, (long long) v_nb1, (long long) v_nb2);
    const float * Q = (const float *) Qb.data(); const float * R = (const float *) Rb.data(); const float * RB = (const float *) RBb.data();
    const float * S = (const float *) Sb.data(); const int32_t * qp = (const int32_t *) Pb.data(); const float * O = (const float *) Ob.data();
    printf("qpos[0]=%d qpos[T-1]=%d  sink range [%.3f, %.3f]\n", qp[0], qp[T - 1], *std::min_element(S, S + T * H), *std::max_element(S, S + T * H));

    auto deq = [&](const std::vector<char> & b, int64_t nb1, int64_t nb2, int key, int g, float * out) {
        for (int blk = 0; blk < BLOCKS_HD; ++blk) {
            const uint8_t * bp = (const uint8_t *) b.data() + (int64_t) key * nb1 + (int64_t) g * nb2 + blk * Q8_BYTES;
            uint16_t db; memcpy(&db, bp, 2);
            const float d = h_bits2f(db);
            for (int i = 0; i < 32; ++i) out[blk * 32 + i] = (float) (_Float16) (d * (float) (int8_t) bp[2 + i]);
        }
    };
    // CPU reference for every (t, h); K/V dequantised once per (key, kv-head)
    std::vector<float> kd((size_t) n_kv * Hkv * D), vd((size_t) n_kv * Hkv * D);
    for (int j = 0; j < n_kv; ++j) for (int g = 0; g < Hkv; ++g) { deq(Kb, k_nb1, k_nb2, j, g, &kd[((size_t) j * Hkv + g) * D]); deq(Vb, v_nb1, v_nb2, j, g, &vd[((size_t) j * Hkv + g) * D]); }
    std::vector<float> ref((size_t) T * H * D);
    for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
        const int g = h / (H / Hkv), pos = qp[t];
        float qh[D]; for (int i = 0; i < D; ++i) qh[i] = (float) (_Float16) Q[(size_t) t * q_s1 + (size_t) h * q_s2 + i];
        std::vector<double> sc(std::min(pos + 1, n_kv));
        double M = 0;
        for (size_t j = 0; j < sc.size(); ++j) {
            double dot = 0; const float * k = &kd[(j * Hkv + g) * D];
            for (int i = 0; i < D; ++i) dot += (double) qh[i] * k[i];
            double b = 0; const int dist = pos - (int) j;
            if (dist < extent) for (int r = 0; r < D_REL; ++r) b += (double) RB[(size_t) dist * D_REL + r] * R[((size_t) t * H + h) * D_REL + r];
            sc[j] = dot * scale + b - S[(size_t) t * H + h];
            M = std::max(M, sc[j]);
        }
        double l = std::exp(-M); double acc[D] = {0};
        for (size_t j = 0; j < sc.size(); ++j) { const double w = std::exp(sc[j] - M); l += w; const float * v = &vd[(j * Hkv + g) * D]; for (int i = 0; i < D; ++i) acc[i] += w * v[i]; }
        for (int i = 0; i < D; ++i) ref[((size_t) t * H + h) * D + i] = (float) (acc[i] / l);
    }
    // standalone kernel on the same bytes
    float *dq, *dR, *dRB, *dS, *dout; int32_t * dqp; char *dk, *dv;
    CK(hipMalloc(&dq, Qb.size()));   CK(hipMemcpy(dq, Qb.data(), Qb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dR, Rb.size()));   CK(hipMemcpy(dR, Rb.data(), Rb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dRB, RBb.size())); CK(hipMemcpy(dRB, RBb.data(), RBb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dS, Sb.size()));   CK(hipMemcpy(dS, Sb.data(), Sb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dqp, Pb.size()));  CK(hipMemcpy(dqp, Pb.data(), Pb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dk, Kb.size()));   CK(hipMemcpy(dk, Kb.data(), Kb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dv, Vb.size()));   CK(hipMemcpy(dv, Vb.data(), Vb.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dout, Ob.size())); CK(hipMemset(dout, 0xff, Ob.size()));
    Params pr{};
    pr.q = dq; pr.q_s1 = q_s1; pr.q_s2 = q_s2; pr.k = dk; pr.k_nb1 = k_nb1; pr.k_nb2 = k_nb2; pr.v = dv; pr.v_nb1 = v_nb1; pr.v_nb2 = v_nb2;
    pr.R = dR; pr.rb = dRB; pr.sink = dS; pr.qpos = dqp; pr.out = dout; pr.T = T; pr.n_kv = n_kv; pr.H = H; pr.Hkv = Hkv; pr.extent = extent; pr.scale = scale;
    CK(launch_relpos_fa_q8<3, 2>(pr, 0)); CK(hipDeviceSynchronize());
    std::vector<float> mine((size_t) T * H * D);
    CK(hipMemcpy(mine.data(), dout, Ob.size(), hipMemcpyDeviceToHost));
    auto cmp = [&](const char * name, const float * a, const float * b) {
        double mx = 0, sd = 0, sr = 0; size_t bad = 0, worst = 0;
        for (size_t i = 0; i < (size_t) T * H * D; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++bad; continue; }
            const double d = a[i] - b[i]; if (std::fabs(d) > mx) { mx = std::fabs(d); worst = i; }
            sd += d * d; sr += (double) b[i] * b[i];
        }
        printf("  %-34s max_abs=%.3e rel_rms=%.3e nonfinite=%zu (worst at t=%zu h=%zu d=%zu)\n", name, mx, std::sqrt(sd / std::max(sr, 1e-30)), bad,
               worst / ((size_t) H * D), (worst / D) % H, worst % D);
    };
    cmp("llama run   vs CPU reference", (const float *) O, ref.data());
    cmp("standalone  vs CPU reference", mine.data(), ref.data());
    cmp("llama run   vs standalone", (const float *) O, mine.data());
    return 0;
}


// ---- compare the dense reference path (fa_dump.bin) with the fused kernel (relpos dump) of the same layer ----------------
static int dump2_check(const char * dense_path, const char * fused_path) {
    FILE * f = fopen(dense_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", dense_path); return 2; }
    int32_t hdr[12]; float scale; int64_t str[6];
    if (fread(hdr, sizeof(hdr), 1, f) != 1 || fread(&scale, 4, 1, f) != 1 || fread(str, sizeof(str), 1, f) != 1) return 2;
    auto rd = [&](FILE * ff, std::vector<char> & v) { size_t n; if (fread(&n, sizeof(n), 1, ff) != 1) exit(2); v.resize(n); if (fread(v.data(), 1, n, ff) != n) exit(2); };
    std::vector<char> Qb, Kb, Vb, Mb, Ob;
    rd(f, Qb); rd(f, Kb); rd(f, Vb); rd(f, Mb); rd(f, Ob);
    fclose(f);
    const int T = hdr[0], n_kv = hdr[1], H = hdr[2], Hkv = hdr[3], mne0 = hdr[4], mne1 = hdr[5], mne2 = hdr[6];
    printf("dense dump: T=%d n_kv=%d H=%d Hkv=%d mask[%d,%d,%d] mask type %d K type %d scale %g\n", T, n_kv, H, Hkv, mne0, mne1, mne2, hdr[7], hdr[8], scale);
    const float * Q = (const float *) Qb.data(); const _Float16 * Mk = (const _Float16 *) Mb.data(); const float * Od = (const float *) Ob.data();
    const int64_t q_s1 = str[0], q_s2 = str[1], k_nb1 = str[2], k_nb2 = str[3], v_nb1 = str[4], v_nb2 = str[5];
    auto deq = [&](const std::vector<char> & b, int64_t nb1, int64_t nb2, int key, int g, float * out) {
        for (int blk = 0; blk < BLOCKS_HD; ++blk) {
            const uint8_t * bp = (const uint8_t *) b.data() + (int64_t) key * nb1 + (int64_t) g * nb2 + blk * Q8_BYTES;
            uint16_t db; memcpy(&db, bp, 2);
            const float d = h_bits2f(db);
            for (int i = 0; i < 32; ++i) out[blk * 32 + i] = (float) (_Float16) (d * (float) (int8_t) bp[2 + i]);
        }
    };
    std::vector<float> kd((size_t) n_kv * Hkv * D), vd((size_t) n_kv * Hkv * D);
    for (int j = 0; j < n_kv; ++j) for (int g = 0; g < Hkv; ++g) { deq(Kb, k_nb1, k_nb2, j, g, &kd[((size_t) j * Hkv + g) * D]); deq(Vb, v_nb1, v_nb2, j, g, &vd[((size_t) j * Hkv + g) * D]); }
    // reference straight from the dense mask: softmax(scale*q.k + mask) with a zero sink key
    std::vector<float> ref((size_t) T * H * D);
    for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
        const int g = h / (H / Hkv);
        float qh[D]; for (int i = 0; i < D; ++i) qh[i] = (float) (_Float16) Q[(size_t) t * q_s1 + (size_t) h * q_s2 + i];
        std::vector<double> sc(n_kv); double M = 0;
        for (int j = 0; j < n_kv; ++j) {
            double dot = 0; const float * k = &kd[((size_t) j * Hkv + g) * D];
            for (int i = 0; i < D; ++i) dot += (double) qh[i] * k[i];
            const double mv = (double) (float) Mk[((size_t) h * mne1 + t) * mne0 + j];
            sc[j] = std::isinf(mv) ? -INFINITY : dot * scale + mv;
            if (sc[j] > M) M = sc[j];
        }
        double l = std::exp(-M); double acc[D] = {0};
        for (int j = 0; j < n_kv; ++j) { if (std::isinf(sc[j])) continue; const double w = std::exp(sc[j] - M); l += w; const float * v = &vd[((size_t) j * Hkv + g) * D]; for (int i = 0; i < D; ++i) acc[i] += w * v[i]; }
        for (int i = 0; i < D; ++i) ref[((size_t) t * H + h) * D + i] = (float) (acc[i] / l);
    }
    auto cmp = [&](const char * name, const float * a, const float * b) {
        double mx = 0, sd = 0, sr = 0; size_t worst = 0;
        for (size_t i = 0; i < (size_t) T * H * D; ++i) {
            const double d = (double) a[i] - b[i]; if (std::fabs(d) > mx) { mx = std::fabs(d); worst = i; } sd += d * d; sr += (double) b[i] * b[i];
        }
        printf("  %-40s max_abs=%.3e rel_rms=%.3e (worst t=%zu h=%zu d=%zu)\n", name, mx, std::sqrt(sd / std::max(sr, 1e-30)), worst / ((size_t) H * D), (worst / D) % H, worst % D);
    };
    cmp("dense-path output vs CPU ref (its mask)", Od, ref.data());
    if (fused_path) {
        FILE * g2 = fopen(fused_path, "rb"); if (!g2) return 2;
        int32_t h2[8]; float sc2; int64_t st2[6]; if (fread(h2, sizeof(h2), 1, g2) != 1 || fread(&sc2, 4, 1, g2) != 1 || fread(st2, sizeof(st2), 1, g2) != 1) return 2;
        std::vector<char> a, b, c, d2, e, f2, g3, o2; rd(g2, a); rd(g2, b); rd(g2, c); rd(g2, d2); rd(g2, e); rd(g2, f2); rd(g2, g3); rd(g2, o2); fclose(g2);
        if (a.size() != Qb.size() || memcmp(a.data(), Qb.data(), a.size()) != 0) printf("  note: Q of the two dumps differs (layers not identical)\n");
        const float * Of = (const float *) o2.data();
        cmp("fused-path output vs dense-path output", Of, Od);
        cmp("fused-path output vs CPU ref (dense mask)", Of, ref.data());
        // mask check: dense mask value vs the fused path's bias formula - sink
        const float * R = (const float *) d2.data(); (void) R;
        const float * RB = (const float *) e.data(); const float * S = (const float *) f2.data(); const float * Rq = (const float *) d2.data();
        const int32_t * qp = (const int32_t *) g3.data(); const int extent = h2[4];
        double mxm = 0; size_t bad = 0, cnt = 0;
        for (int h = 0; h < H; ++h) for (int t = 0; t < T; ++t) for (int j = 0; j < n_kv; ++j) {
            const int dist = qp[t] - j; if (dist < 0) continue;
            double b = 0; if (dist < extent) for (int r = 0; r < D_REL; ++r) b += (double) RB[(size_t) dist * D_REL + r] * Rq[((size_t) t * H + h) * D_REL + r];
            b -= S[(size_t) t * H + h];
            const double mv = (double) (float) Mk[((size_t) h * mne1 + t) * mne0 + j];
            const double df = std::fabs(mv - b); mxm = std::max(mxm, df); ++cnt; if (df > 0.05) ++bad;
        }
        printf("  dense mask vs (bias - sink): max_abs=%.4f, entries off by >0.05: %zu of %zu\n", mxm, bad, cnt);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && !strcmp(argv[1], "dump2")) { return dump2_check(argv[2], argc > 3 ? argv[3] : nullptr); }
    if (argc >= 3 && !strcmp(argv[1], "dump")) { return dump_check(argv[2]); }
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
    fails += run_case("ubatch-512", 512, 2048, 1024, 700);               // real prefill shape: 512-token ubatch with history
    fails += run_case("ubatch-512-cold", 512, 0, 1024, 700);             // first ubatch of a prompt
    fails += run_case("ubatch-2048", 2048, 5000, 1024, 800);             // large ubatch
    fails += run_case("T-odd", 333, 1000, 1024, 600);                    // T not a multiple of 16 or 32
    printf(fails ? "SOME CASES FAILED\n" : "ALL CASES PASSED\n");
    if (!fails) { bench(2048, 32768, 5); bench(2048, 131072, 3); }
    return fails ? 1 : 0;
}
