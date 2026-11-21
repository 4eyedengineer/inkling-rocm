// WARNING: do not run this on a machine in use.  With the engine loaded at 256K it made the engine crash (CUDA unspecified launch failure) and
// drove the free RAM to 0 GB for ~45 s (docs/02_results.md 11.8).  Kept only because the write-up describes it.
// Holds VRAM (and keeps it "in use") to imitate another process whose video memory grows, e.g. the Windows display compositor.
//   vram_hog.exe <GiB> <stop-file>      allocates in 256 MiB pieces, touches them every ~200 ms, exits when the stop file exists
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
__global__ void k_touch(const float4* p, size_t n, float* out) {
    float a = 0.f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { float4 v = p[i]; a += v.x + v.w; }
    if (a == 1234.5f) out[0] = a;
}
int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: vram_hog <GiB> <stop-file>\n"); return 2; }
    const double gib = std::atof(argv[1]);
    const std::string stop = argv[2];
    const size_t piece = 256ull << 20;
    std::vector<void*> ps;
    float* out = nullptr;
    if (hipMalloc(&out, 64) != hipSuccess) return 1;
    for (size_t got = 0; got < (size_t) (gib * 1073741824.0); got += piece) {
        void* d = nullptr;
        if (hipMalloc(&d, piece) != hipSuccess) { std::printf("allocation failed after %.2f GiB\n", got / 1073741824.0); break; }
        hipMemset(d, 1, piece);
        ps.push_back(d);
    }
    std::printf("holding %.2f GiB\n", ps.size() * piece / 1073741824.0); std::fflush(stdout);
    while (FILE* f = std::fopen(stop.c_str(), "r")) { std::fclose(f); break; }   // (stop file left over from an earlier run is not an error: removed by the caller)
    for (;;) {
        if (FILE* f = std::fopen(stop.c_str(), "r")) { std::fclose(f); break; }
        for (void* d : ps) k_touch<<<512, 256>>>((const float4*) d, piece / 16, out);
        hipDeviceSynchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    for (void* d : ps) hipFree(d);
    std::printf("released\n");
    return 0;
}
