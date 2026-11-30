// vk-helper demo/test - what a Vulkan expert helper would gain over Strata's
// current host-row return, on this machine's V100 + 4070 SUPER pair.
//
// The expert shape is Strata's verify window (M=16 rows, K=n_embd, N=n_ff) and
// the workload is one MoE layer's share: 2 experts per token (the pool's miss
// cost in the pcie-auto logs is ~117 us per expert; the Vulkan tier of
// llama.cpp's V6 test moved this same kind of work across the card).
//
// Paths timed per call (submit -> rows readable by the primary):
//   HOST      kernel writes the helper's host-visible memory   (Strata's peer tier today)
//   COPYBACK  kernel writes helper VRAM, copy engine pushes rows into the owner's arena
//   HIDDEN    kernel epilogue writes the owner's arena through the imported dma-buf
//             (+ the owner reading its own VRAM - what CUDA would do next)
//   CPU       the same two experts on 8 threads - the pool reference
//
// build: make; run: ./vk-helper-demo [slots] [k] [n] [reps]
#include "helper.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

using namespace vkhelper;
using clk = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

// Row [16 x n] of A x W^T for one expert, float32, the reference the GPU rows are checked against.
static void cpu_expert(const float* A, const float* W, float* R, int m, int64_t k, int64_t n) {
#pragma omp parallel for schedule(static)
    for (int row = 0; row < m; row++)
        for (int64_t c = 0; c < n; c++) {
            float acc = 0.f;
            for (int64_t i = 0; i < k; i++) acc += A[(int64_t)row * k + i] * W[(int64_t)c * k + i];
            R[(int64_t)row * n + c] = acc;
        }
}

int main(int argc, char** argv) {
    Config cfg;
    cfg.slots = argc > 1 ? atoi(argv[1]) : 4;
    cfg.k = argc > 2 ? atoll(argv[2]) : 2048;
    cfg.n = argc > 3 ? atoll(argv[3]) : 1408;
    const int reps = argc > 4 ? atoi(argv[4]) : 200;
    cfg.rows = (int64_t)cfg.slots * cfg.rowsPerReq;
    omp_set_num_threads(8);

    std::mt19937 rng(20261129);
    auto frac = [&] { return (rng() >> 8) / 8388608.0 - 1.0; };  // [-1, 1)
    std::vector<float> wref((size_t)cfg.slots * cfg.n * cfg.k);
    for (auto& v : wref) v = frac();
    std::vector<float> aref((size_t)cfg.rows * cfg.k);
    for (auto& v : aref) v = frac();

    Helper* h = nullptr;
    try {
        h = new Helper(cfg);
    } catch (const std::string& e) {
        fprintf(stderr, "helper: %s\n", e.c_str());
        return 1;
    }
    for (int s = 0; s < cfg.slots; s++) h->upload_weights(s, wref.data() + (size_t)s * cfg.n * cfg.k);
    memcpy(h->a_rows(), aref.data(), aref.size() * sizeof(float));

    // --- correctness: every path against the CPU reference ---
    std::vector<float> ref((size_t)cfg.rows * cfg.n);
    for (int s = 0; s < cfg.slots; s++)
        cpu_expert(aref.data() + (size_t)s * cfg.rowsPerReq * cfg.k, wref.data() + (size_t)s * cfg.n * cfg.k,
                   ref.data() + (size_t)s * cfg.rowsPerReq * cfg.n, cfg.rowsPerReq, cfg.k, cfg.n);

    auto check = [&](const float* got, const char* name) {
        double worst = 0;
        for (size_t i = 0; i < ref.size(); i++) worst = std::max(worst, (double)std::fabs(got[i] - ref[i]));
        printf("%-9s vs CPU reference: %s (worst |delta| %.2e)\n", name, worst < 2e-3 ? "OK" : "WRONG", worst);
        return worst >= 2e-3;
    };
    int bad = 0;
    uint32_t seq = 1000;
    for (auto [ret, name] : {std::pair{Return::Host, "HOST"}, {Return::Hidden, "HIDDEN"}, {Return::Copyback, "COPYBACK"}}) {
        for (int s = 0; s < cfg.slots; s++) {
            h->submit(s, ++seq, ret);
            h->wait_device();
        }
        bad += check(ret == Return::Host ? h->out_host() : h->owner_read_hidden_all(), name);
    }
    if (bad) {
        printf("FAIL\n");
        delete h;
        return 1;
    }

    // --- latency: submit -> the rows stand in the primary's video memory, the point
    // every path must reach before the layer's all-reduce reads them ---
    printf("\n%d reps per path, M=%d K=%lld N=%lld (one expert per call)\n", reps, cfg.rowsPerReq, (long long)cfg.k,
           (long long)cfg.n);
    auto bench = [&](Return ret) {
        double total = 0;
        for (int r = 0; r < reps; r++) {
            auto t0 = clk::now();
            const int slot = r % cfg.slots;
            h->submit(slot, ++seq, ret);
            h->wait_device();
            // HOST: the rows lie in host RAM - the primary still has to pull them
            // into its VRAM. COPYBACK/HIDDEN put them in the primary's VRAM already;
            // the engine reads them in place (no host step).
            if (ret == Return::Host)
                h->owner_consume_host(h->out_host() + (size_t)slot * cfg.rowsPerReq * cfg.n, (int64_t)cfg.rowsPerReq * cfg.n);
            total += ms_since(t0);
        }
        return total / reps;
    };
    bench(Return::Host);  // warm
    const double tHost = bench(Return::Host);
    const double tHidden = bench(Return::Hidden);
    const double tCopy = bench(Return::Copyback);

    const double flopsPerCall = 2.0 * cfg.rowsPerReq * cfg.n * cfg.k;
    double cpu = 0;
    {  // pool reference: one expert on 8 threads + the same pull into the primary's VRAM
        std::vector<float> dst((size_t)cfg.rowsPerReq * cfg.n);
        cpu_expert(aref.data(), wref.data(), dst.data(), cfg.rowsPerReq, cfg.k, cfg.n);  // warm
        const int cpuReps = std::min(reps / 4, 50);
        auto t0 = clk::now();
        for (int r = 0; r < cpuReps; r++) {
            cpu_expert(aref.data() + (size_t)(r % cfg.slots) * cfg.rowsPerReq * cfg.k,
                       wref.data() + (size_t)(r % cfg.slots) * cfg.n * cfg.k, dst.data(), cfg.rowsPerReq, cfg.k, cfg.n);
            h->owner_consume_host(dst.data(), (int64_t)cfg.rowsPerReq * cfg.n);
        }
        cpu = ms_since(t0) / cpuReps;
    }

    printf("\nper expert row-group, until the rows stand in the primary's VRAM (M=%d):\n", cfg.rowsPerReq);
    printf("  HOST      %8.3f ms  %6.1f GFLOP/s   (rows land in host RAM + the primary pulls them in - Strata's tier today)\n",
           tHost, flopsPerCall / tHost / 1e6);
    printf("  COPYBACK  %8.3f ms  %6.1f GFLOP/s   (compute card's VRAM, then pushed across the card)\n", tCopy,
           flopsPerCall / tCopy / 1e6);
    printf("  HIDDEN    %8.3f ms  %6.1f GFLOP/s   (epilogue writes the primary's VRAM directly - Hidden GEM)\n", tHidden,
           flopsPerCall / tHidden / 1e6);
    printf("  CPU x8    %8.3f ms  %6.1f GFLOP/s   (compute only: the pool leaves mapped rows the primary reads)\n", cpu,
           flopsPerCall / cpu / 1e6);
    printf("\nHIDDEN vs HOST: %.2fx   HIDDEN vs CPU pool: %.2fx\n", tHost / tHidden, cpu / tHidden);
    delete h;
    printf("%s\n", bad ? "FAIL" : "ALL OK");
    return bad;
}
