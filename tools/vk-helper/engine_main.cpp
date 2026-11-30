// strata-vk-peer - a separate engine measuring the Vulkan expert-helper paths.
//
// This is Strata's "Vulkan helper" idea as a standalone engine, in the same shape
// as strata/strata-naive: a CLI (``--help``, ``--check``), launched by run-vk-peer.sh
// from its JSON config (exe + args), with no web server. It is not a chat engine:
// it has no tokenizer and serves no tokens. It answers one question - how fast one
// MoE expert's verify-window rows reach the primary card's VRAM along each return
// path - and validates every path against a CPU reference first.
//
// The default geometry is the shipped model's: Qwen3.8-Flash-Next / qwen4exp
// (engine/include/strata/core/geometry.hpp): n_embd=2560, n_ff=640, 512 experts.
// See README.md for what the four paths mean and the verdict.
#include "helper.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace vkhelper;
using clk = std::chrono::steady_clock;

namespace {

void usage(const char* argv0) {
    printf(
        "strata-vk-peer - the Vulkan expert-helper tier, measured as a separate engine.\n"
        "\n"
        "Times how fast one MoE expert's verify-window rows (M rows, K=n_embd, N=n_ff)\n"
        "get from the helper card to the primary card's video memory, four ways:\n"
        "  HOST      the helper writes host RAM, the primary pulls the rows into its VRAM\n"
        "            (Strata's --peer-device tier today)\n"
        "  COPYBACK  the helper writes its VRAM, a copy engine pushes the rows across\n"
        "  HIDDEN    the helper's epilogue writes the primary's VRAM directly through a\n"
        "            dma-buf (Hidden GEM; needs nvidia-drm peer_vidmem_dmabuf=1)\n"
        "  CPU       the same rows on a thread pool - the reference\n"
        "Every GPU path is checked against the CPU reference before it is timed.\n"
        "\n"
        "Usage:\n"
        "  %s [options]\n"
        "  %s --check                 probe both cards + the dma-buf import, exit 0 if usable\n"
        "  %s --help\n"
        "\n"
        "Options (defaults: the shipped model's flash_next geometry, K=2560 N=640):\n"
        "  --owner N          PCI-ordered NVIDIA index that owns the shared arena (default 1 = V100)\n"
        "  --compute N        the helper card index (default 0 = 4070 SUPER)\n"
        "  --slots N          expert slots in the weight arena (default 8)\n"
        "  --k N              input width n_embd, multiple of 32 (default 2560)\n"
        "  --n N              output width n_ff,  multiple of 32 (default 640)\n"
        "  --rows-per-req N   verify-window rows per expert, 1..16 (default 16)\n"
        "  --reps N           timed repetitions per path (default 300)\n"
        "  --cpu-threads N    the pool reference's threads (default 8)\n"
        "  --no-bench         correctness only\n"
        "  --no-cpu           skip the CPU reference\n",
        argv0, argv0, argv0);
}

struct Opts {
    Config cfg;
    int reps = 300;
    int cpuThreads = 8;
    bool check = false;
    bool bench = true;
    bool cpu = true;
};

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

void cpu_expert(const float* A, const float* W, float* R, int m, int64_t k, int64_t n) {
#pragma omp parallel for schedule(static)
    for (int row = 0; row < m; row++)
        for (int64_t c = 0; c < n; c++) {
            float acc = 0.f;
            for (int64_t i = 0; i < k; i++) acc += A[(int64_t)row * k + i] * W[(int64_t)c * k + i];
            R[(int64_t)row * n + c] = acc;
        }
}

// One expert of a SwiGLU layer is three GEMMs; this engine times one of them, so the
// FLOPs per row-group reported here are M*N*K*2 - read the tier cost at 3x for a
// full expert. It matches llama.cpp's per-matmul shape and keeps the four paths comparable.
double flops(const Config& c) { return 2.0 * c.rowsPerReq * c.n * c.k; }

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    o.cfg.slots = 8;  // flash_next geometry (geometry.hpp): n_embd 2560, n_ff 640
    o.cfg.k = 2560;
    o.cfg.n = 640;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "strata-vk-peer: %s wants a value\n", name); exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else if (a == "--check") o.check = true;
        else if (a == "--owner") o.cfg.ownerIndex = atoi(next("--owner"));
        else if (a == "--compute") o.cfg.computeIndex = atoi(next("--compute"));
        else if (a == "--slots") o.cfg.slots = atoi(next("--slots"));
        else if (a == "--k") o.cfg.k = atoll(next("--k"));
        else if (a == "--n") o.cfg.n = atoll(next("--n"));
        else if (a == "--rows-per-req") o.cfg.rowsPerReq = atoi(next("--rows-per-req"));
        else if (a == "--reps") o.reps = atoi(next("--reps"));
        else if (a == "--cpu-threads") o.cpuThreads = atoi(next("--cpu-threads"));
        else if (a == "--no-bench") o.bench = false;
        else if (a == "--no-cpu") o.cpu = false;
        else { fprintf(stderr, "strata-vk-peer: unknown option '%s' (--help)\n", a.c_str()); return 2; }
    }
    if (o.cfg.k % 32 || o.cfg.n % 32) { fprintf(stderr, "strata-vk-peer: --k and --n must be multiples of 32\n"); return 2; }
    if (o.cfg.rowsPerReq < 1 || o.cfg.rowsPerReq > 16) { fprintf(stderr, "strata-vk-peer: --rows-per-req is 1..16\n"); return 2; }
    o.cfg.rows = (int64_t)o.cfg.slots * o.cfg.rowsPerReq;
    omp_set_num_threads(o.cpuThreads);

    // --check: bring up both devices and try the dma-buf import, then leave. exit 0 =
    // the Hidden-GEM tier is usable here; non-zero + the reason otherwise (CI-safe).
    if (o.check) {
        try {
            Helper h(o.cfg);
            printf("strata-vk-peer: check ok - both NVIDIA cards up and the compute card imports the\n"
                   "                  owner's arena as a dma-buf, so the Hidden-GEM path is available.\n");
            return 0;
        } catch (const std::string& e) {
            fprintf(stderr, "strata-vk-peer: check FAILED - %s\n", e.c_str());
            return 1;
        }
    }

    std::mt19937 rng(20261129);
    auto frac = [&] { return (rng() >> 8) / 8388608.0 - 1.0; };
    std::vector<float> wref((size_t)o.cfg.slots * o.cfg.n * o.cfg.k);
    for (auto& v : wref) v = frac();
    std::vector<float> aref((size_t)o.cfg.rows * o.cfg.k);
    for (auto& v : aref) v = frac();

    Helper* h = nullptr;
    try {
        h = new Helper(o.cfg);
    } catch (const std::string& e) {
        fprintf(stderr, "strata-vk-peer: %s\n(run --check first; the dma-buf path needs nvidia-drm peer_vidmem_dmabuf=1)\n", e.c_str());
        return 1;
    }
    for (int s = 0; s < o.cfg.slots; s++) h->upload_weights(s, wref.data() + (size_t)s * o.cfg.n * o.cfg.k);
    memcpy(h->a_rows(), aref.data(), aref.size() * sizeof(float));

    // correctness: every path against the CPU reference over the whole arena
    std::vector<float> ref((size_t)o.cfg.rows * o.cfg.n);
    for (int s = 0; s < o.cfg.slots; s++)
        cpu_expert(aref.data() + (size_t)s * o.cfg.rowsPerReq * o.cfg.k, wref.data() + (size_t)s * o.cfg.n * o.cfg.k,
                   ref.data() + (size_t)s * o.cfg.rowsPerReq * o.cfg.n, o.cfg.rowsPerReq, o.cfg.k, o.cfg.n);
    auto check = [&](const float* got, const char* name) {
        double worst = 0;
        for (size_t i = 0; i < ref.size(); i++) worst = std::max(worst, (double)std::fabs(got[i] - ref[i]));
        printf("%-9s vs CPU reference: %s (worst |delta| %.2e)\n", name, worst < 2e-3 ? "OK" : "WRONG", worst);
        return worst >= 2e-3;
    };
    uint32_t seq = 1000;
    int bad = 0;
    for (auto [ret, name] : {std::pair{Return::Host, "HOST"}, {Return::Hidden, "HIDDEN"}, {Return::Copyback, "COPYBACK"}}) {
        for (int s = 0; s < o.cfg.slots; s++) {
            h->submit(s, ++seq, ret);
            h->wait_device();
        }
        bad += check(ret == Return::Host ? h->out_host() : h->owner_read_hidden_all(), name);
    }
    if (bad) { printf("FAIL\n"); delete h; return 1; }
    if (!o.bench) { delete h; printf("ALL OK (correctness only)\n"); return 0; }

    // latency: submit -> the rows stand in the primary's video memory (where the
    // layer's reduce reads them). HOST ends with the primary pulling the rows in;
    // COPYBACK/HIDDEN put them there already, so the engine reads them in place.
    printf("\n%d reps per path, M=%d K=%lld N=%lld, %d slots\n", o.reps, o.cfg.rowsPerReq, (long long)o.cfg.k,
           (long long)o.cfg.n, o.cfg.slots);
    auto bench = [&](Return ret) {
        double total = 0;
        for (int r = 0; r < o.reps; r++) {
            auto t0 = clk::now();
            const int slot = r % o.cfg.slots;
            h->submit(slot, ++seq, ret);
            h->wait_device();
            if (ret == Return::Host)
                h->owner_consume_host(h->out_host() + (size_t)slot * o.cfg.rowsPerReq * o.cfg.n,
                                      (int64_t)o.cfg.rowsPerReq * o.cfg.n);
            total += ms_since(t0);
        }
        return total / o.reps;
    };
    const double fp = flops(o.cfg);
    bench(Return::Host);  // warm
    const double tHost = bench(Return::Host), tHidden = bench(Return::Hidden), tCopy = bench(Return::Copyback);

    double cpu = 0;
    if (o.cpu) {
        std::vector<float> dst((size_t)o.cfg.rowsPerReq * o.cfg.n);
        cpu_expert(aref.data(), wref.data(), dst.data(), o.cfg.rowsPerReq, o.cfg.k, o.cfg.n);  // warm
        const int cpuReps = std::min(o.reps / 4, 50);
        auto t0 = clk::now();
        for (int r = 0; r < cpuReps; r++) {
            cpu_expert(aref.data() + (size_t)(r % o.cfg.slots) * o.cfg.rowsPerReq * o.cfg.k,
                       wref.data() + (size_t)(r % o.cfg.slots) * o.cfg.n * o.cfg.k, dst.data(), o.cfg.rowsPerReq,
                       o.cfg.k, o.cfg.n);
            h->owner_consume_host(dst.data(), (int64_t)o.cfg.rowsPerReq * o.cfg.n);
        }
        cpu = ms_since(t0) / cpuReps;
    }

    printf("\nper expert matmul, until the rows stand in the primary's VRAM (M=%d):\n", o.cfg.rowsPerReq);
    printf("  HOST      %8.3f ms  %7.1f GFLOP/s   (rows in host RAM + the primary pulls them in - Strata's tier today)\n",
           tHost, fp / tHost / 1e6);
    printf("  COPYBACK  %8.3f ms  %7.1f GFLOP/s   (helper VRAM, then pushed across the card)\n", tCopy, fp / tCopy / 1e6);
    printf("  HIDDEN    %8.3f ms  %7.1f GFLOP/s   (epilogue writes the primary's VRAM directly - Hidden GEM)\n", tHidden,
           fp / tHidden / 1e6);
    if (o.cpu)
        printf("  CPU x%d   %8.3f ms  %7.1f GFLOP/s   (compute only: the pool leaves mapped rows the primary reads)\n",
               o.cpuThreads, cpu, fp / cpu / 1e6);
    printf("\nHIDDEN vs HOST: %.2fx", tHost / tHidden);
    if (o.cpu) printf("   HIDDEN vs CPU pool: %.2fx", cpu / tHidden);
    printf("\n");
    delete h;
    printf("%s\n", bad ? "FAIL" : "ALL OK");
    return bad;
}
