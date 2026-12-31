#include "src/core/topology.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double gbps(double bytes, double ns) { return bytes / ns; } // bytes/ns == GB/s

int main() {
    const auto& cpu = moksha::detect_cpu_features();
    const auto& opt = moksha::get_optimal_kernels();
    std::printf("CPU: %s\n", cpu.brand);
    std::printf("Kernel: %s\n", opt.backend_name);

    const uint32_t d = 2048;
    const uint32_t iters = 20000;
    std::vector<float> x(d, 0.1f), w(d, 1.0f), y(d, 0.0f);
    for (uint32_t i=0;i<d;i++) x[i] = (float)((i%17)-8) * 0.01f;

    // RMSNorm
    {
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.rmsnorm(y.data(), x.data(), w.data(), d, 1e-5f);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)d * 2 * sizeof(float); // read x + weight, write y
        std::printf("rmsnorm         d=%u  %.2f us  %.2f GB/s  bytes=%g\n", d, ns/1000.0, gbps(bytes,ns), bytes);
    }
    // RoPE
    {
        std::vector<float> qk(d, 0.01f);
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.rope_inplace(qk.data(), d/64, 64, 64, 128, 10000.0f, true);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)d * sizeof(float) * 2;
        std::printf("rope            d=%u  %.2f us  %.2f GB/s  bytes=%g\n", d, ns/1000.0, gbps(bytes,ns), bytes);
    }
    // quantize_q8_0
    {
        const uint32_t n = 4096;
        std::vector<float> src(n, 0.02f);
        std::vector<moksha::block_q8_0> out(n/32);
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.quantize_q8_0(src.data(), out.data(), n, nullptr);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)n*sizeof(float) + (double)(n/32)*sizeof(moksha::block_q8_0);
        std::printf("quantize_q8_0   n=%u  %.2f us  %.2f GB/s  bytes=%g\n", n, ns/1000.0, gbps(bytes,ns), bytes);
    }
    // quantize_q8_K
    {
        const uint32_t n = 4096;
        std::vector<float> src(n, 0.02f);
        std::vector<moksha::block_q8_K> out(n/256);
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.quantize_q8_K(src.data(), out.data(), n, nullptr, nullptr);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)n*sizeof(float) + (double)(n/256)*sizeof(moksha::block_q8_K);
        std::printf("quantize_q8_K   n=%u  %.2f us  %.2f GB/s  bytes=%g\n", n, ns/1000.0, gbps(bytes,ns), bytes);
    }
    // act_fused SWIGLU
    {
        const uint32_t n = 4096;
        std::vector<float> gate(n, 0.1f), up(n, 0.2f), outv(n, 0.0f);
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.act_fused(moksha::ActKind::SWIGLU, gate.data(), up.data(), outv.data(), n, 0.0f);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)n*sizeof(float)*3;
        std::printf("swiglu          n=%u  %.2f us  %.2f GB/s  bytes=%g\n", n, ns/1000.0, gbps(bytes,ns), bytes);
    }

    std::printf("\n(components: rmsnorm/rope/quantize/act. gemv covered by moksha-kernel-harness; model stages by moksha-perf-harness)\n");
    return 0;
}
