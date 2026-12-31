#include "src/core/topology.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/vulkan/vk_loader.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double gbps(double bytes, double ns) { return bytes / ns; } // bytes/ns == GB/s

int main(int argc, char** argv) {
    bool do_vulkan = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--vulkan") == 0) do_vulkan = true;
    }

    const auto& cpu = moksha::detect_cpu_features();
    const auto& opt = moksha::get_optimal_kernels();
    std::printf("CPU: %s\n", cpu.brand);
    std::printf("Kernel: %s\n", opt.backend_name);

    const uint32_t d = 2048;
    const uint32_t iters = 20000;
    std::vector<float> x(d, 0.1f), w(d, 1.0f), y(d, 0.0f);
    for (uint32_t i=0;i<d;i++) x[i] = (float)((i%17)-8) * 0.01f;

    {
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.rmsnorm(y.data(), x.data(), w.data(), d, 1e-5f);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)d * 2 * sizeof(float);
        std::printf("rmsnorm         d=%u  %.2f us  %.2f GB/s  bytes=%g\n", d, ns/1000.0, gbps(bytes,ns), bytes);
    }
    {
        std::vector<float> qk(d, 0.01f);
        uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i=0;i<iters;i++) opt.rope_inplace(qk.data(), d/64, 64, 64, 128, 10000.0f, true);
        uint64_t t1 = moksha::pal::monotonic_ns();
        double ns = (double)(t1-t0)/iters;
        double bytes = (double)d * sizeof(float) * 2;
        std::printf("rope            d=%u  %.2f us  %.2f GB/s  bytes=%g\n", d, ns/1000.0, gbps(bytes,ns), bytes);
    }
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

    std::printf("\nVulkan probe (--vulkan to attempt init):\n");
    if (do_vulkan) {
        moksha::VulkanUmaContext vk{};
        // probe with no arena; pipeline may not be ready but we can report capability
        bool ok = moksha::init_vulkan_uma(&vk, nullptr, 0);
        std::printf("  init_vulkan_uma: %s\n", ok ? "YES" : "NO");
        std::printf("  available=%d unified=%d external_host_mem=%d pipeline_ready=%d\n",
            (int)vk.available, (int)vk.unified_memory, (int)vk.external_host_mem, (int)vk.pipeline_ready);
        if (vk.device_name[0]) std::printf("  device: %s\n", vk.device_name);
        if (!vk.pipeline_ready) {
            std::printf("  (no Vulkan compute pipeline ready; quantized Vulkan kernels not implemented in this tree)\n");
        }
        moksha::shutdown_vulkan_uma(&vk);
    } else {
        std::printf("  skipped (pass --vulkan)\n");
    }

    std::printf("\n(components: rmsnorm/rope/quantize/act/gemv. gemv covered by moksha-kernel-harness; model stages by moksha-perf-harness)\n");
    return 0;
}
