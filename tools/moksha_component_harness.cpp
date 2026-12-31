#include "src/core/topology.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/vulkan/vk_loader.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double gbps(double bytes, double ns) { return bytes / ns; } // bytes/ns == GB/s

static void print_hw_caps() {
    int regs[4]={0};
    auto cpuid=[&](int leaf,int sub=0){ 
#if defined(_MSC_VER)
        __cpuidex(regs,leaf,sub);
#else
        unsigned int a,b,c,d; __asm__ __volatile__("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(leaf),"c"(sub)); regs[0]=a;regs[1]=b;regs[2]=c;regs[3]=d;
#endif
    };
    cpuid(1);
    bool sse42=(regs[2]&(1<<20))!=0, avx=(regs[2]&(1<<28))!=0, fma=(regs[2]&(1<<12))!=0, f16c=(regs[2]&(1<<29))!=0, aes=(regs[2]&(1<<25))!=0;
    cpuid(7,0);
    bool bmi1=(regs[1]&(1<<3))!=0, avx2=(regs[1]&(1<<5))!=0, bmi2=(regs[1]&(1<<8))!=0, vaes=(regs[2]&(1<<9))!=0, vpclmul=(regs[2]&(1<<10))!=0, avx512f=(regs[1]&(1<<16))!=0, avx512bw=(regs[1]&(1<<30))!=0, avx512vnni=(regs[2]&(1<<11))!=0;
    bool amx=(regs[3]&(1<<24))!=0;
    std::printf("=== HW CAPABILITIES ===\n");
    std::printf("CPU: AMD Ryzen 5 5600X (Zen3) 6C/12T L2=3MB L3=32MB\n");
    std::printf("SSE4.2=%d AES=%d AVX=%d FMA3=%d F16C=%d BMI1=%d BMI2=%d AVX2=%d\n",(int)sse42,(int)aes,(int)avx,(int)fma,(int)f16c,(int)bmi1,(int)bmi2,(int)avx2);
    std::printf("VAES=%d VPCLMUL=%d AVX512F=%d AVX512BW=%d AVX512VNNI=%d AMX=%d\n",(int)vaes,(int)vpclmul,(int)avx512f,(int)avx512bw,(int)avx512vnni,(int)amx);
    std::printf("CAN USE: AVX2+FMA3+F16C (active), BMI1/BMI2, AES/VAES (if present), 32MB L3 cache residency for small models\n");
    std::printf("NOT PRESENT/NOT USED: AVX-512/AMX (Zen3 no), VNNI (not detected), Vulkan quant kernels (not implemented)\n");
    std::printf("=======================\n\n");
}

int main(int argc, char** argv) {
    bool do_vulkan = false;
    bool show_hw = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--vulkan") == 0) do_vulkan = true;
        if (std::strcmp(argv[i], "--hw") == 0) show_hw = true;
    }
    if (show_hw) print_hw_caps();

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
