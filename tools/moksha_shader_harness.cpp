// ============================================================================
// moksha-shader-harness -- the harness that owns the verdict for Vulkan
// compute shaders (HARNESS_SPEC section 7, skill rules 1-10).
//
// Contract mapping (docs/HARNESS_SPEC.md):
//   - R7  case model : fixed-shape cases, fixed seed per case, declared
//                      tolerance, named references. Deterministic.
//   - R4  references : O0 = independent float64 accumulate (no shared code
//                      with either impl) > O1 = KernelTable F32 GEMV
//                      (gateA-verified). Both run; O0 owns the verdict.
//   - R8  timing     : GPU device timestamps (vkCmdWriteTimestamp via query
//                      pool -> kernel_ns, scaled by timestampPeriod) and
//                      host submit_sync_ns are reported SEPARATELY. Never
//                      CPU wall time alone.
//   - S7  Vulkan     : probe/init; buffer/upload; correctness vs CPU scalar;
//                      dispatch overhead measured explicitly (empty submit).
//   - Skill rule 6   : CPU vs GPU rounds are interleaved (A,B,A,B); medians,
//                      MAD, CV and the paired effect are printed.
//   - Skill rule 8   : efficiency printed against NAMED ceilings: 13.21
//                      TFLOP/s FP32 compute (2560 SP x 2 x 2.581 GHz) and
//                      384 GB/s GDDR6 memory. Name the bound.
//   - Skill rule 1-2 : the harness computes the verdict from its own
//                      comparisons; no perf number is reported for a case
//                      whose verify failed.
//   - J-DEVICE probe : one probe record line per case per impl:
//                      {name, stage, component, impl, case, bytes_in,
//                       bytes_out, calls, ns, checksum, aux}.
//
// Verdicts / exit codes (skill Rev 0.3): PASS=0, FAIL=1, BUILD/LOAD_FAIL=3,
// UNVERIFIED_REFERENCE=9 (cannot happen here unless references fail to run).
//
// Usage: moksha-shader-harness [verify|bench|all] [case-name|all]
//   all (default): verify first; bench runs only for cases that verified.
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define VK_SYM(name) reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(g_lib), name))
#else
#include <dlfcn.h>
#define VK_SYM(name) dlsym(g_lib, name)
#endif

// --- minimal Vulkan C ABI (verified against SDK 1.4.363.1; traps recorded in
// docs/COMPONENT_AUDIT.md 14.3: instance-dispatch lookups, props-struct
// padding, WriteDescriptorSet 3-pointer tail, "vk" prefix in symbol names) ---
#define VKST_DEVICE_QUEUE_CREATE_INFO  2u
#define VKST_DEVICE_CREATE_INFO        3u
#define VKST_SUBMIT_INFO               4u
#define VKST_MEMORY_ALLOCATE_INFO      5u
#define VKST_QUERY_POOL_CREATE_INFO   11u
#define VKST_BUFFER_CREATE_INFO       12u
#define VKST_SHADER_MODULE_CREATE_INFO 16u
#define VKST_PIPELINE_SHADER_STAGE    18u
#define VKST_COMPUTE_PIPELINE         29u
#define VKST_PIPELINE_LAYOUT          30u
#define VKST_DESC_SET_LAYOUT          32u
#define VKST_DESC_POOL                33u
#define VKST_DESC_SET_ALLOC           34u
#define VKST_WRITE_DESC_SET           35u
#define VKST_COMMAND_POOL             39u
#define VKST_COMMAND_BUFFER_ALLOC     40u
#define VKST_COMMAND_BUFFER_BEGIN     42u
#define VKST_MEMORY_BARRIER           46u

#define VKACC_SHADER_WRITE  0x00000040u
#define VKACC_HOST_READ     0x00002000u
#define VKACC_SHADER_READ   0x00000020u
// Pipeline stage bits (verified against the spec table; an earlier draft had
// BOTTOM_OF_PIPE=0x1000 (TRANSFER!) and HOST=0x40 (LATE_FRAGMENT_TESTS!) --
// the bogus barrier made amdvlk64 drop the BOTTOM_OF_PIPE timestamp write,
// which read back as t1=0 and a ~2^63-tick delta).
#define VKSTAGE_COMPUTE     0x00000800u
#define VKSTAGE_TRANSFER    0x00001000u
#define VKSTAGE_BOTTOM_OF_PIPE 0x00002000u
#define VKSTAGE_HOST        0x00004000u
#define VKSTAGE_TOP_OF_PIPE 0x00000001u

#define VKBUF_USAGE_STORAGE      0x20u
#define VKMEM_DEVICE_LOCAL       0x1u
#define VKMEM_HOST_VISIBLE       0x2u
#define VKMEM_HOST_COHERENT      0x4u

#define VK_QUERY_TYPE_TIMESTAMP  2u
#define VK_QUERY_RESULT_64_BIT   1u

using VkInstance = void*; using VkPhysicalDevice = void*; using VkDevice = void*;
using VkQueue = void*; using VkBuffer = void*; using VkDeviceMemory = void*;
using VkCommandPool = void*; using VkCommandBuffer = void*; using VkDescriptorPool = void*;
using VkDescriptorSet = void*; using VkPipeline = void*; using VkPipelineLayout = void*;
using VkDescriptorSetLayout = void*; using VkShaderModule = void*; using VkQueryPool = void*;
using VkResult = int32_t;

struct VkApplicationInfo {
    uint32_t sType; const void* pNext; const char* pApplicationName;
    uint32_t applicationVersion; const char* pEngineName;
    uint32_t engineVersion; uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkQueueFamilyProps {
    uint32_t queueFlags, queueCount, timestampValidBits;
    uint32_t minImgTransferGranularity[3];
};
// Full-prefix head + opaque tail: the driver writes ~728 bytes. A short struct
// smashes the stack (symptom: AV at vkDestroyInstance, long after the call).
struct VkPhysicalDevicePropsHead {
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t align_pad_[4];    // real struct aligns limits to 8 (VkDeviceSize
                              // members inside); without this pad every tail
                              // offset is shifted 4 bytes early (measured:
                              // timestampPeriod read garbage until padded).
    uint8_t opaque_tail[740]; // limits (504 B) + sparseProperties (20 B) + spare
};
struct VkMemoryType { uint32_t propertyFlags, heapIndex; };
struct VkMemoryHeap { uint64_t size; uint32_t flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};
struct VkDeviceQueueCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint32_t queueFamilyIndex, queueCount; const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};
struct VkBufferCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags; uint64_t size;
    uint32_t usage; uint32_t sharingMode; uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements { uint64_t size, alignment, memoryTypeBits; };
struct VkMemoryAllocateInfo { uint32_t sType; const void* pNext; uint64_t allocationSize; uint32_t memoryTypeIndex; };
struct VkShaderModuleCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint64_t codeSize; const uint32_t* pCode;
};
struct VkQueryPoolCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint32_t queryType, queryCount; uint32_t pipelineStatistics;
};
struct VkDescriptorBufferInfo { VkBuffer buffer; uint64_t offset, range; };
struct VkWriteDescriptorSet {
    uint32_t sType; const void* pNext; VkDescriptorSet dstSet;
    uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding, descriptorType, descriptorCount, stageFlags;
    const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPushConstantRange { uint32_t stageFlags, offset, size; };
struct VkPipelineLayoutCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags, stage;
    VkShaderModule module; const char* pName; const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
    VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize { uint32_t type, descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    uint32_t sType; const void* pNext; uint32_t flags;
    uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    uint32_t sType; const void* pNext; VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts;
};
struct VkCommandPoolCreateInfo { uint32_t sType; const void* pNext; uint32_t flags, queueFamilyIndex; };
struct VkCommandBufferAllocateInfo {
    uint32_t sType; const void* pNext; VkCommandPool commandPool;
    uint32_t level, commandBufferCount;
};
struct VkCommandBufferBeginInfo {
    uint32_t sType; const void* pNext; uint32_t flags; const void* pInheritanceInfo;
};
struct VkSubmitInfo {
    uint32_t sType; const void* pNext;
    uint32_t waitSemaphoreCount; const void* pWaitSemaphores;
    const uint32_t* pWaitDstStageMask;
    uint32_t commandBufferCount; VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const void* pSignalSemaphores;
};
struct VkMemoryBarrier {
    uint32_t sType; const void* pNext; uint32_t srcAccessMask, dstAccessMask;
};

// The SPIR-V module under test (baseline impl).
#include "../src/kernels/vulkan/vk_spirv_gemm.h"
#include "../src/kernels/vulkan/vk_spirv_gemm_tiled.h"

// CPU references, both self-contained (no moksha_lib):
//  O0 = independent float64 oracle (o0_gemm below).
//  O1 = plain F32 GEMV reference (o1_gemm below).
//
// WHY NO moksha_lib/KernelTable ANCHOR ANYMORE: the MinGW-built harness
// crashed inside amdvlk64.dll at *different* driver calls run-to-run
// (descriptor pool -> set layout -> teardown) while identical calls from the
// identically-built vk-gemm-check crashed nowhere. gdb confirmed the fault
// inside amdvlk64 called directly from main. Suspected MinGW/MSVC ABI
// interaction with the driver (user suggestion: "vulkan may require msvc
// compiling"); the tool is now MSVC-buildable to test that hypothesis, so
// the O1 anchor is a local reference loop instead of KernelTable.
// ============================================================================

static void* g_lib = nullptr;

static double now_sec() {
#if defined(_WIN32)
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    return double(c.QuadPart) / double(f.QuadPart);
#else
    return double(clock()) / double(CLOCKS_PER_SEC);
#endif
}

// ============================================================================
// Case model (R7): deterministic shapes with a per-case seed and tolerance.
// Shapes cover the decode GEMV regime, the prefill GEMM regime and odd
// non-divisible dims (R5 odd-shape requirement).
// ============================================================================
struct Case { const char* name; uint32_t M, N, K; int iters; double tol_rel; };
static const Case kCases[] = {
    { "decode_256x8x4096",   256,   8, 4096, 30, 1e-3 },
    { "prefill_512x64x4096", 512,  64, 4096, 20, 1e-3 },
    { "big_2048x512x4096",  2048, 512, 4096, 10, 1e-3 },
    { "odd_263x17x4099",     263,  17, 4099, 20, 1e-3 },
};
static constexpr int kNumCases = (int)(sizeof(kCases) / sizeof(kCases[0]));

// ============================================================================
// Device context
// ============================================================================
struct VkCtx {
    void* (*get_dproc)(void*, const char*) = nullptr;
    VkDevice dev = nullptr; VkQueue queue = nullptr; uint32_t qfam = 0;
    float timestamp_period_ns = 1.0f;

    void  (*GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    VkResult (*AllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void  (*FreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (*CreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void  (*DestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void  (*GetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (*BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, uint64_t) = nullptr;
    VkResult (*MapMemory)(VkDevice, VkDeviceMemory, uint64_t, uint64_t, uint32_t, void**) = nullptr;
    void  (*UnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    VkResult (*CreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*) = nullptr;
    void  (*DestroyQueryPool)(VkDevice, VkQueryPool, const void*) = nullptr;
    VkResult (*ResetQueryPool)(VkDevice, VkQueryPool, uint32_t, uint32_t) = nullptr;
    VkResult (*GetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, uint64_t, void*, uint64_t, uint32_t) = nullptr;
    VkResult (*CreateShaderModule)(VkDevice, const void*, const void*, VkShaderModule*) = nullptr;
    VkResult (*CreateDescriptorSetLayout)(VkDevice, const void*, const void*, VkDescriptorSetLayout*) = nullptr;
    VkResult (*CreatePipelineLayout)(VkDevice, const void*, const void*, VkPipelineLayout*) = nullptr;
    VkResult (*CreateComputePipelines)(VkDevice, void*, uint32_t, const void*, const void*, VkPipeline*) = nullptr;
    VkResult (*CreateDescriptorPool)(VkDevice, const void*, const void*, VkDescriptorPool*) = nullptr;
    VkResult (*AllocateDescriptorSets)(VkDevice, const void*, VkDescriptorSet*) = nullptr;
    void  (*UpdateDescriptorSets)(VkDevice, uint32_t, const void*, uint32_t, const void*) = nullptr;
    VkResult (*CreateCommandPool)(VkDevice, const void*, const void*, VkCommandPool*) = nullptr;
    VkResult (*AllocateCommandBuffers)(VkDevice, const void*, VkCommandBuffer*) = nullptr;
    VkResult (*BeginCommandBuffer)(VkCommandBuffer, const void*) = nullptr;
    VkResult (*EndCommandBuffer)(VkCommandBuffer) = nullptr;
    VkResult (*QueueSubmit)(VkQueue, uint32_t, const void*, void*) = nullptr;
    VkResult (*QueueWaitIdle)(VkQueue) = nullptr;
    void  (*CmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
    void  (*CmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void  (*CmdPushConstants)(VkCommandBuffer, VkPipelineLayout, uint32_t, uint32_t, uint32_t, const void*) = nullptr;
    void  (*CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void  (*CmdPipelineBarrier)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t, const void*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    void  (*CmdWriteTimestamp)(VkCommandBuffer, uint32_t, VkQueryPool, uint32_t) = nullptr;
    void  (*CmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) = nullptr;
    void  (*DestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    void  (*DestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    void  (*DestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    void  (*DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    void  (*DestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    void  (*DestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    void  (*DestroyDevice)(VkDevice, const void*) = nullptr;

    bool resolve(void* (*g)(void*, const char*), VkDevice d, float ts_period) {
        get_dproc = g; dev = d; timestamp_period_ns = ts_period;
#define R(fld) fld = reinterpret_cast<decltype(fld)>(g(d, "vk" #fld))
        R(GetDeviceQueue); R(AllocateMemory); R(FreeMemory); R(CreateBuffer);
        R(DestroyBuffer); R(GetBufferMemoryRequirements); R(BindBufferMemory);
        R(MapMemory); R(UnmapMemory);
        R(CreateQueryPool); R(DestroyQueryPool); R(ResetQueryPool); R(GetQueryPoolResults);
        R(CreateShaderModule); R(CreateDescriptorSetLayout); R(CreatePipelineLayout);
        R(CreateComputePipelines); R(CreateDescriptorPool); R(AllocateDescriptorSets);
        R(UpdateDescriptorSets); R(CreateCommandPool); R(AllocateCommandBuffers);
        R(BeginCommandBuffer); R(EndCommandBuffer); R(QueueSubmit); R(QueueWaitIdle);
        R(CmdBindPipeline); R(CmdBindDescriptorSets); R(CmdPushConstants);
        R(CmdDispatch); R(CmdPipelineBarrier); R(CmdWriteTimestamp); R(CmdResetQueryPool);
        // Traps recorded live: a NULL CmdWriteTimestamp silently no-ops?? No --
        // validate it: if any timestamp fn is NULL the driver thunk table is
        // missing the entry (RADV/AMDVLK expose vkCmd* as trampolines).
        if (!CmdWriteTimestamp || !CmdResetQueryPool) {
            std::printf("  [resolve] CmdWriteTimestamp=%p CmdResetQueryPool=%p  <-- NULL!\n",
                        (void*)CmdWriteTimestamp, (void*)CmdResetQueryPool);
        }
        R(DestroyCommandPool); R(DestroyDescriptorPool); R(DestroyPipeline);
        R(DestroyPipelineLayout); R(DestroyDescriptorSetLayout); R(DestroyShaderModule);
        R(DestroyDevice);
#undef R
        return GetDeviceQueue && AllocateMemory && CreateBuffer && MapMemory &&
               CreateQueryPool && GetQueryPoolResults && CreateShaderModule &&
               CreateComputePipelines && QueueSubmit && QueueWaitIdle &&
               CmdDispatch && CmdWriteTimestamp;
    }

    bool make_buffer(uint64_t bytes, uint32_t usage, uint32_t want_props,
                     const VkPhysicalDeviceMemoryProperties& mp,
                     VkBuffer* out_buf, VkDeviceMemory* out_mem) {
        VkBufferCreateInfo bci{VKST_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage, 0, 0, nullptr};
        if (CreateBuffer(dev, &bci, nullptr, out_buf) != 0) return false;
        VkMemoryRequirements reqs{};
        GetBufferMemoryRequirements(dev, *out_buf, &reqs);
        uint32_t mt = 0xFFFFFFFFu;
        for (uint32_t t = 0; t < mp.memoryTypeCount && t < 32; ++t) {
            if (((reqs.memoryTypeBits >> t) & 1u) &&
                (mp.memoryTypes[t].propertyFlags & want_props) == want_props) { mt = t; break; }
        }
        if (mt == 0xFFFFFFFFu) return false;
        VkMemoryAllocateInfo mai{VKST_MEMORY_ALLOCATE_INFO, nullptr, reqs.size, mt};
        if (AllocateMemory(dev, &mai, nullptr, out_mem) != 0) return false;
        return BindBufferMemory(dev, *out_buf, *out_mem, 0) == 0;
    }
};

// J-DEVICE probe record (one line, machine-greppable).
struct ProbeRec {
    const char* component; const char* impl; const char* kase;
    uint64_t bytes_in, bytes_out, calls, ns; uint32_t checksum; const char* aux;
};
static void emit_probe(const ProbeRec& p) {
    std::printf("PROBE {\"jtag\":\"J-DEVICE\",\"component\":\"%s\",\"impl\":\"%s\","
                "\"case\":\"%s\",\"bytes_in\":%llu,\"bytes_out\":%llu,"
                "\"calls\":%llu,\"ns\":%llu,\"checksum\":%u,\"aux\":\"%s\"}\n",
                p.component, p.impl, p.kase,
                (unsigned long long)p.bytes_in, (unsigned long long)p.bytes_out,
                (unsigned long long)p.calls, (unsigned long long)p.ns,
                p.checksum, p.aux);
}

// O0 independent reference (rule 4): float64 accumulate, no shared code with
// either the SPIR-V shader or the KernelTable GEMV.
static void o0_gemm(const float* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t m = 0; m < M; ++m) {
            const float* wr = w + (size_t)m * K;
            const float* xr = x + (size_t)n * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += double(wr[k]) * double(xr[k]);
            y[(size_t)n * M + m] = (float)acc;
        }
    }
}

// O1 reference: plain F32 GEMV loop (self-contained replacement for the
// KernelTable anchor; verified against O0 in every verify run).
static void o1_gemm(const float* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t m = 0; m < M; ++m) {
            const float* wr = w + (size_t)m * K;
            const float* xr = x + (size_t)n * K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += wr[k] * xr[k];
            y[(size_t)n * M + m] = acc;
        }
    }
}

static double stats_median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static double stats_mad(std::vector<double>& v, double med) {
    std::vector<double> a; a.reserve(v.size());
    for (double d : v) a.push_back(std::fabs(d - med));
    std::sort(a.begin(), a.end());
    return a[a.size() / 2];
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* mode = (argc > 1) ? argv[1] : "all";
    const char* want_case = (argc > 2) ? argv[2] : "all";
    const bool do_verify = (std::strcmp(mode, "verify") == 0 || std::strcmp(mode, "all") == 0);
    const bool do_bench  = (std::strcmp(mode, "bench")  == 0 || std::strcmp(mode, "all") == 0);

    std::printf("moksha-shader-harness (HARNESS_SPEC S7) -- impl=%s\n\n",
                (argc > 3 && std::strcmp(argv[3], "tiled") == 0) ? "tiled" : "baseline");
    // impl selection: argv[3] == "tiled" runs the tiled candidate
    // (kMokshaSpirvGemmTiled, 1 inv = 4 W-rows x 1 token) instead of the
    // baseline kMokshaSpirvUmaGemm, for the A/B the audit backlog asked for.
    const bool use_tiled = (argc > 3 && std::strcmp(argv[3], "tiled") == 0);
    if (!do_verify && !do_bench) { std::printf("usage: %s [verify|bench|all] [case|all]\n", argv[0]); return 3; }

    // ---- loader + instance + compute-only device (S7 probe/init) -------------
#if defined(_WIN32)
    g_lib = reinterpret_cast<void*>(LoadLibraryA("vulkan-1.dll"));
#else
    g_lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) g_lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!g_lib) { std::printf("[FAIL] Vulkan loader not found\n"); return 3; }
    auto get_iproc = reinterpret_cast<void* (*)(VkInstance, const char*)>(VK_SYM("vkGetInstanceProcAddr"));
    if (!get_iproc) { std::printf("[FAIL] vkGetInstanceProcAddr missing\n"); return 3; }

    auto create_instance = reinterpret_cast<VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(
        get_iproc(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{0, nullptr, "moksha-shader-harness", 0, nullptr, 0, (1u << 22) | (3u << 12)};
    VkInstanceCreateInfo ici{1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = nullptr;
    if (!create_instance || create_instance(&ici, nullptr, &inst) != 0) { std::printf("[FAIL] instance\n"); return 3; }

    // Instance-dispatch functions (null through a null instance -- live trap).
    auto enum_devs = reinterpret_cast<VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*)>(
        get_iproc(inst, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDevicePropsHead*)>(
        get_iproc(inst, "vkGetPhysicalDeviceProperties"));
    auto get_qfam = reinterpret_cast<void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProps*)>(
        get_iproc(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto get_mem_props = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)>(
        get_iproc(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto create_device = reinterpret_cast<VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)>(
        get_iproc(inst, "vkCreateDevice"));
    auto get_dproc = reinterpret_cast<void* (*)(VkDevice, const char*)>(
        get_iproc(inst, "vkGetDeviceProcAddr"));
    auto destroy_instance = reinterpret_cast<void (*)(VkInstance, const void*)>(
        get_iproc(nullptr, "vkDestroyInstance"));

    uint32_t ndev = 0;
    if (!enum_devs || enum_devs(inst, &ndev, nullptr) != 0 || ndev == 0) { std::printf("[FAIL] no devices\n"); return 3; }
    if (ndev > 8) ndev = 8;
    VkPhysicalDevice devs[8]{};
    enum_devs(inst, &ndev, devs);

    // COMPUTE-only queue family first (async compute engines, not the 3D units).
    VkPhysicalDevice phys = nullptr; VkPhysicalDevicePropsHead props{};
    uint32_t comp_qf = 0xFFFFFFFFu; uint32_t ts_valid_bits = 0;
    for (int pass = 0; pass < 2 && !phys; ++pass) {
        for (uint32_t i = 0; i < ndev && !phys; ++i) {
            get_props(devs[i], &props);
            uint32_t qn = 0; get_qfam(devs[i], &qn, nullptr);
            if (qn == 0) continue;
            if (qn > 16) qn = 16;
            VkQueueFamilyProps qp[16]{};
            get_qfam(devs[i], &qn, qp);
            for (uint32_t q = 0; q < qn; ++q) {
                const bool compute  = (qp[q].queueFlags & 0x02u) && qp[q].queueCount;
                const bool graphics = (qp[q].queueFlags & 0x01u);
                if (compute && (pass == 1 || !graphics)) {
                    phys = devs[i]; comp_qf = q;
                    ts_valid_bits = qp[q].timestampValidBits; break;
                }
            }
        }
    }
    if (!phys) { std::printf("[FAIL] no compute device\n"); return 3; }
    std::printf("device: %s (api %u.%u.%u, compute-only family %u, timestampValidBits %u)\n",
                props.deviceName, props.apiVersion >> 22, (props.apiVersion >> 12) & 0xFFFu,
                props.apiVersion & 0xFFFu, comp_qf, ts_valid_bits);
    // timestampPeriod: the ABI probe (compiled against the real header) put
    // it at props offset 720 (limits offset 424 + prefix 296). Two earlier
    // guesses (332, 664) and a heuristic float-scan (15.9961 -- some other
    // field) were wrong; the probe is measured, not inferred.
    float ts_period = 0.0f;
    {
        const float f = *reinterpret_cast<const float*>(
            reinterpret_cast<const uint8_t*>(&props) + 720);
        if (f > 1e-3f && f < 1e4f) ts_period = f;
    }
    std::printf("timestampPeriod: %.4f ns/tick (device timestamps)\n", ts_period);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VKST_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, comp_qf, 1, &prio};
    VkDeviceCreateInfo dci{VKST_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    VkDevice raw = nullptr;
    if (!create_device || create_device(phys, &dci, nullptr, &raw) != 0) { std::printf("[FAIL] device\n"); return 3; }

    VkCtx vk;
    if (!vk.resolve(get_dproc, raw, ts_period)) { std::printf("[FAIL] device fns\n"); return 3; }
    vk.GetDeviceQueue(vk.dev, comp_qf, 0, &vk.queue);

    VkPhysicalDeviceMemoryProperties mp{};
    get_mem_props(phys, &mp);
    bool rebar = false;
    for (uint32_t t = 0; t < mp.memoryTypeCount && t < 32; ++t) {
        const uint32_t f = mp.memoryTypes[t].propertyFlags;
        if ((f & VKMEM_DEVICE_LOCAL) && (f & VKMEM_HOST_VISIBLE) && (f & VKMEM_HOST_COHERENT)) {
            rebar = true;
        }
    }
    std::printf("memory: SAM/ReBAR %s\n\n", rebar ? "YES (zero-copy path)" : "no (staging path)");

    // ---- per-case resources ---------------------------------------------------
    int fails = 0, benches = 0;
    constexpr double kPeakTflops = 13.21;  // 2560 SP x 2 x 2.581 GHz (named ceiling)
    constexpr double kMemGBps   = 384.0;   // GDDR6 192-bit (named ceiling)

    for (int ci = 0; ci < kNumCases; ++ci) {
        const Case& C = kCases[ci];
        if (std::strcmp(want_case, "all") != 0 && std::strcmp(want_case, C.name) != 0) continue;

        const uint64_t w_bytes = (uint64_t)C.M * C.K * 4;
        const uint64_t x_bytes = (uint64_t)C.N * C.K * 4;
        const uint64_t y_bytes = (uint64_t)C.N * C.M * 4;
        const double gflop = 2.0 * double(C.M) * double(C.N) * double(C.K) * 1e-9;
        const double traffic_gb = double(w_bytes + x_bytes + y_bytes) / 1e9;

        VkBuffer bw = nullptr, bx = nullptr, by = nullptr;
        VkDeviceMemory mw_ = nullptr, mx_ = nullptr, my_ = nullptr;
        bool ok = true;
        if (rebar) {
            const uint32_t rp = VKMEM_DEVICE_LOCAL | VKMEM_HOST_VISIBLE | VKMEM_HOST_COHERENT;
            ok = ok && vk.make_buffer(w_bytes, VKBUF_USAGE_STORAGE, rp, mp, &bw, &mw_);
            ok = ok && vk.make_buffer(x_bytes, VKBUF_USAGE_STORAGE, rp, mp, &bx, &mx_);
            ok = ok && vk.make_buffer(y_bytes, VKBUF_USAGE_STORAGE, rp, mp, &by, &my_);
        } else {
            ok = ok && vk.make_buffer(w_bytes, VKBUF_USAGE_STORAGE, VKMEM_DEVICE_LOCAL, mp, &bw, &mw_);
            ok = ok && vk.make_buffer(x_bytes, VKBUF_USAGE_STORAGE, VKMEM_DEVICE_LOCAL, mp, &bx, &mx_);
            ok = ok && vk.make_buffer(y_bytes, VKBUF_USAGE_STORAGE, VKMEM_DEVICE_LOCAL, mp, &by, &my_);
        }
        if (!ok) { std::printf("[%s] FAIL alloc\n", C.name); ++fails; continue; }
        std::printf("[%s] alloc ok (%.1f MiB W)\n", C.name, w_bytes / 1048576.0);

        void* mw = nullptr; void* mx = nullptr; void* my = nullptr;
        if (vk.MapMemory(vk.dev, mw_, 0, w_bytes, 0, &mw) != 0 ||
            vk.MapMemory(vk.dev, mx_, 0, x_bytes, 0, &mx) != 0 ||
            vk.MapMemory(vk.dev, my_, 0, y_bytes, 0, &my) != 0) {
            std::printf("[%s] FAIL map\n", C.name); ++fails; continue;
        }
        std::printf("[%s] map ok\n", C.name);
        auto* W = static_cast<float*>(mw);
        auto* X = static_cast<float*>(mx);
        auto* Y = static_cast<float*>(my);

        // Deterministic inputs (R7): seed is fixed per case, W [-0.5,0.5], X [-1,1].
        std::mt19937 rng(1234567u + uint32_t(ci) * 7919u);
        std::uniform_real_distribution<float> uw(-0.5f, 0.5f), ux(-1.0f, 1.0f);
        {
            std::vector<float> wtmp((size_t)C.M * C.K), xtmp((size_t)C.N * C.K);
            for (size_t i = 0; i < wtmp.size(); ++i) wtmp[i] = uw(rng);
            for (size_t i = 0; i < xtmp.size(); ++i) xtmp[i] = ux(rng);
            std::memcpy(mw, wtmp.data(), w_bytes);
            std::memcpy(mx, xtmp.data(), x_bytes);
        }
        std::printf("[%s] data filled\n", C.name);

        // ---- pipeline (S7 buffer/upload) -----------------------------------
        VkShaderModuleCreateInfo smci{VKST_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      use_tiled ? sizeof(moksha::kMokshaSpirvGemmTiled)
                                                : sizeof(moksha::kMokshaSpirvUmaGemm),
                                      use_tiled ? moksha::kMokshaSpirvGemmTiled
                                                : moksha::kMokshaSpirvUmaGemm};
        VkShaderModule sm = nullptr;
        const bool create_sm = true; // bisect switch: SM create ON (null module
                                     // in CreateComputePipelines also faults --
                                     // confirmed by the bisect-off run)
        if (create_sm && vk.CreateShaderModule(vk.dev, &smci, nullptr, &sm) != 0) {
            std::printf("[%s] FAIL shader module\n", C.name); ++fails; continue;
        }
        std::printf("[%s] shader module ok (%d)\n", C.name, (int)create_sm);
        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t b = 0; b < 3; ++b) bindings[b] = {b, 7u, 1, 0x20u, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VKST_DESC_SET_LAYOUT, nullptr, 0, 3, bindings};
        VkDescriptorSetLayout dsl = nullptr;
        VkPushConstantRange pcr{0x20u, 0, 12};
        VkPipelineLayoutCreateInfo plci{VKST_PIPELINE_LAYOUT, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout pl = nullptr;
        VkDescriptorPoolSize psz{7u, 3};
        VkDescriptorPoolCreateInfo dpci{VKST_DESC_POOL, nullptr, 0, 1, 1, &psz};
        VkDescriptorPool dp = nullptr;
        // NOTE: dsai is declared AFTER the pool is created below -- the
        // aggregate initializer copies dp's value; declaring it earlier baked
        // a NULL pool into dsai.descriptorPool and vkAllocateDescriptorSets
        // faulted in amdvlk64 (the crash this harness chased for a session).
        // Ordered creation: shader module FIRST, then the pipeline that
        // consumes it. (An earlier draft built VkComputePipelineCreateInfo
        // with `stage.module = sm` before sm existed -- null module inside
        // the create info.)
        if (vk.CreateDescriptorSetLayout(vk.dev, &dslci, nullptr, &dsl) != 0) {
            std::printf("[%s] FAIL DSL\n", C.name); ++fails; continue;
        }
        std::printf("[%s] A-dsl\n", C.name); std::fflush(stdout);
        if (vk.CreatePipelineLayout(vk.dev, &plci, nullptr, &pl) != 0) {
            std::printf("[%s] FAIL PL\n", C.name); ++fails; continue;
        }
        std::printf("[%s] B-pl\n", C.name); std::fflush(stdout);
        // Proven creation order (matches the working vk-gemm-check): DSL -> PL
        // -> pipeline -> descriptor pool -> descriptor set. Creating the pool
        // before the pipeline faulted inside vkCreateDescriptorPool here.
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VKST_COMPUTE_PIPELINE;
        cpci.stage.sType = VKST_PIPELINE_SHADER_STAGE;
        cpci.stage.stage = 0x20u; cpci.stage.module = sm; cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe = nullptr;
        std::printf("[%s] C-cp (module=%p)\n", C.name, (void*)sm); std::fflush(stdout);
        if (vk.CreateComputePipelines(vk.dev, nullptr, 1, &cpci, nullptr, &pipe) != 0) {
            std::printf("[%s] FAIL compute pipeline\n", C.name); ++fails; continue;
        }
        std::printf("[%s] D-pipe\n", C.name); std::fflush(stdout);
        if (vk.CreateDescriptorPool(vk.dev, &dpci, nullptr, &dp) != 0) {
            std::printf("[%s] FAIL DP\n", C.name); ++fails; continue;
        }
        std::printf("[%s] E-dp\n", C.name); std::fflush(stdout);
        // AFTER pool creation (see NOTE above).
        VkDescriptorSetAllocateInfo dsai{VKST_DESC_SET_ALLOC, nullptr, dp, 1, &dsl};
        VkDescriptorSet dset = nullptr;
        if (vk.AllocateDescriptorSets(vk.dev, &dsai, &dset) != 0) {
            std::printf("[%s] FAIL DS\n", C.name); ++fails; continue;
        }
        std::printf("[%s] F-ds\n", C.name); std::fflush(stdout);
        VkDescriptorBufferInfo binfo[3]{{bw, 0, w_bytes}, {bx, 0, x_bytes}, {by, 0, y_bytes}};
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t b = 0; b < 3; ++b) {
            writes[b].sType = VKST_WRITE_DESC_SET; writes[b].dstSet = dset;
            writes[b].dstBinding = b; writes[b].descriptorCount = 1;
            writes[b].descriptorType = 7u; writes[b].pBufferInfo = &binfo[b];
        }
        vk.UpdateDescriptorSets(vk.dev, 3, writes, 0, nullptr);
        std::printf("[%s] G-uds\n", C.name); std::fflush(stdout);

        VkCommandPoolCreateInfo cpci2{VKST_COMMAND_POOL, nullptr, 0, comp_qf};
        VkCommandPool cp = nullptr;
        if (vk.CreateCommandPool(vk.dev, &cpci2, nullptr, &cp) != 0) {
            std::printf("[%s] FAIL cmdpool\n", C.name); ++fails; continue;
        }
        // AFTER pool creation (same trap as dsai/dp above).
        VkCommandBufferAllocateInfo cbai{VKST_COMMAND_BUFFER_ALLOC, nullptr, cp, 0, 1};
        VkCommandBuffer cb = nullptr;
        if (vk.AllocateCommandBuffers(vk.dev, &cbai, &cb) != 0) {
            std::printf("[%s] FAIL cmd\n", C.name); ++fails; continue;
        }
        std::printf("[%s] H-cmd\n", C.name); std::fflush(stdout);

        // Timestamp query pool: 2 queries per verify + 2 per bench round
        // (with warmups at slot 0) + 2 for the empty-submit control.
        VkQueryPoolCreateInfo qpci{VKST_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                   VK_QUERY_TYPE_TIMESTAMP, 2u * uint32_t(C.iters) + 6u, 0};
        VkQueryPool qp = nullptr;
        if (vk.CreateQueryPool(vk.dev, &qpci, nullptr, &qp) != 0) {
            std::printf("[%s] FAIL query pool\n", C.name); ++fails; continue;
        }

        // baseline: 1 output per invocation -> ceil(M*N/64) groups.
        // tiled   : 1 invocation = 4 W-rows x 1 token -> N * ceil(M/4).
        const uint32_t mb_tiled     = (C.M + 3u) / 4u;
        const uint32_t groups_tiled = ((C.N * mb_tiled) + 63u) / 64u;
        const uint32_t groups = use_tiled ? groups_tiled : ((C.M * C.N + 63u) / 64u);
        const uint32_t pc[3] = {C.M, C.N, C.K};

        // One GPU round: [reset] [ts0] dispatch [barrier] [ts1]; host reads Y.
        auto run_gpu = [&](uint32_t qidx) -> bool {
            VkCommandBufferBeginInfo bi{VKST_COMMAND_BUFFER_BEGIN, nullptr, 0x1u, nullptr};
            if (vk.BeginCommandBuffer(cb, &bi) != 0) return false;
            vk.CmdResetQueryPool(cb, qp, qidx, 2u);
            // Execution dependency after the reset: query ops are not plain
            // memory and program order alone guarantees nothing between CB
            // commands. Without this, ts0/ts1 could be written before the
            // reset completes (slot zeroing races the writes).
            VkMemoryBarrier mb_r{VKST_MEMORY_BARRIER, nullptr, 0u, 0u};
            vk.CmdPipelineBarrier(cb, 0x10000u /*ALL_COMMANDS*/, 0x10000u, 0,
                                  1, &mb_r, 0, nullptr, 0, nullptr);
            vk.CmdWriteTimestamp(cb, VKSTAGE_TOP_OF_PIPE, qp, qidx);
            vk.CmdBindPipeline(cb, 1, pipe);
            vk.CmdBindDescriptorSets(cb, 1, pl, 0, 1, &dset, 0, nullptr);
            vk.CmdPushConstants(cb, pl, 0x20u, 0, 12, pc);
            vk.CmdDispatch(cb, groups, 1, 1);
            // EXECUTION DEPENDENCY dispatch -> ts1 (the 0.031 ms lie): without
            // a barrier the BOTTOM_OF_PIPE timestamp write has no dependency
            // on the dispatch and the driver may execute it in parallel,
            // so the delta degenerates to queue latency (observed: prefill
            // bench "0.031 ms" while the same kernel's verify measured
            // 16.579 ms). BOTTOM_OF_PIPE as dst = all prior work completes
            // first; ts1 written after that point is the true kernel time.
            VkMemoryBarrier mb_e{VKST_MEMORY_BARRIER, nullptr, VKACC_SHADER_WRITE, VKACC_SHADER_READ};
            vk.CmdPipelineBarrier(cb, VKSTAGE_COMPUTE, VKSTAGE_BOTTOM_OF_PIPE, 0,
                                  1, &mb_e, 0, nullptr, 0, nullptr);
            vk.CmdWriteTimestamp(cb, VKSTAGE_BOTTOM_OF_PIPE, qp, qidx + 1u);
            // Host-readback visibility (Y in mapped VRAM -> HOST).
            VkMemoryBarrier mb{VKST_MEMORY_BARRIER, nullptr, VKACC_SHADER_WRITE, VKACC_HOST_READ};
            vk.CmdPipelineBarrier(cb, VKSTAGE_COMPUTE, VKSTAGE_HOST, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vk.EndCommandBuffer(cb);
            VkSubmitInfo si{VKST_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
            return vk.QueueSubmit(vk.queue, 1, &si, nullptr) == 0 && vk.QueueWaitIdle(vk.queue) == 0;
        };
        auto read_ts = [&](uint32_t qidx) -> double { // returns device ms
            // VK_QUERY_RESULT_64_BIT (1) | VK_QUERY_RESULT_WAIT_BIT (2):
            // without WAIT the driver may return UNAVAILABLE slots as
            // undefined words. (An earlier draft passed 0x40, which is not a
            // valid query-result flag at all.) Timestamps above
            // timestampValidBits are also undefined (spec) -- mask to the
            // family's valid width regardless.
            // STRIDE TRAP (this was the whole "t1=0" mystery): with
            // 64_BIT|WITH_AVAILABILITY each query occupies 16 bytes and the
            // driver writes query i at i*stride. Passing stride = the whole
            // buffer size put query 1's write OUTSIDE the buffer (offset 32
            // in a 32-byte buffer) -- it was never written and we read our
            // own zeros. Stride must be bytes-per-query, not buffer size.
            uint64_t t[4] = {0, 0, 0, 0};
            if (vk.GetQueryPoolResults(vk.dev, qp, qidx, 2, sizeof(t), t,
                                       2u * sizeof(uint64_t), 0x1u | 0x2u | 0x4u) != 0) return -1.0;
            static const bool ts_dbg = std::getenv("MOKSHA_TS_DEBUG") != nullptr;
            if (ts_dbg) {
                std::printf("      [ts-raw] t0=%llu a0=%llu t1=%llu a1=%llu period=%.4f valid=%u\n",
                            (unsigned long long)t[0], (unsigned long long)t[1],
                            (unsigned long long)t[2], (unsigned long long)t[3],
                            ts_period, ts_valid_bits);
            }
            const uint64_t mask = (ts_valid_bits >= 64 || ts_valid_bits == 0)
                                  ? ~0ULL : ((1ULL << ts_valid_bits) - 1ULL);
            const uint64_t d = (t[2] & mask) - (t[0] & mask);
            return double(d) * double(ts_period) / 1e6;
        };

        // ---- VERIFY (skill rules 2/4/5): O0 owns the verdict ----------------
        double rel = -1.0;
        if (do_verify) {
            std::printf("[%s] submitting dispatch\n", C.name); std::fflush(stdout);
            if (!run_gpu(0)) { std::printf("[%s] FAIL dispatch\n", C.name); ++fails; continue; }
            std::printf("[%s] dispatch done, reading ts\n", C.name); std::fflush(stdout);
            const double dev_ms = read_ts(0);
            std::printf("[%s] ts=%.3f ms\n", C.name, dev_ms); std::fflush(stdout);

            std::vector<float> y_o0(size_t(C.N) * C.M);
            o0_gemm(W, X, y_o0.data(), C.M, C.N, C.K);          // O0 (verdict)
            std::vector<float> W_cpu(W, W + (size_t)C.M * C.K); // heap: never read the BAR
            std::vector<float> X_cpu(X, X + (size_t)C.N * C.K);
            std::vector<float> y_o1(size_t(C.N) * C.M);
            o1_gemm(W_cpu.data(), X_cpu.data(), y_o1.data(), C.M, C.N, C.K);

            double m0 = 0, r0 = 0, m1 = 0;
            for (size_t i = 0; i < y_o0.size(); ++i) {
                m0 = std::max(m0, std::fabs(double(Y[i]) - double(y_o0[i])));
                r0 = std::max(r0, std::fabs(double(y_o0[i])));
                m1 = std::max(m1, std::fabs(double(y_o1[i]) - double(y_o0[i])));
            }
            const double rel0 = r0 > 0 ? m0 / r0 : m0;
            const double rel1 = r0 > 0 ? m1 / r0 : m1;
            const bool pass = rel0 < C.tol_rel;
            if (!pass) ++fails;
            const uint32_t csum = [&]{ uint32_t h = 2166136261u;
                for (float v : y_o0) { h ^= 0u; h = h * 16777619u;
                    uint32_t b; std::memcpy(&b, &v, 4); h ^= b; h = h * 16777619u; }
                return h; }();
            std::printf("[%s] verify: O0 max=%.3e rel=%.2e (tol %.0e) -> %s | O1-vs-O0 rel=%.2e | dev %.3f ms\n",
                        C.name, m0, rel0, C.tol_rel, pass ? "PASS" : "FAIL", rel1, dev_ms);
            emit_probe({"vk_spirv_gemm.h", use_tiled ? "tiled" : "baseline", C.name,
                        w_bytes + x_bytes, y_bytes, 1,
                        (uint64_t)(dev_ms * 1e6), csum, pass ? "verify_pass" : "verify_fail"});
            rel = rel0;
        }

        // ---- BENCH (rule 3/6/7/8): interleaved, only if verified ------------
        if (do_bench && (rel >= 0.0 && rel < C.tol_rel)) {
            std::vector<float> W_cpu(W, W + (size_t)C.M * C.K);
            std::vector<float> X_cpu(X, X + (size_t)C.N * C.K);
            std::vector<float> y_o1(size_t(C.N) * C.M);

            // Dispatch-overhead control (S7): empty command buffer round trip,
            // measured on BOTH clocks (device ts + host now_sec) so the
            // device/host split stays comparable across all three rows.
            double ovh_ms = 0.0, ovh_host = 0.0;
            {
                VkCommandBufferBeginInfo bi{VKST_COMMAND_BUFFER_BEGIN, nullptr, 0x1u, nullptr};
                const uint32_t qe = 2u * uint32_t(C.iters) + 4u;
                vk.BeginCommandBuffer(cb, &bi);
                vk.CmdResetQueryPool(cb, qp, qe, 2u);
                vk.CmdWriteTimestamp(cb, VKSTAGE_TOP_OF_PIPE, qp, qe);
                vk.CmdWriteTimestamp(cb, VKSTAGE_BOTTOM_OF_PIPE, qp, qe + 1u);
                vk.EndCommandBuffer(cb);
                VkSubmitInfo si{VKST_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
                const double e0 = now_sec();
                vk.QueueSubmit(vk.queue, 1, &si, nullptr); vk.QueueWaitIdle(vk.queue);
                const double e1 = now_sec();
                ovh_ms = read_ts(qe);
                ovh_host = e1 - e0;
            }

            for (int i = 0; i < 3; ++i) run_gpu(0); // warmup (excluded, rule 6)
            std::vector<double> gpu_dev, gpu_host, cpu_t;
            for (int i = 0; i < C.iters; ++i) {
                const uint32_t q = 4u + 2u * uint32_t(i); // pool holds 2*iters+4
                const double c0 = now_sec(); // A: CPU round
                o1_gemm(W_cpu.data(), X_cpu.data(), y_o1.data(), C.M, C.N, C.K);
                const double c1 = now_sec();
                cpu_t.push_back(c1 - c0);

                const double h0 = now_sec(); // B: GPU round (submit+wait)
                run_gpu(q);
                const double h1 = now_sec();
                gpu_host.push_back(h1 - h0);
                gpu_dev.push_back(read_ts(q));
            }
            const double gd = stats_median(gpu_dev), gh = stats_median(gpu_host);
            const double ct = stats_median(cpu_t);
            const double gd_mad = stats_mad(gpu_dev, gd), gh_mad = stats_mad(gpu_host, gh);
            const double ct_mad = stats_mad(cpu_t, ct);
            const double cv_dev = gd > 0 ? stats_mad(gpu_dev, gd) / gd * 100.0 : 0.0;

            const double gf_dev = gflop / (gd * 1e-3);
            // UNIT CONTRACT (this block had a 1000x mixup): read_ts returns
            // MILLISECONDS; now_sec() returns SECONDS. gh/ct are seconds ->
            // GFLOP/s = gflop/gh directly, ms prints need *1e3, and
            // GPU/CPU speedup = ct_s / (gd_ms * 1e-3). The earlier print
            // showed "host 0.001 ms / 18240 GFLOP/s" -- actually 1.0 ms and
            // 16.8 GFLOP/s (host-dispatch-bound, consistent with the user's
            // dispatch-overhead diagnosis for decode).
            const double gf_host = gflop / gh;
            std::printf("[%s] bench: GPU dev %8.3f ms (MAD %.3f CV %.1f%%) %9.2f GFLOP/s (%.2f%% of 13.21 TF, mem %.2f%% of 384 GB/s)\n",
                        C.name, gd, gd_mad, cv_dev, gf_dev, 100.0 * gf_dev / (kPeakTflops * 1000.0),
                        100.0 * (traffic_gb / (gd * 1e-3)) / kMemGBps);
            std::printf("           host submit+wait %8.3f ms (MAD %.3f) %9.2f GFLOP/s | empty-submit dev %.3f ms host %.3f ms\n",
                        gh * 1e3, gh_mad * 1e3, gf_host, ovh_ms, ovh_host * 1e3);
            std::printf("           CPU 1T           %8.3f ms (MAD %.3f) %9.2f GFLOP/s | GPU/CPU %.1fx\n",
                        ct * 1e3, ct_mad * 1e3, gflop / ct, ct / (gd * 1e-3));
            emit_probe({"vk_spirv_gemm.h", use_tiled ? "tiled" : "baseline", C.name,
                        w_bytes + x_bytes, y_bytes, 1,
                        (uint64_t)(gd * 1e6), 0u, "bench"});
            ++benches;
        }

        // ---- teardown --------------------------------------------------------
        vk.DestroyQueryPool(vk.dev, qp, nullptr);
        vk.DestroyCommandPool(vk.dev, cp, nullptr);
        vk.DestroyDescriptorPool(vk.dev, dp, nullptr);
        vk.DestroyPipeline(vk.dev, pipe, nullptr);
        vk.DestroyPipelineLayout(vk.dev, pl, nullptr);
        vk.DestroyDescriptorSetLayout(vk.dev, dsl, nullptr);
        vk.DestroyShaderModule(vk.dev, sm, nullptr);
        vk.UnmapMemory(vk.dev, mw_); vk.UnmapMemory(vk.dev, mx_); vk.UnmapMemory(vk.dev, my_);
        vk.DestroyBuffer(vk.dev, bw, nullptr); vk.FreeMemory(vk.dev, mw_, nullptr);
        vk.DestroyBuffer(vk.dev, bx, nullptr); vk.FreeMemory(vk.dev, mx_, nullptr);
        vk.DestroyBuffer(vk.dev, by, nullptr); vk.FreeMemory(vk.dev, my_, nullptr);
    }

    std::printf("\nverdict: %d case(s) run, %d bench, %d FAIL -> exit %d\n",
                kNumCases, benches, fails, fails == 0 ? 0 : 1);
    vk.DestroyDevice(vk.dev, nullptr);
    destroy_instance(inst, nullptr);
    return fails == 0 ? 0 : 1;
}
