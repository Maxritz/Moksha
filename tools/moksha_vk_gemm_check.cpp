// ============================================================================
// moksha-vk-gemm-check -- verify + benchmark Moksha's SPIR-V F32 GEMM on ANY
// Vulkan compute device (dGPU included), not just the UMA iGPU path.
//
// Why this tool exists: moksha-vk-probe answers "would the UMA path accept
// this machine?" (iGPU + VK_EXT_external_memory_host). On a dGPU such as the
// RX 6700 XT the UMA gate is a designed NO, so the SPIR-V GEMM in
// vk_spirv_gemm.h had never been executed or verified on it. This tool closes
// that gap: build a plain compute device, copy W/X into device-local memory,
// dispatch the same kMokshaSpirvUmaGemm module, read Y back, compare against
// the CPU anchor (KernelTable::gemv_rows F32, gateA-verified) and time both.
//
// Same build discipline as moksha_vk_probe.cpp: no Vulkan SDK, no shaderc, no
// libmoksha; the minimal C ABI is re-declared here (sType constants verified
// against vulkan_core.h of SDK 1.4.363.1). Adding #include <vulkan/vulkan.h>
// here is a regression -- see AGENTS_VULKAN.md fact 1.
//
// Usage: moksha-vk-gemm-check [M] [N] [K] [iters]   (default 256 8 4096 20)
//   M = rows of W (outputs per token), N = tokens, K = reduction dim.
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

// --- minimal Vulkan C ABI -----------------------------------------------------
// sType constants verified against VulkanSDK/1.4.363.1 vulkan_core.h.
#define VKST_APPLICATION_INFO          0u
#define VKST_INSTANCE_CREATE_INFO      1u
#define VKST_DEVICE_QUEUE_CREATE_INFO  2u
#define VKST_DEVICE_CREATE_INFO        3u
#define VKST_SUBMIT_INFO               4u
#define VKST_MEMORY_ALLOCATE_INFO      5u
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

// Access/stage/pipeline bits used here.
#define VKACC_SHADER_WRITE  0x00000040u
#define VKACC_TRANSFER_READ 0x00000800u
#define VKACC_TRANSFER_WRITE 0x00008000u
#define VKACC_HOST_READ     0x00002000u
#define VKACC_SHADER_READ   0x00000020u
#define VKSTAGE_COMPUTE     0x00000800u
#define VKSTAGE_TRANSFER    0x00001000u
#define VKSTAGE_HOST        0x00000040u

#define VKBUF_USAGE_TRANSFER_SRC 0x1u
#define VKBUF_USAGE_TRANSFER_DST 0x2u
#define VKBUF_USAGE_STORAGE      0x20u
#define VKMEM_HOST_VISIBLE       0x2u
#define VKMEM_HOST_COHERENT      0x4u
#define VKMEM_DEVICE_LOCAL       0x1u
#define VKSHaring_EXCLUSIVE      0u

using VkInstance = void*; using VkPhysicalDevice = void*; using VkDevice = void*;
using VkQueue = void*; using VkBuffer = void*; using VkDeviceMemory = void*;
using VkCommandPool = void*; using VkCommandBuffer = void*; using VkDescriptorPool = void*;
using VkDescriptorSet = void*; using VkPipeline = void*; using VkPipelineLayout = void*;
using VkDescriptorSetLayout = void*; using VkShaderModule = void*;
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
struct VkPhysicalDevicePropsHead {
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    // VkPhysicalDeviceLimits counted from vulkan_core.h: 73 u32 + 2 i32 +
    // 10 f32 + 3 Bool32 (u32 each) + 8 VkDeviceSize = 88 x 4B + 8 x 8B
    // = 416 bytes; sparseProperties = 5 x 4 = 20. Full props struct =
    // 20(head) + 256(name) + 16(uuid) + 416(limits) + 20(sparse) = 728B.
    // The padding must cover it or the driver write smashes the caller's
    // stack (seen as an access violation at vkDestroyInstance, long after
    // the call that caused it).
    uint8_t opaque_tail[744];
};
struct VkQueueFamilyProps {
    uint32_t queueFlags, queueCount, timestampValidBits;
    uint32_t minImgTransferGranularity[3];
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
struct VkBufferCopy { uint64_t srcOffset, dstOffset, size; };

// Real SPIR-V module Moksha dispatches (uint32 word array).
#include "../src/kernels/vulkan/vk_spirv_gemm.h"
#include "../src/kernels/vulkan/vk_spirv_gemm_tiled.h"

// CPU anchor: gateA-verified F32 GEMV.
#include "include/moksha.h"
#include "src/kernels/dispatch.h"

static void* g_lib = nullptr;

static double now_sec() {
#if defined(_WIN32)
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    return double(c.QuadPart) / double(f.QuadPart);
#else
    return double(clock()) / double(CLOCKS_PER_SEC);
#endif
}

// A plain compute device handle with the ~25 entry points this tool needs.
struct VkToolDev {
    VkDevice dev = nullptr;
    void* (*get_dproc)(void*, const char*) = nullptr;
    VkQueue queue = nullptr;

    // device-level functions (resolved once)
    void  (*GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    VkResult (*AllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void  (*FreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (*CreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void  (*DestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void  (*GetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (*BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, uint64_t) = nullptr;
    VkResult (*MapMemory)(VkDevice, VkDeviceMemory, uint64_t, uint64_t, uint32_t, void**) = nullptr;
    void  (*UnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    VkResult (*InvalidateMappedMemoryRanges)(VkDevice, uint32_t, const void*) = nullptr;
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
    void  (*CmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const void*) = nullptr;
    void  (*CmdPipelineBarrier)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t, const void*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    void  (*DestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    void  (*DestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    void  (*DestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    void  (*DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    void  (*DestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    void  (*DestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    void  (*DestroyDevice)(VkDevice, const void*) = nullptr;

    bool resolve(void* (*get_dproc_fn)(void*, const char*), VkDevice d) {
        get_dproc = get_dproc_fn; dev = d;
#define R(fld) fld = reinterpret_cast<decltype(fld)>(get_dproc_fn(d, "vk" #fld))
        R(GetDeviceQueue); R(AllocateMemory); R(FreeMemory); R(CreateBuffer);
        R(DestroyBuffer); R(GetBufferMemoryRequirements); R(BindBufferMemory);
        R(MapMemory); R(UnmapMemory); R(InvalidateMappedMemoryRanges);
        R(CreateShaderModule); R(CreateDescriptorSetLayout); R(CreatePipelineLayout);
        R(CreateComputePipelines); R(CreateDescriptorPool); R(AllocateDescriptorSets);
        R(UpdateDescriptorSets); R(CreateCommandPool); R(AllocateCommandBuffers);
        R(BeginCommandBuffer); R(EndCommandBuffer); R(QueueSubmit); R(QueueWaitIdle);
        R(CmdBindPipeline); R(CmdBindDescriptorSets); R(CmdPushConstants);
        R(CmdDispatch); R(CmdCopyBuffer); R(CmdPipelineBarrier);
        R(DestroyCommandPool); R(DestroyDescriptorPool); R(DestroyPipeline);
        R(DestroyPipelineLayout); R(DestroyDescriptorSetLayout); R(DestroyShaderModule);
        R(DestroyDevice);
#undef R
#define CHK(f) if (!f) std::printf("  missing: %s\n", #f);
        CHK(GetDeviceQueue); CHK(AllocateMemory); CHK(CreateBuffer); CHK(MapMemory);
        CHK(CreateShaderModule); CHK(CreateComputePipelines); CHK(QueueSubmit);
        CHK(QueueWaitIdle); CHK(CmdDispatch); CHK(CmdCopyBuffer);
#undef CHK
        return GetDeviceQueue && AllocateMemory && CreateBuffer && MapMemory &&
               CreateShaderModule && CreateComputePipelines && QueueSubmit &&
               QueueWaitIdle && CmdDispatch && CmdCopyBuffer;
    }

    // Allocate + bind `bytes` with the first memory type satisfying want_props.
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
        if (BindBufferMemory(dev, *out_buf, *out_mem, 0) != 0) return false;
        return true;
    }
};

int main(int argc, char** argv) {
    // Unbuffered-ish stdout so a hard crash cannot take pending diagnostics with it.
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("moksha-vk-gemm-check -- verify + bench the SPIR-V F32 GEMM on a plain compute device\n\n");

    const uint32_t M = (argc > 1) ? (uint32_t)std::strtoul(argv[1], nullptr, 10) : 256u;
    const uint32_t N = (argc > 2) ? (uint32_t)std::strtoul(argv[2], nullptr, 10) : 8u;
    const uint32_t K = (argc > 3) ? (uint32_t)std::strtoul(argv[3], nullptr, 10) : 4096u;
    const int iters  = (argc > 4) ? std::atoi(argv[4]) : 20;

    // ---- 1. Loader + instance -------------------------------------------------
#if defined(_WIN32)
    g_lib = reinterpret_cast<void*>(LoadLibraryA("vulkan-1.dll"));
#else
    g_lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) g_lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!g_lib) { std::printf("[FAIL] Vulkan loader not found\n"); return 1; }
    auto get_iproc = reinterpret_cast<void* (*)(VkInstance, const char*)>(VK_SYM("vkGetInstanceProcAddr"));
    if (!get_iproc) { std::printf("[FAIL] vkGetInstanceProcAddr missing\n"); return 1; }

    auto create_instance = reinterpret_cast<VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(
        get_iproc(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{VKST_APPLICATION_INFO, nullptr, "moksha-vk-gemm-check", 0, nullptr, 0, (1u<<22)|(3u<<12)};
    VkInstanceCreateInfo ici{VKST_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = nullptr;
    if (create_instance(&ici, nullptr, &inst) != 0) { std::printf("[FAIL] vkCreateInstance(1.3)\n"); return 1; }
    // Physical-device functions are instance-dispatch: query them AFTER
    // vkCreateInstance, through the instance (loader returns null for a null
    // instance handle on dispatch-table-only entry points).
    auto enum_devs = reinterpret_cast<VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*)>(
        get_iproc(inst, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDevicePropsHead*)>(
        get_iproc(inst, "vkGetPhysicalDeviceProperties"));
    auto get_qfam = reinterpret_cast<void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProps*)>(
        get_iproc(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto get_mem_props = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)>(
        get_iproc(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto destroy_instance = reinterpret_cast<void (*)(VkInstance, const void*)>(
        get_iproc(nullptr, "vkDestroyInstance"));
    auto create_device = reinterpret_cast<VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)>(
        get_iproc(inst, "vkCreateDevice"));
    auto get_dproc = reinterpret_cast<void* (*)(VkDevice, const char*)>(
        get_iproc(inst, "vkGetDeviceProcAddr"));
    if (!create_instance || !enum_devs || !create_device || !get_dproc || !get_props || !get_qfam || !get_mem_props) {
        std::printf("[FAIL] core instance functions missing: create_instance=%d enum_devs=%d get_props=%d get_qfam=%d get_mem_props=%d create_device=%d get_dproc=%d\n",
                    create_instance != nullptr, enum_devs != nullptr, get_props != nullptr,
                    get_qfam != nullptr, get_mem_props != nullptr, create_device != nullptr, get_dproc != nullptr);
        return 1;
    }

    // ---- 2. First device with a compute queue --------------------------------
    uint32_t ndev = 0;
    if (enum_devs(inst, &ndev, nullptr) != 0 || ndev == 0) { std::printf("[FAIL] no physical devices\n"); return 1; }
    if (ndev > 8) ndev = 8;
    VkPhysicalDevice devs[8]{};
    enum_devs(inst, &ndev, devs);

    VkPhysicalDevice phys = nullptr;
    VkPhysicalDevicePropsHead props{};
    uint32_t comp_qf = 0xFFFFFFFFu;
    // Prefer a COMPUTE-ONLY family (async compute engines on RDNA2/GCN): the
    // first family usually carries GRAPHICS too and lands on the 3D engine.
    // Family scan pass 1: (COMPUTE set && GRAPHICS clear); pass 2: COMPUTE set.
    for (int pass = 0; pass < 2 && !phys; ++pass) {
        for (uint32_t i = 0; i < ndev && !phys; ++i) {
            get_props(devs[i], &props);
            uint32_t qn = 0;
            get_qfam(devs[i], &qn, nullptr);
            if (qn == 0) continue;
            if (qn > 16) qn = 16;
            VkQueueFamilyProps qp[16]{};
            get_qfam(devs[i], &qn, qp);
            std::printf("device %u families:", i);
            for (uint32_t q = 0; q < qn; ++q)
                std::printf(" [f%u flags=%#x n=%u]", q, qp[q].queueFlags, qp[q].queueCount);
            std::printf("\n");
            for (uint32_t q = 0; q < qn; ++q) {
                const bool compute  = (qp[q].queueFlags & 0x02u) != 0 && qp[q].queueCount > 0;
                const bool graphics = (qp[q].queueFlags & 0x01u) != 0;
                if (compute && (pass == 1 || !graphics)) { phys = devs[i]; comp_qf = q; break; }
            }
        }
    }
    if (!phys) { std::printf("[FAIL] no compute-capable device\n"); return 1; }
    std::printf("device: %s (type %u, api %u.%u.%u)\n", props.deviceName, props.deviceType,
                props.apiVersion >> 22, (props.apiVersion >> 12) & 0xFFFu, props.apiVersion & 0xFFFu);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VKST_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, comp_qf, 1, &prio};
    VkDeviceCreateInfo dci{VKST_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    VkDevice raw_dev = nullptr;
    if (create_device(phys, &dci, nullptr, &raw_dev) != 0) { std::printf("[FAIL] vkCreateDevice\n"); return 1; }

    VkToolDev vk;
    if (!vk.resolve(get_dproc, raw_dev)) { std::printf("[FAIL] required device functions missing\n"); return 1; }
    std::printf("[stage] device functions resolved\n");
    vk.GetDeviceQueue(vk.dev, comp_qf, 0, &vk.queue);
    std::printf("[stage] queue acquired (family %u)\n", comp_qf);

    VkPhysicalDeviceMemoryProperties mp{};
    get_mem_props(phys, &mp);

    // ---- 2b. ReBAR fingerprint (user direction: use ReBAR) --------------------
    // A DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type only exists when the
    // BAR (256 MB on this card without ReBAR) is resized to cover the VRAM:
    // then the whole 12 GB is host-mappable and a dGPU zero-copy path like the
    // iGPU UMA one becomes possible (weights read directly from VRAM by the
    // shader, host writes them without a staging copy).
    bool rebar = false;
    uint32_t rebar_mt = 0xFFFFFFFFu;
    std::printf("memory types:");
    for (uint32_t t = 0; t < mp.memoryTypeCount && t < 32; ++t) {
        const uint32_t f = mp.memoryTypes[t].propertyFlags;
        std::printf(" [t%u flags=%#x heap=%u]", t, f, mp.memoryTypes[t].heapIndex);
        if ((f & VKMEM_DEVICE_LOCAL) && (f & VKMEM_HOST_VISIBLE) && (f & VKMEM_HOST_COHERENT)) {
            rebar = true; rebar_mt = t;
        }
    }
    std::printf("\nheaps:");
    for (uint32_t h = 0; h < mp.memoryHeapCount && h < 16; ++h)
        std::printf(" [h%u sz=%llu MiB flags=%#x]", h,
                    (unsigned long long)(mp.memoryHeaps[h].size >> 20),
                    mp.memoryHeaps[h].flags);
    std::printf("\nReBAR (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT): %s",
                rebar ? "YES" : "no");
    if (rebar) std::printf("  (memory type t%u, host maps full VRAM)\n", rebar_mt);
    else std::printf("  (BAR not resized: host sees only the 256 MB window; staging copies required)\n");

    // ---- 3. Buffers ------------------------------------------------------------
    // ReBAR path (user direction; SAM == Resizable BAR, AMD's branding):
    // when a DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type exists (t14 here),
    // the whole VRAM is host-mappable. W/X are written by the host DIRECTLY
    // into VRAM and Y is read straight back -- no staging buffers, no upload/
    // download copies. This is the dGPU analogue of the iGPU UMA zero-copy
    // path in vk_uma_ctx.cpp. Without ReBAR, fall back to staging-copy.
    const char* mode = (argc > 5) ? argv[5] : "auto";
    bool use_rebar = rebar;
    if (std::strcmp(mode, "rebar") == 0 && !rebar) {
        std::printf("[FAIL] rebar mode requested but no ReBAR memory type\n");
        return 1;
    }
    if (std::strcmp(mode, "staging") == 0) use_rebar = false;
    const uint64_t w_bytes = (uint64_t)M * K * 4;
    const uint64_t x_bytes = (uint64_t)N * K * 4;
    const uint64_t y_bytes = (uint64_t)N * M * 4;

    VkBuffer dev_w = nullptr, dev_x = nullptr, dev_y = nullptr;
    VkDeviceMemory dev_wm = nullptr, dev_xm = nullptr, dev_ym = nullptr;
    VkBuffer st_w = nullptr, st_x = nullptr, st_y = nullptr;
    VkDeviceMemory st_wm = nullptr, st_xm = nullptr, st_ym = nullptr;

    bool ok = true;
    if (use_rebar) {
        const uint32_t rp = VKMEM_DEVICE_LOCAL | VKMEM_HOST_VISIBLE | VKMEM_HOST_COHERENT;
        ok = ok && vk.make_buffer(w_bytes, VKBUF_USAGE_STORAGE, rp, mp, &dev_w, &dev_wm);
        ok = ok && vk.make_buffer(x_bytes, VKBUF_USAGE_STORAGE, rp, mp, &dev_x, &dev_xm);
        ok = ok && vk.make_buffer(y_bytes, VKBUF_USAGE_STORAGE, rp, mp, &dev_y, &dev_ym);
        std::printf("[path] ReBAR zero-copy: W/X/Y live in mapped VRAM (no staging)\n");
    } else {
        ok = ok && vk.make_buffer(w_bytes, VKBUF_USAGE_STORAGE | VKBUF_USAGE_TRANSFER_DST, VKMEM_DEVICE_LOCAL, mp, &dev_w, &dev_wm);
        ok = ok && vk.make_buffer(x_bytes, VKBUF_USAGE_STORAGE | VKBUF_USAGE_TRANSFER_DST, VKMEM_DEVICE_LOCAL, mp, &dev_x, &dev_xm);
        ok = ok && vk.make_buffer(y_bytes, VKBUF_USAGE_STORAGE | VKBUF_USAGE_TRANSFER_SRC, VKMEM_DEVICE_LOCAL, mp, &dev_y, &dev_ym);
        const uint32_t st_props = VKMEM_HOST_VISIBLE | VKMEM_HOST_COHERENT;
        ok = ok && vk.make_buffer(w_bytes, VKBUF_USAGE_TRANSFER_SRC, st_props, mp, &st_w, &st_wm);
        ok = ok && vk.make_buffer(x_bytes, VKBUF_USAGE_TRANSFER_SRC, st_props, mp, &st_x, &st_xm);
        ok = ok && vk.make_buffer(y_bytes, VKBUF_USAGE_TRANSFER_DST, st_props, mp, &st_y, &st_ym);
        std::printf("[path] staging-copy: host RAM -> VRAM via transfer queue\n");
    }
    if (!ok) { std::printf("[FAIL] buffer allocation\n"); return 1; }
    std::printf("[stage] buffers allocated (%s)\n", use_rebar ? "3 ReBAR" : "6 staging");

    void* mw = nullptr; void* mx = nullptr; void* my = nullptr;
    if (use_rebar) {
        // Host maps VRAM directly; writes below land in the same memory the
        // shader reads (coherent: no flush needed).
        if (vk.MapMemory(vk.dev, dev_wm, 0, w_bytes, 0, &mw) != 0 ||
            vk.MapMemory(vk.dev, dev_xm, 0, x_bytes, 0, &mx) != 0 ||
            vk.MapMemory(vk.dev, dev_ym, 0, y_bytes, 0, &my) != 0) {
            std::printf("[FAIL] MapMemory (ReBAR)\n"); return 1;
        }
    } else if (vk.MapMemory(vk.dev, st_wm, 0, w_bytes, 0, &mw) != 0 ||
               vk.MapMemory(vk.dev, st_xm, 0, x_bytes, 0, &mx) != 0 ||
               vk.MapMemory(vk.dev, st_ym, 0, y_bytes, 0, &my) != 0) {
        std::printf("[FAIL] MapMemory\n"); return 1;
    }
    std::printf("[stage] host mappings live\n");
    auto* W = static_cast<float*>(mw);
    auto* X = static_cast<float*>(mx);
    auto* Y = static_cast<float*>(my);

    // Deterministic test data: W in [-0.5, 0.5], X in [-1, 1].
    // Generated in HEAP first, then memcpy'd into the mapped window: on ReBAR
    // the window is uncached PCIe BAR memory -- the CPU must never read it
    // (a previous version read W/X from the staging map for the CPU anchor and
    // measured 209 ms for 17 MFLOP: it was timing the BAR, not the CPU).
    std::mt19937 rng(1234567u);
    std::uniform_real_distribution<float> uw(-0.5f, 0.5f), ux(-1.0f, 1.0f);
    {
        std::vector<float> wtmp((size_t)M * K), xtmp((size_t)N * K);
        for (size_t i = 0; i < (size_t)M * K; ++i) wtmp[i] = uw(rng);
        for (size_t i = 0; i < (size_t)N * K; ++i) xtmp[i] = ux(rng);
        std::memcpy(mw, wtmp.data(), w_bytes);
        std::memcpy(mx, xtmp.data(), x_bytes);
    }

    // ---- 4. Pipeline from the real SPIR-V module ------------------------------
    // argv[6] == "tiled" runs the tiled candidate (kMokshaSpirvGemmTiled,
    // 1 invocation = 4 W-rows x 1 token) instead of the baseline
    // kMokshaSpirvUmaGemm - the A/B the audit backlog asked for.
    const bool  use_tiled = (argc > 6 && std::strcmp(argv[6], "tiled") == 0);
    const char* impl_name = use_tiled ? "tiled" : "baseline";
    VkShaderModuleCreateInfo smci{VKST_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  use_tiled ? sizeof(moksha::kMokshaSpirvGemmTiled)
                                            : sizeof(moksha::kMokshaSpirvUmaGemm),
                                  use_tiled ? moksha::kMokshaSpirvGemmTiled
                                            : moksha::kMokshaSpirvUmaGemm};
    VkShaderModule sm = nullptr;
    if (vk.CreateShaderModule(vk.dev, &smci, nullptr, &sm) != 0) { std::printf("[FAIL] CreateShaderModule\n"); return 1; }
    std::printf("impl: %s\n", impl_name);

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t b = 0; b < 3; ++b) {
        bindings[b] = {b, 7u /*STORAGE_BUFFER*/, 1, 0x20u /*COMPUTE*/, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{VKST_DESC_SET_LAYOUT, nullptr, 0, 3, bindings};
    VkDescriptorSetLayout dsl = nullptr;
    if (vk.CreateDescriptorSetLayout(vk.dev, &dslci, nullptr, &dsl) != 0) { std::printf("[FAIL] DSL\n"); return 1; }

    VkPushConstantRange pcr{0x20u, 0, 12};
    VkPipelineLayoutCreateInfo plci{VKST_PIPELINE_LAYOUT, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl = nullptr;
    if (vk.CreatePipelineLayout(vk.dev, &plci, nullptr, &pl) != 0) { std::printf("[FAIL] PipelineLayout\n"); return 1; }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VKST_COMPUTE_PIPELINE;
    cpci.stage.sType = VKST_PIPELINE_SHADER_STAGE;
    cpci.stage.stage = 0x20u;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = nullptr;
    if (vk.CreateComputePipelines(vk.dev, nullptr, 1, &cpci, nullptr, &pipe) != 0) { std::printf("[FAIL] ComputePipeline\n"); return 1; }
    std::printf("[stage] pipeline created\n");

    VkDescriptorPoolSize psz{7u /*STORAGE_BUFFER*/, 3};
    VkDescriptorPoolCreateInfo dpci{VKST_DESC_POOL, nullptr, 0, 1, 1, &psz};
    VkDescriptorPool dp = nullptr;
    if (vk.CreateDescriptorPool(vk.dev, &dpci, nullptr, &dp) != 0) { std::printf("[FAIL] DescriptorPool\n"); return 1; }
    std::printf("[stage] descriptor pool\n");
    VkDescriptorSetAllocateInfo dsai{VKST_DESC_SET_ALLOC, nullptr, dp, 1, &dsl};
    VkDescriptorSet dset = nullptr;
    if (vk.AllocateDescriptorSets(vk.dev, &dsai, &dset) != 0) { std::printf("[FAIL] AllocateDescriptorSets\n"); return 1; }
    std::printf("[stage] descriptor set\n");

    VkDescriptorBufferInfo binfo[3]{{dev_w, 0, w_bytes}, {dev_x, 0, x_bytes}, {dev_y, 0, y_bytes}};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t b = 0; b < 3; ++b) {
        writes[b].sType = VKST_WRITE_DESC_SET;
        writes[b].dstSet = dset;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = 7u;
        writes[b].pBufferInfo = &binfo[b];
    }
    vk.UpdateDescriptorSets(vk.dev, 3, writes, 0, nullptr);
    std::printf("[stage] descriptors written\n");

    VkCommandPoolCreateInfo cpci2{VKST_COMMAND_POOL, nullptr, 0, comp_qf};
    VkCommandPool cp = nullptr;
    if (vk.CreateCommandPool(vk.dev, &cpci2, nullptr, &cp) != 0) { std::printf("[FAIL] CommandPool\n"); return 1; }
    VkCommandBufferAllocateInfo cbai{VKST_COMMAND_BUFFER_ALLOC, nullptr, cp, 0, 1};
    VkCommandBuffer cb = nullptr;
    if (vk.AllocateCommandBuffers(vk.dev, &cbai, &cb) != 0) { std::printf("[FAIL] AllocateCommandBuffers\n"); return 1; }
    std::printf("[stage] command buffer\n");

    // ---- 5. One-time upload (staging mode only; ReBAR already has data in VRAM)
    if (!use_rebar) {
        VkCommandBufferBeginInfo bi{VKST_COMMAND_BUFFER_BEGIN, nullptr, 0x1u /*ONE_TIME_SUBMIT*/, nullptr};
        if (vk.BeginCommandBuffer(cb, &bi) != 0) { std::printf("[FAIL] BeginCommandBuffer\n"); return 1; }
        VkBufferCopy cw{0, 0, w_bytes}, cx{0, 0, x_bytes};
        vk.CmdCopyBuffer(cb, st_w, dev_w, 1, &cw);
        vk.CmdCopyBuffer(cb, st_x, dev_x, 1, &cx);
        VkMemoryBarrier mb{VKST_MEMORY_BARRIER, nullptr, VKACC_TRANSFER_WRITE, VKACC_SHADER_READ};
        vk.CmdPipelineBarrier(cb, VKSTAGE_TRANSFER, VKSTAGE_COMPUTE, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vk.EndCommandBuffer(cb);
        VkSubmitInfo si{VKST_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        if (vk.QueueSubmit(vk.queue, 1, &si, nullptr) != 0 || vk.QueueWaitIdle(vk.queue) != 0) {
            std::printf("[FAIL] upload submit\n"); return 1;
        }
    }
    std::printf("[stage] upload done (%s)\n", use_rebar ? "none needed" : "staging copied");

    // ---- 6. Dispatch helper: one GEMM + readback ------------------------------
    // baseline: 1 output per invocation, LocalSize 64 -> ceil(M*N/64) groups.
    // tiled   : 1 invocation = 4 W-rows x 1 token -> N * ceil(M/4) invocations.
    const uint32_t total  = M * N;
    const uint32_t groups_base = (total + 63u) / 64u;
    const uint32_t mb          = (M + 3u) / 4u;
    const uint32_t groups_tiled = ((N * mb) + 63u) / 64u;
    const uint32_t groups = use_tiled ? groups_tiled : groups_base;
    const uint32_t pc[3] = {M, N, K};
    auto run_gpu = [&]() -> bool {
        VkCommandBufferBeginInfo bi{VKST_COMMAND_BUFFER_BEGIN, nullptr, 0x1u, nullptr};
        if (vk.BeginCommandBuffer(cb, &bi) != 0) return false;
        vk.CmdBindPipeline(cb, 1 /*COMPUTE*/, pipe);
        vk.CmdBindDescriptorSets(cb, 1, pl, 0, 1, &dset, 0, nullptr);
        vk.CmdPushConstants(cb, pl, 0x20u, 0, 12, pc);
        vk.CmdDispatch(cb, groups, 1, 1);
        if (!use_rebar) {
            // compute writes -> transfer reads -> copy Y out -> host read
            VkMemoryBarrier mb1{VKST_MEMORY_BARRIER, nullptr, VKACC_SHADER_WRITE, VKACC_TRANSFER_READ};
            vk.CmdPipelineBarrier(cb, VKSTAGE_COMPUTE, VKSTAGE_TRANSFER, 0, 1, &mb1, 0, nullptr, 0, nullptr);
            VkBufferCopy cy{0, 0, y_bytes};
            vk.CmdCopyBuffer(cb, dev_y, st_y, 1, &cy);
            VkMemoryBarrier mb2{VKST_MEMORY_BARRIER, nullptr, VKACC_TRANSFER_WRITE, VKACC_HOST_READ};
            vk.CmdPipelineBarrier(cb, VKSTAGE_TRANSFER, VKSTAGE_HOST, 0, 1, &mb2, 0, nullptr, 0, nullptr);
        } else {
            // compute writes -> host read straight from mapped VRAM (coherent).
            VkMemoryBarrier mb{VKST_MEMORY_BARRIER, nullptr, VKACC_SHADER_WRITE, VKACC_HOST_READ};
            vk.CmdPipelineBarrier(cb, VKSTAGE_COMPUTE, VKSTAGE_HOST, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vk.EndCommandBuffer(cb);
        VkSubmitInfo si{VKST_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        return vk.QueueSubmit(vk.queue, 1, &si, nullptr) == 0 && vk.QueueWaitIdle(vk.queue) == 0;
    };

    // ---- 7. CPU anchor ---------------------------------------------------------
    // IMPORTANT: copy W/X into ordinary heap memory first. Staging maps on a
    // dGPU are typically uncached PCI-BAR windows; reading them from the CPU
    // is orders of magnitude slower than RAM and once made this "anchor" take
    // 209 ms for a 17 MFLOP problem. The anchor must measure the CPU, not the BAR.
    const moksha::KernelTable& kt = moksha::get_optimal_kernels();
    std::vector<float> W_cpu(W, W + (size_t)M * K);
    std::vector<float> X_cpu(X, X + (size_t)N * K);
    std::vector<float> y_cpu(size_t(N) * M);
    for (uint32_t n = 0; n < N; ++n) {
        kt.gemv_rows(moksha::GgmlType::F32, W_cpu.data(), X_cpu.data() + (size_t)n * K, nullptr, nullptr,
                     y_cpu.data() + (size_t)n * M, M, K, 0ULL, false);
    }

    // ---- 8. Verify --------------------------------------------------------------
    if (!run_gpu()) { std::printf("[FAIL] dispatch submit\n"); return 1; }
    std::printf("[stage] first dispatch done\n");
    double max_diff = 0.0, ref_mag = 0.0;
    for (size_t i = 0; i < (size_t)N * M; ++i) {
        const double d = std::fabs(double(Y[i]) - double(y_cpu[i]));
        if (d > max_diff) max_diff = d;
        const double m = std::fabs(double(y_cpu[i]));
        if (m > ref_mag) ref_mag = m;
    }
    const double rel = ref_mag > 0.0 ? max_diff / ref_mag : max_diff;
    std::printf("verify: max|vk-cpu| = %.3e  (|ref|max = %.3f, rel = %.2e)  -> %s\n",
                max_diff, ref_mag, rel, (rel < 1e-3) ? "PASS" : "FAIL");

    // ---- 9. Bench ----------------------------------------------------------------
    if (rel < 1e-3) {
        // GPU: median of `iters` dispatch+wait rounds at the requested shape.
        // Readback of Y is included. At small shapes fixed submit cost
        // dominates; the honest throughput number is the large-shape run.
        std::vector<double> gt;
        for (int i = 0; i < 3; ++i) run_gpu(); // warmup
        for (int i = 0; i < iters; ++i) {
            const double t0 = now_sec();
            run_gpu();
            const double t1 = now_sec();
            gt.push_back(t1 - t0);
        }
        std::sort(gt.begin(), gt.end());
        const double gpu_t = gt[gt.size() / 2];

        // CPU: same work on the heap copies, median of `iters`.
        std::vector<double> ct;
        for (int i = 0; i < iters; ++i) {
            const double t0 = now_sec();
            for (uint32_t n = 0; n < N; ++n) {
                kt.gemv_rows(moksha::GgmlType::F32, W_cpu.data(), X_cpu.data() + (size_t)n * K, nullptr, nullptr,
                             y_cpu.data() + (size_t)n * M, M, K, 0ULL, false);
            }
            const double t1 = now_sec();
            ct.push_back(t1 - t0);
        }
        std::sort(ct.begin(), ct.end());
        const double cpu_t = ct[ct.size() / 2];

        const double gflop = 2.0 * double(M) * double(N) * double(K) * 1e-9;
        const double traffic_gb = double(w_bytes + x_bytes + y_bytes) / 1e9;
        constexpr double kPeakTflops = 13.21; // RX 6700 XT: 2560 SP x 2 x 2.581 GHz
        std::printf("GPU : %8.3f ms  %10.2f GFLOP/s  (%6.1f GB/s, dispatch+wait incl. readback)\n",
                    gpu_t * 1e3, gflop / gpu_t, traffic_gb / gpu_t);
        std::printf("CPU : %8.3f ms  %10.2f GFLOP/s  (%6.1f GB/s, 1T KernelTable F32 GEMV, heap-resident)\n",
                    cpu_t * 1e3, gflop / cpu_t, traffic_gb / cpu_t);
        std::printf("speedup: %.2fx GPU vs CPU (1T)   peak-FP32 util: %.3f%% of 13.21 TFLOP/s\n",
                    cpu_t / gpu_t, 100.0 * (gflop / gpu_t) / (kPeakTflops * 1000.0));
    }

    // ---- 10. Teardown ------------------------------------------------------------
    std::printf("[stage] teardown begin\n");
    vk.QueueWaitIdle(vk.queue);
    // Unmap whatever is actually mapped: ReBAR maps dev_*m, staging maps st_*m.
    // Unmapping a null VkDeviceMemory handle is an access violation (seen live).
    if (use_rebar) {
        vk.UnmapMemory(vk.dev, dev_wm);
        vk.UnmapMemory(vk.dev, dev_xm);
        vk.UnmapMemory(vk.dev, dev_ym);
    } else {
        vk.UnmapMemory(vk.dev, st_wm);
        vk.UnmapMemory(vk.dev, st_xm);
        vk.UnmapMemory(vk.dev, st_ym);
    }
    std::printf("[stage] unmapped\n");
    vk.DestroyCommandPool(vk.dev, cp, nullptr);
    vk.DestroyDescriptorPool(vk.dev, dp, nullptr);
    vk.DestroyPipeline(vk.dev, pipe, nullptr);
    vk.DestroyPipelineLayout(vk.dev, pl, nullptr);
    vk.DestroyDescriptorSetLayout(vk.dev, dsl, nullptr);
    vk.DestroyShaderModule(vk.dev, sm, nullptr);
    std::printf("[stage] pipeline objects destroyed\n");
    if (!use_rebar) {
        vk.DestroyBuffer(vk.dev, st_w, nullptr); vk.FreeMemory(vk.dev, st_wm, nullptr);
        vk.DestroyBuffer(vk.dev, st_x, nullptr); vk.FreeMemory(vk.dev, st_xm, nullptr);
        vk.DestroyBuffer(vk.dev, st_y, nullptr); vk.FreeMemory(vk.dev, st_ym, nullptr);
    }
    vk.DestroyBuffer(vk.dev, dev_w, nullptr); vk.FreeMemory(vk.dev, dev_wm, nullptr);
    vk.DestroyBuffer(vk.dev, dev_x, nullptr); vk.FreeMemory(vk.dev, dev_xm, nullptr);
    vk.DestroyBuffer(vk.dev, dev_y, nullptr); vk.FreeMemory(vk.dev, dev_ym, nullptr);
    std::printf("[stage] buffers destroyed\n");
    vk.DestroyDevice(vk.dev, nullptr);
    std::printf("[stage] device destroyed\n");
    destroy_instance(inst, nullptr);
    std::printf("[stage] instance destroyed\n");
    return (rel < 1e-3) ? 0 : 2;
}
