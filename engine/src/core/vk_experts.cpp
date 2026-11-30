// src/core/vk_experts.cpp - the Vulkan helper-GPU expert tier.  See include/strata/core/vk_experts.hpp
// for the contract (RemoteExperts's begin/owns/finish protocol over Vulkan, rows returned through host
// memory) and tools/vk-helper/README.md for the measurement this tier is built on.
//
// An engine built WITHOUT Vulkan headers, the loader and glslc compiles this file too: every entry
// point reports "this build has no Vulkan expert tier" and the CPU pool keeps every row it kept before.
#include "strata/core/vk_experts.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/remote_experts.hpp"       // helpers' holds() during the open ranking walk
#include "strata/kernels/window_limits.hpp"     // kWindowMaxT: the dense-row cap this tier sizes to
#include "strata/kernels/cpu/expert.hpp"          // the canonical Q2_0 blob constants
#include "strata/kernels/cpu/expert_layout.hpp"   // the native pack's per-layer formats
#include "strata/quant/dequant.hpp"               // a native blob's rows -> floats

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_HAVE_VULKAN)
#include <vulkan/vulkan.h>
#include "vkgen/expert_gu_spv.h"      // generated at build time: glslc + spv2h (tools/vk-shaders/)
#include "vkgen/expert_down_spv.h"
#include "vkgen/expert_gu_cm_spv.h"   // cooperative-matrix variants (f16 arenas, f32 accumulate)
#include "vkgen/expert_down_cm_spv.h"
#include "vkgen/expert_gu_sg_spv.h"   // f16 arenas + subgroupAdd reduction (no tensor cores)
#include "vkgen/expert_down_sg_spv.h"
#include <cuda_runtime.h>             // pciBusID: the Vulkan device matched to the CUDA helper
#include <algorithm>
#include <stdexcept>
#endif

namespace strata::core {

// The window this tier sizes its pinned arenas to: the verify window's dense rows never exceed
// kWindowMaxT tokens x K routed experts (CAP), and its one-token path never exceeds K.
static constexpr int64_t kH = strata::kernels::cpu::H;
static constexpr int64_t kFF = strata::kernels::cpu::FF;
static constexpr int64_t kCapDense = (int64_t) strata::kernels::kWindowMaxT * strata::core::kCompiledGeometry.n_expert_used;

#if !defined(STRATA_HAVE_VULKAN)

struct VkExperts::Impl {};
VkExperts::VkExperts() = default;
VkExperts::~VkExperts() = default;
bool VkExperts::open(int, int, int64_t, int64_t, const std::vector<std::pair<int32_t, int32_t>>&,
                     const ExpertCache&, const std::vector<const RemoteExperts*>&, ExpertSource&,
                     const std::vector<uint8_t>&, std::string& err) {
    err = "--vk-expert-cache: this engine was built without the Vulkan expert tier "
          "(it needs Vulkan headers, libvulkan and glslc at configure time)";
    return false;
}
void VkExperts::close() {}
bool VkExperts::valid() const { return false; }
bool VkExperts::begin(int64_t, const float*, const int32_t*, int64_t, int64_t, const int32_t*,
                      const int32_t*, std::string& err) {
    err = "the Vulkan expert tier is not in this build";
    return false;
}
bool VkExperts::holds(int64_t, int32_t) const { return false; }
bool VkExperts::finish(float*, std::string&) { return true; }

#else  // STRATA_HAVE_VULKAN

namespace {

#define VKX(x)                                                                                                    \
    do {                                                                                                          \
        const VkResult r_ = (x);                                                                                  \
        if (r_ != VK_SUCCESS) throw std::string(__FILE__ ": ") + #x + " -> VkResult " + std::to_string((int) r_); \
    } while (0)

/// fp16 -> fp32 without F16C, matching the CPU kernel's `h2f` (src/kernels/cpu/expert.cpp) subnormal for
/// subnormal: the canonical blob's scales ride this path.
float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    const uint32_t sign = (uint32_t) (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            uint32_t e = 127 - 15 + 1, m = man;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            f = (sign << 31) | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

/// fp32 -> fp16 (round-to-nearest-even), the inverse of `h2f` above: the f16 arena paths store the
/// dequantized weights, the gathered activations and both intermediates as half, halving the pinned
/// arenas' PCIe traffic. Subnormals and the overflow-to-inf edge follow the IEEE mapping.
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u | (m ? 0x200u : 0u));   // inf / overflow
    if (e <= 0) {                                                          // subnormal / zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = uint32_t(14 - e);
        uint32_t r = m >> shift;
        if ((m >> (shift - 1)) & 1u) r++;
        return (uint16_t) (sign | r);
    }
    uint32_t r = (uint32_t(e) << 10) | (m >> 13);
    if ((m >> 12) & 1u) r++;
    return (uint16_t) (sign | r);
}

struct Buf {
    VkBuffer b{};
    VkDeviceMemory m{};
    void* map = nullptr;
};

/// One pushed dispatch's parameters (identical layout in both shaders).
struct Pc {
    uint32_t slot, base, m, k, n, kTiles;
};

}  // namespace

struct VkExperts::Impl {
    // ---- Vulkan state (compute device only: the rows cross the bus through host memory) ----
    VkInstance inst_{};
    VkPhysicalDevice pd_{};
    VkDevice dev_{};
    VkQueue queue_{};
    uint32_t qf_ = 0;
    VkCommandPool pool_{};
    VkFence fence_{};            // the fallback completion object when timelines are unavailable
    // Timeline semaphore instead of a fence (VK_KHR_timeline_semaphore is core in 1.2): begin() waits
    // the previous layer's value host-side before touching the pinned arenas, so the arenas a launched
    // layer still reads are never rewritten - and the wait itself is a value compare, not a fence reset.
    VkSemaphore done_{};
    bool timeline_ = false;      // VK_KHR_timeline_semaphore (core 1.2) vs the plain fence fallback
    uint64_t seq_ = 0;

    // ---- what THIS helper GPU supports, decided once at open() ----
    //   0 = f32 SIMT tiles (the baseline; f32 arenas)
    //   1 = f16 arenas + one subgroup per output element (VK_KHR_shader_subgroup_arithmetic)
    //   2 = f16 arenas + cooperative matrix (VK_KHR_cooperative_matrix, an f16 16x16x16 form)
    int variant_ = 0;
    int esz_ = 4;                  // the arena's element size in bytes (4 for variant 0, 2 for the half ones)
    bool ext_host_mem_ = false;    // VK_EXT_external_memory_host: the pinned arenas are imported host RAM
    bool ext_budget_ = false;      // VK_EXT_memory_budget: the helper's own VRAM view (suggest_slots)
    bool ext_priority_ = false;    // VK_EXT_memory_priority: weights low, hot arenas high
    uint64_t host_align_ = 0;      // external_memory_host's minimum import alignment
    double dev_total_ = 0, dev_used_ = 0;  // memory_budget's view of the helper, GiB
    int64_t kGUBytes = 2 * kFF * kH * 4;   // one slot's gate+up blob, element-size dependent
    int64_t kDBytes = kH * kFF * 4;        // one slot's down blob

    Buf wgu_, wdown_;          // weight arenas: [slot][2*FF][H] gate-then-up blocks, [slot][H][FF] down
    Buf a_h_, h_h_, out_h_;    // pinned arenas: activations, intermediate, result rows (dense rows)
    void* host_a_ = nullptr;   // the posix_memalign'd blocks external_memory_host imports (f32 or f16)
    void* host_h_ = nullptr;
    void* host_out_ = nullptr;

    VkDescriptorSetLayout dsl_{};
    VkDescriptorPool dpool_{};
    VkPipelineLayout playout_{};
    VkPipeline pipe_gu_{}, pipe_down_{};
    VkDescriptorSet set_gu_{}, set_down_{};
    VkCommandBuffer cb_{};

    // ---- the slot table: (layer, expert) -> weight-arena slot, -1 = not resident ----
    std::vector<int32_t> slot_of;      // layers * experts
    int slots_ = 0;

    // ---- this layer's claim: dense rows, in the order the GU dispatch consumes them ----
    struct Expert {
        int32_t slot;
        int32_t base, m;               // dense-row range in the arenas
    };
    std::vector<Expert> experts_;
    std::vector<int32_t> dense_row_;   // dense -> routed entry index (finish()'s scatter)
    int64_t n_dense_ = 0;

    float* a_host = nullptr;           // a_h_ maps: row d = the activation of token tok(d), duplicated
    float* h_host = nullptr;
    float* out_host = nullptr;
    // The same three arenas as half, when variant_ != 0 (the shader element type).
    uint16_t* a_host_h = nullptr;
    uint16_t* h_host_h = nullptr;
    uint16_t* out_host_h = nullptr;

    /// Match a memory type and bind it, with two optional pNext hops:
    ///  - `import_host` (VK_EXT_external_memory_host): the allocation IS the host block - the pinned
    ///    arenas stop being copies of host RAM and become the same pages the CPU writes, so gather and
    ///    scatter touch them with zero staging and the GPU reads them over PCIe directly.
    ///  - `priority` (VK_EXT_memory_priority): the weight arenas run low (they stream rarely and want
    ///    to be the first thing the driver pages), the hot arenas high.
    /// Either hop failing falls back to the plain path - the tier never depends on an extension.
    Buf alloc(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
              void* import_host = nullptr, float priority = 0.f) {
        Buf buf;
        VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        if (import_host) {
            emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bytes;
        bci.usage = usage;
        bci.pNext = import_host ? &emb : nullptr;
        VKX(vkCreateBuffer(dev_, &bci, nullptr, &buf.b));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev_, buf.b, &req);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd_, &mp);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++) {
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & want) == want) type = i;
        }
        if (type == UINT32_MAX) throw std::string("no Vulkan memory type fits the tier's buffers");
        VkMemoryPriorityAllocateInfoEXT pri{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
        pri.priority = priority;
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        if (import_host) {
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = import_host;
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        // An imported allocation's size must be a whole number of import alignments.
        mai.allocationSize = import_host && host_align_ > 1
                                 ? (req.size + host_align_ - 1) / host_align_ * host_align_
                                 : req.size;
        mai.memoryTypeIndex = type;
        if (import_host) {
            imp.pNext = ext_priority_ ? (void*) &pri : nullptr;
            pri.pNext = nullptr;
            mai.pNext = &imp;
        } else if (ext_priority_) {
            pri.pNext = nullptr;
            mai.pNext = &pri;
        }
        if (vkAllocateMemory(dev_, &mai, nullptr, &buf.m) != VK_SUCCESS) {
            if (!import_host) throw std::string("vkAllocateMemory failed for the tier's buffers");
            // An import that this driver rejects: the caller retries plain (VK_EXT_external_memory_host
            // is a pure win, never a requirement).
            vkDestroyBuffer(dev_, buf.b, nullptr);
            buf = {};
            return Buf{};
        }
        VKX(vkBindBufferMemory(dev_, buf.b, buf.m, 0));
        if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VKX(vkMapMemory(dev_, buf.m, 0, VK_WHOLE_SIZE, 0, &buf.map));
        return buf;
    }

    /// A pinned arena: imported host RAM when VK_EXT_external_memory_host works here, plain
    /// host-visible memory otherwise. Either way `map`/`*owned` end up pointing at memory the CPU
    /// writes directly; `*owned` is the block to free(), null when the buffer's own map serves.
    Buf host_arena(VkDeviceSize bytes, void** owned, void** map) {
        *owned = nullptr;
        if (ext_host_mem_ && host_align_ > 0) {
            const size_t align = std::max<uint64_t>(host_align_, 4096u);
            const size_t size = (bytes + align - 1) / align * align;  // imports are whole-alignment blocks
            void* p = nullptr;
            if (posix_memalign(&p, align, size) == 0) {
                std::memset(p, 0, size);  // the padded tail rows the 16-row coopmat tiles read
                Buf b = alloc(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              p, 1.0f);
                if (b.b) {
                    *owned = p;
                    *map = p;  // the CPU side is the host block itself: no vkMapMemory round-trip
                    return b;
                }
                free(p);
            }
        }
        Buf b = alloc(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      nullptr, 1.0f);
        *map = b.map;
        std::memset(b.map, 0, bytes);
        return b;
    }

    void free_host_mem() {
        for (void** p : {&host_a_, &host_h_, &host_out_}) {
            if (*p) free(*p);
            *p = nullptr;
        }
    }

    /// Gather one token row into the activation arena (element type follows the shader variant).
    void gather_row(int64_t d, const float* src) {
        if (variant_ == 0) {
            std::memcpy(a_host + (size_t) d * kH, src, (size_t) kH * sizeof(float));
        } else {
            uint16_t* dst = a_host_h + (size_t) d * kH;
            for (int64_t j = 0; j < kH; ++j) dst[j] = f2h(src[j]);
        }
    }

    /// Scatter one result row out of the result arena.
    void scatter_row(int64_t d, float* dst) {
        if (variant_ == 0) {
            std::memcpy(dst, out_host + (size_t) d * kH, (size_t) kH * sizeof(float));
        } else {
            const uint16_t* src = out_host_h + (size_t) d * kH;
            for (int64_t j = 0; j < kH; ++j) dst[j] = h2f((const uint8_t*) &src[j]);
        }
    }

    void destroy_dev() {
        if (!dev_) return;
        vkDeviceWaitIdle(dev_);
        for (Buf* p : {&wgu_, &wdown_, &a_h_, &h_h_, &out_h_}) {
            if (p->b) vkDestroyBuffer(dev_, p->b, nullptr);
            if (p->m) vkFreeMemory(dev_, p->m, nullptr);
            *p = Buf{};
        }
        free_host_mem();
        if (pipe_gu_) { vkDestroyPipeline(dev_, pipe_gu_, nullptr); pipe_gu_ = {}; }
        if (pipe_down_) { vkDestroyPipeline(dev_, pipe_down_, nullptr); pipe_down_ = {}; }
        if (playout_) { vkDestroyPipelineLayout(dev_, playout_, nullptr); playout_ = {}; }
        if (dpool_) { vkDestroyDescriptorPool(dev_, dpool_, nullptr); dpool_ = {}; }
        if (dsl_) { vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr); dsl_ = {}; }
        if (done_) { vkDestroySemaphore(dev_, done_, nullptr); done_ = {}; }
        if (fence_) { vkDestroyFence(dev_, fence_, nullptr); fence_ = {}; }
        if (pool_) { vkDestroyCommandPool(dev_, pool_, nullptr); pool_ = {}; }
        vkDestroyDevice(dev_, nullptr);
        dev_ = {};
    }

    /// submit `cb` so that `done_` (timeline) reaches `seq_`, or fence_ on a device without timelines.
    void submit(VkCommandBuffer cb) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        if (timeline_) {
            ++seq_;
            tsi.signalSemaphoreValueCount = 1;
            tsi.pSignalSemaphoreValues = &seq_;
            si.pNext = &tsi;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &done_;
        }
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKX(vkQueueSubmit(queue_, 1, &si, timeline_ ? VK_NULL_HANDLE : fence_));
    }

    /// block until every submitted launch finished (a no-op once its timeline value is reached).
    void wait_done() {
        if (timeline_) {
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &done_;
            wi.pValues = &seq_;
            VKX(vkWaitSemaphores(dev_, &wi, UINT64_MAX));
            return;
        }
        VKX(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
        VKX(vkResetFences(dev_, 1, &fence_));
    }

    /// The CUDA device's PCI address as Vulkan sees it: match bus/device/function.
    static VkPhysicalDevice pick_device(VkInstance inst, int cuda_device, std::string& name, std::string& err) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, cuda_device) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "vk experts: cannot read CUDA" + std::to_string(cuda_device) + "'s properties";
            return {};
        }
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        if (n == 0) { err = "vk experts: the Vulkan loader sees no device"; return {}; }
        std::vector<VkPhysicalDevice> all(n);
        vkEnumeratePhysicalDevices(inst, &n, all.data());
        for (VkPhysicalDevice pd : all) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &pci;
            vkGetPhysicalDeviceProperties2(pd, &p2);
            if (p2.properties.vendorID != 0x10DE) continue;
            // cudaDeviceProp names bus, device and domain but no function (a GPU is function 0), so the
            // Vulkan side's function is reported but not compared.
            if ((int) pci.pciBus != p.pciBusID || (int) pci.pciDevice != p.pciDeviceID)
                continue;
            name = p2.properties.deviceName;
            return pd;
        }
        err = "vk experts: no Vulkan device at CUDA" + std::to_string(cuda_device) + "'s PCI address (" +
              std::to_string(p.pciDomainID) + ":" + std::to_string(p.pciBusID) + ":" +
              std::to_string(p.pciDeviceID) + ")";
        return {};
    }
};

// The header declares these for the pimpl; defined here, where Impl is complete - the destructor
// destroys the unique_ptr<Impl>, which needs the type.
VkExperts::VkExperts() = default;
VkExperts::~VkExperts() = default;

// Dequantize one canonical (Q2_0 pack) expert blob into the GU slot layout [2*FF][H] and the down
// layout [H][FF] (row-major, the same [rows][cols] order the CUDA helper's blobs keep).  The GU slot
// is BLOCKED: gate rows occupy [0, FF) and up rows [FF, 2*FF) -- the layout every GU shader reads
// (its `ubase = gbase + n*k` steps a whole n=kFF past the gate block).  The formula is
// `s2_expert_scalar`'s weight side: w[j] = ((code - 1) * d_w) with d_w the row's fp16 block scales.
static void dequant_q2_0_expert(const uint8_t* blob, float* gu, float* dn) {
    using namespace strata::kernels::cpu;
    for (int64_t r = 0; r < kFF; ++r) {   // gate row r -> gu[r], up row r -> gu[kFF + r]
        const uint8_t* gc = blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU;
        const uint8_t* gs = blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2;
        const uint8_t* uc = blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU;
        const uint8_t* us = blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2;
        float* wr = gu + (size_t) r * kH;
        float* ur = gu + (size_t) (kFF + r) * kH;
        for (int b = 0; b < SC_GU; ++b) {
            const float d_g = h2f(gs + 2 * b), d_u = h2f(us + 2 * b);
            for (int j = 0; j < QK; ++j) {
                const int o = b * QK + j;
                wr[o] = (float) (((gc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d_g;
                ur[o] = (float) (((uc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d_u;
            }
        }
    }
    for (int64_t r = 0; r < kH; ++r) {   // down row r (of H), reducing over FF
        const uint8_t* dc = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* ds = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        float* w = dn + (size_t) r * kFF;
        for (int b = 0; b < SC_D; ++b) {
            const float d = h2f(ds + 2 * b);
            for (int j = 0; j < QK; ++j)
                w[b * QK + j] = (float) (((dc[b * 16 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1) * d;
        }
    }
}

// A native pack's expert: ggml dequantization of each row of the three slices.  False (slot stays
// empty, the expert keeps running on the pool) for a format `dequant_row` does not handle, a Hadamard
// layer (the rotation is not implemented here), or an NVFP4 layer (its per-expert scales are).
static bool dequant_native_expert(const strata::kernels::cpu::NativeFmt& fmt, const uint8_t* blob,
                                  float* gu, float* dn) {
    using namespace strata::kernels::cpu;
    if (fmt.had_gu || fmt.had_d || fmt.tail_off != 0) return false;
    if (!strata::quant::can_dequant((strata::quant::Type) fmt.gu_type) ||
        !strata::quant::can_dequant((strata::quant::Type) fmt.d_type))
        return false;
    for (int64_t r = 0; r < fmt.n_ff; ++r) {   // gate rows [0,FF), up rows [FF,2FF): the GU slot's blocks
        if (!strata::quant::dequant_row((strata::quant::Type) fmt.gu_type, blob + (size_t) r * fmt.gu_row,
                                        gu + (size_t) r * fmt.n_embd, fmt.n_embd))
            return false;
        if (!strata::quant::dequant_row((strata::quant::Type) fmt.gu_type, blob + fmt.up_off + (size_t) r * fmt.gu_row,
                                        gu + (size_t) (fmt.n_ff + r) * fmt.n_embd, fmt.n_embd))
            return false;
    }
    for (int64_t r = 0; r < fmt.n_embd; ++r)   // down rows [H][FF]
        if (!strata::quant::dequant_row((strata::quant::Type) fmt.d_type, blob + fmt.down_off + (size_t) r * fmt.d_row,
                                        dn + (size_t) r * fmt.n_ff, fmt.n_ff))
            return false;
    return true;
}

bool VkExperts::open(int cuda_device, int slots, int64_t layers, int64_t experts,
                     const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                     const std::vector<const RemoteExperts*>& helpers, ExpertSource& source,
                     const std::vector<uint8_t>& claimed, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    impl_ = std::make_unique<Impl>();
    Impl& in = *impl_;
    try {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VKX(vkCreateInstance(&ici, nullptr, &in.inst_));
        in.pd_ = Impl::pick_device(in.inst_, cuda_device, name_, err);
        if (!in.pd_) {
            vkDestroyInstance(in.inst_, nullptr);
            in.inst_ = {};
            impl_.reset();
            return false;
        }
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(in.pd_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(in.pd_, &nq, qf.data());
        for (uint32_t i = 0; i < nq; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { in.qf_ = i; break; }

        // Ask, never assume (the safety note of tools/vk-helper/VULKAN-API.md): the shader variant,
        // the 0-copy arenas and the completion object are chosen from what THIS helper advertises,
        // with the f32 SIMT path as the floor.
        uint32_t ndext = 0;
        vkEnumerateDeviceExtensionProperties(in.pd_, nullptr, &ndext, nullptr);
        std::vector<VkExtensionProperties> dext(ndext);
        vkEnumerateDeviceExtensionProperties(in.pd_, nullptr, &ndext, dext.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : dext)
                if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        const bool a_host = has_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        const bool a_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        const bool a_prio = has_ext(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        // The f16-subgroup variant needs no device extension at all: subgroup operations (subgroupAdd)
        // are core Vulkan 1.1 and the SPIR-V's GL_KHR_shader_subgroup_arithmetic is a shader-side
        // capability the driver advertises through its supported subgroup ops, not something a device
        // create enables.  So this variant is gated on the helper's core version alone.
        VkPhysicalDeviceProperties vprops;
        vkGetPhysicalDeviceProperties(in.pd_, &vprops);
        const bool a_sub = vprops.apiVersion >= VK_API_VERSION_1_1;
        // An f16 cooperative-matrix form (f16 x f16 -> f32, 16x16x16, subgroup scope) is what the
        // tensor-core variant needs; Volta's NV coopmat registers none, so a V100 helper lands on
        // the f16-subgroup variant, and only a card without either keeps the f32 tiles.
        bool cm_form = false;
        if (has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
            auto get_cm = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) vkGetInstanceProcAddr(
                in.inst_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            if (get_cm) {
                uint32_t n = 0;
                if (get_cm(in.pd_, &n, nullptr) == VK_SUCCESS && n) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> props(n);
                    for (auto& p : props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    get_cm(in.pd_, &n, props.data());
                    for (const auto& p : props)
                        if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.MSize == 16 && p.NSize == 16 &&
                            p.KSize == 16 && p.scope == VK_SCOPE_SUBGROUP_KHR)
                            cm_form = true;
                }
            }
        }
        in.variant_ = cm_form ? 2 : (a_sub ? 1 : 0);
        const int64_t esz = in.variant_ != 0 ? 2 : 4;   // the arena's element size: half or float
        in.esz_ = (int) esz;
        in.kGUBytes = 2 * kFF * kH * esz;
        in.kDBytes = kH * kFF * esz;

        float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = in.qf_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        std::vector<const char*> want_exts;
        if (cm_form) want_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        if (a_host) want_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        if (a_budget) want_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if (a_prio) want_exts.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        // The f16 variants store weights and activations in half: storageBuffer16BitAccess is the
        // feature that makes that legal, and the coopmat variant needs its own feature bit on top.
        VkPhysicalDevice16BitStorageFeatures st16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        st16.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        cmf.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if (cm_form) {
            cmf.pNext = &st16;
            feats2.pNext = &cmf;
        } else if (in.variant_ == 1) {
            st16.pNext = nullptr;
            feats2.pNext = &st16;
        }
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t) want_exts.size();
        dci.ppEnabledExtensionNames = want_exts.data();
        // pEnabledFeatures must be NULL when a Features2 chain rides in pNext (and every basic
        // feature the f32 path used was default-off anyway - plain float compute needs none).
        dci.pNext = in.variant_ != 0 ? &feats2 : nullptr;
        VKX(vkCreateDevice(in.pd_, &dci, nullptr, &in.dev_));
        vkGetDeviceQueue(in.dev_, in.qf_, 0, &in.queue_);
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = in.qf_;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VKX(vkCreateCommandPool(in.dev_, &cpi, nullptr, &in.pool_));

        // Host-import alignment + the budget view, now that the extensions are enabled on the device.
        if (a_host) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT ihp{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2b.pNext = &ihp;
            vkGetPhysicalDeviceProperties2(in.pd_, &p2b);
            if (ihp.minImportedHostPointerAlignment > 0) {
                in.ext_host_mem_ = true;
                in.host_align_ = ihp.minImportedHostPointerAlignment;
            }
        }
        in.ext_priority_ = a_prio;
        if (a_budget) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2c{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2c.pNext = &budget;
            vkGetPhysicalDeviceProperties2(in.pd_, &p2c);
            for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; ++i) {
                in.dev_total_ += (double) budget.heapBudget[i] / 1073741824.0;
                in.dev_used_ += (double) budget.heapUsage[i] / 1073741824.0;
            }
        }
        // Timeline semaphore where the device core has one (1.2+): a submitted launch signals a value,
        // finish() waits for that value - no fence reset round-trips. Older drivers keep the fence.
        VkPhysicalDeviceProperties dprops;
        vkGetPhysicalDeviceProperties(in.pd_, &dprops);
        in.timeline_ = dprops.apiVersion >= VK_API_VERSION_1_2;
        if (in.timeline_) {
            VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            sti.initialValue = 0;
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            sci.pNext = &sti;
            VKX(vkCreateSemaphore(in.dev_, &sci, nullptr, &in.done_));
        }
        // (fence_ itself is created once below, next to the upload staging: the uploads use it on
        // every device, and the launch path uses it too when there is no timeline.)

        // buffers: two device-local weight arenas (GU reads gate+up as ONE blob, DOWN its own),
        // three pinned arenas sized to the window's worst case of dense rows - imported host RAM
        // when the driver lets us, so gather/scatter write the pages the GPU reads (0-copy).
        // The 16-row coopmat tiles read whole tiles at any base, so the pinned rows pad to a full
        // block past the cap; the pad is zeroed once here and read as zeros for ever.
        const int64_t cap_rows = kCapDense + 16;
        in.slots_ = std::max(1, slots);
        in.wgu_ = in.alloc((VkDeviceSize) in.slots_ * in.kGUBytes,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, nullptr, 0.0f);
        in.wdown_ = in.alloc((VkDeviceSize) in.slots_ * in.kDBytes,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, nullptr, 0.0f);
        in.a_h_ = in.host_arena((VkDeviceSize) cap_rows * kH * esz, &in.host_a_, (void**) &in.a_host);
        in.h_h_ = in.host_arena((VkDeviceSize) cap_rows * kFF * esz, &in.host_h_, (void**) &in.h_host);
        in.out_h_ = in.host_arena((VkDeviceSize) cap_rows * kH * esz, &in.host_out_, (void**) &in.out_host);
        if (in.variant_ != 0) {   // the f16 arenas: the same memory, half view
            in.a_host_h = (uint16_t*) in.a_host;
            in.h_host_h = (uint16_t*) in.h_host;
            in.out_host_h = (uint16_t*) in.out_host;
            in.a_host = in.h_host = in.out_host = nullptr;
        }

        // descriptors: both stages share one layout (W in, A in, R out); only the bound buffers differ.
        VkDescriptorSetLayoutBinding bnd[3]{};
        for (uint32_t i = 0; i < 3; i++)
            bnd[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 3;
        dli.pBindings = bnd;
        VKX(vkCreateDescriptorSetLayout(in.dev_, &dli, nullptr, &in.dsl_));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 2;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VKX(vkCreateDescriptorPool(in.dev_, &dpi, nullptr, &in.dpool_));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof(Pc)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &in.dsl_;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VKX(vkCreatePipelineLayout(in.dev_, &pli, nullptr, &in.playout_));

        auto pipeline = [&](const unsigned char* spv, size_t len) {
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = len;
            smi.pCode = reinterpret_cast<const uint32_t*>(spv);
            VkShaderModule sm;
            VKX(vkCreateShaderModule(in.dev_, &smi, nullptr, &sm));
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            st.module = sm;
            st.pName = "main";
            VkComputePipelineCreateInfo cpi2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpi2.stage = st;
            cpi2.layout = in.playout_;
            VkPipeline pipe;
            VKX(vkCreateComputePipelines(in.dev_, VK_NULL_HANDLE, 1, &cpi2, nullptr, &pipe));
            vkDestroyShaderModule(in.dev_, sm, nullptr);
            return pipe;
        };
        // The pipeline follows the variant the device probed for: coopmat tensor cores, the f16
        // subgroup reduction, or the f32 SIMT tiles.  Every pair shares the descriptor layout.
        in.pipe_gu_ = pipeline(in.variant_ == 2 ? expert_gu_cm_spv : in.variant_ == 1 ? expert_gu_sg_spv
                                                                                       : expert_gu_spv,
                               in.variant_ == 2 ? expert_gu_cm_spv_len : in.variant_ == 1 ? expert_gu_sg_spv_len
                                                                                          : expert_gu_spv_len);
        in.pipe_down_ = pipeline(in.variant_ == 2 ? expert_down_cm_spv : in.variant_ == 1 ? expert_down_sg_spv
                                                                                           : expert_down_spv,
                                 in.variant_ == 2 ? expert_down_cm_spv_len : in.variant_ == 1 ? expert_down_sg_spv_len
                                                                                              : expert_down_spv_len);

        auto mkset = [&](VkBuffer w, VkBuffer a, VkBuffer r) {
            VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            sai.descriptorPool = in.dpool_;
            sai.descriptorSetCount = 1;
            sai.pSetLayouts = &in.dsl_;
            VkDescriptorSet ds;
            VKX(vkAllocateDescriptorSets(in.dev_, &sai, &ds));
            VkDescriptorBufferInfo bi[3] = {{w, 0, VK_WHOLE_SIZE}, {a, 0, VK_WHOLE_SIZE}, {r, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet wr[3]{};
            for (int i = 0; i < 3; i++)
                wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, (uint32_t) i, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
            vkUpdateDescriptorSets(in.dev_, 3, wr, 0, nullptr);
            return ds;
        };
        in.set_gu_ = mkset(in.wgu_.b, in.a_h_.b, in.h_h_.b);
        in.set_down_ = mkset(in.wdown_.b, in.h_h_.b, in.out_h_.b);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = in.pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VKX(vkAllocateCommandBuffers(in.dev_, &cai, &in.cb_));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKX(vkCreateFence(in.dev_, &fci, nullptr, &in.fence_));

        // upload staging (one slot at a time): the dequant target is ALWAYS f32, sized by element
        // size 4 regardless of the variant; the f16 variants then convert it into a half staging.
        const VkDeviceSize stage_f32 = (VkDeviceSize) 2 * kFF * kH * 4 + (VkDeviceSize) kH * kFF * 4;
        Buf stage = in.alloc(stage_f32,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        Buf stage16{};
        if (in.variant_ != 0)
            stage16 = in.alloc((VkDeviceSize) in.kGUBytes + in.kDBytes,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkCommandBuffer upcb;
        {
            VkCommandBufferAllocateInfo u{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            u.commandPool = in.pool_;
            u.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            u.commandBufferCount = 1;
            VKX(vkAllocateCommandBuffers(in.dev_, &u, &upcb));
        }

        in.slot_of.assign((size_t) layers * (size_t) experts, -1);
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        int32_t slot = 0;
        for (const auto& pair : ranked) {
            if ((int64_t) slot >= in.slots_) break;
            const int64_t l = pair.first, e = pair.second;
            if (l < 0 || l >= layers || e < 0 || e >= experts) continue;
            const size_t index = (size_t) l * (size_t) experts + (size_t) e;
            if (!claimed.empty() && claimed[index]) continue;
            if (primary.slot_of(l, (int32_t) e) >= 0) continue;
            bool taken = false;
            for (const RemoteExperts* h : helpers)
                if (h && h->holds(l, (int32_t) e)) { taken = true; break; }
            if (taken) continue;
            if (in.slot_of[index] >= 0) continue;
            const uint8_t* blob = source.blob(l, e);
            if (blob == nullptr) continue;
            // one slot of f32 weights, into the f32 staging (the GU slot is [2*FF][H], down follows)
            float* gu = (float*) stage.map;
            float* dn = gu + (size_t) 2 * kFF * kH;
            bool ok = false;
            if (lay.native) {
                ok = dequant_native_expert(lay.fmt[(size_t) l], blob, gu, dn);
            } else {
                dequant_q2_0_expert(blob, gu, dn);
                ok = true;
            }
            if (!ok) continue;   // a format this tier does not compute: the pool keeps it
            // The half variants keep the arenas in f16: convert the f32 staging into the half one.
            // In both stagings the down blob sits gvb bytes past the gate/up blob, so the copies below
            // are element-size agnostic once the source buffer and slot sizes are picked.
            const VkDeviceSize gvb = in.kGUBytes, db = in.kDBytes;
            VkBuffer src = stage.b;
            if (in.variant_ != 0) {
                uint16_t* g16 = (uint16_t*) stage16.map;
                uint16_t* d16 = g16 + (size_t) 2 * kFF * kH;
                const size_t ng = (size_t) 2 * kFF * kH, nd = (size_t) kH * kFF;
                for (size_t j = 0; j < ng; ++j) g16[j] = f2h(gu[j]);
                for (size_t j = 0; j < nd; ++j) d16[j] = f2h(dn[j]);
                src = stage16.b;
            }
            // copy it to the slot
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKX(vkBeginCommandBuffer(upcb, &bi));
            VkBufferCopy c1{0, (VkDeviceSize) slot * gvb, gvb};
            vkCmdCopyBuffer(upcb, src, in.wgu_.b, 1, &c1);
            VkBufferCopy c2{gvb, (VkDeviceSize) slot * db, db};
            vkCmdCopyBuffer(upcb, src, in.wdown_.b, 1, &c2);
            VKX(vkEndCommandBuffer(upcb));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &upcb;
            VKX(vkQueueSubmit(in.queue_, 1, &si, in.fence_));
            VKX(vkWaitForFences(in.dev_, 1, &in.fence_, VK_TRUE, UINT64_MAX));
            VKX(vkResetFences(in.dev_, 1, &in.fence_));
            in.slot_of[index] = slot;
            ++slot;
        }
        vkFreeCommandBuffers(in.dev_, in.pool_, 1, &upcb);
        vkDestroyBuffer(in.dev_, stage.b, nullptr);
        vkFreeMemory(in.dev_, stage.m, nullptr);
        if (stage16.b) { vkDestroyBuffer(in.dev_, stage16.b, nullptr); vkFreeMemory(in.dev_, stage16.m, nullptr); }

        resident_ = slot;
        gib_ = ((double) in.slots_ * (in.kGUBytes + in.kDBytes)) / 1073741824.0;
        if (slot == 0) {
            err = "vk experts: none of the ranked pairs is computable on Vulkan by this tier "
                  "(unsupported expert format, or every pair is already cached elsewhere)";
            close();
            return false;
        }
        const char* vname = in.variant_ == 2 ? "coopmat f16" : in.variant_ == 1 ? "subgroup f16" : "f32 tiles";
        std::fprintf(stderr, "strata generate: Vulkan expert tier on %s (CUDA%d): %lld of %d slots held "
                             "(%.2f GiB of %s weights%s) in %.1f s\n",
                     name_.c_str(), cuda_device, (long long) slot, in.slots_, gib_, vname,
                     in.ext_host_mem_ ? ", host-imported arenas" : "",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    } catch (const std::string& e) {
        err = e;
        close();
        return false;
    } catch (const std::exception& e) {
        err = std::string("vk experts: ") + e.what();
        close();
        return false;
    }
}

void VkExperts::close() {
    if (!impl_) return;
    impl_->destroy_dev();
    if (impl_->inst_) { vkDestroyInstance(impl_->inst_, nullptr); impl_->inst_ = {}; }
    impl_.reset();
    resident_ = 0;
    gib_ = 0;
}

bool VkExperts::valid() const { return impl_ != nullptr && resident_ > 0; }

bool VkExperts::holds(int64_t layer, int32_t expert) const {
    if (!valid() || layer < 0 || expert < 0) return false;
    const int64_t n_layers = strata::core::kCompiledGeometry.n_layers;
    const int64_t n_expert = strata::core::kCompiledGeometry.n_expert;
    if (layer >= n_layers || expert >= n_expert) return false;
    return impl_->slot_of[(size_t) layer * (size_t) n_expert + (size_t) expert] >= 0;
}

bool VkExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                      const int32_t* kind, const int32_t* primary_res, std::string& err) {
    using namespace std::chrono;
    const auto c0 = steady_clock::now();
    if (!valid()) { err = "the Vulkan expert tier is not open"; return false; }
    const int64_t n = n_tok * k;
    if (n <= 0 || n > kCapDense || n_tok > strata::kernels::kWindowMaxT ||
        k != (int64_t) strata::core::kCompiledGeometry.n_expert_used || layer < 0 ||
        layer >= (int64_t) strata::core::kCompiledGeometry.n_layers) {
        err = "vk experts: invalid layer, routing width or window size";
        return false;
    }
    Impl& in = *impl_;
    const int64_t n_expert = strata::core::kCompiledGeometry.n_expert;
    if ((int64_t) owned_.size() < n) owned_.resize((size_t) n);
    std::fill_n(owned_.begin(), (size_t) n, (uint8_t) 0);
    in.experts_.clear();
    in.dense_row_.clear();
    in.n_dense_ = 0;

    // Claim: a CPU-candidate entry (kind -1, or null kind on the one-token path) of an expert this
    // tier's slot table holds and the primary cache does not.  Rows are gathered per expert into the
    // dense arenas; the activation row is duplicated per dense row (x_pin[d] = x[tok(d)]).
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert) continue;
        if (primary_res && primary_res[(size_t) layer * (size_t) n_expert + (size_t) e] >= 0) continue;
        const int32_t slot = in.slot_of[(size_t) layer * (size_t) n_expert + (size_t) e];
        if (slot < 0) continue;
        owned_[(size_t) i] = 1;
        int32_t idx = -1;   // this expert's group in experts_
        for (size_t g = 0; g < in.experts_.size(); ++g)
            if (in.experts_[g].slot == slot) { idx = (int32_t) g; break; }
        if (idx < 0) {
            in.experts_.push_back({slot, (int32_t) in.n_dense_, (int32_t) in.n_dense_});
            idx = (int32_t) in.experts_.size() - 1;
        }
        in.experts_[(size_t) idx].m = (int32_t) ++in.n_dense_;
        in.dense_row_.push_back((int32_t) i);
    }
    computed_ += (int64_t) in.experts_.size();
    if (in.experts_.empty()) {
        ms_begin_ += duration<double, std::milli>(steady_clock::now() - c0).count();
        return true;
    }
    // Gather the activations: dense row d is the token row of entry dense_row_[d].  gather_row stores
    // it as float or half depending on the shader variant (the arena's element type).
    for (int64_t d = 0; d < in.n_dense_; ++d)
        in.gather_row(d, x + (size_t) (in.dense_row_[(size_t) d] / k) * kH);

    // Record this layer's one command buffer: every expert's GU dispatch, one device-wide barrier,
    // then every DOWN dispatch (queue order orders the h rows).
    try {
        VKX(vkResetCommandBuffer(in.cb_, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKX(vkBeginCommandBuffer(in.cb_, &bi));
        // Per-variant geometry, exactly as the oracle in tools/vk-shaders/vk_kernels_test.cpp runs it:
        //   - the coopmat variant (2) tiles 16x16x16: kTiles = k/16, one workgroup per 16 rows x 16 cols;
        //   - the f32 SIMT variant (0) tiles 32: kTiles = k/32, 16 rows x 32 cols per workgroup;
        //   - the f16 subgroup variant (1) runs one subgroup per output element: one row x one col.
        const int kdiv = in.esz_ == 2 ? 16 : 32;                 // the k-tile width baked into kTiles
        const int coldiv = in.variant_ == 0 ? 32 : (in.variant_ == 2 ? 16 : 1);
        const int rowdiv = in.variant_ == 1 ? 1 : 16;            // subgroup: one dense row per workgroup
        vkCmdBindPipeline(in.cb_, VK_PIPELINE_BIND_POINT_COMPUTE, in.pipe_gu_);
        vkCmdBindDescriptorSets(in.cb_, VK_PIPELINE_BIND_POINT_COMPUTE, in.playout_, 0, 1, &in.set_gu_, 0, nullptr);
        for (const auto& gr : in.experts_) {
            const Pc pc{(uint32_t) gr.slot, (uint32_t) gr.base, (uint32_t) gr.m, (uint32_t) kH, (uint32_t) kFF,
                        (uint32_t) (kH / kdiv)};
            vkCmdPushConstants(in.cb_, in.playout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pc), &pc);
            const uint32_t dx = (uint32_t) (rowdiv == 16 ? (gr.m - gr.base + 15) / 16 : (gr.m - gr.base));
            vkCmdDispatch(in.cb_, dx, (uint32_t) (kFF / coldiv), 1);
        }
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(in.cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(in.cb_, VK_PIPELINE_BIND_POINT_COMPUTE, in.pipe_down_);
        vkCmdBindDescriptorSets(in.cb_, VK_PIPELINE_BIND_POINT_COMPUTE, in.playout_, 0, 1, &in.set_down_, 0, nullptr);
        for (const auto& gr : in.experts_) {
            const Pc pc{(uint32_t) gr.slot, (uint32_t) gr.base, (uint32_t) gr.m, (uint32_t) kFF, (uint32_t) kH,
                        (uint32_t) (kFF / kdiv)};
            vkCmdPushConstants(in.cb_, in.playout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pc), &pc);
            const uint32_t dx = (uint32_t) (rowdiv == 16 ? (gr.m - gr.base + 15) / 16 : (gr.m - gr.base));
            vkCmdDispatch(in.cb_, dx, (uint32_t) (kH / coldiv), 1);
        }
        VKX(vkEndCommandBuffer(in.cb_));
        in.submit(in.cb_);
    } catch (const std::string& e) {
        err = e;
        return false;
    }
    launched_layers_++;
    returned_bytes_ += (uint64_t) in.n_dense_ * kH * sizeof(float);
    full_row_bytes_ += (uint64_t) n * kH * sizeof(float);
    ms_begin_ += duration<double, std::milli>(steady_clock::now() - c0).count();
    return true;
}

bool VkExperts::finish(float* out, std::string& err) {
    using namespace std::chrono;
    if (!valid()) return true;
    Impl& in = *impl_;
    if (in.experts_.empty()) return true;
    const auto w0 = steady_clock::now();
    try {
        in.wait_done();   // the timeline value begin()'s submit signaled, or the fence fallback
    } catch (const std::string& e) {
        err = e;
        return false;
    }
    ms_wait_ += duration<double, std::milli>(steady_clock::now() - w0).count();
    // scatter the dense rows back to the routed rows they belong to (RemoteExperts::finish's job, same),
    // reading the result arena as float or half to match the variant.
    for (size_t d = 0; d < in.dense_row_.size(); ++d)
        in.scatter_row((int64_t) d, out + (size_t) in.dense_row_[d] * kH);
    in.experts_.clear();
    return true;
}

#endif  // STRATA_HAVE_VULKAN

}  // namespace strata::core
