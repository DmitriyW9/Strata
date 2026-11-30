// vk-helper: a Vulkan "expert helper" PoC for Strata's two-GPU tier.
//
// Strata runs on two CUDA cards (here: RTX 4070 SUPER + Tesla V100). CUDA P2P
// between a Volta and an Ada card is refused by the closed driver, so every row
// the second card computes returns GPU -> host -> GPU. The patched nvidia-drm
// (peer_vidmem_dmabuf=1) shares video memory between the two cards as a dma-buf,
// but only Vulkan can touch it:
// ../../../how-to-enable-p2p-on-nvidia-gpus/docs/volta-dmabuf.md
//
// This PoC times the same expert GEMM (Strata's verify-window shape) with three
// return paths:
//   Host     - the kernel writes into the compute card's host-visible memory.
//   Copyback - the kernel writes into its VRAM, a copy engine pushes the rows
//              into the owner card's arena (a write across the card).
//   Hidden   - the kernel's epilogue writes straight into the owner's arena,
//              imported as a dma-buf: the rows never touch host memory.
// against a CPU-pool reference on the same rows.
//
// One process, two Vulkan devices. The "owner" device (V100 in PCI order #1)
// exports R's arena as a dma-buf standing in for the CUDA primary's VRAM; the
// "compute" device (4070 SUPER, #0) imports it and runs the shader. The host
// plays Strata's pool thread: pinned control words + vkQueueSubmit only.
#pragma once

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace vkhelper {

enum class Return { Host, Copyback, Hidden };

struct Config {
    int ownerIndex = 1;    // NVIDIA GPUs in PCI order: 1 = Tesla V100 (the CUDA primary)
    int computeIndex = 0;  // 0 = RTX 4070 SUPER (the helper card)
    int slots = 32;        // experts in the weight arena
    int rowsPerReq = 16;   // verify-window rows per dispatch
    int64_t k = 2048;      // n_embd  (multiple of 32)
    int64_t n = 1408;      // n_ff    (multiple of 32)
    int64_t rows = 1024;   // result arena rows
};

struct Buf {
    VkBuffer b{};
    VkDeviceMemory m{};
    void* map = nullptr;
};

class Helper {
public:
    explicit Helper(const Config& cfg);  // throws std::string on failure
    ~Helper();

    void upload_weights(int slot, const float* w);
    float* a_rows() { return static_cast<float*>(bufA_.map); }
    const float* out_host() const { return static_cast<const float*>(bufRHost_.map); }

    // One expert: rows [slot*rowsPerReq, +rowsPerReq) of A x slot's weights -> R.
    // Command buffers are pre-recorded; per call the host writes seq into the
    // pinned word and submits.
    void submit(int slot, uint32_t seq, Return ret);
    void wait_device();  // fence + reset: the rows and the echo word are down

    // The owner copies rows of its arena (written across the card) to its own mapped
    // staging: how the primary would read rows its helper put into its VRAM. One
    // call's rows = one slot; all = every slot (for the reference check).
    const float* owner_read_hidden(int slot);
    const float* owner_read_hidden_all();

    // The HOST path's other half: the primary takes the rows from host memory into
    // its own VRAM (Strata's peer tier leaves them pinned and CUDA copies/reads them
    // across PCIe). Timed as part of the HOST call so every path ends the same way:
    // rows standing in the primary's video memory.
    void owner_consume_host(const float* rows, int64_t nFloats);

private:
    struct Pc {
        uint32_t slot, base, m, k, n, kTiles;
    };

    Buf alloc(VkDevice dev, VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
              VkMemoryPropertyFlags avoid, bool exportable, int importFd = -1);

    Config cfg_;
    VkInstance inst_{};
    VkPhysicalDevice pdOwner_{}, pdCompute_{};
    VkDevice devOwner_{}, devCompute_{};
    VkQueue queueCompute_{}, queueOwner_{};
    VkCommandPool poolCompute_{}, poolOwner_{};

    Buf weights_{}, bufA_{}, bufRHost_{}, bufRLocal_{}, bufRHidden_{}, bufRImport_{}, seq_{}, stage_{}, dstConsume_{};
    uint32_t* seqHost_ = nullptr;  // mapped seq_: word0 = request number, word1 = echo
    int fdHidden_ = -1;

    VkDescriptorSetLayout dsl_{};
    VkDescriptorPool dpool_{};
    VkPipelineLayout playout_{};
    VkPipeline pipe_{};
    std::vector<VkCommandBuffer> cbHost_, cbHidden_, cbCopyback_;
    VkFence fence_{};
};

}  // namespace vkhelper
