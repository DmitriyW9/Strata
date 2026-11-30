#pragma once

// strata/core/vk_experts.hpp - a helper-GPU expert tier on VULKAN, returning rows through host memory.
//
// WHY VULKAN ON A CUDA ENGINE.  The pair this engine serves on (Volta + Ada, closed driver 580) refuses
// CUDA P2P in every direction, so every second-card expert returns GPU -> host -> GPU anyway
// (`RemoteExperts` does exactly that with pinned rows).  Vulkan reaches the same host memory with the
// same zero-copy semantics on a second CUDA device WITHOUT any cross-device CUDA registration, and the
// PoC (`tools/vk-helper`) measured the expert GEMM on the verify-window shape at ~7x the CPU pool with
// the plain host return - no dma-buf, no patched nvidia-drm, no CUPTI.  The compute card reads the
// activation rows from host memory and writes result rows back to host memory; the primary's pool-side
// combine then reads them over PCIe like every other CPU-pool row.
//
// THE CONTRACT IS `RemoteExperts`'s classical protocol, deliberately:  open() fills a slot table from
// the ranked pairs the primary cache does not hold (dequantizing each expert blob to f32 into the
// helper's VRAM); begin(layer, ...) claims the routing entries whose (layer, expert) sits in a slot and
// are not already claimed (kind -1) nor a primary hit; owns(i) reports the claim; finish(out) waits for
// the GPU and copies each owned entry's row into `out + i * H`.  Everything else - the plan, the PCIe
// share, the hits - stays exactly as it is, so this tier coexists with the CUDA tiers (it is asked AFTER
// them and takes only what they left) and falls back to the CPU pool for every expert it does not hold.
//
// ARITHMETIC: f32 gate/up/down with the engine's own dequantizations (`strata::quant::dequant_row` for
// a native pack, the Q2_0 pack parser for the canonical blob), so it is CLOSE to the pool's quantized
// kernels but NOT bitwise equal to them: the same statement `--peer-device` makes of its CUDA experts.
// A layer the tier cannot serve (Hadamard-rotated blobs, NVFP4 tails, a type dequant_row lacks) is
// simply never resident: those rows keep running on the pool, unchanged.
//
// The header carries no Vulkan types: the implementation is behind a pimpl so this header stays in the
// portable tree.  An engine built without Vulkan headers/loader/glslc reports that on open() and the
// flag is refused; the flag itself is always visible so a config moves between builds predictably.
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

class ExpertSource;
class ExpertCache;
class RemoteExperts;

/// One helper GPU's expert tier over Vulkan.  Not thread-safe, exactly like `RemoteExperts`: the serve
/// loop calls begin/owns/finish in order on the pool thread.
class VkExperts {
public:
    VkExperts();
    ~VkExperts();
    VkExperts(const VkExperts&) = delete;
    VkExperts& operator=(const VkExperts&) = delete;

    /// Open the Vulkan device that is the CUDA device `cuda_device` (matched by PCI bus id, so the
    /// tier lands on the helper card regardless of enumeration order) and fill up to `slots` expert
    /// slots from `ranked` in order: pairs the primary cache holds, pairs in `claimed`, and pairs any
    /// already-open CUDA `helpers` tier holds are skipped.  `source` supplies the blobs (f32 copies are
    /// made at open, like the CUDA tier).  False with `err` when Vulkan is unavailable in this build,
    /// the device is missing, VRAM is short or no ranked pair is supported.
    bool open(int cuda_device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
              const std::vector<const RemoteExperts*>& helpers, ExpertSource& source,
              const std::vector<uint8_t>& claimed, std::string& err);
    void close();
    /// The tier is open with at least one resident expert.
    bool valid() const;

    /// The layer's routing entries this tier serves.  Same shape and same rules as `RemoteExperts::begin`:
    /// `kind` may be null (the one-token path builds it), entries with kind != -1 or a primary-cache hit
    /// are never claimed.  Computes the claimed rows on the GPU (fenced by `finish`); returns with the
    /// work in flight.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
               const int32_t* kind, const int32_t* primary_res, std::string& err);
    bool owns(int64_t index) const { return owned_[(size_t) index] != 0; }
    /// This tier's slot table holds (layer, expert): begin() will take its rows unless the plan gave them away.
    bool holds(int64_t layer, int32_t expert) const;
    /// Wait for the layer's work and copy each owned entry's row to `out + index * H`.  A no-op when the
    /// layer claimed nothing.
    bool finish(float* out, std::string& err);

    int64_t resident() const { return resident_; }
    double gib() const { return gib_; }
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }
    const std::string& device_name() const { return name_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    // Claim state (tiny; outside the pimpl so owns() stays in the header).
    std::vector<uint8_t> owned_;
    int64_t resident_ = 0;
    double gib_ = 0;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    std::string name_;
};

}  // namespace strata::core
