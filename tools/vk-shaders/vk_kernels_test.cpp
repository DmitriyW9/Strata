// tools/vk-shaders/vk_kernels_test.cpp - standalone numeric harness for the Vulkan expert shaders.
//
// Compiles every expert_{gu,down}[,_cm,_sg].comp variant with glslc, runs a two-expert, three-row
// GU -> DOWN chain on a chosen device (default: the one whose name matches argv), and compares every
// stage against a CPU oracle: f32 shaders against the float reference, f16 variants against the same
// reference computed over half-rounded weights and activations (the representation they really see).
//
// It also pins down the GU weight-arena contract the shaders assume: gate rows [0,FF) then up rows
// [FF,2FF), BLOCKED, not interleaved - the harness builds the arena that way from (gate, up) row
// pairs, exactly what the host dequant must produce.
//
// Build:  g++ -O2 -std=c++17 vk_kernels_test.cpp -o vk_kernels_test -lvulkan
// Run:    ./vk_kernels_test [device-name-substring]   (needs glslc in PATH; ~60 MiB VRAM)

#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

static constexpr int FF = 640;   // n_ff   (GU output width / DOWN reduction width)
static constexpr int H = 2560;   // n_embd (GU reduction width / DOWN output width)

#define VKX(x)                                                                                                    \
    do {                                                                                                          \
        const VkResult r_ = (x);                                                                                  \
        if (r_ != VK_SUCCESS) {                                                                                   \
            std::fprintf(stderr, "FATAL %s -> VkResult %d\n", #x, (int) r_);                                     \
            std::exit(2);                                                                                         \
        }                                                                                                         \
    } while (0)

// ---------------------------------------------------------------- fp16 (RNE), portable

static uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return uint16_t(sign | 0x7C00u | (m ? 0x200u : 0u));            // inf / overflow -> inf
    if (e <= 0) {                                                                  // subnormal / zero
        if (e < -10) return uint16_t(sign);
        m |= 0x800000u;
        const uint32_t shift = uint32_t(14 - e);
        uint32_t r = m >> shift;
        if ((m >> (shift - 1)) & 1u) r++;                                         // round ties to even step
        return uint16_t(sign | r);
    }
    uint32_t r = (uint32_t(e) << 10) | (m >> 13);
    if ((m >> 12) & 1u) r++;                                                     // round to nearest even
    return uint16_t(sign | r);
}

static float h2f_(uint16_t h) {
    const uint32_t sign = (uint32_t(h) >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = sign << 31;
        } else {
            uint32_t ee = 127 - 15 + 1, mm = m;
            while (!(mm & 0x400u)) { mm <<= 1; --ee; }
            f = (sign << 31) | (ee << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        f = (sign << 31) | 0x7F800000u | (m << 13);
    } else {
        f = (sign << 31) | ((e - 15 + 127) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// ---------------------------------------------------------------- small utils

static std::vector<char> read_file(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

static void write_file(const std::string& p, const std::vector<char>& d) {
    std::ofstream out(p, std::ios::binary);
    out.write(d.data(), (std::streamsize) d.size());
}

struct Pc {
    uint32_t slot, base, m, k, n, kTiles;
};

// ---------------------------------------------------------------- Vulkan fixture

struct Buf {
    VkBuffer b{};
    VkDeviceMemory m{};
    void* map = nullptr;
};

struct Fix {
    VkInstance inst{};
    VkPhysicalDevice pd{};
    VkDevice dev{};
    VkQueue q{};
    uint32_t qf = 0;
    VkCommandPool pool{};
    VkFence fence{};
    bool coop = false;

    Buf alloc(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags want) {
        Buf buf;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bytes;
        bci.usage = usage;
        VKX(vkCreateBuffer(dev, &bci, nullptr, &buf.b));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buf.b, &req);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++) {
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & want) == want) type = i;
        }
        if (type == UINT32_MAX) throw std::string("no memory type");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        VKX(vkAllocateMemory(dev, &mai, nullptr, &buf.m));
        VKX(vkBindBufferMemory(dev, buf.b, buf.m, 0));
        if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            VKX(vkMapMemory(dev, buf.m, 0, VK_WHOLE_SIZE, 0, &buf.map));
        return buf;
    }

    void open(const char* want_name) {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VKX(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> all(n);
        vkEnumeratePhysicalDevices(inst, &n, all.data());
        const char* needle = want_name && *want_name ? want_name : "4070";
        for (VkPhysicalDevice p : all) {
            VkPhysicalDeviceProperties pr;
            vkGetPhysicalDeviceProperties(p, &pr);
            if (std::strstr(pr.deviceName, needle)) { pd = p; break; }
        }
        if (!pd) { std::fprintf(stderr, "no device matching '%s'\n", needle); std::exit(2); }
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(pd, &pr);
        std::fprintf(stderr, "harness device: %s\n", pr.deviceName);
        // The cooperative-matrix query is instance-level and not in every loader header: fetch it
        // through the instance (same workaround the engine-side probe uses).
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getcm =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) vkGetInstanceProcAddr(
                inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (getcm) {
            uint32_t cn = 0;
            if (getcm(pd, &cn, nullptr) == VK_SUCCESS && cn) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cms(cn);
                for (auto& c : cms) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                getcm(pd, &cn, cms.data());
                for (const auto& c : cms)
                    if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.MSize == 16 && c.NSize == 16 &&
                        c.KSize == 16 && c.scope == VK_SCOPE_SUBGROUP_KHR)
                        coop = true;
            }
        }
        std::fprintf(stderr, "cooperativeMatrix: %d\n", (int) coop);

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf_(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf_.data());
        for (uint32_t i = 0; i < nq; ++i)
            if (qf_[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
        float prio = 1.f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = qf;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        const char* dext[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qi;
        dci.enabledExtensionCount = coop ? 1u : 0u;
        dci.ppEnabledExtensionNames = dext;
        VKX(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qf, 0, &q);
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = qf;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VKX(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKX(vkCreateFence(dev, &fci, nullptr, &fence));
    }

    VkPipeline pipeline(const std::string& spv_path) {
        const std::vector<char> code = read_file(spv_path);
        if (code.empty()) { std::fprintf(stderr, "missing %s\n", spv_path.c_str()); std::exit(2); }
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule sm;
        VKX(vkCreateShaderModule(dev, &smi, nullptr, &sm));
        VkDescriptorSetLayoutBinding bnd[3]{};
        for (uint32_t i = 0; i < 3; i++)
            bnd[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 3;
        dli.pBindings = bnd;
        VkDescriptorSetLayout dsl;
        VKX(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof(Pc)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VkPipelineLayout pl;
        VKX(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        st.module = sm;
        st.pName = "main";
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = st;
        cpi.layout = pl;
        VkPipeline pipe;
        VKX(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
        vkDestroyShaderModule(dev, sm, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        return pipe;
    }
};

// One variant run: bind W/A/R, dispatch two expert groups (3 rows each), fence, return R.
struct Runner {
    Fix& fix;
    VkPipeline pipe;
    Buf w, a, r;
    VkDescriptorSetLayout dsl{};
    VkDescriptorPool dpool{};
    VkPipelineLayout playout{};
    VkDescriptorSet set{};

    Runner(Fix& f_, VkPipeline p_, Buf w_, Buf a_, Buf r_)
        : fix(f_), pipe(p_), w(w_), a(a_), r(r_) {
        VkDescriptorSetLayoutBinding bnd[3]{};
        for (uint32_t i = 0; i < 3; i++)
            bnd[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 3;
        dli.pBindings = bnd;
        VKX(vkCreateDescriptorSetLayout(fix.dev, &dli, nullptr, &dsl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VKX(vkCreateDescriptorPool(fix.dev, &dpi, nullptr, &dpool));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof(Pc)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VKX(vkCreatePipelineLayout(fix.dev, &pli, nullptr, &playout));
        VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sai.descriptorPool = dpool;
        sai.descriptorSetCount = 1;
        sai.pSetLayouts = &dsl;
        VKX(vkAllocateDescriptorSets(fix.dev, &sai, &set));
        VkDescriptorBufferInfo bi[3] = {{w.b, 0, VK_WHOLE_SIZE}, {a.b, 0, VK_WHOLE_SIZE}, {r.b, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet wr[3]{};
        for (int i = 0; i < 3; i++)
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, (uint32_t) i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
        vkUpdateDescriptorSets(fix.dev, 3, wr, 0, nullptr);
    }

    // groups: (slot, base, m) pairs exclusive-m; tile widths: x = rows per block, y = cols per block
    void run(const std::vector<Pc>& groups, uint32_t row_div, uint32_t col_div_y) {
        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = fix.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VKX(vkAllocateCommandBuffers(fix.dev, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKX(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &set, 0, nullptr);
        for (const Pc& pc : groups) {
            vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pc), &pc);
            const uint32_t dx = row_div == 16u ? (pc.m - pc.base + 15) / 16u : (pc.m - pc.base);
            vkCmdDispatch(cb, dx, col_div_y, 1);
        }
        VKX(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKX(vkQueueSubmit(fix.q, 1, &si, fix.fence));
        VKX(vkWaitForFences(fix.dev, 1, &fix.fence, VK_TRUE, UINT64_MAX));
        VKX(vkResetFences(fix.dev, 1, &fix.fence));
        vkFreeCommandBuffers(fix.dev, fix.pool, 1, &cb);
    }
};

// ---------------------------------------------------------------- the numeric chain

// Two experts (slots 0 and 1), three dense rows each; the GU arenas are BLOCKED as the shader
// contract requires (gate [0,FF) then up [FF,2FF)); activations A rows 0..2 -> expert 0, 3..5 -> 1.
int main(int argc, char** argv) {
    Fix fix;
    fix.open(argc > 1 ? argv[1] : nullptr);

    const int M = 6;  // dense rows total
    std::vector<float> gate0(FF * H), up0(FF * H), dwn0(H * FF), gate1(FF * H), up1(FF * H), dwn1(H * FF);
    std::vector<float> x(M * H);
    auto rnd = [](uint32_t& s) {
        s = s * 1664525u + 1013904223u;
        return ((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
    };
    uint32_t s = 12345u;
    for (auto* v : {&gate0, &up0, &dwn0, &gate1, &up1, &dwn1, &x})
        for (auto& f : *v) f = 0.25f * rnd(s);

    // The f16 representation the cm/sg variants really see: half-round every input once.
    auto f16 = [](const std::vector<float>& v) {
        std::vector<uint16_t> o(v.size());
        for (size_t i = 0; i < v.size(); i++) o[i] = f2h(v[i]);
        return o;
    };
    auto hexp = [](const std::vector<uint16_t>& v) {
        std::vector<float> o(v.size());
        for (size_t i = 0; i < v.size(); i++) o[i] = h2f_(v[i]);
        return o;
    };

    // Reference chain in float, over a given representation. quant_h: the f16 variants store the
    // intermediate in half, so DOWN must see half-rounded h - the oracle models the storage, not luck.
    auto chain = [&](const std::vector<float>& g0, const std::vector<float>& u0,
                     const std::vector<float>& w0, const std::vector<float>& g1,
                     const std::vector<float>& u1, const std::vector<float>& w1,
                     const std::vector<float>& xa, std::vector<float>& h, std::vector<float>& out,
                     bool quant_h) {
        h.assign((size_t) M * FF, 0.f);
        out.assign((size_t) M * H, 0.f);
        const std::vector<float>* G[2] = {&g0, &g1};
        const std::vector<float>* U[2] = {&u0, &u1};
        const std::vector<float>* D[2] = {&w0, &w1};
        for (int d = 0; d < M; ++d) {
            const int slot = d < 3 ? 0 : 1;
            const std::vector<float>& gg = *G[slot];
            for (int r = 0; r < FF; ++r) {
                double gt = 0, ut = 0;
                const float *gr = &gg[(size_t) r * H], *ur = &(*U[slot])[(size_t) r * H], *xr = &xa[(size_t) d * H];
                for (int j = 0; j < H; ++j) { gt += (double) gr[j] * xr[j]; ut += (double) ur[j] * xr[j]; }
                h[(size_t) d * FF + r] = (float) ((gt / (1.0 + std::exp(-gt))) * ut);
            }
            if (quant_h)
                for (auto& v : h) v = h2f_(f2h(v));
            for (int r = 0; r < H; ++r) {
                double acc = 0;
                const float* dr = &(*D[slot])[(size_t) r * FF];
                const float* hr = &h[(size_t) d * FF];
                for (int j = 0; j < FF; ++j) acc += (double) dr[j] * hr[j];
                out[(size_t) d * H + r] = (float) acc;
            }
        }
    };

    std::vector<float> h_ref, out_ref, h_f16ref, out_f16ref;
    chain(gate0, up0, dwn0, gate1, up1, dwn1, x, h_ref, out_ref, false);
    {
        const auto g0 = hexp(f16(gate0)), u0 = hexp(f16(up0)), d0 = hexp(f16(dwn0));
        const auto g1 = hexp(f16(gate1)), u1 = hexp(f16(up1)), d1 = hexp(f16(dwn1));
        const auto xh = hexp(f16(x));
        chain(g0, u0, d0, g1, u1, d1, xh, h_f16ref, out_f16ref, true);
    }

    // ---------- compile every variant ----------
    const char* names[] = {"expert_gu", "expert_down", "expert_gu_cm", "expert_down_cm",
                           "expert_gu_sg", "expert_down_sg"};
    std::vector<std::string> spv;
    for (const char* n : names) {
        const std::string comp = std::string(n) + ".comp";
        const std::string out = std::string("/tmp/vkht_") + n + ".spv";
        std::string cmd = "glslc --target-env=vulkan1.3 -O " + comp + " -o " + out;
        if (std::system(cmd.c_str()) != 0) { std::fprintf(stderr, "glslc failed: %s\n", n); return 2; }
        spv.push_back(out);
    }

    // ---------- arenas ----------
    const bool f16_variant[6] = {false, false, true, true, true, true};
    auto upload = [&](const void* src, size_t bytes, Buf& dst) {
        Buf stage = fix.alloc(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::memcpy(stage.map, src, bytes);
        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = fix.pool;
        cai.commandBufferCount = 1;
        VKX(vkAllocateCommandBuffers(fix.dev, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKX(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy c{0, 0, bytes};
        vkCmdCopyBuffer(cb, stage.b, dst.b, 1, &c);
        VKX(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKX(vkQueueSubmit(fix.q, 1, &si, fix.fence));
        VKX(vkWaitForFences(fix.dev, 1, &fix.fence, VK_TRUE, UINT64_MAX));
        VKX(vkResetFences(fix.dev, 1, &fix.fence));
        vkFreeCommandBuffers(fix.dev, fix.pool, 1, &cb);
        vkDestroyBuffer(fix.dev, stage.b, nullptr);
        vkFreeMemory(fix.dev, stage.m, nullptr);
    };

    // Blocked GU arena per slot: gate rows then up rows (the shader contract).
    auto gu_blocked_f32 = [&](const std::vector<float>& g, const std::vector<float>& u) {
        std::vector<float> w(2 * FF * H);
        std::memcpy(w.data(), g.data(), FF * H * 4);
        std::memcpy(w.data() + (size_t) FF * H, u.data(), FF * H * 4);
        return w;
    };
    auto gu_blocked_f16 = [&](const std::vector<uint16_t>& g, const std::vector<uint16_t>& u) {
        std::vector<uint16_t> w(2 * FF * H);
        std::memcpy(w.data(), g.data(), FF * H * 2);
        std::memcpy(w.data() + (size_t) FF * H, u.data(), FF * H * 2);
        return w;
    };
    auto down_f32 = [&](const std::vector<float>& d0, const std::vector<float>& d1) {
        std::vector<float> w(2 * H * FF);
        std::memcpy(w.data(), d0.data(), H * FF * 4);
        std::memcpy(w.data() + (size_t) H * FF, d1.data(), H * FF * 4);
        return w;
    };
    auto down_f16 = [&](const std::vector<uint16_t>& d0, const std::vector<uint16_t>& d1) {
        std::vector<uint16_t> w(2 * H * FF);
        std::memcpy(w.data(), d0.data(), H * FF * 2);
        std::memcpy(w.data() + (size_t) H * FF, d1.data(), H * FF * 2);
        return w;
    };

    const std::vector<float> gu_f = [&] {
        auto a = gu_blocked_f32(gate0, up0), b = gu_blocked_f32(gate1, up1);
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }();
    const std::vector<float> dn_f = down_f32(dwn0, dwn1);
    const auto g0h = f16(gate0), u0h = f16(up0), g1h = f16(gate1), u1h = f16(up1), d0h = f16(dwn0),
               d1h = f16(dwn1), xh = f16(x);
    const std::vector<uint16_t> gu_h = [&] {
        auto a = gu_blocked_f16(g0h, u0h), b = gu_blocked_f16(g1h, u1h);
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }();
    const std::vector<uint16_t> dn_h = down_f16(d0h, d1h);

    int failures = 0;
    // GU -> h, DOWN -> out, one shader-generation ("f32"/"cm"/"sg").
    auto run_gen = [&](const char* tag, bool use_f16, int gu_idx, int dn_idx, uint32_t f32_col,
                       uint32_t f16_col) {
        if (use_f16 && !fix.coop && std::strcmp(tag, "cm") == 0) {
            std::printf("%-16s SKIP (no cooperative matrix)\n", tag);
            return;
        }
        const uint32_t esz = use_f16 ? 2u : 4u;
        // A/h/out padded so a coopmat load starting at any group's base still reads allocated rows.
        const int Mp = 32;
        Buf wgu = fix.alloc((VkDeviceSize) 4 * FF * H * esz,  // 2 slots x [2FF][H] pitch
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf wdn = fix.alloc((VkDeviceSize) 2 * H * FF * esz,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf wa = fix.alloc((VkDeviceSize) Mp * H * esz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        Buf wh = fix.alloc((VkDeviceSize) Mp * FF * esz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        Buf wo = fix.alloc((VkDeviceSize) Mp * H * esz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::memset(wa.map, 0, (size_t) Mp * H * esz);
        std::memset(wh.map, 0, (size_t) Mp * FF * esz);
        std::memset(wo.map, 0, (size_t) Mp * H * esz);
        if (use_f16) {
            upload(gu_h.data(), gu_h.size() * 2, wgu);
            upload(dn_h.data(), dn_h.size() * 2, wdn);
            std::memcpy(wa.map, xh.data(), (size_t) M * H * 2);
        } else {
            upload(gu_f.data(), gu_f.size() * 4, wgu);
            upload(dn_f.data(), dn_f.size() * 4, wdn);
            std::memcpy(wa.map, x.data(), (size_t) M * H * 4);
        }
        const VkPipeline pgu = fix.pipeline(spv[(size_t) gu_idx]);
        const VkPipeline pdn = fix.pipeline(spv[(size_t) dn_idx]);
        Runner rgu{fix, pgu, wgu, wa, wh}, rdn{fix, pdn, wdn, wh, wo};
        const uint32_t kT_gu = H / (use_f16 ? 16u : 32u), kT_dn = FF / (use_f16 ? 16u : 32u);
        const uint32_t rowdiv = std::strcmp(tag, "sg") == 0 ? 1u : 16u;
        std::vector<Pc> ggu = {{0, 0, 3, H, FF, kT_gu}, {1, 3, 6, H, FF, kT_gu}};
        std::vector<Pc> gdn = {{0, 0, 3, FF, H, kT_dn}, {1, 3, 6, FF, H, kT_dn}};
        rgu.run(ggu, rowdiv, use_f16 ? FF / f16_col : FF / f32_col);
        // The shader's own h, expanded to float: DOWN is judged against a down-only oracle over THIS h
        // (a stage-level unit test), so GU representation noise cannot masquerade as a DOWN bug.
        std::vector<float> hshader((size_t) M * FF);
        for (int d = 0; d < M; ++d)
            for (int r = 0; r < FF; ++r)
                hshader[(size_t) d * FF + r] =
                    use_f16 ? h2f_(((uint16_t*) wh.map)[(size_t) d * FF + r]) : ((float*) wh.map)[(size_t) d * FF + r];
        rdn.run(gdn, rowdiv, use_f16 ? H / f16_col : H / f32_col);
        std::vector<float> oref((size_t) M * H);
        {
            const std::vector<float> d0f = use_f16 ? hexp(d0h) : dwn0;
            const std::vector<float> d1f = use_f16 ? hexp(d1h) : dwn1;
            for (int d = 0; d < M; ++d) {
                const std::vector<float>& dd = d < 3 ? d0f : d1f;
                for (int r = 0; r < H; ++r) {
                    double acc = 0;
                    const float* dr = &dd[(size_t) r * FF];
                    const float* hr = &hshader[(size_t) d * FF];
                    for (int j = 0; j < FF; ++j) acc += (double) dr[j] * hr[j];
                    oref[(size_t) d * H + r] = (float) acc;
                }
            }
        }
        const std::vector<float>& href = use_f16 ? h_f16ref : h_ref;
        // rms over the reference, for a scale-aware relative metric: near-zero outputs carry
        // representation noise (f16 storage), so error is normalized to the signal scale, not |want|.
        auto rms_of = [](const std::vector<float>& v) {
            double s = 0;
            for (float f : v) s += (double) f * f;
            return (float) std::sqrt(s / (double) v.size());
        };
        const float hrms = rms_of(href), orms = rms_of(oref);
        double hmax = 0, omax = 0;
        int hd = -1, hr_ = -1, od = -1, or_ = -1;
        for (int d = 0; d < M; ++d) {
            for (int r = 0; r < FF; ++r) {
                const float got = hshader[(size_t) d * FF + r];
                const float want = href[(size_t) d * FF + r];
                const float e = std::fabs(got - want) / (1e-3f + std::fabs(want));
                if (!(got == got)) { std::printf("%-16s h NaN at %d,%d\n", tag, d, r); failures++; }
                if (e > hmax) { hmax = e; hd = d; hr_ = r; }
            }
            for (int r = 0; r < H; ++r) {
                const float got = use_f16 ? h2f_(((uint16_t*) wo.map)[(size_t) d * H + r])
                                          : ((float*) wo.map)[(size_t) d * H + r];
                const float want = oref[(size_t) d * H + r];
                const float e = std::fabs(got - want) / std::max(0.02f * orms, std::fabs(want));
                if (!(got == got)) { std::printf("%-16s out NaN at %d,%d\n", tag, d, r); failures++; }
                if (e > omax) { omax = e; od = d; or_ = r; }
            }
        }
        const double tol = use_f16 ? 0.05 : 5e-3;
        const double htol = use_f16 ? 0.05 : 5e-3;
        const bool ok = hmax < htol && omax < tol;
        std::printf("%-16s h_max_rel=%.5f out_max_rel=%.5f (rms %.4f/%.4f)  %s (tol %g)\n", tag, hmax, omax,
                    hrms, orms, ok ? "PASS" : "FAIL", tol);
        if (!ok) {
            auto hget = [&](int d, int r) {
                return use_f16 ? h2f_(((uint16_t*) wh.map)[(size_t) d * FF + r]) : ((float*) wh.map)[(size_t) d * FF + r];
            };
            auto oget = [&](int d, int r) {
                return use_f16 ? h2f_(((uint16_t*) wo.map)[(size_t) d * H + r]) : ((float*) wo.map)[(size_t) d * H + r];
            };
            std::printf("  h argmax d=%d r=%d got=%.6f want=%.6f\n", hd, hr_, hget(hd, hr_), href[(size_t) hd * FF + hr_]);
            std::printf("  out argmax d=%d r=%d got=%.6f want=%.6f\n", od, or_, oget(od, or_), oref[(size_t) od * H + or_]);
            std::printf("  h row pattern got:");
            for (int d = 0; d < M; d++) std::printf(" %.4f", hget(d, 137));
            std::printf(" | want:");
            for (int d = 0; d < M; d++) std::printf(" %.4f", href[(size_t) d * FF + 137]);
            std::printf("\n");
            failures++;
        }
        for (VkPipeline p : {pgu, pdn}) vkDestroyPipeline(fix.dev, p, nullptr);
        for (Buf* p : {&wgu, &wdn, &wa, &wh, &wo}) {
            vkDestroyBuffer(fix.dev, p->b, nullptr);
            vkFreeMemory(fix.dev, p->m, nullptr);
        }
    };

    run_gen("f32", false, 0, 1, 32, 0);
    run_gen("sg", true, 4, 5, 32, 1);
    run_gen("cm", true, 2, 3, 32, 16);

    std::printf(failures ? "RESULT: %d failure(s)\n" : "RESULT: all variants match the CPU oracle\n",
                failures ? failures : 0);
    return failures ? 1 : 0;
}
