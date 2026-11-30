// Decides the vk-helper verdict: can CUDA share video memory with the Vulkan
// helper on THIS machine? A CUDA primary needs one of:
//   (a) exporting its cudaMalloc memory as a dma-buf (so a Vulkan writer on the
//       other card fills it) - needs CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED;
//   (b) importing the dma-buf that a Vulkan device exported (so CUDA reads rows
//       the helper wrote) - same attribute, cuMemGetHandleForAddressRange path.
// On the closed 580 driver both go through this attribute. Print it per device.
#include <cuda.h>
#include <cstdio>

int main() {
    cuInit(0);
    int n = 0;
    cuDeviceGetCount(&n);
    for (int i = 0; i < n; i++) {
        CUdevice d;
        cuDeviceGet(&d, i);
        int dma = -1, name = 0;
        char nm[128] = {};
        cuDeviceGetName(nm, sizeof nm, d);
        cuDeviceGetAttribute(&dma, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, d);
        cuDeviceGetAttribute(&name, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, d);
        printf("%d: %-32s DMA_BUF_SUPPORTED=%d  VMM=%d\n", i, nm, dma, name);
        // Try the export path directly: allocate and ask for a dma-buf fd.
        CUdeviceptr p;
        if (cuMemAlloc(&p, 1 << 20) == CUDA_SUCCESS) {
            size_t sz = 0;
            int fd = -1;
            CUresult r = cuMemGetHandleForAddressRange((void*)(uintptr_t)&fd, p, 1 << 20,
                                                       CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
            printf("   cuMemGetHandleForAddressRange(DMA_BUF) -> %d (%s)\n", (int)r,
                   r == CUDA_SUCCESS ? "export works" : "export refused");
            (void)sz;
            cuMemFree(p);
        }
    }
    return 0;
}
