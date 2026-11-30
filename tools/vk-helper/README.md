# vk-helper: a Vulkan expert-helper for Strata's two-GPU tier (PoC)

The "expensive, strategic" option from the applicability study, built and measured:
a **Vulkan helper card** that computes MoE expert rows and returns them through the
shared video memory of the patched `nvidia-drm` (**Hidden GEM**), instead of
Strata's current GPU → host → GPU path.

Machine: Tesla V100-PCIE-32GB + RTX 4070 SUPER, closed driver 580.178.04 with
`nvidia_drm.peer_vidmem_dmabuf=1` (boot-installed). No CUDA P2P between these cards.

## What it measures

Three ways for a helper on the second card to hand one expert's verify-window rows
(`M=16`, `K=n_embd`, `N=n_ff`) to the primary, timed to the point the rows stand in
the **primary's video memory** (where the layer's reduce reads them):

| Path | What happens | Strata today |
|---|---|---|
| **HOST** | kernel writes host-visible RAM, then the primary pulls the rows into its VRAM | yes (`--peer-device` / `RemoteExperts` leave mapped host rows) |
| **COPYBACK** | kernel writes the helper's VRAM, a copy engine pushes the rows into the primary's arena | — (a write across the card) |
| **HIDDEN** | the kernel epilogue writes the primary's arena **directly**, through a dma-buf import | — (Hidden GEM) |
| **CPU ×8** | 8 threads compute the rows, then the same primary pull | the pool's miss path reference |

The dma-buf is exported by the primary's Vulkan device (stand-in for the CUDA
primary's VRAM) and imported by the helper — the exact mechanism proved in
[`volta-dmabuf.md`](../../../how-to-enable-p2p-on-nvidia-gpus/docs/volta-dmabuf.md).
GEMM correctness is checked against an OpenMP float32 reference on every path.

## Build & run

```sh
make test            # glslc compiles expert.comp; needs Vulkan loader + g++/OpenMP
./vk-helper-demo [slots] [k] [n] [reps]
./cuda_probe         # driver-API probe (see the verdict)
```

## As a separate engine (`strata-vk-peer`)

The same measurement, packaged the way Strata ships its engines so it can be run
alongside `strata` without touching the running server. It follows the `strata-naive`
profile — a standalone binary with `--help` and a CI-safe `--check` — because
`terminal/serve/server.py` drives a chat server (token→token) and its registry only
knows `mock`/`strata`; a benchmark engine is run directly, not through it.

```sh
make -C tools/vk-helper bin              # -> engine-cuda12/strata-vk-peer
make -C tools/vk-helper install-config   # -> strata-vk-peer.json (config, for parity)
./run-vk-peer.sh --check                 # validate both cards + dma-buf import, exit 0/1
./run-vk-peer.sh                         # default flash_next geometry, full report
./run-vk-peer.sh --reps 300 --slots 16   # any flags pass through to the binary
```

Binary in `engine-cuda12/`, config `strata-vk-peer.json`, launcher `run-vk-peer.sh` —
the same three-part shape as every other engine. VRAM footprint is tiny (~50 MiB of
weights at the default geometry), so it runs safely next to a live `strata`.

At the real `flash_next` geometry (`K=2560 N=640`, one expert matmul, M=16) the shape
is smaller and more latency-bound than the PoC scaffold, and that **changes which fast
path wins**. 300-rep run, 8 slots (all three GPU paths bit-match the CPU reference):

| Path | per expert matmul | GFLOP/s |
|---|---:|---:|
| HOST (Strata's return today) | 0.508 ms | 103 |
| **COPYBACK** | **0.165 ms** | **318** |
| HIDDEN (Hidden GEM) | 0.187 ms | 280 |
| CPU ×8 (pool reference) | 2.245 ms | 23 |

The headline reversal: here **COPYBACK beats HIDDEN (0.165 vs 0.187 ms)** — the
opposite of the `K=2048 N=1408` scaffold, where direct HIDDEN write won. At this
smaller compute (26 MFLOP/expert vs 92) the write path dominates, and a *local* VRAM
write followed by a copy-engine DMA push is cheaper than a compute shader writing
scattered across PCIe into the peer's VRAM. So a Vulkan-primary port should use the
**COPYBACK shape, not the direct-write Hidden-GEM shape** — the literal "Hidden GEM"
idea is not the fastest landing at flash_next's geometry. Both still cut HOST by
**~2.7–3×** and the CPU pool by **~12×**.

Scaling 8→16 slots barely moves per-call cost (0.508 → 0.538 ms HOST, 0.165 → 0.183
COPYBACK): the pre-recorded command buffers mean slot count adds memory, not latency,
so the arena can grow for batchier work with no per-row penalty. Use `--check` after
any driver change to see whether the CUDA end has unblocked (it gates both fast paths —
COPYBACK and HIDDEN both need the imported owner arena; only HOST runs on a CUDA primary).

## Results (2026-11-29, 300 reps, one expert = one dispatch)

`M=16 K=2048 N=1408`, 8 slots. All three GPU paths bit-match the CPU reference.

| Path | per expert row-group | GFLOP/s |
|---|---:|---:|
| HOST (Strata's return today) | 0.642 ms | 144 |
| COPYBACK | 0.178 ms | 518 |
| **HIDDEN (Hidden GEM)** | **0.165 ms** | **559** |
| CPU ×8 (pool reference) | 4.63 ms | 20 |

**HIDDEN beats HOST by 3.9× and the CPU pool by 28×** on this shape. The gain over
HOST is mostly *not* the cross-card copy — it is that the compute and the cross-card
write overlap inside one command stream, so the host never round-trips a row. The
result holds across shapes (`K=4096 N=2048` → HIDDEN 3.1× HOST, 40× CPU).

> Absolute times are a **scaffold**, not a tuned kernel: this reference shader is a
> plain float32 GEMM on 8 CPU threads for the baseline, at `M=16 K=2048 N=1408`
> (92 MFLOP/expert). Do not compare them head-to-head with Strata's logged
> "117 µs per missed expert" (that is its ~60-thread pool on quantized blobs, and a
> tuned `coopmat2` kernel here would be several times faster). Only the **ratios
> between the four paths**, measured on identical work, are the result.

## Verdict — and the catch that decides it

The Vulkan helper mechanism **works and is fast on this machine**, exactly as the
`volta-dmabuf.md` + llama.cpp V6 line predicted. Two things must both be true for
Strata to use it, and only one is true today:

1. **The helper side must be Vulkan.** Easy — this PoC is it. Expert GEMM is simple
   compute; 4070 SUPER has `NV_coopmat2` for a much faster kernel than this
   reference shader.
2. **The primary side must *produce/consume* the shared arena.** ❌ On the closed
   580 driver CUDA cannot: `./cuda_probe` reports

   ```
   0: RTX 4070 SUPER   DMA_BUF_SUPPORTED=0   VMM=1
   1: Tesla V100-PCIE   DMA_BUF_SUPPORTED=0   VMM=1
   ```

   CUDA here can neither export its `cudaMalloc` memory as a dma-buf (so a Vulkan
   writer cannot fill real CUDA tensors) nor import a Vulkan dma-buf (so CUDA cannot
   read rows a Vulkan helper wrote). The whole `volta-dmabuf.md` line says the same:
   *Vulkan only; CUDA, NCCL, PyTorch, vLLM keep going through system RAM.*

So a full Hidden-GEM helper cannot bolt onto Strata's **CUDA** primary as it stands:
the arena both ends touch has to be Vulkan-allocated, and CUDA cannot read or write
one. The three ways this could still land:

- **A Vulkan helper returning through host memory (works today, no dma-buf).** The
  HOST path needs no CUDA↔Vulkan import at all — the helper reads pinned host
  activations and writes pinned host rows, exactly how Strata's `--peer-device` tier
  moves rows between two CUDA cards today. This is a genuine, deployable win over the
  **CPU pool**: `4.63 / 0.642 = 7.2×` faster per expert on this shape, because a
  4070 SUPER GEMM simply outruns 8 CPU threads. But it is the *same transport* Strata
  already uses, so the only gain over its existing CUDA peer tier is the helper's
  kernel quality, not a faster path. Modest.
- **Full Hidden GEM (skip the host hop).** Needs CUDA to import/export the arena —
  blocked by `DMA_BUF_SUPPORTED=0`. When a driver change clears it, HOST → HIDDEN is a
  **3.9× cut** on every cross-card expert row-group and this PoC's kernel/measurement
  is ready to drop in.
- **Vulkan-primary engine.** Move Strata's primary onto Vulkan too (the V6 llama.cpp
  shape). A whole-engine port, not a tier change. Out of scope here.

**Recommendation.** Do not integrate Hidden GEM now — the closed 580 driver blocks
the CUDA end. Keep `tools/vk-helper/` as the validated prototype and re-run
`./cuda_probe` after every driver update; the moment `DMA_BUF_SUPPORTED` turns 1 the
fast path is written and measured. Two things are true today regardless: a Vulkan
helper already beats the CPU pool ~7× through host memory, and the *hardware* half of
this research (both cards on CPU PCIe lanes → 6.7/13.4 GB/s in Strata's own
`pcie-auto` logs) already speeds up Strata's host-staged tier with no code change.
