# This box: V100-PCIE 32 GB + RTX 4070 SUPER 12 GB

Machine-specific notes for the checkout at `/home/dmitriy/projects/ai/LLM/Strata` (the symlink
`/home/dmitriy/разное/projects/ai/LLM/Strata` is the same tree). Nothing here is upstream policy: it is what this
computer does, and what is still unmeasured on it.

## Hardware and software

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 9 5950X, 16 cores / 32 threads |
| RAM | 94 GiB (a loaded 110 GB model leaves about 4–7 GiB free) |
| GPU 0 | NVIDIA GeForce RTX 4070 SUPER 12 GB, `sm_89` |
| GPU 1 | Tesla V100-PCIE 32 GB, `sm_70`, on a x16 link (the 4070 SITS ON A ~x4 LINK: the engine measured 2.9 GB/s against the V100's 13.1 GB/s) |
| Driver / CUDA | 580.178.04, CUDA 12.9 in `/usr/local/cuda-12.9` (the system `nvcc` is 13.4 — build with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc`) |
| Python | 3.14.10 in `.venv` |
| Memory guard | `systemd-oomd` is **inactive** here and `user@1000.service` has `ManagedOOMMemoryPressure=auto` |

Build for both cards: `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="70;89"`, and for a Volta card also
`-DSTRATA_EXPERIMENTAL_SM60=ON` (the CMake gate for `arch < 75`). The Naive engine needs `-DSTRATA_BUILD_NAIVE=ON`.
`tools/packaging/build_split_cuda.sh` builds the two-card engine, with `STRATA_SPLIT_ARCH2=89` beside `70`.

## The served model: `strata-ud-q4_k_xl.pcie-auto.json`

`"gpu": [1, 0]` (V100 first, so the 4070 SUPER is the last stage and carries the head and the drafter),
`"layer_split": "auto"`, `"gpu_order": "as_given"`, `--expert-cache auto`, `--prefill auto`, `--kv int8` with
`--kv-resident 32768` at `--max-context 262144`, `--vram-reserve-mib 700`, `--vram-reserve-later-mib 2048`,
`--ple-io direct`, vision on the CPU reader. Since 2026-11-23 also `--adapt-every 4 --adapt-swaps 96
--adapt-decay 0.7`, which keeps the adaptive-cache curve this box has been running (see the 0.2.20 section), and the
environment `STRATA_SM70_TABLE`, `STRATA_ARGMAX_ROWS_SM70`, `STRATA_KV_HOST_DMA`, `STRATA_MTP_KEEP`,
`STRATA_ROUTE_TAIL_SKIP=7`, `STRATA_SPLIT_CPU_SHARE=0`.

### What the engine itself chose on this box (from `strata-ud-q4_k_xl.pcie-auto.log`, engine 0.1.61, 2026-11-19 00:08)

These lines are this computer's own numbers, so they are the baseline to compare any change against:

- cost model: `CUDA0 80 SMs at 1.38 GHz -> 0.66 ms per layer`, `CUDA1 56 SMs at 2.64 GHz -> 0.49 ms`;
- link term: `CUDA0 link 13.1 GB/s x1.00`, `CUDA1 link 2.9 GB/s x4.44`;
- split: `K=44`, `NEAR TIE with K=41`, caches holding 10 985 of 24 576 profiled pairs (~97.5 % of routed mass);
- expert cache: 8 822 slots (25.63 GiB) on the V100, 1 847 slots (5.72 GiB) on the 4070 SUPER; the run ended with
  1 987 MiB free on the 4070 SUPER, which is why `--vram-reserve-later-mib 2048` is a guess worth A/B-ing;
- KV: `32768 of 262144 cells per QSA layer in VRAM, the K/V in 2.84 GiB of pinned RAM`, 95–96 % of KV block reads hit VRAM;
- drafter: DFlash2 on CUDA1, `--spec 6 --draft-conf 0.35`; the engine adds `on a 12 GB NVIDIA card the MTP drafter
  was faster in most measurements (code prompts at a window of 6 gained 3%)`.

Older speed ladder for this model on this box (`benchmark-output/2026-11-06/`): 8k 770–1143 prompt tok/s,
32k 1209–1277, 64k 1253–1283, 262k 976; decode 60–76 tok/s; TTFT 264.7 s at 243 333 prompt tokens.

### Why four switches left the config on 2026-11-19 (engine 0.1.62)

Read from the code, not measured; each is now either a default or inert here:

- `STRATA_STAGE_TRIM=1` — the trim is the default with a split since PR #4522 (`engine/src/program/generate.cpp:5589`),
  and setting it marks "the user asked", which skips the early spill-walk choice of the split
  (`engine/src/program/generate.cpp:5605`).
- `STRATA_HC_Q8=1` — `NativeDense::apply_hc_q8_default` sets it itself for a GGUF that carries Q8_0 hyper-connection
  rows, which the UD files do (`engine/src/core/native_dense.cpp:659-667`).
- `--remote-expert-opt` — needs a remote expert cache (`engine/src/program/generate.cpp:9761`), which this config has
  none of, and it turns off the self-chosen asynchronous tier (`engine/include/strata/core/adapt_async_default.hpp:54`).
- `--spec 4 --spec-min-p 0.5 --mtp DIR` — the drafting policy removes the MTP-only flags when it picks DFlash2
  (`terminal/strata_control/drafting.py:1597`); the real start line in the log carries `--draft dflash2 … --spec 6
  --draft-conf 0.35`. `--mtp-draft-vocab` stays: DFlash2 uses it.

Kept: `STRATA_SM70_TABLE=1` and `STRATA_ARGMAX_ROWS_SM70=1` (community numbers for a Volta: +10–15 % decode and
+0.7–0.8 %, measured on a V100-**SXM2** under Windows — `docs/bench-results/2026-10-08-community-v100-sm70-table/`,
`docs/NVIDIA_V100.md`; **not yet measured on this PCIe V100 under Linux**), `STRATA_MTP_KEEP=1` (keeps the drafter on
the 12 GB last stage, `engine/src/program/generate.cpp:7973,7996`), `STRATA_KV_HOST_DMA=1` (inert on CUDA by itself,
required for `STRATA_DP_PREFILL`).

## What the v0.2.16 / 0.1.62 merge changed for this box

- Two paths in the local configs moved with the tree: `data/expert-profile.bin` and `data/draft_vocab_cyrillic.bin`
  are now `terminal/data/…`. With an unreadable profile a split is refused (`engine/src/program/generate.cpp:4718-4721`).
- The Terminal starts the engine with `MALLOC_ARENA_MAX=2` (`terminal/strata_control/childenv.py:20-36`; since 0.2.17
  the config's own `"env"` is applied at `terminal/serve/server.py:3737` and Strata's start defaults are filled only
  for the names the config does not carry, `terminal/strata_control/speed_switches.py:183-185`). Measured upstream
  for the server's RSS growth only, on another machine; what it costs a 32-thread box whose experts also run on the
  CPU is **not measured here**. `"MALLOC_ARENA_MAX": "16"` in the config is the way to undo it.
- The new memory guard does nothing here: `make_room` and the SIGSTOP pacer only work under a user manager that
  `systemd-oomd` watches with a kill limit (`terminal/serve/oomd_pacer.py:71,94`), and on this machine oomd is
  inactive with `ManagedOOMMemoryPressure=auto` (checked with `systemctl`). No page-cache drop, no pause at load.
- Volta prompt path: default-on int8 prompt tiles and a record-write kernel (`#6053`), bit-identical, measured on a
  V100-SXM2; `STRATA_I8_SM70=0` is the switch back. Whether the PCIe V100 gains the same is **unmeasured**.
- `strata-vision` no longer uses llama.cpp's `mtmd`; this box runs the CPU reader, and its speed after the rebuild is
  **unmeasured**.

## 2026-11-21: what the v0.2.17 / 0.1.63 merge changed for this box

Nothing in this range touched a Volta or Ada default: `engine/include/strata/core/arch_defaults.hpp`,
`engine/include/strata/kernels/i8_expert_rule.hpp` and `docs/NVIDIA_V100.md` are byte-identical between `58ee32277`
(0.1.62) and `3142b66b9` (0.1.63) — checked with `git diff --quiet`. The new defaults are cc-12.0/12.1, HIP, SYCL,
Metal and Windows rules. What does reach this box is three reversions of what it ran on 2026-11-19:

- **The route tail skip is Off now unless you name it.** The engine's rule for an unset value became 0 on every
  backend (`engine/include/strata/core/tail_skip_default.hpp:2-3,12`, owner decision 2026-11-19; 0.1.42–0.1.62 set
  rank 7 at a CUDA serve start), and the server writes `STRATA_ROUTE_TAIL_SKIP=0` into every engine start it builds
  (`terminal/serve/server.py:3739-3741`, `terminal/strata_control/speed_switches.py:177-186`). This box ran **with**
  it: `strata serve: route tail skip: 5560236 missed experts skipped (5852608 entries) since the start`
  (`strata-ud-q4_k_xl.pcie-auto.log:3968`). Upstream's own numbers for this model family are +29 % decode for rank 7
  on an RTX 5090 with DFlash2 `--spec 6` (KL 0.0126, top-1 97.3 %), while `docs/DETAILS.md` also records 1–2 % slower
  on a Tesla V100 at a 94.8 % expert-cache hit. Both arms are open here, so the config keeps the previous behaviour:
  `"STRATA_ROUTE_TAIL_SKIP": "7"`. It wins because a name the config carries is never rewritten
  (`terminal/strata_control/speed_switches.py:183-185`). Measure 0 against 7 before trusting either.
- **A two-card split arms the CPU prompt share by default** (`engine/include/strata/prefill/share_rules.hpp:105-117`,
  `engine/src/program/generate.cpp:11966-11997`, `STRATA_SPLIT_CPU_SHARE=0` turns it back). The share needs 3 GiB of
  free RAM beside its own buffers (`share_rules.hpp:124`), and its own header says that on tight RAM "chats failed
  and the engine restarted" until it was turned off. This box serves a 110 GB model from 94 GiB of RAM and is down to
  1–7 GiB, so the config keeps the pre-merge path: `"STRATA_SPLIT_CPU_SHARE": "0"`.
- **The CPU expert pool runs its one-batch layer call by default** (`engine/src/kernels/cpu/pool.cpp:853-854`,
  `STRATA_POOL_DEP=0` is the way back), measured bit-exact and 2.9 % off another machine's CPU. Left at the new
  default here and put on the A/B list instead: this CPU is different hardware, and guessing for it is what the last
  paragraph is about.

Not affected: the parser's flag list is the same 198 flags at both refs (nothing our config passes is obsolete), no
directory moved again, `MALLOC_ARENA_MAX=2` and the (here inactive) memory guard are unchanged, and none of the
local configs carries `--resident-budget-gib`, so the one-time RAM-budget rewrite cannot touch them.

## 2026-11-23: what the v0.2.20 / 0.1.66 merge changed for this box

Three releases at once (0.1.63 to 0.1.66). Most of the diff is two new model families with their own binaries
(`engine/src/hy4flash`, `engine/src/inkling2`) and nothing of them touches this qwen path.

**Neither of the two new default switch-tables arms here.** 0.1.65 added a 21-switch table for Volta
(`engine/src/core/nv_defaults.cpp:137-167`, upstream's own +24.32 % decode measured on a dual **V100-SXM2-16GB
NVLink** with locked clocks) and a 16-switch table for Ada (`:74-105`, measured on an RTX 4090). Both are armed only
when every visible card has the same compute capability (`engine/src/program/generate.cpp:4421-4446`); this split is
sm_70 plus sm_89, so the engine skips them and the box keeps running on its two own pins. Whether setting those
switches by hand on a PCIe V100 with an Ada head beats the two pins is open — the +24 % number is NVLink SXM2, a
different card and a different link.

**One default did reach this box, and it is pinned back.** Issue #4870 (`engine/src/program/generate.cpp:15038-15060`)
reads the expert cache's coverage and, for 15-65 %, replaces the adaptive curve with a faster one: every 4 rounds to
2, swaps 96 to 192, decay 0.7 to 0.92, saying so with `strata serve: #4870 mid-coverage expert cache (…): adaptive
defaults every 4 -> 2 …`. This box sits at 43 % coverage (8 822 + 1 847 slots of 24 576 pairs), so the rule would
have fired at the next start. Upstream measured +8 % hit rate and +10 % decode; the code names no hardware, and a
doubled exchange is exactly the pressure a box with 1-7 GiB of free RAM and swap already in use should not take on
on trust. The config therefore names the old numbers itself (`--adapt-every 4 --adapt-swaps 96 --adapt-decay 0.7`;
the rule leaves a value the command line gave, `:15050-15052`), and the new curve is the first thing to measure.

New in 0.1.64-0.1.66 that this box does **not** get by default, and what to think about it:

- low-VRAM track 6A (`engine/include/strata/core/low_vram_rules.hpp`, new file): the auto VRAM reserve drops to
  480/550 MiB for 8.5/12.5 GiB cards — we pass `--vram-reserve-mib 700` and `--vram-reserve-later-mib 2048` by hand,
  so it does not apply; the tiny-cache dampening needs coverage under 15 %, we are at 43 %; `STRATA_L3_PF` may arm
  itself on a card under 13 GiB (`engine/src/program/generate.cpp:10408-10424` reads the current device), so the
  start log of the next start should be read for that line before believing any number.
- `STRATA_ROUTE_TAIL_RENORM` (off by default, `engine/src/core/device_hits_plan.hpp:29`) renormalises the router sum
  when the tail skip drops experts — worth one arm beside the tail-skip A/B.
- `--ssd-experts` with a new three-tier NVMe scheduler (`engine/include/strata/core/ssd_stream_scheduler.hpp`) and
  `--ram-experts-gb` (an alias of `--resident-budget-gib`, which no local config carries). Both opt-in; the SSD one
  forces `--mmap-experts`, so it is a different machine shape than the one this box runs today.
- `STRATA_VHEAD_BITPLANE` (the LM head, cc >= 80) — that is the 4070 SUPER's head, off by default, opt-in.
- The parser's flags went from 198 to 202 and none was removed; all twelve flags this config passes are still read.
- The server's environment order is unchanged where it matters: the config's `env` is applied, and the start defaults
  fill only the names it does not carry (`terminal/serve/server.py:3893-3899`,
  `terminal/strata_control/speed_switches.py:183-185`), so all six pins survive; the new `OMP_NUM_THREADS` injection
  waits for a config that names threads or pool-workers, which this one does not.
- Both pins from 2026-11-21 are still needed and still work: the tail skip rule
  (`engine/include/strata/core/tail_skip_default.hpp`) is byte-identical, and the split CPU-share rule
  (`engine/include/strata/prefill/share_rules.hpp:108-117`) still defaults to armed on a two-card split.

## To measure when the GPU is free (nothing here was measured on 2026-11-19, 2026-11-21 or 2026-11-23)

`terminal/tools/measure_configs.py` says it outright: the server must be stopped first, the arms need the GPU to
themselves — here both cards are full while a model is served. One knob per arm, a config of its own with its own
`port` and `log`, `--max-context` and `--kv-resident` unchanged, and read the engine's own lines: `room for experts`,
`expert cache N slots`, `MiB of VRAM free with everything loaded`, `PCIe share:`, `decode expert cache hit rate`,
`KV streaming`. In the order of expected size:

Before any A/B: the first start on the 0.1.66 engine is itself an arm. Read it against the 0.1.61 baseline in this
file — `version 0.1.66` in the start line; the `layer split` line with its K and slot counts (0.1.61 said `K=44`,
`NEAR TIE with K=41`, 8 822 and 1 847 slots); **no** `#4870 mid-coverage expert cache` line, because the config now
names the curve it pins; a `route tail skip` line, which is the proof that `STRATA_ROUTE_TAIL_SKIP=7` reached the
engine; and any line about `STRATA_L3_PF` or the low-VRAM rules, which 0.1.64 added and which no one has seen on this
box yet.

1. the #4870 curve the config now pins away: drop the three `--adapt-*` args (the engine then prints `#4870
   mid-coverage expert cache (…): every 4 -> 2, swaps 96 -> 192, decay 0.70 -> 0.92`) against keeping them — decode
   tok/s, `decode expert cache hit rate`, and RSS plus swap over an hour, since a doubled exchange is exactly what
   this box has no free RAM for;
2. `STRATA_ROUTE_TAIL_SKIP` 7 against 0 — the biggest single swap on this model (`docs/QUANTS.md:155-160` gives the
   quality side: UD-Q4_K_XL KL 0.056 → 0.086), and the reason this box's evidence is 0.1.62-era; with it,
   `STRATA_ROUTE_TAIL_RENORM=1` as a third arm;
3. `STRATA_SPLIT_CPU_SHARE` 0 against 1 (watch the start-up line and `prompt tok/s`, and whether the engine says only
   so much RAM is free and refuses to arm);
4. `STRATA_POOL_DEP` 1 against 0 — 0.1.64-0.1.66 rewrote the pool's one-batch internals, so even the old A/B is stale;
5. the 21 Volta switches of `engine/src/core/nv_defaults.cpp:137-167` set by hand against the two pins this box uses
   (upstream's +24.32 % is a V100-SXM2 on NVLink with locked clocks, this is a PCIe card at x16 with an Ada head);
6. `--vram-reserve-later-mib` 2048 against 1024 and 1536 (about 1 GiB of cache on the 12 GB card);
7. `"drafting": "mtp"` against the DFlash2 default (the engine's own note says +3 % on code prompts at a window of 6);
8. `--layer-split 41` against `auto` (the log calls 41 and 44 a near tie; 0.1.64-0.1.66 changed the per-stage slot trim
   (`engine/include/strata/core/residency_trim.hpp:16-40`), so re-read the printed split and slot count before comparing);
7. `STRATA_SM70_TABLE` and `STRATA_I8_SM70` on, then off, on this PCIe V100;
8. `MALLOC_ARENA_MAX` 2 against 16 (decode tok/s and RSS over an hour);
9. `STRATA_DP_PREFILL=1` (it wants `STRATA_STAGE_TRIM=0`, no `--draft dflash2` and every expert in RAM,
   `docs/MULTI_GPU.md:155` — so it cannot be tried beside the Terminal's drafting policy).

## What is deployed in `engine-cuda12/` right now

Built and installed here on 2026-11-24 from the merged tree; the model served on 8080 was **not** stopped and is not
affected — it still runs the 0.1.61 inode it started with (`engine started: … engine-cuda12/strata`, 2026-11-23
18:18). Everything below lands at the next start of the model.

- `strata` — **0.1.66**, 190.6 MB. The old one is kept as `strata.old-0.1.61.pre-0.1.66` (284 MB: 0.1.66 is smaller
  because upstream removed the vendored `ggml-cuda`/MMQ build path, `3e26b4e15`). The fork's own switches are in the
  binary — `STRATA_ARENA_THREADS`, `STRATA_DP_PREFILL`, `STRATA_KV_HOST_DMA`, `STRATA_QPN8` each appear once in it.
- `strata-vision` — **0.1.66**, 1 MB against the old 103 MB, and that is the point: since 0.2.16 the picture reader
  is its own tower on cuBLAS rather than llama.cpp's `mtmd`, so the binary no longer drags a CUDA stack along. It
  links `libcublas`, `libcublasLt` and `libcudart`, like the file it replaced. Old one:
  `strata-vision.old-0.1.61.pre-0.1.66`.
- `strata-naive` — **0.1.66** (see the Naive section), `strata-naive.old-0.1.63.pre-0.1.66` kept.
- `libstrata_kq.so` — **moved aside** as `libstrata_kq.so.old-0.1.61.pre-0.1.66`. Nothing in 0.1.66 loads it: the
  loader `src/prefill/mmq_kq_loader.cpp` and the library's build rule went away with `3e26b4e15`, and `ldd` on the
  old 0.1.61 binary already showed no `NEEDED` entry — the file had been dead weight since 0.1.62.
- `BUILD.json` — refreshed the way `terminal/setup.py` writes it: `version 0.1.66`, `archs [70, 89]`, `vision "gpu"`,
  `toolkit 12`, and `src` / `vision_src` recomputed with setup's own `source_hash` (`d76445cd2c987e00` /
  `8e7b24e25e42d555`), so a later `--update` sees the engine as matching this tree.

**How this deploy was built, since the old build folders are dead ends.** `build-cuda12` and `build-vision-cuda12`
were configured before 0.2.16 moved the engine sources into `engine/`; their `CMAKE_HOME_DIRECTORY` is the repo root,
which has no `CMakeLists.txt` any more, so `ninja` in them only tries (and fails) to re-run CMake. The fresh
configuration, which is the same toolchain the 0.1.61 files were built with:

```sh
cmake -G Ninja -S engine -B build-0220-deploy -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="70;89" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  "-DCMAKE_CUDA_FLAGS=-Xcompiler=-include,/home/dmitriy/projects/ai/LLM/Strata/tools/cuda_glibc_compat.h" \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_NAIVE=OFF -DSTRATA_BUILD_SPLIT=OFF
cmake -G Ninja -S terminal/tools/vision -B build-0220-vision -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES="70;89" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  "-DCMAKE_CUDA_FLAGS=-Xcompiler=-include,/home/dmitriy/projects/ai/LLM/Strata/tools/cuda_glibc_compat.h"
```

Three things in it are not optional on this box: the `cuda_glibc_compat.h` include (without it nvcc 12.9 stops on
`cospi` in `bits/mathcontrols.h`), `g++-14` as the CUDA host compiler (the system g++ is newer than nvcc 12.9 takes),
and `STRATA_EXPERIMENTAL_SM60=ON` — `cmake/backends/cuda.cmake:54` refuses `70;89` without it, saying plainly that a
Volta build is unsupported upstream. The build ran `-j1` under `ulimit -v 9000000` with `nice -n 19 ionice -c3`,
because the served model leaves about 2 GiB of RAM and 146 edges had to go one at a time; 146 edges took about 50
minutes and the served model answered throughout.

## 2026-11-24: the first start on 0.1.66 faulted in the verify window

The model started on the new engine at 11:32 and its log stops at 11:48 on two lines:

```
strata serve: verify: layer 44 never rang (operation not supported on global/shared address space)
[strata] 2026-11-24 11:48:38 native ERR verify: layer 44 never rang (operation not supported on global/shared address space)
```

**What the words are.** `cudaGetErrorString` of **717, `cudaErrorInvalidAddressSpace`**
(`/usr/local/cuda-12.9/include/driver_types.h:902-911`): *while executing a kernel, the device encountered an
instruction which can only operate on memory locations in certain address spaces (global, shared, or local), but was
supplied a memory address not belonging to an allowed address space* — and the header adds that the error is sticky:
*"any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and
relaunched."* That is why the log simply ends: the engine could not carry on. The line itself is
[engine/src/core/verify.cpp:4010-4028](../engine/src/core/verify.cpp#L4010-L4028), printed while the host waits for a
stage's progress flag and `cudaStreamQuery` answers something other than `cudaErrorNotReady` — so a kernel of that
stage had already faulted.

**Where.** The first DFlash2 verify window after the capture, at layer 44 — the first layer of the CUDA1 stage
(`layer split: layers 0-43 (CUDA0), 44-47 (CUDA1), one hand-off per window`). Both stages had captured their 4-token
window cleanly (`captured the 4-token window (upload no error, sync no error)`), so the capture was fine and the launch
of a real 8-token window is what faulted.

**What had changed: the engine, and only the engine.** The config, its six `env` keys, the pack and the card order
(`"gpu": [1, 0]`) are the same as the run that served this model from 2026-11-23 18:18 into 2026-11-24 on engine
**0.1.61**, and that run answered requests with `STRATA_ROUTE_TAIL_SKIP=7` on — so neither the pin nor the split is
new. The merge range rewrote exactly this path (verify.cpp +571 lines, dflash2.cu +975).

**Ruled out by reading — static, unconfirmed.** The on-device hit plan was off:
[engine/src/core/verify.cpp:1414-1427](../engine/src/core/verify.cpp#L1414-L1427) keeps `device_hits_` and
`device_plan_` off unless `STRATA_VERIFY_DEVICE_PLAN` or `STRATA_VERIFY_DEVICE_HITS` is set ("off by default unless arch
defaults opt in"), and this config sets neither — and the mixed-cc gate keeps the new arch tables away from this box.
The log's `token graph hit path: … decided on the device` is the token graph's own hit path
[engine/src/program/generate.cpp:11150-11165](../engine/src/program/generate.cpp#L11150-L11165), which a split does not
take at all (`!multi_gpu`, "a split's token graph cannot span stages"). The cluster and distributed-shared-memory
kernels are Hopper-only at compile time ([engine/src/kernels/cuda/qsa_select.cu:1413-1416](../engine/src/kernels/cuda/qsa_select.cu#L1413-L1416),
[engine/src/kernels/cuda/sampler.cu:206-209](../engine/src/kernels/cuda/sampler.cu#L206-L209), both commented "a trap,
never launched" for older targets), and this box is sm_70 and sm_89.

**Also in that log, for the split's future here.** CUDA1 came up with **1627 expert-cache slots** on a **2.9 GB/s**
link, which shrank the prompt chunk to 7424 tokens, and the engine said outright that "a card this small can serve as
a helper expert cache instead of a split stage" (docs/SECOND_GPU.md). CUDA0 was left with 756 MiB free.

**Not measured.** Both cards belong to another model right now, so none of this was reproduced or bisected: the fault
was seen once, in the model's own log.

**Ways to start this model again, cheapest first — one change per try, and a config of its own per arm.**

1. Put back `engine-cuda12/strata.old-0.1.61.pre-0.1.66` — the build that served this model the day before. Rename the
   live file aside, copy that one in, put `version` and `src` back in `BUILD.json`. This is also the control arm for
   the report upstream.
2. `"drafting": "off"` — **prepared**: [strata-ud-q4_k_xl.nodraft.json](../strata-ud-q4_k_xl.nodraft.json) and
   [run-ud-q4_k_xl.nodraft.sh](../run-ud-q4_k_xl.nodraft.sh), a copy of the served config whose only engine-facing
   difference is that key (`args`, `env` and `gpu` are byte-identical; it listens on 8092, on localhost only, and logs
   to `strata-ud-q4_k_xl.nodraft.log`). Checked in code, not on a GPU: `drafting.apply` strips the draft flags for
   `off` ([terminal/strata_control/drafting.py:1716-1719](../terminal/strata_control/drafting.py#L1716-L1719)) and the
   engine's `o.draft` is set only by `--draft` ([engine/src/program/generate.cpp:4200](../engine/src/program/generate.cpp#L4200)),
   so with no flag the engine starts no model drafter. What the missing drafter costs in decode speed is unmeasured;
   the served config runs DFlash2 at `--spec 6`.

   **Two things that made the first version of this arm refuse to start**, both found in its own log on 2026-11-24:

   - A native (IQ) pack cannot run without a spec window: the engine stops at once with *"is a native (IQ) pack: it
     needs `--native SHARD1`, `--spec T (T >= 2)` and `--prefill CHUNK`"*
     ([engine/src/program/generate.cpp:5816-5818](../engine/src/program/generate.cpp#L5816-L5818)), and `"drafting": "off"`
     passes no `--spec` at all — `DRAFT_FLAGS`
     ([terminal/strata_control/drafting.py:1633](../terminal/strata_control/drafting.py#L1633)) does not list it, and the
     `off` branch adds nothing. So the arm carries `"user_args": ["--spec", "6", "--suffix-draft", "0"]`, the place the
     Terminal keeps a person's own options in (`strata_control/user_args.py`, whose own docstring names `--spec` as the
     example). `--spec` is not one of the draft flags, so it survives the strip; checked by running `user_args.capture`
     → `merge` → `drafting.apply` on the file: the drafter comes out `off`, `--draft` absent, `--spec 6` present.
     Worth a line upstream: **`"drafting": "off"` cannot start a model whose pack is native (IQ)** — the choice is
     refused by the engine, not by the Terminal.
   - `--spec 6` alone would not have made a drafter-free run: `suffix_draft` **defaults to 3**
     ([engine/src/program/generate.cpp:1198](../engine/src/program/generate.cpp#L1198)), so with a spec window and no
     model drafter the engine drafts from the suffix tree and still builds verify windows — the arm would have proved
     nothing. `--suffix-draft 0` turns that off, and the lookup drafter is off on its own here:
     [engine/include/strata/core/lookup_default.hpp:23-28](../engine/include/strata/core/lookup_default.hpp#L23-L28)
     returns 12 only when there is no layer split and `suffix_draft` is on. Static reading; whether the fault follows
     the verify window or the drafter is exactly what this arm is meant to tell apart.
3. One card: `"gpu": [1]`. `layer_split_of()`
   [terminal/serve/server_parts/engines.py:783-786](../terminal/serve/server_parts/engines.py#L783-L786) adds
   `--layer-split auto` only when a config names more than one card, so with one card the engine prints "one GPU
   visible, so no split" ([engine/src/program/generate.cpp:4893](../engine/src/program/generate.cpp#L4893)) and there is
   no second stage to fault in. Whether CUDA0 then holds the whole model at the current `--vram-reserve-*` is
   unconfirmed — the same start left it 756 MiB free *with* four layers offloaded.
4. `--peer-device` in `args`, which the same helper honours by not adding the split: the second card becomes an
   expert-cache tier. Untested here, and the peer tier reads its rows over P2P, which this pair may not have.
5. **Take the two sm_70 pins out of `env`** — the cheapest arm of all, no rebuild. `STRATA_SM70_TABLE=1` is this fork's
   own forcing of the Volta table on a box whose mixed compute capability made upstream skip it, and that table is 21
   switches, among them `STRATA_GDN_SPLIT=1`. Upstream then found that exact switch poisonous: `e6c2d002e` (0.1.67,
   #6747) says the sm_70 table's `STRATA_GDN_SPLIT=1` *"holds kVerifyMaxT (8) rows per thread and has no batched
   commit"*, so a window wider than that *"ended the engine (`invalid arguments`, HTTP 503, restart loop under a
   supervisor)"* — and 0.1.67 now drops the table's switch by itself, keeping a user's own `STRATA_GDN_SPLIT=1` only
   with a clamped window and a warning. That guard fires on `--lookup-max-t` only, and a layer split has no lookup
   window (`lookup_default.hpp:23-28` returns 0 with a split), so **0.1.67 does not cover our faulted run** — but it
   shows the class: a switch from the table we force on, meeting a verify window the kernel cannot run. Our faulted
   run's window was *"up to 8 tokens"*, which is `kVerifyMaxT` itself. A lead from reading `e6c2d002e` and the log, and
   the arm is one edit in `env`: drop `STRATA_SM70_TABLE` and `STRATA_ARGMAX_ROWS_SM70` and start again.

**The bisection, for when the cards are free.** Written before the tree moved on: `93883c376` merged v0.2.21 (engine
0.1.67), which carries `e6c2d002e`, so the order of work changed — arm 5 first (a config edit, no build), then a rebuild
at the current tree, and the bisection only if both still fault. It is still written down because it is the only thing
that names a commit.

The tags carry the engine versions: `v0.2.17` is 0.1.63, `v0.2.18`
0.1.64, `v0.2.19` 0.1.65, `v0.2.20` 0.1.66; the control is the kept 0.1.61 binary and the failure is the deployed
0.1.66, so three builds between them bracket it. One build is a worktree, the configure block above, `ninja -j1 strata`
under `ulimit -v` and `nice`/`ionice` (about 50 minutes while another model is served), and the candidate goes to a
path of its own — never over the deployed file. The fault shows itself in the **first** verify window after the
capture, so one 8-token prompt against the candidate is enough to tell fault from no-fault, and the arm to test with
is the served config, not the drafting-off one. `git log --oneline v0.2.17..v0.2.20 -- engine/src/core/verify.cpp
engine/src/core/dflash2.cpp engine/src/kernels/cuda/verify_kernels.cu engine/src/kernels/cuda/dflash2.cu` lists 12
commits to read while the build runs. The first to read is `53f59c064`: its own message says it extends the tiny-cache
(`< 25 %` resident) swap dampening and Zipf-head pinning **to multi-GPU layer splits**, and two of its lines are
visible in this very log (`--prefill auto stays at 8192 … (#5199)` and the 7424-token chunk that CUDA1's 1627 slots
forced). A lead from its commit message and the log, nothing more — it is not a finding until a build says so.

### 2026-11-25: the same config on 0.1.67 is not faulting

At 01:03 this model started again from `engine-cuda12/strata`, which now reports **0.1.67** (`BUILD.json`: version
0.1.67, `src b0c77e575f34d2fe`, `vision_src 259ad3fe697497fd`). That rebuild was not made in this session — it followed
the deploy steps written above, and the engine folder now carries 0.1.67. Config, `env` (all six keys), pack and card
order are unchanged, `DFlash2 drafter on`, and both stages built their verify windows: `verify: window up to 8 tokens,
107.9 MiB of device buffers`, `756 MiB of VRAM free with everything loaded`, CUDA1 `expert cache 1591 slots`.

Through 02:30 the log holds **two** `never rang` lines, both from 2026-11-24 11:48 — nothing since — and the run served
97 prompts in about 80 minutes of real traffic, with its own lines reporting drafting working (`suffix drafts: 45
windows, 116 of 176 drafts accepted`, `decode expert cache hit rate: 90.0 %`, `KV streaming: 92.53 % … hit VRAM`).

What is **not** established: that 0.1.67 fixed anything. The #6747 guard did not fire here — there is no
`STRATA_GDN_SPLIT=1 (the sm_70 default) is dropped` line, as expected, since a layer split has no lookup window — so
whatever stopped the fault is not that. The one visible difference from the faulted run is the prompt chunk: the
faulted run shrank it to **7424 tokens with a 384-slot ring**, this one runs **8192 tokens with a 132-slot ring**. And
the earlier fault came 16 minutes into its run, so being 80 minutes in is past that mark but proves nothing about the
state that produced it.

Two practical consequences. The bisection above has nothing to bisect while the fault does not come back, and arm 5
(dropping `STRATA_SM70_TABLE` and `STRATA_ARGMAX_ROWS_SM70`) is not needed; both stay written down for the day it
returns. And the rollback this section used to offer is **gone**: `strata.old-0.1.61.pre-0.1.66` and
`strata-vision.old-0.1.61.pre-0.1.66` are no longer in `engine-cuda12/`, and nothing kept the 0.1.66 build either — the
folder went 0.1.61 → 0.1.66 → 0.1.67 with only the newest kept. Anyone who wants a way back should copy the current
file aside before the next deploy.

## Two hazards on this checkout

**Running upstream's setup or tests from this folder moves the local files away.** `terminal/setup.py:8382-8407`
(`move_over_old_layout`) treats `strata-*.json`, `run-*.sh` and `engine-cuda12/` in the root of a checkout as leftovers
of the pre-0.2.16 layout and **moves them into `terminal/`**, rewriting the paths inside them; the patterns are
`terminal/setup.py:8373-8374` (the directory list still names `engine-cuda12`), the skip-guard is `:8390-8392`, and in
this tree the function has exactly one caller, `setup.main()` at `terminal/setup.py:11418`. `.gitignore` hides what
lands there (`/terminal/strata-*.json`, `/terminal/run-*.sh`), so `git status` only says the root copies were deleted.
It happened three times on this fork: in this folder on 2026-11-19, in a throwaway `git worktree` on 2026-11-21, and
again on 2026-11-23 in a fresh worktree of the merged tree — each time during a plain `python -m pytest` over
`terminal/serve` and `terminal/tests/terminal`. The 2026-11-23 run was stopped with a plugin that ends the run the
moment a root config disappears, and it named the test: **`terminal/tests/terminal/test_intel_app_install.py`,
`SetupControlMode::test_the_dispatch_in_main_is_by_mode` (`:246-252`)** calls `setup.main()` (line 251) to check which
mode dispatches where, mocking only `setup.CONTROL`, the two setup functions and `sys.argv`. `main()` opens with the
layout pass (`terminal/setup.py:11418`), the guard lets it through in a checkout of this layout, and the move happens
before the mocked Intel code the test is actually about. The 2026-11-21 note blamed `setup.update_install` instead;
that was wrong — its two test files run green and leave all five root configs where they are, and nothing else in
`setup.py` renames a root file. The test file is byte-identical at 0.1.63, so it has been the mover all along. The
rule stays: **run that suite from a separate clone or a worktree, never from this root** — and since 2026-11-23 this
is not only about tidiness, because the served model runs from `engine-cuda12/strata` in this very folder, and a move
would leave its binary and its configs somewhere else for the next restart.

**Nine tests fail here for the box's own reasons, and none of them came from a merge** (all nine were re-run in
worktrees of `strata/main` and of `pre-merge-2026-11-23` on 2026-11-23 and fail identically at both refs):

- `terminal/tests/terminal/test_connections.py::…test_deeply_nested_telemetry_returns_one_redacted_error` — it
  assumes a 20 000-deep JSON breaks the parser; Python 3.14.10 parses it. The file is byte-identical to
  `strata/main`.
- `terminal/serve/test_server.py::ThinkingBudget::test_tokens_drained_after_the_stop_join_the_thinking` — does not
  exist on `strata/main`; fails the same way at every `pre-merge-*` ref.
- Eight TUI tests: `test_fix2_tui_0216.py::S2Nothing80ColumnsCut` ×2, `test_fix_tui_0216.py::SmallWindow`,
  `test_launch_tui.py` ×2, `test_tuiqa_monitor.py::LightTheme` ×3 — window-layout assertions this terminal fails.

## Naive (local-only) model

`Naive-N0.5-Flash` runs on the CPU path through its own binary. Build it with `-DSTRATA_BUILD_NAIVE=ON`
(`STRATA_EXPERIMENTAL_SM60=ON` for this Volta card), serve it with `run-naive.sh` and
`strata-naive-naive.json` (port 8081, so it can run beside the model on 8080). The engine's own check on the real
shards, engine 0.1.66, this box, 2026-11-23:

```
$ ./build-naive2/strata-naive \
      --native /home/dmitriy/projects/ai/LLM/models/Naive-N0.5-Flash-MQ87/Naive-N0.5-Flash-MQ87-00001-of-00004.gguf \
      --draft  /home/dmitriy/projects/ai/LLM/models/Naive-N0.5-Flash-MQ87/draft/Naive-N0.5-Flash-DSpark-Draft-Q8_0.gguf \
      --check
ok: naive_n05_flash, 48 layers (9 DSA + 39 SWA), 256 experts top-8 sigmoid/noaux_tc, 4 shards
ok: draft, 5 layers, block 7, 8 taps, markov 256
```

The model lives in `models/Naive-N0.5-Flash-MQ87/` (the shard names carry `MQ87` too) and the draft in its `draft/`
subfolder; naming the folder `Naive-N0.5-Flash` gets `missing model shard` from the engine.

`ctest --test-dir build-naive2 -R "naive_(kernels|runtime)"` passes both (2/2). Run by hand, `naive_kernels_test`
wants the fixtures directory as its first argument, or a working directory of `engine/` — from the repo root it
reports 14 failed checks and "cannot open fixture tests/naive/fixtures/…", which is the missing argument, not a
regression (`engine/CMakeLists.txt:302-303` passes that argument for `ctest`).

After the tree move the Naive sources are in `engine/src/naive` and `engine/include/strata/naive`, the fixtures and
the numpy oracle in `engine/tests/naive` and `terminal/tools/naive_*.py`; `docs/NAIVE.md` carries the details.

## 2026-12-04: `strata/main` merge and Q4_K_XL choice

The merge brings the Terminal and engine to 0.2.25 / 0.1.73. The local `strata-naive` and `strata-llama`
(GigaChat4) paths remain separate binaries. The new deterministic mode is off by default; peer autonomous mode
is opt-in and gated to an sm_120 main card, so it does not apply to this sm_70 + sm_89 pair. The new peer direct
signal is also opt-in. The native-dense tensor allowlist has expanded, which may change GPU-resident weights
for some models; its impact on this box and UD-Q4_K_XL has not been measured. This is code review, not a
performance result.

For Qwen3.8-Flash-Next-UD-Q4_K_XL, the best balanced existing profile for long prompts is
`strata-ud-q4_k_xl.pcie-auto.json`: V100 first, 4070 SUPER second, int8 KV with 32k resident and a 262k
maximum context. Keep the existing automatic cache and prefill choices. The saved 2026-11-06, three-run
medians show the two mixed-GPU variants are close: at 32k they measured 25.8-26.0 s TTFT and 67.8-70.1
decode tok/s; at 262k they measured 264.7-268.6 s TTFT and 63.1-64.6 decode tok/s. The
`ud-q4_k_xl-ladder` report measured 24.6 s / 72.4 tok/s at 32k and 278.9 s / 62.9 tok/s at 262k. These
older results are not an A/B of engine 0.1.73, and the small differences do not establish a general winner.
For routine short prompts, do not send a longer context than the task needs; keep the two-card profile for
longer prompts and memory headroom.

At the time of this check, the running Qwen NVFP4 server was in the separate
`/home/dmitriy/projects/ai/LLM/strata-nvfp4` checkout, using about 11.4/12.3 GiB on the 4070 SUPER and
31.5/32.8 GiB on the V100. System memory had about 7 GiB available. No launch, restart, build or benchmark
was run against that server; a same-box performance comparison on engine 0.1.73 remains outstanding.
