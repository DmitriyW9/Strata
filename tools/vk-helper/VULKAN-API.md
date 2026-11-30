# Vulkan API, полезные движку Strata

Документ — результат разбора того, как устроен tier `--vk-expert-cache`
(`engine/src/core/vk_experts.cpp`, шейдеры `tools/vk-shaders/*.comp`), и что из
поверхности Vulkan 1.2–1.4 можно добавить движку дальше. Разбит по подсистемам
движка; каждый пункт — «что это», «где у нас упиралось», «что даёт на этой паре
(V100 sm_70 + RTX 4070 SUPER sm_89, закрытый драйвер 580)».

Уровень поддержки отмечен так:

- ✅ — уже используется в движке/PoC
- 🟢 — есть на 4070 SUPER, можно брать
- 🟡 — есть частично / только на одной из карт / нужен открытый модуль ядра
- 🔴 — на этой паре недоступно или бесполезно

---

## 0. Текущее состояние tier'а (baseline для анализа)

`VkExperts` повторяет классический (не-reduce) протокол `RemoteExperts`:
`begin → owns → finish`, забирает только те (layer, expert), что оставили CUDA-tier'ы.
Веса деquantизуются в f32 при `open()` в две device-local арены (GU `[slot][2·FF][H]`,
DOWN `[slot][H][FF]`); три host-visible pinned арены (A / h / out) на `kCapDense=80` строк.
На слой пишется **один** command buffer: GU-dispatch по группам экспертов → device-wide
pipeline barrier → DOWN-dispatch по группам; `submit` + `fence`.

Используемый минимум Vulkan: instance → device по PCI (`VK_EXT_pci_bus_info`) →
compute-очередь, `VK_BUFFER_USAGE_STORAGE_BUFFER`, SSBO-дескрипторы (3 binding),
push constants, `vkWaitForFences`. Этого хватает для корректности, но почти всё
скоростное и транспортное — ниже.

---

## 1. Транспорт между картами (самое ценное для двух-GPU режима)

### 1.1. 🟡 `VK_EXT_external_memory_host` — импорт pinned RAM
Позволяет Vulkan-устройству **замапить уже существующую host-память** (page-locked
буфер CUDA или `mlock`'нутый anon) как `VkDeviceMemory`, без копирования в staging.
Сейчас арены A/h/out — обычные `HOST_VISIBLE|HOST_COHERENT` с `vkMapMemory`: драйвер
копирует в свою внутреннюю staging-область. Если A/out аллоцировать через `cudaHostAlloc` на
стороне primary и импортировать в Vulkan-helpers, получаем **ноль-копийную** выдачу
активаций и строк напрямую в ту же физпамять, что читает CUDA-primary.

- Убирает memcpy gather (сейчас `memcpy(a_host … x[tok])`) и scatter в `finish`.
- Требует `memoryTypeExternalHandleSupportProperties` / alignment по странице;
  на закрытом nvidiadrv host-import поддерживается, но alignment — 64 KiB, а не 4.

### 1.2. 🟡 `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` — peer VRAM через dma-buf
Ключ к **Hidden GEM** из PoC (`tools/vk-helper`, [volta-dmabuf.md]). Primary (V100)
экспортирует свой arena как dma-buf, helper (4070S) импортирует fd в `VkDeviceMemory`
и его compute-шейдер пишет **прямо в VRAM primary**, минуя host. На этой паре это
**единственный** P2P-путь: CUDA P2P между sm_70 и sm_89 закрыт драйвером.

- Сейчас tier отдаёт строки через host (CUDA-P2P-пути нет). dma-buf импорт
  поднимает пропускную строку expert_out с ~PCIe до прямого VRAM→VRAM.
- **Статус модуля (проверено):** `sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf`
  → **`Y`** — `nvidia_drm` загружен с параметром, прежняя регрессия `which-setup.py
  «not loaded»` снята. Это разблокирует **Vulkan↔Vulkan** dma-buf (путь HIDDEN в PoC
  `tools/vk-helper`: owner-арена экспортируется одним Vulkan-устройством, импортируется другим).
- **Но для тира движка остаётся второй, решающий блокиратор — CUDA-конец.** `cuda_probe`
  (перезапущен 2026-11-30, закрытый 580) даёт **`DMA_BUF_SUPPORTED=0`** на обеих картах:
  CUDA-драйвер не может ни импортировать Vulkan dma-buf, ни экспортировать свою `cudaMalloc`
  arena. Пока primary = CUDA (движок такой и есть), tier обязан оставлять возврат через host;
  прямой VRAM→VRAM в `VkExperts` нереализуем даже при `peer_vidmem_dmabuf=Y`.
- На стороне CUDA тот же dma-buf импортируется в `cudaExternalMemory` — но лишь когда
  `DMA_BUF_SUPPORTED=1`; тогда reduce читает arena как нативный CUDA-буфер.

### 1.3. 🟢 `VK_KHR_external_semaphore_fd` / `VK_EXT_semaphore_fd`
Перенос signal/wait между Vulkan-helpers и CUDA-stream'ами через fd. Даёт
**аппаратный** handoff «helper коншил GU → primary может читать» без host-fence-опроса.
В паре с 1.2 это заменяет `vkWaitForFences` в `finish()` на waited-on-CUDA-event.

### 1.4. 🟢 Async compute + отдельная transfer-очередь
Сейчас одна compute-очередь с приоритетом 1.0. Вынести COPYBACK-стиль проталкивания
строк (helper VRAM → arena) на **выделенную transfer queue** — перекрывает copy-engine
с вычислением следующего слоя. В PoC COPYBACK ровно это и измерял как «write across
the card». Очередь `VK_QUEUE_TRANSFER_BIT` есть на обеих картах.

---

## 2. Ускорение самих expert-ядер (GU/DOWN GEMM)

### 2.1. 🟢 `VK_KHR_cooperative_matrix` (core в 1.3) — tensor-core GEMM
Сейчас GU/DOWN — naïve tiled GEMM на `shared` (16×8 wg, тайлы 32×33). Cooperative
matrix (`coopmat`) выкладывает tile на fragment-регистры и вызывает `OpCooperative
MatrixMultiply` — на Turing+ это маппится на **tensor cores** (fp16 accum). Для
H=2560/FF=640 с M≤8 это главный резерв: текущий fp32-tile упирается в ALU, а
coopmat fp16 даёт кратно больше FLOP/цикл на 4070S.

- Цена: weights надо держать в **fp16** (сейчас f32 → в 2× больше VRAM и прогона по L2).
  Деquant в fp16 при `open()` — тот же `h2f`, только хранение half.
- `VK_NV_cooperative_matrix2` (4070S есть): добавляет **fp8**-type coopmat и
  row-scope multicast — целится в MXFP4/NVFP4 expert'ы напрямую (сейчас tier их
  отвергает: `dequant_native_expert` возвращает false на `tail_off!=0`).

### 2.2. 🟢 `VK_KHR_16bit_storage` / fp8 storage types
`VK_KHR_8bit_storage` + `VK_KHR_cooperative_matrix` fp8 (`E4M3/E5M2`) = арена весов
в 4 бита/вес ложится в coopmat без деquant'а в f32 вообще. Для Q2_0/Q4_0 expert'ов
это убирает и деquant-работу в `open()`, и требования к пропускной способности L2.

### 2.3. 🟢 Subgroup ops (`VK_KHR_subgroup_size_control`)
Редукция DOWN (сумма по FF) сейчас идёт через `shared` и дерево без atomic. На 4070S
subgroup-shuffle (`__shfl`-аналог `OpGroupNonUniformFAdd`) сводит частичные суммы без
`shared`-банков. `fullSubgroupSupport` = true; выставлять `subgroupSize=32` в local size.

### 2.4. 🔴 `VK_NV_memory_decompression` (LZ4/Snappy декод на GPU)
Красиво подошло бы под PLE/KV-архив, но требуется **sm_90+** — на 4070S (sm_89) его
нет. Отмечаем как «не для этого железа».

---

## 3. Управление памятью expert-кэша (admission / KV / PLE offload)

### 3.1. 🟢 `VK_EXT_memory_budget`
Спрашивает реальную свободную device-local память **до** аллокации арены. Сейчас
auto-slots считаются через `cudaMemGetInfo` на vk_dev (headroom 1.5 GiB, per_slot =
`3·n_embd·n_ff·4`). `memoryBudget` даёт точнее (учитывает other clients) и позволяет
динамически ресайзить слоты между запросами, а не фиксировать cap 2048 при старте.

### 3.2. 🟢 `VK_EXT_memory_priority`
Расставить приоритеты: expert-веса GU/DOWN — низкий (вытесняются при нехватке),
арена out/gather текущего слоя — высокий. Не даёт OOM на горячем слое.

### 3.3. 🟡 `VK_EXT_pageable_device_local_memory`
Device-local память поверх управляемого swap'а драйвера. Превращает 12 GiB VRAM 4070S
в «виртуальный» expert-кэш: редкозаходимые expert'ы (длинный хвост профиля) физически
в RAM, но без явной выгрузки движком. На закрытом nvidiadrv поддержка неполная
(нужен `nvidia_uvm`+UVM paging); как fallback — сейчас у нас ручная admission.

### 3.4. 🟡 Sparse binding (`VK_KHR_sparse_memory_buffer` / buffer `SPARSE_BINDING`)
Огромная виртуальная GU-арена на **все 512 expert'ов**, но физические страницы только
под resident-подмножество. Убирает пересборку арены при adapt-swap'ах
(`--adapt-swaps 96`): страница expert'а просто перекиндывается, вместо перезаписи 19.7
MiB. Heavy-rebind-путь adapt-ера стал бы O(страница), не O(expert).

---

## 4. Каденс пула и многослойный пайплайн

### 4.1. 🟢 Timeline semaphores (`VK_KHR_timeline_semaphore`, core 1.2)
Сейчас один бинарный `fence` на слой, и `begin` следующего слоя ждёт `finish`
прошлого. Timeline-семафор с монотонным value «слой N готов» даёт **многоуровневую**
загрузку: record слоя N+1, пока GPU считает N; primary читает слой по мере
готовности. Именно то, чего не хватает verify-окнам (`dispatch_multi`).

### 4.2. 🟢 Descriptor indexing + update-after-bind (`VK_EXT_descriptor_indexing`)
Сейчас W/A/R перепривязываются **на каждый слой** через пере-рекорд CB. Bindless-массив SSBO
(`NonUniform` indexing) + update-after-bind = **один** CB на весь инференс, индекс
слота — из push constant / device address. Убирает CPU-стоимость per-layer record
(а её при 8–128 слоях ×2 dispatch видно на коротких запросах).

### 4.3. 🟢 `VK_KHR_buffer_device_address` (core 1.3)
Прямые указатели в шейдере вместо биндингов. С 4.2 — bindless expert tier, где
`slot_of[layer][expert]` читается из device-буфера и адрес GU/DOWN считается на лету.
Также enables `OpConvertUToPtr` для 1.2-импорта host-pinned арен без дескрипторов.

---

## 5. Наблюдаемость и Portability

### 5.1. 🟢 `VK_EXT_debug_utils` / `VK_EXT_debug_marker`
Обернуть каждый expert-group label'ом → в RenderDoc / `nvidia` profiling видно,
сколько CU-времени слой висит в GU vs barrier vs DOWN. Сейчас tier для профилирования
«чёрный ящик» между CUDA-ядрами.

### 5.2. 🟢 `VK_EXT_calibration_control` / performance query
Счётчики occupancy/dram-throughput с шейдерных стадий — калибровать геометрию expert-GEMM
против реального железа вместо ручных тайлов 32×33.

### 5.3. Portability уже учтён
`vk_experts.cpp` без `STRATA_HAVE_VULKAN` собирается в portable-стабы
(open → «built without the Vulkan expert tier»), поэтому `expert_source.cpp` линкуется
в Metal/SYCL-сборках. Все расширения запрашивать **перечислением доступных**, а не
жёстко: на V100 без vulkan-driver tier просто не поднимется и корректно останется на CPU pool.

---

## 6. Сводная матрица «расширение → подсистема Strata»

| Расширение | Expert tier (GU/DOWN) | KV / PLE staging | Vision encoder | Drafter (dflash2) | Карта |
|---|:--:|:--:|:--:|:--:|:--:|
| external_memory_host | gather/scatter 0-copy | KV host DMA | input embed | — | 🟡 обе |
| external_memory_dma_buf | Hidden GEM return | KV→peer VRAM | feature return | draft hidden | 🟡 drm=Y, CUDA=0 |
| external_semaphore_fd | finish→reduce handoff | — | — | verify handoff | 🟢 |
| async/transfer queue | COPYBACK overlap | KV prefetch overlap | — | — | 🟢 |
| cooperative_matrix | **fp16 tensor GEMM** | — | attn GEMM | — | 🟢 4070S |
| coopmat2 / fp8 storage | **fp8/MXFP4 native** | — | — | — | 🟢 4070S |
| subgroup ops | DOWN reduction | argmax rows | softmax | topk | 🟢 |
| memory_budget | slot admission | arena sizing | — | — | 🟢 |
| memory_priority | resident vs tail | hot KV vs cold | — | — | 🟢 |
| pageable_device_local | 512-expert вирт.кэш | giant KV | — | — | 🟡 |
| sparse binding | adapt-swap rebind O(page) | KV defrag | — | — | 🟡 |
| timeline semaphore | multi-layer pipelining | — | — | window cadence | 🟢 |
| descriptor indexing + BDA | bindless, 1 CB | bindless KV | bindless attn | — | 🟢 |
| debug_utils / perf query | profiling | — | — | — | 🟢 |
| memory_decompression | — | PLE/KV archive | — | — | 🔴 sm_90 |

---

## 7. Рекомендуемая очерёдность внедрения

1. **dma-buf return (1.2)** — самый большой куш: возвращает expert-строки в VRAM
   primary напрямую; CUDA P2P на этой паре закрыт, и это единственный P2P-путь.
   Модуль больше **не** блокиратор: `peer_vidmem_dmabuf=Y` (проверено `sudo cat`). Остался
   CUDA-конец — `cuda_probe` → **`DMA_BUF_SUPPORTED=0`** на обеих картах (закрытый 580),
   поэтому для CUDA-primary tier возврат dma-buf нереализуем. Готовить его стоит под
   **Vulkan-primary порт** (обе стороны Vulkan — путь HIDDEN в PoC уже меряется) либо
   дождаться драйвера с `DMA_BUF_SUPPORTED=1`. Перепроверять `./tools/vk-helper/cuda_probe`
   после каждого обновления драйвера: как только станет `1`, HOST→dma-buf — замена одного
   аллокатора арены + импорта fd в `vk_experts.cpp` (контракт seam'а не меняется).
2. **cooperative_matrix (2.1)** — fp16 arena + coopmat GEMM: кратно быстрее текущих
   naïve-tile fp32 на 4070S. Дёшево по коду (меняется тело `expert_*.comp`).
   ✅ **внедрено** (2026-11-30): `variant_=2`, шейдеры `expert_{gu,down}_cm.comp`
   (f16×f16→f32, 16×16×16, `gl_ScopeSubgroup`), конвейер выбирается в `open()` по наличию
   f16-coopmat-формы; геометрия `kTiles=k/16`, dispatch по 16-кратным тайлам.
3. **timeline semaphores (4.1)** — пайплайн слоёв, снимает host-fence-serialize
   между `begin`/`finish`.
   ✅ **внедрено**: `done_` (timeline, core 1.2) + `submit()`/`wait_done()`; `seq_`-value
   вместо fence-reset. Fence остался только для upload и как fallback на device < 1.2.
4. **external_memory_host (1.1)** + **subgroup (2.3)** — 0-copy gather/scatter и
   дешёвая редукция: чистый win без новых зависимостей от drm-модуля.
   ✅ **внедрено**: `host_arena()` импортирует host RAM в pinned-арены (`gather_row`/
   `scatter_row` пишут прямо в страницы GPU); `variant_=1` — `expert_{gu,down}_sg.comp`
   (один subgroup на элемент, `subgroupAdd`). Device-расширение для subgroup-ops не нужно
   (core с 1.1) — вариант гейтится по `apiVersion`. Upload для f16-вариантов идёт в две
   стадии: де-квант в f32-стейджинг, затем `f2h`-конверсия в f16-стейджинг.
5. bindless (4.2/4.3), sparse (3.4), memory hints (3.1/3.2) — second wave,
   снижают CPU-overhead и делают adapt-swap/KV-offload асимптотически дешевле.
   ◐ **memory hints частично**: `memory_budget` (бюджет/использование VRAM helper'а) и
   `memory_priority` (веса low, горячие арены high) подключены в `open()` с graceful-fallback;
   bindless/sparse — не трогали.

> Замечание по safety: tier спрашивает расширения списком; ни одно из пунктов выше
> не меняет контракт seam'а (`begin/owns/finish`, `kind=2`, non-weighted rows).
> Любое из них — внутренняя оптимизация `VkExperts`, CPU pool остаётся fallback.
