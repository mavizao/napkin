# NAPKIN Official Performance Benchmark Suite — AMD Ryzen AI Max+ 395 (`gfx1151` + XDNA 2)

**Where to look:**

| Numbers | Version | Section |
| :--- | :--- | :--- |
| **The three models today, in tokens per second** | **v2.8.0** | [12.7](#127-v280-the-three-models-in-the-same-test-windows-11-93-w) |
| What v2.8.0 changed in Qwen4-35B-A3B | v2.8.0 and v2.7.0 | [12.8](#128-v280-the-new-mtp-weights-of-qwen4-35b-a3b-windows-11) |
| What v2.7.0 changed in the two Qwen models | v2.7.0 and v2.6.1 | [12.6](#126-v270-vs-v261-the-two-qwen-models-windows-11-85-w) |
| What v2.6.0 changed in the three models, in long conversations | v2.6.0 and v2.5.0 | [12.5](#125-v260-vs-v250-windows-11-85-w) |
| Mistral 5 Nano, one slot and several slots, `--fast` and Normal, images | v2.5.0 and v2.4.0 | [12.3](#123-mistral-5-nano-nemochonk-nano-95b-a7b-preview-at-85-w) |
| Qwen3.8-Flash-Next in 144 combinations of mode, slots, context and workload | v1.0.0 | [2](#2-executive-summary--cold-prefill-throughput-avg-toks) to 9 |
| Qwen4-35B-A3B, Normal and `--fast` | v1.0.0 | [12.1 and 12.2](#121-qwen4-35b-a3b-cold-prefill--resident-weights-reference) |
| How each one was measured | | [10](#10-benchmark-workload-design--methodology) |

The rest of this header describes the v1.0.0 campaign of Sections 1 to 11.

> **Models & Modes Tested:** `Qwen3.8-Flash-Next` in **Normal Mode** (`INT8` GDN/QSA/MTP dense) and **Opt-in `--fast` Mode** (`MK395_GDN_MXFP4=6` W4A16 GDN/QSA/MTP dense), both with lossless `Delta-E8M0` SMEM MoE scale compression (`δ = 0`) and `0 B/lane` register spill  
> **Hardware:** AMD Ryzen AI Max+ 395 (Strix Halo, gfx1151 Radeon 8060S 40 RDNA 3.5 CUs + XDNA 2 NPU, 128 GB unified LPDDR5X-8000, 64 GB assigned to iGPU)  
> **OS & Power Envelope:** Windows 11, verified High performance plan, G-Helper mode 1, 85 W (SPL = sPPT = fPPT = 85 W), unlocked session  
> **Decoding Policy (144-cell matrix below):** Temperature `0.0` (greedy `argmax`, bit-exact 2-plane WMMA triage, and `B=1` `DFlash2 T=8` bursts), Non-thinking (`enable_thinking = false`), `100%` cold prefill (`cached_tokens = 0`). *(NAPKIN also supports real GPU stochastic sampling with `temperature`, `top_p`, `top_k`, and `seed` via deterministic Philox-4x32-10 + unified `M=4` (`k=3`) exact speculative rejection sampling; omitting `temperature` on OpenAI/Anthropic uses the standard `0.7` API default with a random 64-bit seed and disables `B=1` `DFlash2 T=8`, while passing `temperature: 0` selects the greedy fast path measured across all 144 cells below. Passing `seed` guarantees exact target-distribution sampling under any concurrency and bit-exact reproducibility under the same batch/draft trajectory.)*  
> **NPU & Precision Scope:** On Windows with XRT, the XDNA 2 NPU overlaps on prefill chunks **`>= 2,048` tokens** for **`37.3%`** (Flash-Next) / **`33.2%`** (Qwen4) of the **Layer-0 GDN input projection**; all remaining layers, short prompts, decode, and Linux Phase 1A run 100% on the `gfx1151` GPU. In **Normal mode**, dense projections use `INT8` per-channel quantization (our `δ = 0` baseline against the unpruned reference path) while MoE experts remain official AMD Quark `MXFP4` with lossless **`Delta-E8M0`** scale compression (`δ = 0`, `−2.88 GiB`); opt-in **`--fast`** moves dense GDN/QSA/MTP projections to `MXFP4 W4A16`, delivering **`+5.1%`** (`B=1`), **`+6.2%`** (`B=2`), and **`+13.1%`** (`B=4`) median decode gains across the 144 cells below.  
> **Engine Commit & Date:** `v1.0.0` · Measured `2026-12-18 23:48:43 UTC`

---

## 1. Kernel & Unified GPU Memory Usage During the Runs (`Normal` vs `--fast`)

Measured live via Windows 11 `IDXCoreAdapter::QueryState(AdapterMemoryBudget)` and the native HIP allocator inside each active serving session:

| Mode | Batch Profile | Slots × Max Context | Total Kernel + GPU Memory in Run (`DXCore`) | Resident Model Weights | Session KV + Arenas + Engram | Engram GPU Hot Tier | Pre-Allocated Radix Pool | Speculative Stack Active |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`--fast`** (`MXFP4`) | **`B=1`** | `1 × 262,144` | **76.93 GiB** (peak `76.93 GiB`) | `63.24 GiB` | `13.31 GiB` | `2.38 GiB (16,000,000 rows)` | `2.00 GiB` (`6` slots) | `DFlash2 T=8` (`γ=7`) + `Prompt Lookup` + `MTP k=3` |
| **`--fast`** (`MXFP4`) | **`B=2`** | `2 × 131,072` | **76.18 GiB** (peak `76.18 GiB`) | `63.24 GiB` | `12.57 GiB` | `1.56 GiB (10,500,000 rows)` | `2.00 GiB` (`6` slots) | Batched `MTP k=3` (`J1/J2` HIP Graphs, `V=2`) |
| **`--fast`** (`MXFP4`) | **`B=4`** | `4 × 65,536` | **76.99 GiB** (peak `76.99 GiB`) | `63.24 GiB` | `13.14 GiB` | `1.56 GiB (10,500,000 rows)` | `2.00 GiB` (`6` slots) | Sub-batch `MTP k=3` (`J1/J2/J3/J4` HIP Graphs + Vision Tower) |
| **`Normal`** (`INT8`) | **`B=1`** | `1 × 262,144` | **78.29 GiB** (peak `78.29 GiB`) | `64.39 GiB` | `13.31 GiB` | `2.38 GiB (16,000,000 rows)` | `2.00 GiB` (`6` slots) | `DFlash2 T=8` (`γ=7`) + `Prompt Lookup` + `MTP k=3` |
| **`Normal`** (`INT8`) | **`B=2`** | `2 × 131,072` | **77.69 GiB** (peak `77.69 GiB`) | `64.46 GiB` | `12.57 GiB` | `1.56 GiB (10,500,000 rows)` | `2.00 GiB` (`6` slots) | Batched `MTP k=3` (`J1/J2` HIP Graphs, `V=2`) |
| **`Normal`** (`INT8`) | **`B=4`** | `4 × 65,536` | **78.78 GiB** (peak `78.78 GiB`) | `64.46 GiB` | `13.15 GiB` | `1.56 GiB (10,500,000 rows)` | `2.00 GiB` (`6` slots) | Sub-batch `MTP k=3` (`J1/J2/J3/J4` HIP Graphs + Vision Tower) |

> **Memory notes:** Lossless `Delta-E8M0` SMEM compression shrinks the 144 MoE scale banks by **2.88 GiB** (`δ = 0` bit-exact) in both modes, `--fast` (`MK395_GDN_MXFP4=6`) reduces resident dense weights by **1.15–1.22 GiB** over Normal `INT8` (**1.36–1.79 GiB** less total `DXCore` unified memory in run), and inactive persistent scratch recycling (`scratchTempInativo`) saves **249.8–865.6 MiB** across `B=1..4` sessions.

---

## 2. Executive Summary — Cold Prefill Throughput (`avg tok/s`)

Average cold prefill throughput (`tok/s`) after inference start (`100%` cold `cached_tokens = 0`, XDNA 2 NPU prefill enabled; full `min / avg / max` prefill tables are in Sections 4–9):

### 2.1 Opt-In `--fast` Mode (`Qwen3.8-Flash-Next-fast`, `MK395_GDN_MXFP4=6`) — Cold Prefill (`avg tok/s`)

| Workload | `B=1` @ `0` | `B=1` @ `4k` | `B=1` @ `8k` | `B=1` @ `32k` | `B=2` @ `0` | `B=2` @ `4k` | `B=2` @ `8k` | `B=2` @ `32k` | `B=4` @ `0` | `B=4` @ `4k` | `B=4` @ `8k` | `B=4` @ `32k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose** | **`689`** | **`1,391`** | **`1,417`** | **`1,354`** | **`648`** | **`1,389`** | **`1,343`** | **`1,324`** | **`532`** | **`1,296`** | **`1,276`** | **`1,284`** |
| **Repetitive prose** | **`684`** | **`1,390`** | **`1,431`** | **`1,345`** | **`608`** | **`1,342`** | **`1,317`** | **`1,357`** | **`526`** | **`1,308`** | **`1,283`** | **`1,260`** |
| **Code creation** | **`765`** | **`1,382`** | **`1,434`** | **`1,323`** | **`690`** | **`1,334`** | **`1,292`** | **`1,361`** | **`576`** | **`1,254`** | **`1,337`** | **`1,262`** |
| **Repetitive code creation** | **`768`** | **`1,353`** | **`1,453`** | **`1,306`** | **`622`** | **`1,343`** | **`1,339`** | **`1,359`** | **`617`** | **`1,270`** | **`1,294`** | **`1,256`** |
| **Code edit** | **`1,014`** | **`1,425`** | **`1,424`** | **`1,300`** | **`1,001`** | **`1,340`** | **`1,392`** | **`1,322`** | **`979`** | **`1,261`** | **`1,288`** | **`1,296`** |
| **Repetitive code edit** | **`1,280`** | **`1,375`** | **`1,429`** | **`1,286`** | **`1,201`** | **`1,329`** | **`1,370`** | **`1,364`** | **`1,149`** | **`1,273`** | **`1,292`** | **`1,290`** |

### 2.2 Normal Mode (`Qwen3.8-Flash-Next`, Default `INT8` GDN/QSA/MTP) — Cold Prefill (`avg tok/s`)

| Workload | `B=1` @ `0` | `B=1` @ `4k` | `B=1` @ `8k` | `B=1` @ `32k` | `B=2` @ `0` | `B=2` @ `4k` | `B=2` @ `8k` | `B=2` @ `32k` | `B=4` @ `0` | `B=4` @ `4k` | `B=4` @ `8k` | `B=4` @ `32k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose** | **`642`** | **`1,476`** | **`1,454`** | **`1,344`** | **`599`** | **`1,335`** | **`1,310`** | **`1,297`** | **`506`** | **`1,291`** | **`1,299`** | **`1,234`** |
| **Repetitive prose** | **`634`** | **`1,454`** | **`1,417`** | **`1,319`** | **`572`** | **`1,296`** | **`1,285`** | **`1,333`** | **`480`** | **`1,256`** | **`1,331`** | **`1,280`** |
| **Code creation** | **`743`** | **`1,430`** | **`1,479`** | **`1,317`** | **`665`** | **`1,299`** | **`1,286`** | **`1,354`** | **`565`** | **`1,242`** | **`1,281`** | **`1,240`** |
| **Repetitive code creation** | **`749`** | **`1,378`** | **`1,459`** | **`1,302`** | **`681`** | **`1,321`** | **`1,296`** | **`1,335`** | **`575`** | **`1,224`** | **`1,301`** | **`1,271`** |
| **Code edit** | **`1,038`** | **`1,390`** | **`1,448`** | **`1,292`** | **`1,007`** | **`1,296`** | **`1,372`** | **`1,399`** | **`958`** | **`1,254`** | **`1,287`** | **`1,212`** |
| **Repetitive code edit** | **`1,207`** | **`1,395`** | **`1,466`** | **`1,308`** | **`1,116`** | **`1,282`** | **`1,313`** | **`1,344`** | **`1,092`** | **`1,214`** | **`1,293`** | **`1,225`** |

---

## 3. Executive Summary — Decode Throughput (`avg tok/s`)

Average aggregate decode throughput (`tok/s`) after inference start (Non-thinking; full `min / avg / max` decode tables follow below):

### 3.1 Opt-In `--fast` Mode (`Qwen3.8-Flash-Next-fast`, `MK395_GDN_MXFP4=6`) — Decode (`avg tok/s`)

| Workload | `B=1` @ `0` | `B=1` @ `4k` | `B=1` @ `8k` | `B=1` @ `32k` | `B=2` @ `0` | `B=2` @ `4k` | `B=2` @ `8k` | `B=2` @ `32k` | `B=4` @ `0` | `B=4` @ `4k` | `B=4` @ `8k` | `B=4` @ `32k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose** | **`45.0`** | **`47.0`** | **`46.5`** | **`46.3`** | **`70.1`** | **`67.2`** | **`67.8`** | **`67.5`** | **`116.1`** | **`109.6`** | **`103.5`** | **`108.9`** |
| **Repetitive prose** | **`106.5`** | **`100.2`** | **`96.2`** | **`94.6`** | **`112.2`** | **`105.0`** | **`101.2`** | **`104.8`** | **`179.7`** | **`157.9`** | **`164.2`** | **`165.4`** |
| **Code creation** | **`96.8`** | **`84.6`** | **`82.5`** | **`83.0`** | **`109.2`** | **`107.5`** | **`106.3`** | **`100.2`** | **`180.6`** | **`169.9`** | **`166.9`** | **`147.2`** |
| **Repetitive code creation** | **`107.3`** | **`101.8`** | **`100.1`** | **`91.0`** | **`109.5`** | **`104.0`** | **`103.5`** | **`103.1`** | **`175.2`** | **`160.9`** | **`155.9`** | **`165.1`** |
| **Code edit** | **`101.2`** | **`94.1`** | **`91.9`** | **`88.7`** | **`106.7`** | **`107.4`** | **`106.2`** | **`102.2`** | **`174.1`** | **`168.0`** | **`168.7`** | **`153.3`** |
| **Repetitive code edit** | **`91.8`** | **`102.1`** | **`96.6`** | **`91.0`** | **`103.8`** | **`102.6`** | **`99.9`** | **`101.1`** | **`165.7`** | **`159.6`** | **`155.7`** | **`158.5`** |

### 3.2 Normal Mode (`Qwen3.8-Flash-Next`, Default `INT8` GDN/QSA/MTP) — Decode (`avg tok/s`)

| Workload | `B=1` @ `0` | `B=1` @ `4k` | `B=1` @ `8k` | `B=1` @ `32k` | `B=2` @ `0` | `B=2` @ `4k` | `B=2` @ `8k` | `B=2` @ `32k` | `B=4` @ `0` | `B=4` @ `4k` | `B=4` @ `8k` | `B=4` @ `32k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose** | **`42.7`** | **`44.6`** | **`43.5`** | **`43.4`** | **`67.7`** | **`69.1`** | **`68.0`** | **`64.7`** | **`102.2`** | **`96.6`** | **`98.5`** | **`95.8`** |
| **Repetitive prose** | **`102.5`** | **`96.7`** | **`93.0`** | **`88.9`** | **`109.2`** | **`100.8`** | **`98.6`** | **`99.3`** | **`159.4`** | **`148.5`** | **`145.2`** | **`146.8`** |
| **Code creation** | **`89.7`** | **`87.7`** | **`87.7`** | **`80.0`** | **`102.3`** | **`99.6`** | **`97.5`** | **`91.3`** | **`156.9`** | **`149.5`** | **`147.4`** | **`129.6`** |
| **Repetitive code creation** | **`98.8`** | **`95.7`** | **`95.7`** | **`85.9`** | **`99.9`** | **`97.5`** | **`96.5`** | **`99.5`** | **`148.1`** | **`139.8`** | **`140.8`** | **`144.3`** |
| **Code edit** | **`80.4`** | **`87.7`** | **`89.7`** | **`84.7`** | **`105.7`** | **`98.5`** | **`99.5`** | **`96.6`** | **`160.6`** | **`149.4`** | **`142.8`** | **`137.2`** |
| **Repetitive code edit** | **`95.8`** | **`93.3`** | **`92.6`** | **`89.3`** | **`95.8`** | **`94.7`** | **`93.7`** | **`96.0`** | **`146.6`** | **`142.9`** | **`137.6`** | **`141.6`** |

### 3.3 Charts of the v1.0.0 Campaign

<details>
<summary>Decode by slots, decode by context, cold prefill and memory</summary>

![Decode throughput of Qwen3.8-Flash-Next with 1, 2 and 4 slots](assets/charts/01_decode_scaling_b1_to_b4.png)

![Decode throughput from 0 to 32k tokens of context](assets/charts/02_context_scaling_0_to_32k.png)

![Cold prefill throughput](assets/charts/03_cold_prefill_85w.png)

![Unified memory in use, and the kernel count of v1.0.0](assets/charts/04_unified_memory_and_kernels.png)

</details>

---

## 4. Opt-In `--fast` Mode (`MK395_GDN_MXFP4=6`) — `B=1` (`1 × 262,144` Profile)

Measured after inference start (`temperature = 0`, Non-thinking, `100%` cold prefill `cached_tokens = 0`). `B=1` activates the full **3-tier speculative cascade** (`Prompt Lookup n-gram` + `DFlash2 T=8` block-diffusion drafter + `MTP k=3`).

### 4.1 Cold Prefill Throughput (`min / avg / max tok/s`)

| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `175` | `175` | `679.0` | **`688.7`** | `701.9` | `2` |
| `0` (short) | **Repetitive prose** | `177` | `177` | `680.7` | **`684.0`** | `690.4` | `2` |
| `0` (short) | **Code creation** | `206` | `206` | `752.2` | **`765.1`** | `781.9` | `2` |
| `0` (short) | **Repetitive code creation** | `219` | `219` | `747.2` | **`768.4`** | `794.1` | `2` |
| `0` (short) | **Code edit** | `641` | `641` | `919.1` | **`1,014.4`** | `1,134.0` | `2` |
| `0` (short) | **Repetitive code edit** | `939` | `939` | `1,266.7` | **`1,279.5`** | `1,294.5` | `2` |
| `4,096` | **Prose** | `4,096` | `4,096` | `1,382.4` | **`1,391.3`** | `1,402.5` | `2` |
| `4,096` | **Repetitive prose** | `4,096` | `4,096` | `1,386.1` | **`1,389.8`** | `1,395.7` | `2` |
| `4,096` | **Code creation** | `4,096` | `4,096` | `1,358.6` | **`1,381.8`** | `1,408.1` | `2` |
| `4,096` | **Repetitive code creation** | `4,096` | `4,096` | `1,348.2` | **`1,352.8`** | `1,359.6` | `2` |
| `4,096` | **Code edit** | `4,096` | `4,096` | `1,425.1` | **`1,425.3`** | `1,427.8` | `2` |
| `4,096` | **Repetitive code edit** | `4,096` | `4,096` | `1,373.2` | **`1,374.6`** | `1,378.2` | `2` |
| `8,192` | **Prose** | `8,192` | `8,192` | `1,414.1` | **`1,416.9`** | `1,421.7` | `2` |
| `8,192` | **Repetitive prose** | `8,192` | `8,192` | `1,408.1` | **`1,430.7`** | `1,456.3` | `2` |
| `8,192` | **Code creation** | `8,192` | `8,192` | `1,427.2` | **`1,433.9`** | `1,442.8` | `2` |
| `8,192` | **Repetitive code creation** | `8,192` | `8,192` | `1,424.0` | **`1,453.1`** | `1,485.6` | `2` |
| `8,192` | **Code edit** | `8,192` | `8,192` | `1,420.6` | **`1,424.5`** | `1,430.5` | `2` |
| `8,192` | **Repetitive code edit** | `8,192` | `8,192` | `1,429.2` | **`1,429.2`** | `1,431.2` | `2` |
| `32,768` | **Prose** | `32,768` | `32,768` | `1,256.3` | **`1,354.3`** | `1,438.4` | `4` |
| `32,768` | **Repetitive prose** | `32,768` | `32,768` | `1,293.2` | **`1,345.4`** | `1,384.9` | `4` |
| `32,768` | **Code creation** | `32,768` | `32,768` | `1,272.8` | **`1,323.0`** | `1,421.8` | `4` |
| `32,768` | **Repetitive code creation** | `32,768` | `32,768` | `1,242.4` | **`1,306.1`** | `1,421.2` | `4` |
| `32,768` | **Code edit** | `32,768` | `32,768` | `1,225.3` | **`1,299.9`** | `1,411.4` | `4` |
| `32,768` | **Repetitive code edit** | `32,768` | `32,768` | `1,241.1` | **`1,286.1`** | `1,359.3` | `4` |

### 4.2 Decode Throughput (`min / avg / max tok/s`)

| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Spec. Acceptance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `256` | `32.7` | **`45.0`** | `63.8` | `40.7%` |
| `0` (short) | **Repetitive prose** | `256` | `92.4` | **`106.5`** | `124.4` | `86.9%` |
| `0` (short) | **Code creation** | `256` | `70.3` | **`96.8`** | `124.0` | `81.1%` |
| `0` (short) | **Repetitive code creation** | `256` | `88.0` | **`107.3`** | `127.8` | `88.6%` |
| `0` (short) | **Code edit** | `256` | `74.2` | **`101.2`** | `140.6` | `82.1%` |
| `0` (short) | **Repetitive code edit** | `256` | `45.5` | **`91.8`** | `130.8` | `82.8%` |
| `4,096` | **Prose** | `256` | `33.7` | **`47.0`** | `61.2` | `44.4%` |
| `4,096` | **Repetitive prose** | `256` | `79.6` | **`100.2`** | `120.7` | `88.3%` |
| `4,096` | **Code creation** | `256` | `66.9` | **`84.6`** | `105.1` | `73.2%` |
| `4,096` | **Repetitive code creation** | `256` | `84.7` | **`101.8`** | `119.0` | `88.6%` |
| `4,096` | **Code edit** | `256` | `67.6` | **`94.1`** | `133.8` | `82.8%` |
| `4,096` | **Repetitive code edit** | `256` | `70.4` | **`102.1`** | `120.4` | `82.8%` |
| `8,192` | **Prose** | `256` | `27.5` | **`46.5`** | `67.5` | `44.2%` |
| `8,192` | **Repetitive prose** | `256` | `55.5` | **`96.2`** | `121.2` | `88.3%` |
| `8,192` | **Code creation** | `256` | `45.2` | **`82.5`** | `102.4` | `72.4%` |
| `8,192` | **Repetitive code creation** | `256` | `84.0` | **`100.1`** | `118.6` | `88.6%` |
| `8,192` | **Code edit** | `256` | `66.3` | **`91.9`** | `132.2` | `81.6%` |
| `8,192` | **Repetitive code edit** | `256` | `54.6` | **`96.6`** | `118.0` | `82.8%` |
| `32,768` | **Prose** | `256` | `33.5` | **`46.3`** | `61.9` | `46.0%` |
| `32,768` | **Repetitive prose** | `256` | `68.7` | **`94.6`** | `120.1` | `88.3%` |
| `32,768` | **Code creation** | `256` | `48.7` | **`83.0`** | `101.5` | `76.7%` |
| `32,768` | **Repetitive code creation** | `256` | `65.5` | **`91.0`** | `114.2` | `88.6%` |
| `32,768` | **Code edit** | `256` | `69.5` | **`88.7`** | `113.9` | `82.8%` |
| `32,768` | **Repetitive code edit** | `256` | `72.2` | **`91.0`** | `108.3` | `82.8%` |

---

## 5. Opt-In `--fast` Mode (`MK395_GDN_MXFP4=6`) — `B=2` (`2 × 131,072` Profile)

Aggregate throughput across **2 concurrent requests** running simultaneously (`temperature = 0`, Non-thinking, `100%` cold prefill `cached_tokens = 0`). Decode `min / avg / max` is measured strictly inside the steady-state `2`-way concurrent overlap window.

### 5.1 Cold Prefill Throughput (`min / avg / max tok/s`)

| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `175` | `350` | `615.6` | **`647.8`** | `683.4` | `2` |
| `0` (short) | **Repetitive prose** | `177` | `354` | `606.3` | **`608.3`** | `610.3` | `2` |
| `0` (short) | **Code creation** | `206` | `412` | `687.6` | **`690.2`** | `692.9` | `2` |
| `0` (short) | **Repetitive code creation** | `219` | `438` | `558.7` | **`621.7`** | `700.6` | `2` |
| `0` (short) | **Code edit** | `641` | `1,282` | `955.5` | **`1,001.0`** | `1,051.0` | `2` |
| `0` (short) | **Repetitive code edit** | `939` | `1,878` | `1,182.9` | **`1,201.0`** | `1,219.7` | `2` |
| `4,096` | **Prose** | `4,096` | `8,192` | — (`n=1`) | **`1,389.4`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive prose** | `4,096` | `8,192` | — (`n=1`) | **`1,342.1`** | — (`n=1`) | `1` |
| `4,096` | **Code creation** | `4,096` | `8,192` | — (`n=1`) | **`1,333.5`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code creation** | `4,096` | `8,192` | — (`n=1`) | **`1,343.0`** | — (`n=1`) | `1` |
| `4,096` | **Code edit** | `4,096` | `8,192` | — (`n=1`) | **`1,340.2`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code edit** | `4,096` | `8,192` | — (`n=1`) | **`1,329.3`** | — (`n=1`) | `1` |
| `8,192` | **Prose** | `8,192` | `16,384` | — (`n=1`) | **`1,343.1`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive prose** | `8,192` | `16,384` | — (`n=1`) | **`1,317.0`** | — (`n=1`) | `1` |
| `8,192` | **Code creation** | `8,192` | `16,384` | — (`n=1`) | **`1,291.9`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code creation** | `8,192` | `16,384` | — (`n=1`) | **`1,339.3`** | — (`n=1`) | `1` |
| `8,192` | **Code edit** | `8,192` | `16,384` | — (`n=1`) | **`1,392.0`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code edit** | `8,192` | `16,384` | — (`n=1`) | **`1,369.7`** | — (`n=1`) | `1` |
| `32,768` | **Prose** | `32,768` | `65,536` | — (`n=1`) | **`1,324.1`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive prose** | `32,768` | `65,536` | — (`n=1`) | **`1,356.7`** | — (`n=1`) | `1` |
| `32,768` | **Code creation** | `32,768` | `65,536` | — (`n=1`) | **`1,361.3`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code creation** | `32,768` | `65,536` | — (`n=1`) | **`1,358.9`** | — (`n=1`) | `1` |
| `32,768` | **Code edit** | `32,768` | `65,536` | — (`n=1`) | **`1,321.7`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code edit** | `32,768` | `65,536` | — (`n=1`) | **`1,364.3`** | — (`n=1`) | `1` |

### 5.2 Decode Throughput (`min / avg / max tok/s`)

| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Per-Slot Decode `avg` | Spec. Acceptance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `256` | `49.8` | **`70.1`** | `107.2` | `35.0` | `42.1%` |
| `0` (short) | **Repetitive prose** | `256` | `92.9` | **`112.2`** | `139.1` | `56.1` | `92.0%` |
| `0` (short) | **Code creation** | `256` | `75.9` | **`109.2`** | `129.4` | `54.6` | `92.1%` |
| `0` (short) | **Repetitive code creation** | `256` | `90.3` | **`109.5`** | `123.1` | `54.7` | `93.6%` |
| `0` (short) | **Code edit** | `256` | `92.7` | **`106.7`** | `129.4` | `53.3` | `90.8%` |
| `0` (short) | **Repetitive code edit** | `256` | `83.1` | **`103.8`** | `121.3` | `51.9` | `88.1%` |
| `4,096` | **Prose** | `256` | `51.1` | **`67.2`** | `83.9` | `33.6` | `45.5%` |
| `4,096` | **Repetitive prose** | `256` | `90.9` | **`105.0`** | `123.4` | `52.5` | `93.8%` |
| `4,096` | **Code creation** | `256` | `85.3` | **`107.5`** | `136.0` | `53.7` | `89.9%` |
| `4,096` | **Repetitive code creation** | `256` | `89.0` | **`104.0`** | `120.2` | `52.0` | `92.6%` |
| `4,096` | **Code edit** | `256` | `95.7` | **`107.4`** | `127.8` | `53.7` | `91.7%` |
| `4,096` | **Repetitive code edit** | `256` | `74.8` | **`102.6`** | `122.9` | `51.3` | `88.2%` |
| `8,192` | **Prose** | `256` | `54.5` | **`67.8`** | `84.5` | `33.9` | `47.8%` |
| `8,192` | **Repetitive prose** | `256` | `84.8` | **`101.2`** | `118.2` | `50.6` | `92.2%` |
| `8,192` | **Code creation** | `256` | `75.6` | **`106.3`** | `127.9` | `53.2` | `91.5%` |
| `8,192` | **Repetitive code creation** | `256` | `93.0` | **`103.5`** | `111.4` | `51.7` | `92.6%` |
| `8,192` | **Code edit** | `256` | `85.1` | **`106.2`** | `123.4` | `53.1` | `91.7%` |
| `8,192` | **Repetitive code edit** | `256` | `84.5` | **`99.9`** | `109.1` | `50.0` | `88.2%` |
| `32,768` | **Prose** | `640` | `51.4` | **`67.5`** | `91.7` | `33.7` | `48.4%` |
| `32,768` | **Repetitive prose** | `640` | `76.2` | **`104.8`** | `121.5` | `52.4` | `92.9%` |
| `32,768` | **Code creation** | `640` | `74.1` | **`100.2`** | `122.8` | `50.1` | `90.0%` |
| `32,768` | **Repetitive code creation** | `640` | `82.3` | **`103.1`** | `111.5` | `51.6` | `97.0%` |
| `32,768` | **Code edit** | `640` | `85.7` | **`102.2`** | `126.0` | `51.1` | `93.4%` |
| `32,768` | **Repetitive code edit** | `640` | `72.7` | **`101.1`** | `117.9` | `50.5` | `95.5%` |

---

## 6. Opt-In `--fast` Mode (`MK395_GDN_MXFP4=6`) — `B=4` (`4 × 65,536` Profile)

Aggregate throughput across **4 concurrent requests** running simultaneously (`temperature = 0`, Non-thinking, `100%` cold prefill `cached_tokens = 0`). Decode `min / avg / max` is measured strictly inside the steady-state `4`-way concurrent overlap window.

### 6.1 Cold Prefill Throughput (`min / avg / max tok/s`)

| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `175` | `700` | `493.2` | **`532.4`** | `578.5` | `2` |
| `0` (short) | **Repetitive prose** | `177` | `708` | `524.3` | **`526.0`** | `527.7` | `2` |
| `0` (short) | **Code creation** | `206` | `824` | `552.2` | **`575.8`** | `601.6` | `2` |
| `0` (short) | **Repetitive code creation** | `219` | `876` | `615.8` | **`616.9`** | `618.1` | `2` |
| `0` (short) | **Code edit** | `641` | `2,564` | `975.2` | **`979.0`** | `982.8` | `2` |
| `0` (short) | **Repetitive code edit** | `939` | `3,756` | `1,146.5` | **`1,148.8`** | `1,151.0` | `2` |
| `4,096` | **Prose** | `4,096` | `16,384` | — (`n=1`) | **`1,295.7`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive prose** | `4,096` | `16,384` | — (`n=1`) | **`1,307.8`** | — (`n=1`) | `1` |
| `4,096` | **Code creation** | `4,096` | `16,384` | — (`n=1`) | **`1,254.3`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code creation** | `4,096` | `16,384` | — (`n=1`) | **`1,270.1`** | — (`n=1`) | `1` |
| `4,096` | **Code edit** | `4,096` | `16,384` | — (`n=1`) | **`1,260.7`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code edit** | `4,096` | `16,384` | — (`n=1`) | **`1,272.8`** | — (`n=1`) | `1` |
| `8,192` | **Prose** | `8,192` | `32,768` | — (`n=1`) | **`1,276.2`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive prose** | `8,192` | `32,768` | — (`n=1`) | **`1,283.1`** | — (`n=1`) | `1` |
| `8,192` | **Code creation** | `8,192` | `32,768` | — (`n=1`) | **`1,337.3`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code creation** | `8,192` | `32,768` | — (`n=1`) | **`1,293.5`** | — (`n=1`) | `1` |
| `8,192` | **Code edit** | `8,192` | `32,768` | — (`n=1`) | **`1,288.4`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code edit** | `8,192` | `32,768` | — (`n=1`) | **`1,292.1`** | — (`n=1`) | `1` |
| `32,768` | **Prose** | `32,768` | `131,072` | — (`n=1`) | **`1,283.5`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive prose** | `32,768` | `131,072` | — (`n=1`) | **`1,260.2`** | — (`n=1`) | `1` |
| `32,768` | **Code creation** | `32,768` | `131,072` | — (`n=1`) | **`1,261.9`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code creation** | `32,768` | `131,072` | — (`n=1`) | **`1,255.9`** | — (`n=1`) | `1` |
| `32,768` | **Code edit** | `32,768` | `131,072` | — (`n=1`) | **`1,296.0`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code edit** | `32,768` | `131,072` | — (`n=1`) | **`1,290.2`** | — (`n=1`) | `1` |

### 6.2 Decode Throughput (`min / avg / max tok/s`)

| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Per-Slot Decode `avg` | Spec. Acceptance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `256` | `87.4` | **`116.1`** | `155.2` | `29.0` | `44.8%` |
| `0` (short) | **Repetitive prose** | `256` | `144.4` | **`179.7`** | `235.6` | `44.9` | `92.2%` |
| `0` (short) | **Code creation** | `256` | `129.8` | **`180.6`** | `216.8` | `45.2` | `92.1%` |
| `0` (short) | **Repetitive code creation** | `256` | `136.8` | **`175.2`** | `205.2` | `43.8` | `93.0%` |
| `0` (short) | **Code edit** | `256` | `104.6` | **`174.1`** | `226.6` | `43.5` | `90.8%` |
| `0` (short) | **Repetitive code edit** | `256` | `117.4` | **`165.7`** | `193.9` | `41.4` | `88.1%` |
| `4,096` | **Prose** | `256` | `70.5` | **`109.6`** | `136.7` | `27.4` | `48.2%` |
| `4,096` | **Repetitive prose** | `256` | `131.3` | **`157.9`** | `177.9` | `39.5` | `92.6%` |
| `4,096` | **Code creation** | `256` | `139.0` | **`169.9`** | `203.6` | `42.5` | `89.7%` |
| `4,096` | **Repetitive code creation** | `256` | `142.3` | **`160.9`** | `178.1` | `40.2` | `92.6%` |
| `4,096` | **Code edit** | `256` | `135.1` | **`168.0`** | `202.1` | `42.0` | `91.7%` |
| `4,096` | **Repetitive code edit** | `256` | `119.4` | **`159.6`** | `188.1` | `39.9` | `88.1%` |
| `8,192` | **Prose** | `256` | `81.8` | **`103.5`** | `129.4` | `25.9` | `44.9%` |
| `8,192` | **Repetitive prose** | `256` | `148.4` | **`164.2`** | `182.6` | `41.1` | `93.1%` |
| `8,192` | **Code creation** | `256` | `132.9` | **`166.9`** | `197.0` | `41.7` | `89.9%` |
| `8,192` | **Repetitive code creation** | `256` | `145.4` | **`155.9`** | `167.6` | `39.0` | `92.6%` |
| `8,192` | **Code edit** | `256` | `148.1` | **`168.7`** | `185.4` | `42.2` | `91.7%` |
| `8,192` | **Repetitive code edit** | `256` | `143.8` | **`155.7`** | `170.8` | `38.9` | `88.1%` |
| `32,768` | **Prose** | `896` | `85.9` | **`108.9`** | `131.0` | `27.2` | `51.9%` |
| `32,768` | **Repetitive prose** | `896` | `137.8` | **`165.4`** | `191.9` | `41.3` | `95.2%` |
| `32,768` | **Code creation** | `896` | `113.2` | **`147.2`** | `192.8` | `36.8` | `89.2%` |
| `32,768` | **Repetitive code creation** | `896` | `129.2` | **`165.1`** | `180.5` | `41.3` | `96.4%` |
| `32,768` | **Code edit** | `896` | `126.4` | **`153.3`** | `176.2` | `38.3` | `94.4%` |
| `32,768` | **Repetitive code edit** | `896` | `115.1` | **`158.5`** | `191.6` | `39.6` | `93.8%` |

---

## 7. Normal Mode (Default `INT8` GDN/QSA/MTP) — `B=1` (`1 × 262,144` Profile)

Measured after inference start (`temperature = 0`, Non-thinking, `100%` cold prefill `cached_tokens = 0`). `B=1` activates the full **3-tier speculative cascade** (`Prompt Lookup n-gram` + `DFlash2 T=8` block-diffusion drafter + `MTP k=3`).

### 7.1 Cold Prefill Throughput (`min / avg / max tok/s`)

| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `175` | `175` | `641.4` | **`641.9`** | `645.2` | `2` |
| `0` (short) | **Repetitive prose** | `177` | `177` | `632.9` | **`633.5`** | `636.9` | `2` |
| `0` (short) | **Code creation** | `206` | `206` | `742.1` | **`742.6`** | `746.4` | `2` |
| `0` (short) | **Repetitive code creation** | `219` | `219` | `747.8` | **`748.7`** | `752.7` | `2` |
| `0` (short) | **Code edit** | `641` | `641` | `1,010.4` | **`1,037.9`** | `1,069.0` | `2` |
| `0` (short) | **Repetitive code edit** | `939` | `939` | `1,205.4` | **`1,207.1`** | `1,210.6` | `2` |
| `4,096` | **Prose** | `4,096` | `4,096` | `1,469.4` | **`1,476.1`** | `1,485.7` | `2` |
| `4,096` | **Repetitive prose** | `4,096` | `4,096` | `1,424.5` | **`1,453.8`** | `1,486.8` | `2` |
| `4,096` | **Code creation** | `4,096` | `4,096` | `1,415.4` | **`1,429.5`** | `1,446.4` | `2` |
| `4,096` | **Repetitive code creation** | `4,096` | `4,096` | `1,362.1` | **`1,378.0`** | `1,396.6` | `2` |
| `4,096` | **Code edit** | `4,096` | `4,096` | `1,354.2` | **`1,389.7`** | `1,429.5` | `2` |
| `4,096` | **Repetitive code edit** | `4,096` | `4,096` | `1,364.4` | **`1,395.1`** | `1,429.6` | `2` |
| `8,192` | **Prose** | `8,192` | `8,192` | `1,427.9` | **`1,454.2`** | `1,483.8` | `2` |
| `8,192` | **Repetitive prose** | `8,192` | `8,192` | `1,409.9` | **`1,417.2`** | `1,426.8` | `2` |
| `8,192` | **Code creation** | `8,192` | `8,192` | `1,471.2` | **`1,479.0`** | `1,489.4` | `2` |
| `8,192` | **Repetitive code creation** | `8,192` | `8,192` | `1,438.0` | **`1,458.6`** | `1,482.0` | `2` |
| `8,192` | **Code edit** | `8,192` | `8,192` | `1,423.4` | **`1,448.3`** | `1,476.4` | `2` |
| `8,192` | **Repetitive code edit** | `8,192` | `8,192` | `1,449.5` | **`1,465.6`** | `1,484.4` | `2` |
| `32,768` | **Prose** | `32,768` | `32,768` | `1,261.6` | **`1,343.7`** | `1,453.2` | `4` |
| `32,768` | **Repetitive prose** | `32,768` | `32,768` | `1,276.9` | **`1,319.1`** | `1,406.9` | `4` |
| `32,768` | **Code creation** | `32,768` | `32,768` | `1,272.4` | **`1,317.0`** | `1,400.5` | `4` |
| `32,768` | **Repetitive code creation** | `32,768` | `32,768` | `1,247.8` | **`1,302.0`** | `1,389.8` | `4` |
| `32,768` | **Code edit** | `32,768` | `32,768` | `1,245.1` | **`1,292.2`** | `1,370.0` | `4` |
| `32,768` | **Repetitive code edit** | `32,768` | `32,768` | `1,242.7` | **`1,307.9`** | `1,392.3` | `4` |

### 7.2 Decode Throughput (`min / avg / max tok/s`)

| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Spec. Acceptance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `256` | `31.1` | **`42.7`** | `65.7` | `40.6%` |
| `0` (short) | **Repetitive prose** | `256` | `84.9` | **`102.5`** | `127.9` | `88.3%` |
| `0` (short) | **Code creation** | `256` | `74.5` | **`89.7`** | `116.4` | `83.7%` |
| `0` (short) | **Repetitive code creation** | `256` | `85.2` | **`98.8`** | `117.4` | `88.6%` |
| `0` (short) | **Code edit** | `256` | `29.7` | **`80.4`** | `113.2` | `81.4%` |
| `0` (short) | **Repetitive code edit** | `256` | `67.2` | **`95.8`** | `117.3` | `82.8%` |
| `4,096` | **Prose** | `256` | `29.7` | **`44.6`** | `52.5` | `45.7%` |
| `4,096` | **Repetitive prose** | `256` | `75.4` | **`96.7`** | `118.4` | `88.3%` |
| `4,096` | **Code creation** | `256` | `61.1` | **`87.7`** | `112.2` | `83.7%` |
| `4,096` | **Repetitive code creation** | `256` | `79.6` | **`95.7`** | `115.2` | `88.6%` |
| `4,096` | **Code edit** | `256` | `60.4` | **`87.7`** | `126.0` | `81.0%` |
| `4,096` | **Repetitive code edit** | `256` | `52.7` | **`93.3`** | `112.4` | `82.8%` |
| `8,192` | **Prose** | `256` | `30.5` | **`43.5`** | `58.9` | `45.9%` |
| `8,192` | **Repetitive prose** | `256` | `57.1` | **`93.0`** | `118.1` | `88.3%` |
| `8,192` | **Code creation** | `256` | `50.1` | **`87.7`** | `103.1` | `83.7%` |
| `8,192` | **Repetitive code creation** | `256` | `79.6` | **`95.7`** | `114.3` | `88.6%` |
| `8,192` | **Code edit** | `256` | `71.4` | **`89.7`** | `107.8` | `80.3%` |
| `8,192` | **Repetitive code edit** | `256` | `73.5` | **`92.6`** | `109.1` | `82.8%` |
| `32,768` | **Prose** | `256` | `33.2` | **`43.4`** | `58.0` | `46.4%` |
| `32,768` | **Repetitive prose** | `256` | `65.6` | **`88.9`** | `110.2` | `88.3%` |
| `32,768` | **Code creation** | `256` | `47.0` | **`80.0`** | `99.5` | `81.1%` |
| `32,768` | **Repetitive code creation** | `256` | `63.2` | **`85.9`** | `115.3` | `88.6%` |
| `32,768` | **Code edit** | `256` | `61.0` | **`84.7`** | `126.9` | `80.3%` |
| `32,768` | **Repetitive code edit** | `256` | `69.6` | **`89.3`** | `108.6` | `82.8%` |

---

## 8. Normal Mode (Default `INT8` GDN/QSA/MTP) — `B=2` (`2 × 131,072` Profile)

Aggregate throughput across **2 concurrent requests** running simultaneously (`temperature = 0`, Non-thinking, `100%` cold prefill `cached_tokens = 0`). Decode `min / avg / max` is measured strictly inside the steady-state `2`-way concurrent overlap window.

### 8.1 Cold Prefill Throughput (`min / avg / max tok/s`)

| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `175` | `350` | `560.3` | **`599.2`** | `644.0` | `2` |
| `0` (short) | **Repetitive prose** | `177` | `354` | `571.6` | **`571.7`** | `571.8` | `2` |
| `0` (short) | **Code creation** | `206` | `412` | `663.5` | **`665.3`** | `667.2` | `2` |
| `0` (short) | **Repetitive code creation** | `219` | `438` | `680.2` | **`681.0`** | `681.8` | `2` |
| `0` (short) | **Code edit** | `641` | `1,282` | `1,003.7` | **`1,007.2`** | `1,010.6` | `2` |
| `0` (short) | **Repetitive code edit** | `939` | `1,878` | `1,085.6` | **`1,115.8`** | `1,147.8` | `2` |
| `4,096` | **Prose** | `4,096` | `8,192` | — (`n=1`) | **`1,334.7`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive prose** | `4,096` | `8,192` | — (`n=1`) | **`1,295.5`** | — (`n=1`) | `1` |
| `4,096` | **Code creation** | `4,096` | `8,192` | — (`n=1`) | **`1,299.0`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code creation** | `4,096` | `8,192` | — (`n=1`) | **`1,321.3`** | — (`n=1`) | `1` |
| `4,096` | **Code edit** | `4,096` | `8,192` | — (`n=1`) | **`1,295.5`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code edit** | `4,096` | `8,192` | — (`n=1`) | **`1,282.2`** | — (`n=1`) | `1` |
| `8,192` | **Prose** | `8,192` | `16,384` | — (`n=1`) | **`1,309.9`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive prose** | `8,192` | `16,384` | — (`n=1`) | **`1,284.6`** | — (`n=1`) | `1` |
| `8,192` | **Code creation** | `8,192` | `16,384` | — (`n=1`) | **`1,286.2`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code creation** | `8,192` | `16,384` | — (`n=1`) | **`1,295.7`** | — (`n=1`) | `1` |
| `8,192` | **Code edit** | `8,192` | `16,384` | — (`n=1`) | **`1,372.0`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code edit** | `8,192` | `16,384` | — (`n=1`) | **`1,313.1`** | — (`n=1`) | `1` |
| `32,768` | **Prose** | `32,768` | `65,536` | — (`n=1`) | **`1,297.3`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive prose** | `32,768` | `65,536` | — (`n=1`) | **`1,333.3`** | — (`n=1`) | `1` |
| `32,768` | **Code creation** | `32,768` | `65,536` | — (`n=1`) | **`1,353.8`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code creation** | `32,768` | `65,536` | — (`n=1`) | **`1,335.0`** | — (`n=1`) | `1` |
| `32,768` | **Code edit** | `32,768` | `65,536` | — (`n=1`) | **`1,399.0`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code edit** | `32,768` | `65,536` | — (`n=1`) | **`1,343.8`** | — (`n=1`) | `1` |

### 8.2 Decode Throughput (`min / avg / max tok/s`)

| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Per-Slot Decode `avg` | Spec. Acceptance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `256` | `47.4` | **`67.7`** | `105.1` | `33.9` | `46.5%` |
| `0` (short) | **Repetitive prose** | `256` | `74.4` | **`109.2`** | `122.3` | `54.6` | `93.8%` |
| `0` (short) | **Code creation** | `256` | `88.3` | **`102.3`** | `125.7` | `51.2` | `92.1%` |
| `0` (short) | **Repetitive code creation** | `256` | `74.4` | **`99.9`** | `113.4` | `50.0` | `92.6%` |
| `0` (short) | **Code edit** | `256` | `73.1` | **`105.7`** | `145.8` | `52.9` | `90.3%` |
| `0` (short) | **Repetitive code edit** | `256` | `82.1` | **`95.8`** | `121.6` | `47.9` | `88.1%` |
| `4,096` | **Prose** | `256` | `54.5` | **`69.1`** | `89.7` | `34.6` | `51.0%` |
| `4,096` | **Repetitive prose** | `256` | `89.7` | **`100.8`** | `113.5` | `50.4` | `95.5%` |
| `4,096` | **Code creation** | `256` | `87.9` | **`99.6`** | `123.4` | `49.8` | `88.5%` |
| `4,096` | **Repetitive code creation** | `256` | `86.3` | **`97.5`** | `105.3` | `48.7` | `93.3%` |
| `4,096` | **Code edit** | `256` | `81.1` | **`98.5`** | `123.5` | `49.2` | `91.0%` |
| `4,096` | **Repetitive code edit** | `256` | `76.4` | **`94.7`** | `105.6` | `47.3` | `88.2%` |
| `8,192` | **Prose** | `256` | `55.1` | **`68.0`** | `84.0` | `34.0` | `54.7%` |
| `8,192` | **Repetitive prose** | `256` | `79.5` | **`98.6`** | `114.8` | `49.3` | `94.5%` |
| `8,192` | **Code creation** | `256` | `69.9` | **`97.5`** | `114.4` | `48.8` | `88.5%` |
| `8,192` | **Repetitive code creation** | `256` | `80.9` | **`96.5`** | `109.9` | `48.3` | `92.6%` |
| `8,192` | **Code edit** | `256` | `88.0` | **`99.5`** | `121.6` | `49.7` | `91.7%` |
| `8,192` | **Repetitive code edit** | `256` | `85.1` | **`93.7`** | `103.9` | `46.8` | `88.2%` |
| `32,768` | **Prose** | `640` | `47.3` | **`64.7`** | `84.4` | `32.3` | `52.3%` |
| `32,768` | **Repetitive prose** | `640` | `81.1` | **`99.3`** | `112.1` | `49.6` | `92.9%` |
| `32,768` | **Code creation** | `640` | `64.3` | **`91.3`** | `114.9` | `45.7` | `90.8%` |
| `32,768` | **Repetitive code creation** | `640` | `69.4` | **`99.5`** | `111.6` | `49.8` | `97.0%` |
| `32,768` | **Code edit** | `640` | `82.5` | **`96.6`** | `115.6` | `48.3` | `92.5%` |
| `32,768` | **Repetitive code edit** | `640` | `75.9` | **`96.0`** | `112.3` | `48.0` | `95.1%` |

---

## 9. Normal Mode (Default `INT8` GDN/QSA/MTP) — `B=4` (`4 × 65,536` Profile)

Aggregate throughput across **4 concurrent requests** running simultaneously (`temperature = 0`, Non-thinking, `100%` cold prefill `cached_tokens = 0`). Decode `min / avg / max` is measured strictly inside the steady-state `4`-way concurrent overlap window.

### 9.1 Cold Prefill Throughput (`min / avg / max tok/s`)

| Context | Workload | Prompt Tokens / Slot | Batch Prompt Tokens | Prefill `min` (`tok/s`) | Prefill `avg` (`tok/s`) | Prefill `max` (`tok/s`) | Samples |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `175` | `700` | `506.2` | **`506.5`** | `506.7` | `2` |
| `0` (short) | **Repetitive prose** | `177` | `708` | `462.0` | **`479.9`** | `499.1` | `2` |
| `0` (short) | **Code creation** | `206` | `824` | `547.4` | **`564.6`** | `582.9` | `2` |
| `0` (short) | **Repetitive code creation** | `219` | `876` | `551.4` | **`574.6`** | `599.8` | `2` |
| `0` (short) | **Code edit** | `641` | `2,564` | `947.7` | **`958.2`** | `969.1` | `2` |
| `0` (short) | **Repetitive code edit** | `939` | `3,756` | `1,070.7` | **`1,091.5`** | `1,113.0` | `2` |
| `4,096` | **Prose** | `4,096` | `16,384` | — (`n=1`) | **`1,290.8`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive prose** | `4,096` | `16,384` | — (`n=1`) | **`1,255.8`** | — (`n=1`) | `1` |
| `4,096` | **Code creation** | `4,096` | `16,384` | — (`n=1`) | **`1,241.5`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code creation** | `4,096` | `16,384` | — (`n=1`) | **`1,224.0`** | — (`n=1`) | `1` |
| `4,096` | **Code edit** | `4,096` | `16,384` | — (`n=1`) | **`1,254.4`** | — (`n=1`) | `1` |
| `4,096` | **Repetitive code edit** | `4,096` | `16,384` | — (`n=1`) | **`1,213.7`** | — (`n=1`) | `1` |
| `8,192` | **Prose** | `8,192` | `32,768` | — (`n=1`) | **`1,299.4`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive prose** | `8,192` | `32,768` | — (`n=1`) | **`1,331.2`** | — (`n=1`) | `1` |
| `8,192` | **Code creation** | `8,192` | `32,768` | — (`n=1`) | **`1,280.9`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code creation** | `8,192` | `32,768` | — (`n=1`) | **`1,300.7`** | — (`n=1`) | `1` |
| `8,192` | **Code edit** | `8,192` | `32,768` | — (`n=1`) | **`1,286.8`** | — (`n=1`) | `1` |
| `8,192` | **Repetitive code edit** | `8,192` | `32,768` | — (`n=1`) | **`1,293.0`** | — (`n=1`) | `1` |
| `32,768` | **Prose** | `32,768` | `131,072` | — (`n=1`) | **`1,233.7`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive prose** | `32,768` | `131,072` | — (`n=1`) | **`1,279.7`** | — (`n=1`) | `1` |
| `32,768` | **Code creation** | `32,768` | `131,072` | — (`n=1`) | **`1,240.0`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code creation** | `32,768` | `131,072` | — (`n=1`) | **`1,271.2`** | — (`n=1`) | `1` |
| `32,768` | **Code edit** | `32,768` | `131,072` | — (`n=1`) | **`1,211.5`** | — (`n=1`) | `1` |
| `32,768` | **Repetitive code edit** | `32,768` | `131,072` | — (`n=1`) | **`1,225.4`** | — (`n=1`) | `1` |

### 9.2 Decode Throughput (`min / avg / max tok/s`)

| Context | Workload | Output Tokens / Slot | Decode `min` (`tok/s`) | Decode `avg` (`tok/s`) | Decode `max` (`tok/s`) | Per-Slot Decode `avg` | Spec. Acceptance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (short) | **Prose** | `256` | `75.2` | **`102.2`** | `147.0` | `25.5` | `46.6%` |
| `0` (short) | **Repetitive prose** | `256` | `124.3` | **`159.4`** | `183.9` | `39.9` | `94.3%` |
| `0` (short) | **Code creation** | `256` | `121.8` | **`156.9`** | `186.8` | `39.2` | `92.1%` |
| `0` (short) | **Repetitive code creation** | `256` | `124.3` | **`148.1`** | `171.9` | `37.0` | `92.6%` |
| `0` (short) | **Code edit** | `256` | `126.8` | **`160.6`** | `194.6` | `40.2` | `90.5%` |
| `0` (short) | **Repetitive code edit** | `256` | `124.0` | **`146.6`** | `168.8` | `36.7` | `88.1%` |
| `4,096` | **Prose** | `256` | `78.7` | **`96.6`** | `129.8` | `24.2` | `50.7%` |
| `4,096` | **Repetitive prose** | `256` | `121.2` | **`148.5`** | `175.0` | `37.1` | `95.0%` |
| `4,096` | **Code creation** | `256` | `129.1` | **`149.5`** | `172.8` | `37.4` | `88.5%` |
| `4,096` | **Repetitive code creation** | `256` | `119.8` | **`139.8`** | `158.1` | `34.9` | `92.6%` |
| `4,096` | **Code edit** | `256` | `125.9` | **`149.4`** | `178.4` | `37.4` | `91.7%` |
| `4,096` | **Repetitive code edit** | `256` | `127.0` | **`142.9`** | `172.6` | `35.7` | `88.1%` |
| `8,192` | **Prose** | `256` | `61.6` | **`98.5`** | `140.0` | `24.6` | `53.8%` |
| `8,192` | **Repetitive prose** | `256` | `121.6` | **`145.2`** | `163.6` | `36.3` | `94.7%` |
| `8,192` | **Code creation** | `256` | `138.9` | **`147.4`** | `159.6` | `36.9` | `89.4%` |
| `8,192` | **Repetitive code creation** | `256` | `125.7` | **`140.8`** | `155.5` | `35.2` | `92.6%` |
| `8,192` | **Code edit** | `256` | `101.0` | **`142.8`** | `171.6` | `35.7` | `91.7%` |
| `8,192` | **Repetitive code edit** | `256` | `127.5` | **`137.6`** | `153.5` | `34.4` | `88.1%` |
| `32,768` | **Prose** | `896` | `67.5` | **`95.8`** | `127.2` | `23.9` | `54.7%` |
| `32,768` | **Repetitive prose** | `896` | `123.5` | **`146.8`** | `167.1` | `36.7` | `95.4%` |
| `32,768` | **Code creation** | `896` | `96.9` | **`129.6`** | `161.3` | `32.4` | `90.3%` |
| `32,768` | **Repetitive code creation** | `896` | `115.5` | **`144.3`** | `161.4` | `36.1` | `97.0%` |
| `32,768` | **Code edit** | `896` | `108.3` | **`137.2`** | `154.8` | `34.3` | `94.0%` |
| `32,768` | **Repetitive code edit** | `896` | `122.1` | **`141.6`** | `162.2` | `35.4` | `95.0%` |

---

## 10. Benchmark Workload Design & Methodology

### Why These 6 English Workloads?

| Workload | Prompt Structure | What It Exercises in the Engine |
| :--- | :--- | :--- |
| **Prose** | Structured English guide on relational database B-trees, SQL query planning, WAL & ACID (`0..32,768` input tokens) | High-confidence natural English exposition; exercises `DFlash2 T=8` neural block-diffusion speculation (`γ=7`) and `MTP k=3` on canonical prose without copyable prompt templates. |
| **Repetitive prose** | 24 standardized English cluster-node readiness paragraphs incrementing `Node 01..24` | High structural predictability in natural English; drives rapid `T=8` verification streaks and suffix-disambiguated `Prompt Lookup` hits once the first paragraph establishes the template. |
| **Code creation** | Idiomatic Java 21 `OrderSettlementRecord` domain class (`Builder`, getters, `with*`, `equals`/`hashCode`) | Real-world structured code synthesis; predictable syntactic tokens (`public`, `return`, `Objects.requireNonNull`) accelerate speculative draft acceptance. |
| **Repetitive code creation** | 30 Java JSON field decoders (`decodeField01..30`) with uniform validation & extraction | Peak code-generation throughput; exercises counter-aware suffix disambiguation in `lookup_draft.h` alongside `DFlash2 T=8` WMMA verification. |
| **Code edit** | Uploaded 65-line mutable Java `CustomerSettlementAccount` class + refactoring specification | Realistic IDE/Claude Code editing workflow; base class tokens reside in context so `Prompt Lookup` + `DFlash2` copy unchanged signatures while synthesizing new `with*`/`Builder` blocks. |
| **Repetitive code edit** | Uploaded 16-field Java `TelemetryFrame` class + systematic `withMetric01..16` & `validateMetric01..16` expansion | Best-case context-assisted code transformation; combines in-context structural reuse with deterministic identifier increments. |

### Measurement Rules

1. **Both Modes Measured on the Same Engine Commit (`Normal` & `--fast`):** Normal mode explicitly passes `gdn_mxfp4=0` (`MK395_GDN_MXFP4=0`) to both the resident and the engine batch manifest so all GDN, QSA, and MTP dense projections run in standard `INT8`; `--fast` mode passes `gdn_mxfp4=6` (`MK395_GDN_MXFP4=6`, `W4A16` MXFP4 GDN `in_proj`/`out_proj`, QSA, and MTP dense projections, keeping GDN `b|a` gates and MTP MoE in `INT8`). Both modes run on a single clean resident instance at a time (the published 144-cell campaign ran against the pre-packaging `C:\mk395` harness binaries `residente_pesos.exe` and `mk395_motor.dll`, now packaged as `napkin-resident.exe` and `napkin-engine.dll`).
2. **After-Inference-Start Timing:** The GPU weight resident and the batch session (`POST /api/engine/start`) are already open before timing begins (`preparo_ms = 0`). Prefill timing starts when the request enters the engine (`start`) and ends when the first output token is ready (`phase = generating`); decode timing spans from the first token to completion.
3. **Cold vs. Warm `Radix` Prefix Regimes (`--cache-modes cold,warm`):** In `cold` mode (default), every request prepends a unique deterministic session header at the opening of the user message (well within the first `2,048`-token Radix block) and selects a distinct passage offset so the first block hash never collides (`reused_tokens == 0` asserted fail-loud on actual `end` reuse). In `warm` mode (`--warm-radix`, contexts `>= 2,560`), an untimed priming pass per `(mode, temperature, batch, context, workload)` cell populates the `2,048`-token Radix blocks of the shared prefix and every measured slot asserts effective `reused_tokens >= 2,048`.
4. **Authentic Public-Domain Scientific Prose Corpus & Exact Token Verification (`0`, `4,096`, `8,192`, `32,768`+):** Contexts `>= 4,096` are padded with contiguous, unwrapped paragraphs from `benchmarks/corpus/public_domain_scientific_prose.txt` (`1,359` pure authorial paragraphs / `244,734` words; SHA-256 `6fe20035d766…`; worldwide Public Domain scientific works by Albert Einstein [1920], Nikola Tesla [1892], Michael Faraday [1861], and Charles Darwin [1859]; runtime-verified free of `SQL`, `B-Tree`, `Write-Ahead Logging`, `ACID`, and `Java` identifiers so `Prompt Lookup` never matches background text). Every measured request asserts `inicio.tokens_prompt == target_context` fail-loud.
5. **Genuine `min / avg / max tok/s` Without Burst, Fencepost, or Single-Sample Fabrication:**
   - **Prefill:** `avg` is total prefilled tokens divided by elapsed prefill wall time; `min` and `max` are recorded across `>= 1,024`-token `B=1` (or `>= 2,048 × B`-token `B >= 2`) cold prefill progress intervals and across aggregate batch prefill trials (`tok_prefill_batch / dur_prefill_batch`). The `Samples` column shows the exact sample count `n` per cell; when a cell consists of a single aggregate batch measurement (`n = 1`), `min` and `max` are explicitly marked `— (n=1)` rather than repeating `avg` three times.
   - **Decode:** Suppressed empty streaming deltas are ignored, non-empty deltas are weighted proportionally by UTF-8 byte length summing exactly to `tokens_saida - 1`, and back-to-back speculative tokens emitted by the same GPU verification step (`<= 3 ms`) are coalesced into a single step completion before partitioning into `>= 500 ms` (`>= 16 × B` tokens) step-to-step windows. For `B=2` and `B=4`, `min / avg / max` are measured strictly inside the `B`-way concurrent overlap window `[max(t_first_token), min(t_last_token)]` anchored at the first step completion `> max(t_first_token)` (eliminating in-flight step fencepost inflation and failing loud if `B`-way overlap is absent unless `--allow-partial-overlap` is requested).
6. **Power & Quiet-Machine Verification:** At suite startup, the runner inspects the Windows `High performance` power plan and G-Helper `85 W` package limit live via `napkin.cli` (`--require-85w` aborts if `85 W` is not verified; temperature is not read by sensor in the Python runner). Before and immediately after every trial, `verificar_maquina_quieta` asserts zero active games (`dota2.exe`, `cs2.exe`), zero Windows `LogonUI.exe` lock screen (Modern Standby), and a single clean resident process (`residente_pesos.exe` in the `C:\mk395` campaign harness).
7. **Speculative Draft Acceptance (`Spec. Acceptance`):** Extracted directly from the native engine `stderr` per slot (`drafts_accepted / drafts_proposed`, summing `mtp verificado` `k=3` and `mtp adaptativo_t8` `T=8` steps). Under deterministic greedy decoding (`temperature = 0.0`), when the generated prefix of a task (such as refactoring an uploaded Java class header) is invariant across background context lengths, the exact integer fraction `accepted / proposed` reproduces deterministically across those cells.

---

## 11. Complete Optimization & Algorithm Ledger Active in This Build

| Subsystem | Active Optimization / Algorithm | Physical Effect on Ryzen AI Max+ 395 (`gfx1151`) |
| :--- | :--- | :--- |
| **Quantization & Scale Compression** | **Normal `INT8` Dense** & **Opt-in `MK395_GDN_MXFP4=6` (`--fast`)** + **Lossless `Delta-E8M0` v2.2** SMEM MoE scale compression | Cuts dense & MoE DRAM reads while shrinking 144 MoE scale banks by **−2.88 GiB** (`δ = 0` bit-exact) via `address_space(4)` scalar K$ prefetch in SGPRs. |
| **Heterogeneous NPU + iGPU Prefill** | **XDNA 2 NPU E3 Bridge (`NPU_entrada`)** + **`128×256×64` WMMA (`Occ=8`)** + **`f4_moe_grande` VOPD (`Occ=8..10`)** + **`hipExtAnyOrderLaunch` GDN overlap** | Runs NPU prefill projections concurrently with RDNA 3.5 CUs; `pularCabeca` skips `finalHC + lm_head` on intermediate chunks; adaptive `2,048`-token slicing protects concurrent decode latency. |
| **3-Tier Speculative Decoding (`B=1`)** | **Counter-Aware `Prompt Lookup`** (`n`-gram suffix disambiguation) + **`DFlash2 T=8` (`γ=7`)** 5-layer MXFP4 Split-K4 block-diffusion drafter + **`MTP k=3`** | Fills `8`-token WMMA verification tiles (`verify_t8`) in a single target forward pass; fused 5-tap target capture inside `densa_hc_cima` feeds `DFlash2` with zero extra launches. |
| **Multi-Slot HIP Graph Serving (`B=1..4`)** | **Pre-captured Native `HIP Graphs`** (`J1`, `J2`, `J3`, `J4` sub-batching) + **1-Bit and 2-Bit `lm_head` Triage with Exact Refinement (`cabeca_triagem_m16.h`)** + **16 KiB Sliced-LDS `qsa_selecionar` (`Occ=14`)** | Eliminates host kernel-launch overhead across `644` Flash-Next, `589` Qwen4, and `109` Mistral 5 Nano compiled `gfx1151` engine kernels on Windows (**`0 B/lane` spill**), computing exact logits only for the vocabulary rows that survive a statistical triage (greedy, or sampling without `top_p` and `top_k`) and amortizing MoE expert reads across concurrent slots. |
| **Memory & Prefix Reuse** | **Shared Unified-Memory `Radix Prefix Cache`** (checkpoints at `2,048`-token boundaries and near the end of each prompt) + **16M/10.5M-row `Engram/PLE` GPU Hot Tier** with async CPU prewarm | Restores recurrent DeltaNet + QSA KV states in `O(1)` D2D copies (`δ = 0`) on multi-turn chats while keeping host-RAM `n`-gram lookups off the critical GPU path. |

---

## 12. Platform Physical Limits & Secondary Catalog Reference (`Qwen4-35B-A3B` at `85 W`)

> **Static Catalog Reference Note:** The 144-cell automated JSON suite above measures the primary production model `Qwen3.8-Flash-Next`. The tables below summarize dedicated `85 W` A-B-B-A validation runs for the secondary catalog model **`Qwen4-35B-A3B`** (`models/catalog.json`, `19.7 GiB` resident GPU weights), separated into Prefill and Decode tables:

### 12.1 `Qwen4-35B-A3B` Cold Prefill & Resident Weights (Reference)

| Model & Mode | Slots × Context | Resident GPU Weights (`catalog.json`) | Cold Prefill `4k` (`tok/s`) | Cold Prefill `8k` Prose / Code (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B** (`Normal`, `INT8` GDN) | `4 × 131,072` | `19.7 GiB` | — | **`2,534` / `2,687`** (`2,551` / `2,731` @ `4×65k`) |
| **Qwen4-35B-A3B-fast** (`--fast`, `gdn_mxfp4=3`) | `4 × 131,072` | `~19.6 GiB` | **`3,009`** | **`2,517` / `2,715`** |

### 12.2 `Qwen4-35B-A3B` Decode & Radix Prefix Reuse (Reference)

| Model & Mode | Slots × Context | Decode `B=1` Prose / Code (`tok/s`) | Decode `B=2` Total (`tok/s`) | Decode `B=4` Total (`tok/s`) | Radix Reuse (`B=4`, `6k`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B** (`Normal`, `INT8` GDN) | `4 × 131,072` | **`58.2` / `67.2`** (up to `75.8` @ `8k`) | **`70.1`** | **`79.3`** (`87.1` @ `4×65k`) | **`6.22×`** (`4/4 δ=0`) |
| **Qwen4-35B-A3B-fast** (`--fast`, `gdn_mxfp4=3`) | `4 × 131,072` | **`52.5–71.2`** (`verify −10.7%`) | **`65.4`** (`verify −7.0%`) | **`82.9`** (`verify −4.2%`) | `4/4 δ=0` |

### 12.3 `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B-Preview`) at `85 W`

Measured on the same **Ryzen AI Max+ 395 (`128 GB`, `64 GB` UMA, `85 W`, Windows 11)** with `GPU_RESOURCE_CACHE_SIZE=0`, native `FP8` KV cache, lossless `Delta-E8M0` SMEM compression, `gfx1151` engine and resident kernels compiled ahead of time (`0 B/lane` spill audited on both Windows COFF and Linux ELF), decode optimizations (1-bit `lm_head` triage with `64` exact columns, sparse column-major `w2`, a ring of `4` GDP states, fused `wide_pre+RMSNorm` / `wide_pos+out_proj`, fused GDP `w_in_proj`/`qkv_conv1d`, high-occupancy Latent MoE `w1`/`w2` at `49`/`52` VGPRs with `480` expert-parallel CTAs, 1-wave32 warp-parallel top-10 router, GPU MoE expert deduplication for `M=2..4` verify, and CPU `Prompt Lookup` + MTP with adaptive depth `1–3`), tiled WMMA `128×256×64` + per-expert WMMA MoE + batched sparse DSA prefill (`4,096`-token macro-blocks), and the 30-layer **Pixtral WMMA Vision Tower** (`imagem_linhas_max=2048`):

**Unified Memory Matrix (`DXCore` & Host Private RAM — Measured in `models/engines/mistral-5-nano.json`, Pixtral 30L active):**

| Profile (`Slots × Context`) | Total Dedicated KV | Resident `--fast` / `Normal` (`GiB`) | GPU Delta Recorded (`GiB`) | Total DXCore `--fast` (`GiB`) | Host RAM Delta (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1 × 65,536`** | `64k` | `48.56` / `50.58` | `4.45` | `53.01` | `3.13` |
| **`1 × 131,072`** | `128k` | `48.62` / `50.58` | `4.42` *(pre-Wave 4)* | `53.04` | `3.13` |
| **`1 × 262,144`** | `256k` | `48.62` / `50.58` | `5.19` *(pre-Wave 4)* | `53.81` | `3.13` |
| **`2 × 131,072`** | `256k` | `48.62` / `50.58` | `5.34` *(pre-Wave 4)* | `53.96` | `3.15` |
| **`4 × 65,536`** | `256k` | `48.62` / `50.58` | `5.63` *(pre-Wave 4)* | `54.25` | `3.17` |
| **`2 × 262,144`** | `512k` | `48.56` / `50.58` | **`7.12`** | **`55.68`** | `3.15` |
| **`4 × 131,072`** | `512k` | `48.56` / `50.58` | **`7.42`** | **`55.98`** | `3.18` |
| **`4 × 262,144`** | **`1M` (`1,048,576`)** | `48.56` / `50.58` | **`10.29`** | **`58.85`** | `3.18` |

*(Because Mistral 5 Nano's native FP8 DSA MQA-1 KV + indexer costs only `5.73 KiB/token` across all 9 layers, `4 × 262,144` = `1M` total dedicated KV fits in **`58.85 GiB`** total DXCore in `--fast` with `contaminado=False`, leaving `~50+ GiB` free on 128 GB without requiring a shared overcommit pool. The `4×131k → 4×262k` measured delta is `2.87 GiB`, matching `512k × 5.73 KiB = 2.866 GiB`.)*

*(The matrix above was measured with the `512`-token prefill arena. The `2,048`-token arena adds `449 MiB` of GPU memory, whatever the slot count: peak DXCore went from `53.29` to `53.73 GiB` at `1 × 65,536`, `--fast`. The `4,096`-token arena of v2.3.0 is about `386 MiB` larger than the `2,048`-token one, computed from the buffer sizes. The column-major `w2` weights of v2.5.0 raise the resident from `48.56` to `49.23 GiB` in `--fast` and from `50.58` to `51.01 GiB` in Normal, measured with DXCore right after the load; the table above predates them. In Normal the engine also builds the `112 MiB` triage plane of the `lm_head`, once for all slots.)*

**4-Shard Parallel Streaming Loader (`58.9 GiB` Checkpoint, `--fast`, `Delta-E8M0` `-2.140 GiB`, `contaminado=False`):**

| Platform / Storage | Sequential 1-Thread Baseline | 4-Shard Parallel Loader | Speedup | Parity (`17 * 23`) |
| :--- | :---: | :---: | :---: | :--- |
| **Windows 11 (`G:` NVMe)** | — | **`86.7–88.0 s`** (`~670 MB/s`) | — | `tokens=[32536, 2]` (`391</s>`), `δ = 0` |
| **WSL2 Linux (`/mnt/g`, 9p)** | `755.0 s` (`12m 35s`) | **`331.1 s`** (`5m 31s`) | **`2.28×` (`−7m 04s`)** | `tokens=[32536, 2]` (`391</s>`), `δ = 0` vs Windows |

**Cold Text Prefill (`--fast`, `85 W`, `100%` Cold — Token-by-Token GEMV vs Tiled WMMA `64×128×64` + Batched Sparse DSA):**

| Prompt Length | GEMV / Serial Sparse Baseline | WMMA + Grouped MoE + Batched Sparse DSA | Speedup | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`511` tokens** | `5,222.1 ms` (`97.9 tok/s`) | **`1,588.6 ms` (`321.7 tok/s`)** | **`3.29×`** | Dense causal WMMA attention (`<= 2048`), `lm_head` skipped on intermediate chunks |
| **`4,096` tokens (cold)** | `46,500.1 ms` (`88.1 tok/s`, serial 1-CU sparse) | **`13,502.9 ms` (`303.3 tok/s`)** | **`3.44×`** | Batched 64-token sparse DSA saturating all 40 CUs (`16 MiB` fixed score arena) |
| **`8,192` tokens (cold)** | `135,434.4 ms` (`60.5 tok/s`, serial 1-CU sparse) | **`27,991.0 ms` (`292.7 tok/s`)** | **`4.84×`** | Nearly flat throughput from `512` → `8,192` tokens (`321.7` → `292.7 tok/s`) |

*(Precision note: `MTP M=4` vs `M=1` and `triagem=sim` vs `triagem=nao` are `100%` bit-exact `δ = 0`; WMMA `BF16` prefill vs GEMV `FP16` prefill produces semantically equivalent summaries with minor `BF16` vs `FP16` mantissa wording differences on long prompts.)*

**Cold Text Prefill — `512`-Token Blocks vs Per-Expert WMMA MoE + `2,048`-Token Blocks (`--fast`, `B=1`, `85 W`, Windows 11):**

| Prompt Length | v2.1.0 (`tok/s`) | Current (`tok/s`) | Speedup |
| :--- | :---: | :---: | :---: |
| **`512` tokens** | `317.3` | **`557.7`** | **`1.76×`** |
| **`4,096` tokens** | `299.4` | **`887.1`** | **`2.96×`** |
| **`8,192` tokens** | `289.8` | **`861.1`** | **`2.97×`** |

*(Latent MoE `w1`/`w2` now run as WMMA `BF16` GEMMs, one work-group row per expert, instead of scalar grouped kernels; the macro-block grew from `512` to `2,048` tokens, so each expert's weights are read once for about four times more tokens; the dense GEMMs dispatch token tiles first. Same conditions as the long-context decode table below.)*

**Cold Text Prefill — v2.2.0 vs v2.3.0 (`--fast`, `B=1`, `85 W`, Windows 11):**

| Prompt Length | v2.2.0 (`tok/s`) | v2.3.0 (`tok/s`) | Speedup |
| :--- | :---: | :---: | :---: |
| **`512` tokens** | `555.2` | **`1,225.5`** | **`2.21×`** |
| **`4,096` tokens** | `874.9` | **`1,804.4`** | **`2.06×`** |
| **`8,192` tokens** | `845.7` | **`1,750.5`** | **`2.07×`** |

*(Memory requests now stay in flight across work-group barriers: the barrier waits only for LDS, and weights, activations, and GDP token inputs are requested two to four steps ahead. The GDP recurrence stores its LDS data so that all lanes hit distinct banks, the MXFP4 GEMM accumulates `4×4` WMMA fragments per wave in `128×256×64` tiles, and the expert MoE reads `128 B` of contiguous weights per row and starts each tile at a different column, so work-groups spread over the memory channels. The macro-block grew from `2,048` to `4,096` tokens, the busiest experts are dispatched first, and the GDP recurrence shares one dispatch with the expert MoE of the same block. The causal convolution runs inside the recurrence, each residual write is fused with the next residual read, and the DSA indexer now uses WMMA. Weights, precision, and top-k are unchanged. Conditions: `M=1` rows, median of three runs per cell on English prose, both builds alternating in the same resident session, no concurrent build. Absolute values drift by about `5%` between sessions. Parity: identical text between `M=1`, `M=4`, and the default regime on prompts of `512`, `2,044–2,047`, `4,096`, and `8,192` tokens, and with two slots running `8,192` and `8,200` tokens at once. The text differs from v2.2.0 because floating-point sums are taken in a different order.)*

**Cold Text Prefill — v2.4.0 vs v2.5.0 (`B=1`, `85 W`, Windows 11):**

| Mode | Prompt Length | v2.4.0 (`tok/s`): `M=1` / `M=4` / default | v2.5.0 (`tok/s`): `M=1` / `M=4` / default | Speedup (`M=1`) |
| :--- | :--- | :---: | :---: | :---: |
| **`--fast`** | **`512` tokens** | `1,292` / `1,285` / `1,286` | **`1,434`** / **`1,621`** / **`1,607`** | **`1.11×`** |
|  | **`4,096` tokens** | `1,984` / `1,975` / `1,966` | **`2,282`** / **`2,327`** / **`2,232`** | **`1.15×`** |
|  | **`8,192` tokens** | `1,956` / `1,942` / `1,935` | **`2,340`** / **`2,314`** / **`2,254`** | **`1.20×`** |
| **Normal** | **`512` tokens** | `1,116` / `1,134` / `1,126` | **`1,487`** / **`1,474`** / **`1,448`** | **`1.33×`** |
|  | **`4,096` tokens** | `1,552` / `1,662` / `1,734` | **`2,227`** / **`2,203`** / **`2,183`** | **`1.43×`** |
|  | **`8,192` tokens** | `1,545` / `1,642` / `1,704` | **`2,235`** / **`2,205`** / **`2,174`** | **`1.45×`** |

*(The output projection `w2` of each expert now sums only the activations that are not zero, about 12% of them after `sqReLU`, serves up to `128` tokens per read of the weights, and skips the columns that no token of the group uses. The GEMMs pick a `128`- or `256`-row tile per matrix, whichever keeps the `20` WGPs busy, which helps short prompts most. Activation rows carry `128` extra bytes, so rows no longer start on the same memory channel, and two neighboring lanes share each `32 B` row of MXFP4 weights. The GDP recurrence computes its decays and gates for `32` tokens at a time. Each wave of the DSA attention handles `128` of the `256` dimensions, keeps the queries in registers, and reads `K` straight from memory. A prompt cut at the last `2,048`-token boundary keeps its prefix state inside the block, without an extra block. Weights, precision, and top-k are unchanged. Conditions: one run per cell in each resident load, four loads per version in `--fast` and two in Normal, alternated, median; English prose; no concurrent build. The `512`-token `M=1` cell of `--fast` is the first prompt after each load and was uneven: `1,254`, `1,268`, `1,600`, and `1,602`. Parity: identical text between `M=1`, `M=4`, the default regime, and the full `lm_head` without triage on prompts of `512`, `2,044–2,047`, `4,096`, `8,192`, and `8,200` tokens, and with two slots running `8,192` and `8,200` tokens at once, in both modes. The text can differ from v2.4.0 because floating-point sums are taken in a different order.)*

**Mistral 5 Nano — `85 W` vs `93 W` Package Limit (`B=1`, Windows 11, `tok/s`):**

| Mode | Regime | Prompt Length | Prefill `85 W` | Prefill `93 W` | Change | Decode `85 W` | Decode `93 W` | Change |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--fast`** | `M=1` | `512` tokens | `1,434` | `1,668` | `+16.3%` ¹ | `77.8` | `77.6` | `-0.2%` |
|  |  | `4,096` tokens | `2,282` | `2,431` | `+6.5%` | `74.6` | `68.8` | `-7.8%` ² |
|  |  | `8,192` tokens | `2,340` | `2,424` | `+3.6%` | `70.7` | `72.5` | `+2.6%` ² |
|  | `M=4` | `512` tokens | `1,621` | `1,654` | `+2.0%` | `78.0` | `78.7` | `+1.0%` |
|  |  | `4,096` tokens | `2,327` | `2,417` | `+3.8%` | `73.3` | `71.9` | `-1.9%` |
|  |  | `8,192` tokens | `2,314` | `2,327` | `+0.6%` | `78.9` | `82.6` | `+4.7%` |
|  | Default | `512` tokens | `1,607` | `1,636` | `+1.8%` | `91.2` | `90.7` | `-0.6%` |
|  |  | `4,096` tokens | `2,232` | `2,311` | `+3.5%` | `84.5` | `84.3` | `-0.2%` |
|  |  | `8,192` tokens | `2,254` | `2,305` | `+2.3%` | `84.8` | `86.0` | `+1.4%` |
| **Normal** | `M=1` | `512` tokens | `1,487` | `1,531` | `+3.0%` | `50.0` | `50.4` | `+0.8%` |
|  |  | `4,096` tokens | `2,227` | `2,316` | `+4.0%` | `50.0` | `49.9` | `-0.2%` |
|  |  | `8,192` tokens | `2,235` | `2,296` | `+2.7%` | `49.6` | `49.6` | `0.0%` |
|  | `M=4` | `512` tokens | `1,474` | `1,491` | `+1.1%` | `70.4` | `71.0` | `+0.9%` |
|  |  | `4,096` tokens | `2,203` | `2,284` | `+3.7%` | `61.3` | `61.8` | `+0.9%` |
|  |  | `8,192` tokens | `2,205` | `2,259` | `+2.5%` | `60.8` | `62.1` | `+2.0%` |
|  | Default | `512` tokens | `1,448` | `1,466` | `+1.2%` | `72.7` | `74.2` | `+1.9%` |
|  |  | `4,096` tokens | `2,183` | `2,259` | `+3.5%` | `63.2` | `64.3` | `+1.8%` |
|  |  | `8,192` tokens | `2,174` | `2,227` | `+2.5%` | `63.4` | `64.1` | `+1.1%` |

*(Same sources and prompts as v2.5.0 in the table above, compiled again. The extra `8 W` help the prefill, which is bound by compute; decode is bound by memory bandwidth and stays within noise. Conditions: English prose, no concurrent build, median. At `85 W`: one run per cell in each resident load, four loads in `--fast` and two in Normal. At `93 W`: two runs per cell in each of two loads per mode, with the modes alternated. The `93 W` runs came after the `85 W` ones, not interleaved with them. Greedy text is identical at both limits. ¹ Not a real gain of that size: two of the four `85 W` samples were slow (`1,254` and `1,268`, against `1,600` and `1,602`), for a reason not found. ² Uneven cells: `M=1` decode in `--fast` swings between about `68` and `77 tok/s` from run to run at both limits, so these two changes are noise.)*

**Pixtral 30L WMMA Vision Tower Validation (`128×128×64` WMMA GEMM + `BQ=64 × BKV=32` FlashAttention WMMA, `contaminado=False`):**

| Test Case | Patches → Visual Tokens | Output | Before WMMA Prefill TTFT | After WMMA Prefill TTFT (`tok/s`) | Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`112 × 112` solid blue (`--fast`)** | `64` → `16` | `Blue` | `419.0 ms` | **`204.7 ms`** (`180.7 tok/s`) | **`2.05×`** |
| **`112 × 112` solid blue (`Normal`)** | `64` → `16` | `Blue` | `364.0 ms` | — *(validated pre-WMMA)* | — |
| **`1024 × 1024` solid blue (`--fast`)** | `5,476` → `1,369` (`1,423` total) | `Blue` | `19,816.3 ms` | **`4,632.2 ms`** (`307.2 tok/s`) | **`4.28×`** |
| **`1024 × 1024` bicolor (red/blue, `--fast`)** | `5,476` → `1,369` (`1,424` total) | `Red and blue.` | `21,309.7 ms` | **`4,583.6 ms`** (`310.7 tok/s`) | **`4.65×`** |
| **Multi-image (`2×224×224` red/green, `--fast`)** | `256 + 256` → `64 + 64` | `image1=red, image2=green` | `2,188.4 ms` | — *(validated pre-WMMA)* | — |

**Sustained 128-Token Greedy Decode (`--fast`, `B=1`, `85 W`, Non-thinking, `100%` `δ = 0` Bit-Exact Across All Regimes):**

| Decode Regime | Prose (`tok/s`) | Code (`tok/s`) | Notes |
| :--- | :---: | :---: | :--- |
| **Pre-Wave 4 `M=1` (HIP Graph)** | `35.76` | `36.08` | Initial baseline (`27.97 / 27.71 ms/tok`) |
| **Wave 4 `M=1` (fusions, dense `lm_head`)** | `40.49` | `40.55` | `+12.8%` from `wide`/`GDP`/`sqReLU`/`MoE` fusions (`δ = 0`) |
| **Wave 4 `M=1` (+ 2-plane WMMA `lm_head` triage)** | `43.25` | `43.49` | `+20.7%` vs baseline (`~23.0 ms/tok`, `1.21×` above `200 GB/s` floor) |
| **Pre-Wave 4 `MTP M=4` (`mtp=sim`)** | `28.49` | `31.83` | `draft3_ms = 26.43 ms` without 2-plane triage |
| **Wave 4 `MTP M=4` (`depth=3`, no MoE dedup)** | `35.36` | `46.87` | `draft=10.15 ms`, `verif4=46.62 ms`, `total=57.79 ms` (`40/40` experts/layer) |
| **Wave 4 `MTP M=4` (`depth=3`, MoE dedup)** | `36.48` | `48.74` | `draft=10.48 ms`, `verif4=44.38 ms`, `total=55.85 ms` (`25.18/40` unique experts, `-37%` MoE loads) |
| **Wave 4 `MTP M=4` Adaptive (fallback to `M=1`)** | `39.26` | `47.98` | Mixed prose→code (`200` tok): `44.13 tok/s` vs `M=1` `42.69 tok/s` (`δ = 0`) |
| **Wave 4 `MTP M=2` Fixed (`depth=1`, MoE dedup)** | **`46.65–47.25`** | **`52.22–52.61`** | `draft1=3.65 ms`, `verif2=30.66 ms`, `total=35.48 ms` (`15.25/20` unique experts; `56.25` JSON rep. / `55.91` code rep.; `δ = 0`) |
| **Wave 4 `MTP M=2 ↔ M=4` Hybrid (`mtp_hibrido=sim`, no lookup)** | `43.85` | `52.15` | Pre-Wave 5 hybrid (`12/12 δ = 0`): `61.84` rep. JSON / `61.01` rep. code `tok/s` |
| **Wave 5 `M=1` (high-occ MoE `49/52` VGPRs + warp router + `64/96`-CTA `gate/down`)** | **`47.32`** | **`48.06–48.58`** | **`+32.3%` prose / `+33.2–34.6%` code vs baseline · `+9.4%` prose / `+10.5–11.7%` code vs Wave 4 `M=1`** (`46.90` JSON rep., `47.17` code rep., `41.85` code edit) |
| **Wave 5 `MTP M=2 ↔ M=4` Hybrid (without lookup)** | **`49.88–49.98`** | **`58.85–59.39`** | `draft1=4.66–4.76 ms`, `verif2=28.87–29.16 ms`; `62.86–65.14` code edit / `61.45–62.63` JSON rep. / `68.66–68.93` code rep. (`δ = 0`) |
| **Wave 5 `MTP M=2 ↔ M=4` + `Prompt Lookup` (NEW DEFAULT, `lookup=sim`)** | **`49.47–50.40`** | **`57.50–58.55`** | **`15/15 δ = 0` bit-exact (`contaminado=False`)**: **`80.62–81.86 tok/s`** code edit (`3.70 tok/rod`, **`+92.6%` vs `M=1`**), **`78.03–79.48 tok/s`** rep. code (`80.16` fixed `M=4`), **`67.22–69.07 tok/s`** rep. JSON |

**Long-Context Decode Above `2,048` Tokens (`4,096`-Token Prompt, `--fast`, `B=1`, `85 W`, Windows 11) — Per-Token Serial vs Batched Sparse DSA:**

| Decode Regime | Before (`tok/s`) | After (`tok/s`) | Change | Before → After (`ms/step`) | Tokens / Step |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default (`MTP M=2 ↔ M=4` + `Prompt Lookup`)** | `27.94` | **`35.22`** | **`+26%`** | `61.26 → 48.59` | `1.71` |
| **Fixed `MTP M=4` (`depth=3`, no lookup)** | `21.15` | **`29.63`** | **`+40%`** | `98.01 → 69.96` | `2.07` |
| **`M=1` (`mtp=nao`)** | `29.11` | `29.07` | unchanged | `34.35 → 34.40` | `1.00` |

*(Above `2,048` tokens, decode now scores the Lightning Indexer and selects the top-`2,048` positions for all `M` tokens in one batch, and runs the `FP32` attention for every token in a single `(16 heads × M)` dispatch instead of one dispatch per token. `M=1` has a single token per step, so it does not gain. Conditions: one run per regime on a single English prose prompt, `256` greedy output tokens, no concurrent build; the baseline was measured about 30 minutes earlier on the same prompt and machine. Parity: `M=1`, `M=4`, and the default regime produced identical text at `4,096` tokens; `M=1` and `M=4` also matched on prompts of `2,044–2,047` tokens, which cross the `2,048` boundary during decode; all five outputs are identical to the baseline build.)*

**Decode with Split Attention (`32` Work-Groups per Token, `--fast`, `B=1`, `85 W`, Windows 11) — v2.1.0 vs v2.2.0:**

| Decode Regime | Prompt | v2.1.0 (`tok/s`) | v2.2.0 (`tok/s`) | Change | v2.1.0 → v2.2.0 (`ms/step`) | Tokens / Step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default (`MTP M=2 ↔ M=4` + `Prompt Lookup`)** | `512` | `44.57` | **`49.45`** | **`+11%`** | `38.66 → 34.15` | `1.72` / `1.69` |
| | `4,096` | `34.42` | **`49.62`** | **`+44%`** | `49.39 → 34.73` | `1.70` / `1.72` |
| | `8,192` | `32.88` | **`48.01`** | **`+46%`** | `50.36 → 34.71` | `1.66` / `1.67` |
| **Fixed `MTP M=4` (`depth=3`, no lookup)** | `512` | `36.23` | **`41.13`** | **`+14%`** | `56.76 → 51.67` | `2.06` / `2.12` |
| | `4,096` | `30.18` | **`41.17`** | **`+36%`** | `69.84 → 52.94` | `2.11` / `2.18` |
| | `8,192` | `27.34` | **`39.92`** | **`+46%`** | `71.19 → 52.79` | `1.95` / `2.11` |
| **`M=1` (`mtp=nao`)** | `512` | `40.84` | **`50.13`** | **`+23%`** | `24.49 → 19.95` | `1.00` |
| | `4,096` | `28.95` | **`49.34`** | **`+70%`** | `34.54 → 20.27` | `1.00` |
| | `8,192` | `28.48` | **`49.17`** | **`+73%`** | `35.11 → 20.34` | `1.00` |

*(The `FP32` attention of each token is split into `32` work-groups of `64` positions with partial softmax sums, followed by one reduction, so a single token now occupies the whole GPU. Step time no longer grows between `512` and `8,192` tokens. Conditions: one run per cell on English prose, `256` greedy output tokens, both builds in the same resident session, no concurrent build. Parity: `M=1`, `M=4`, and the default regime produced identical text at `512`, `4,096`, and `8,192` tokens, on prompts of `2,044–2,047` tokens, and with two slots running `8,192` and `8,200` tokens at once. The text differs from the v2.1.0 build because floating-point sums are taken in a different order.)*

**Decode with Prefetched GEMV and MoE Weights (`--fast`, `B=1`, `85 W`, Windows 11) — v2.2.0 vs v2.3.0:**

| Decode Regime | Prompt | v2.2.0 → v2.3.0 (`ms/step`) | Change | v2.3.0 (`tok/s`) | Tokens / Step |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default (`MTP M=2 ↔ M=4` + `Prompt Lookup`)** | `512` | `34.56 → 30.50` | **`−12%`** | **`57.27`** | `1.75` |
| | `4,096` | `35.22 → 30.11` | **`−15%`** | **`56.84`** | `1.71` |
| | `8,192` | `35.52 → 30.71` | **`−14%`** | **`55.73`** | `1.71` |
| **Fixed `MTP M=4` (`depth=3`, no lookup)** | `512` | `53.40 → 40.21` | **`−25%`** | **`51.56`** | `2.07` |
| | `4,096` | `55.32 → 40.55` | **`−27%`** | **`53.29`** | `2.16` |
| | `8,192` | `54.27 → 40.90` | **`−25%`** | **`49.48`** | `2.02` |
| **`M=1` (`mtp=nao`)** | `512` | `20.60 → 18.50` | **`−10%`** | **`54.06`** | `1.00` |
| | `4,096` | `20.72 → 18.39` | **`−11%`** | **`54.39`** | `1.00` |
| | `8,192` | `20.71 → 18.70` | **`−10%`** | **`53.48`** | `1.00` |

*(Each wave requests the next weight rows before computing the current one, activations sit in LDS on distinct banks, all outputs of a wave are written in one memory round trip, and rows of `2 KiB` are read from different starting columns. Independent small projections share one dispatch, and the routed expert sum is fused with its `RMSNorm`. Compare the `ms/step` columns: the generated text changed with the order of the floating-point sums, and so did the draft acceptance. Same runs, conditions, and parity checks as the prefill table above.)*

**Decode with Sparse `w2`, 1-Bit `lm_head` Triage and Queued Steps (`B=1`, `85 W`, Windows 11) — v2.4.0 vs v2.5.0:**

| Mode | Decode Regime | Prompt | v2.4.0 → v2.5.0 (`ms/step`) | v2.4.0 → v2.5.0 (`tok/s`) | Change (`tok/s`) | Tokens / Step |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`--fast`** | **Default (`MTP` depth `1–3` + `Prompt Lookup`)** | `512` | `27.85 → 19.28` | `63.3` → **`90.2`** | **`+42%`** | `1.76` / `1.74` |
|  |  | `4,096` | `27.65 → 18.35` | `54.7` → **`84.4`** | **`+54%`** | `1.51` / `1.55` |
|  |  | `8,192` | `27.63 → 18.88` | `59.7` → **`85.2`** | **`+43%`** | `1.65` / `1.61` |
|  | **Fixed `MTP M=4` (`depth=3`, no lookup)** | `512` | `37.87 → 24.93` | `53.4` → **`77.8`** | **`+46%`** | `2.02` / `1.94` |
|  |  | `4,096` | `38.36 → 25.29` | `48.6` → **`76.7`** | **`+58%`** | `1.86` / `1.94` |
|  |  | `8,192` | `38.28 → 25.16` | `50.6` → **`82.1`** | **`+62%`** | `1.94` / `2.06` |
|  | **`M=1` (`mtp=nao`)** | `512` | `17.84 → 12.83` | `56.1` → **`77.9`** | **`+39%`** | `1.00` |
|  |  | `4,096` | `17.81 → 13.31` | `56.2` → **`75.2`** | **`+34%`** | `1.00` |
|  |  | `8,192` | `17.85 → 13.12` | `56.0` → **`76.2`** | **`+36%`** | `1.00` |
| **Normal** | **Default (`MTP` depth `1–3` + `Prompt Lookup`)** | `512` | `47.52 → 30.19` | `36.6` → **`71.3`** | **`+95%`** | `1.74` / `2.15` |
|  |  | `4,096` | `45.46 → 29.49` | `35.8` → **`62.4`** | **`+74%`** | `1.63` / `1.84` |
|  |  | `8,192` | `45.94 → 29.62` | `35.9` → **`62.2`** | **`+73%`** | `1.65` / `1.84` |
|  | **Fixed `MTP M=4` (`depth=3`, no lookup)** | `512` | `66.15 → 32.62` | `32.6` → **`69.4`** | **`+112%`** | `2.16` / `2.26` |
|  |  | `4,096` | `68.11 → 33.23` | `29.1` → **`59.6`** | **`+105%`** | `1.98` / `1.98` |
|  |  | `8,192` | `66.39 → 33.22` | `27.5` → **`59.6`** | **`+116%`** | `1.83` / `1.98` |
|  | **`M=1` (`mtp=nao`)** | `512` | `29.51 → 20.08` | `33.9` → **`49.8`** | **`+47%`** | `1.00` |
|  |  | `4,096` | `29.63 → 20.14` | `33.8` → **`49.7`** | **`+47%`** | `1.00` |
|  |  | `8,192` | `29.70 → 20.31` | `33.7` → **`49.2`** | **`+46%`** | `1.00` |

*(A second copy of the expert `w2` weights, stored by column, lets decode read only the columns whose activation is not zero; in `--fast` the shared and dense `w2` do the same. The `lm_head` triage reads one sign bit per weight plus `64` exact `INT8` columns, and the rows within `12` standard deviations of the best one are recomputed exactly, in `INT8` in `--fast` and in the original `BF16` in Normal, where every choice used to read the whole `1.5 GiB` matrix. Over `250` recorded states kept out of the calibration the largest error was `5.4` deviations, and the text matched the full `lm_head` in every parity check. Small projections share dispatches, the MTP drafts are chained on the GPU, and the draft depth follows a moving average of the accepted tokens, weighed by the step cost measured for each mode. The GDP state is a ring of `4` versions, so rejecting drafts changes an index instead of copying `30 MB`, and the next step is queued before the host asks for it. HIP Graphs brought no gain on Windows and were removed from this model. Draft acceptance changes with the text and with the adaptive depth. Same runs, conditions, and parity checks as the prefill table above.)*

**Concurrent Requests (`4` slots, `160` output tokens each, `85 W`, Windows 11) — v2.4.0 vs v2.5.0:**

| Mode | `2` requests (`tok/s`) | `3` requests (`tok/s`) | `4` requests (`tok/s`) |
| :--- | :---: | :---: | :---: |
| **`--fast`** | `61.7` → **`113.5`** (+84%) | `70.8` → **`124.7`** (+76%) | `75.5` → **`140.8`** (+86%) |
| **Normal** | `37.1` → **`98.0`** (+164%) | `43.6` → **`95.8`** (+120%) | `47.2` → **`110.1`** (+133%) |

*(Output tokens of all requests divided by the wall time from the first request to the last token, so prefill is included; short prompts of prose, code, and repetitive text started together; median of four rounds. Until v2.4.0 the slots took turns. Now one trunk pass serves up to `4` slots: the dense matrices, the experts, and the `lm_head` are read once for all of them, and each slot keeps its own GDP state and KV. With two slots, each one still carries one draft. Greedy text is identical to the same request running alone, also when requests start and finish at different times. With `temperature > 0` and MTP, a fixed `seed` reproduces the text only under the same drafts, and drafts now also depend on how many requests are active.)*

**Decode with Temperature (`B=1`, `85 W`, Windows 11) — v2.4.0 vs v2.5.0:**

| Mode | Sampling | `M=1`: v2.4.0 → v2.5.0 (`tok/s`) | Default: v2.4.0 → v2.5.0 (`tok/s`) |
| :--- | :--- | :---: | :---: |
| **`--fast`** | `temperature=0.7, top_p=0.95` | `48.1` → **`60.5`** (+26%) | `62.4` → **`90.1`** (+44%) |
|  | `temperature=1.0` | `49.8` → **`60.8`** (+22%) | `60.7` → **`83.3`** (+37%) |
|  | `temperature=0.8, top_k=40` | `48.6` → **`59.1`** (+22%) | `57.2` → **`91.5`** (+60%) |
| **Normal** | `temperature=0.7, top_p=0.95` | `31.5` → **`36.4`** (+15%) | `37.3` → **`63.5`** (+70%) |
|  | `temperature=1.0` | `33.1` → **`36.7`** (+11%) | `36.6` → **`59.5`** (+63%) |
|  | `temperature=0.8, top_k=40` | `32.7` → **`36.1`** (+11%) | `37.9` → **`60.0`** (+59%) |

*(Mean of a prose and a code prompt, `160` output tokens, fixed `seed`, two resident loads per version. Sampling needs every logit, so the triage does not apply and the whole `lm_head` is read. The sampler now spreads the scan of the `262,144` logits over `128` work-groups and applies `top_p` and `top_k` to the short list of tokens that can pass them; it draws the same tokens as before for the same `seed` and drafts.)*

**Short-Prompt Decode and Vision (`--fast`, `B=1`, `85 W`, Windows 11) — v2.4.0 vs v2.5.0:**

| Workload | Default: v2.4.0 → v2.5.0 (`tok/s`) | Tokens / Step | `M=1`: v2.4.0 → v2.5.0 (`tok/s`) |
| :--- | :---: | :---: | :---: |
| **Prose** | `60.8 → 84.5` | `1.55` | `56.4 → 77.6` |
| **Code** | `71.3 → 110.3` | `2.40` | `56.2 → 77.9` |
| **Repetitive JSON** | `106.7 → 152.9` | `3.53` | `55.8 → 77.2` |
| **Repetitive code** | `107.4 → 150.6` | `3.53` | `56.1 → 77.1` |
| **Code edit** | `91.5 → 136.3` | `3.09` | `56.4 → 77.3` |
| **`112×112` image (`45` tokens, prefill)** | `345 → 433` | — | `347 → 440` |
| **`1024×1024` image (`1,431` tokens, prefill)** | `1,797 → 2,041` | — | `1,814 → 2,049` |

*(Mean of two runs per cell, one in each resident load, up to `128` greedy output tokens. The output text is identical between `M=1`, the default regime, and repeated runs. Both images are answered `Red left, blue right.`)*

**Short-Prompt Decode and Vision (`--fast`, `B=1`, `85 W`, Windows 11) — v2.2.0 vs v2.3.0:**

| Workload | Default: v2.2.0 → v2.3.0 (`tok/s`) | Tokens / Step | `M=1`: v2.2.0 → v2.3.0 (`tok/s`) |
| :--- | :---: | :---: | :---: |
| **Prose** | `50.8 → 59.6` | `1.67` | `49.4 → 56.0` |
| **Code** | `60.1 → 68.4` | `2.12` | `49.9 → 54.9` |
| **Repetitive JSON** | `79.3 → 104.6` | `3.43` | `49.9 → 55.2` |
| **Repetitive code** | `78.0 → 105.2` | `3.63` | `50.0 → 54.7` |
| **Code edit** | `68.7 → 89.7` | `2.76` | `49.9 → 55.6` |
| **`112×112` image (`45` tokens, prefill)** | `144 → 338` | — | `147 → 340` |
| **`1024×1024` image (`1,431` tokens, prefill)** | `837 → 1,753` | — | `843 → 1,710` |

*(Mean of two runs per cell, up to `128` greedy output tokens, release binaries alternated in the same resident session. The output text is identical between `M=1`, the default regime, and repeated runs. Both images are answered `Red left, blue right.`)*

**Short-Prompt Decode and Vision (`--fast`, `B=1`, `85 W`, Windows 11) — v2.1.1 vs v2.2.0:**

| Workload | Default: v2.1.1 → v2.2.0 (`tok/s`) | Tokens / Step | `M=1`: v2.1.1 → v2.2.0 (`tok/s`) |
| :--- | :---: | :---: | :---: |
| **Prose** | `50.4 → 52.0` | `1.63` | `49.5 → 50.5` |
| **Code** | `60.7 → 61.4` | `2.23` | `49.4 → 50.6` |
| **Repetitive JSON** | `82.0 → 81.8` | `3.43` | `49.0 → 50.4` |
| **Repetitive code** | `81.9 → 80.5` | `3.43` | `49.1 → 50.6` |
| **Code edit** | `70.1 → 71.9` | `2.76` | `48.0 → 50.4` |

*(Mean of two runs per cell, up to `128` greedy output tokens, builds alternated in the same resident session; the runs of each cell stay within `1%`. The output text is identical between `M=1`, the default regime, and repeated runs. Short prompts gain little because the attention covers few positions. These prompts are not the ones of the Wave 4/5 table above, so compare only within this table.)*

*(Vision: v2.0.0 to v2.1.1 refused every image sent to Mistral 5 Nano through the server, because the engine rejected the 64-bit content hash of the image. It is fixed: a `112×112` and a `1024×1024` red/blue image are both answered `Red left, blue right.`, and the `1,431`-token prompt of the larger one is prefilled at `858 tok/s`.)*

| Operator (`M=1` Profiled w/ `hipEvent` syncs) | Pre-Wave 4 (`ms`) | Wave 4 (`ms`) | Wave 5 (`ms`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`moe` (28 Latent MoE, 512E top-10, Delta-E8M0)** | `14.546` | `13.124–13.614` | **`13.65–14.41`** *(w/ 6× sub-syncs; **`rot` `4.33 → 1.02–1.41 ms`**)* | Sub-profile breakdown: `rot=1.02–1.41 ms` (`3–4×` faster via 1-wave32 warp router + `64`-CTA `gate`), `down=0.77–1.05 ms`, `w1=3.12–3.25 ms` (`49` VGPRs), `w2=3.41–3.57 ms` (`52` VGPRs, `480` expert-parallel CTAs), `up=1.29–1.42 ms`, `shared=3.56–3.63 ms` |
| **`gdp` (32 GDP `H=3` Householder layers)** | `9.665` | `8.169–8.555` | **`8.83–9.13`** *(w/ 3× sub-syncs)* | `in=5.97–6.34 ms`, `rec=1.41–1.57 ms`, `wo=1.41–1.87 ms`; `wide_ler_duplo_rmsnorm` on 20 GDP+MoE blocks + fused `FUSAO_ENTRADA=1` on 12 pure GDP blocks |
| **`lm_head` (`262,144 × 3,072` INT8)** | `4.006` | `2.875–3.055` | **`2.02–2.19`** | Tile-contiguous `512 B` 2-plane WMMA triage (`tri=1.98–2.03 ms`, `ref=0.03–0.18 ms`, `vivos=1–5/16,384` on greedy prompts) |
| **`wide` (44 × 2 Wide Residual `pre`/`pos`)** | `2.424` | `0.675–1.311` | **`0.70–0.74`** | **`−71%` vs pre-Wave 4** (`FUSAO_ENTRADA=1` on pure GDP + `wide_ler_duplo_rmsnorm` on GDP+MoE/DSA+MoE) |
| **`dsa` (8 DSA MQA-16 + FP8 Indexer)** | `1.667` | `1.556–1.661` | **`1.48–1.82`** | Short-context graph path |
| **`densa` (4 Dense FFN layers)** | `1.098` | `1.551–1.705` | **`0.96–1.05`** | Fused `wide_pre+RMSNorm` + `sqReLU` + `wide_pos` |
| **`emb`** | `0.004` | `0.004–0.026` | **`0.02–0.09`** | Negligible |
| **Profiled `M=1` Total / Steady-State Graph** | `33.410` | `28.896–29.100` | **`28.14` (w/ 250+ sub-syncs) / `~20.6–21.1 ms` graph** | Unprofiled `M=1` HIP Graph steady-state reaches **`47.32–48.58 tok/s`** |

### 12.4 Native Linux (ROCm 10.2), Zero-`.mkg1` Dynamic KV Pool (`--kv-pool` / `--yarn`) & `--no-npu` Validation Summary

This section records the validation of v2.5.0. Today the Linux engines use ROCm 10.3, and the kernel counts are in [ARCHITECTURE.md](ARCHITECTURE.md#1-design-philosophy).

- **Native Linux (Phase 1A GPU-only, zero `.hsaco`, zero `.mkg1`):** **`1,603` Linux ELF `gfx1151` kernels** (`715+4` `qwen3.8-flash-next`, `711+4` `qwen4-35b-a3b`, and `165+4` `mistral-5-nano`) and **`1,643` Windows COFF kernels** (`735+4` + `731+4` + `165+4`) compiled natively and audited at **`0 B/lane` spill** (`0` spills across all 3 catalog models). Validated end-to-end on WSL2 ROCm 10.2 running both `Qwen4-35B-A3B` (text + vision) and `Mistral 5 Nano` (`--fast`, `331.1 s` parallel load) without PyTorch, plus POSIX `AF_UNIX`/`flock`/`SO_PEERCRED`/`/dev/shm`/`sysfs` harness.
- **Zero-`.mkg1` In-Memory Synthesis (`−2.50 GB` Release Savings) & Dynamic Shared QSA KV Pool (`--kv-pool` / `--yarn`):**
  - Removed `programa_mkg1.h`, `napkin programs`, and all `435` `programs/*.mkg1/.tsv` release artifacts (`qwen4-35b-a3b`: `1,159.09 MB → 3.40 MB`; `qwen3.8-flash-next`: `2,547.19 MB → 1,206.80 MB` in 1 part), verified **`δ = 0` bit-exact** against legacy `.mkg1` on GPU in both Qwen models.
  - Raised QSA tile selection ceiling to **`32` tiles = `1M` (`1,048,576`) tokens per slot** (`1.17 KiB` fusion LDS, reading tile candidates directly from GL2) with atomic admission reservation, idle local prefix eviction and FIFO zero-HTTP-400 backpressure queue (`CondutorLote`), validated on GPU (`contaminado=False`):

| Model & Mode | Profile (`Slots × Context`) | Shared KV Pool (`--kv-pool`) | Dynamic GPU Buffers (`proprios` + Engram) | Free GPU Remaining (`DXCore`) | Host RAM Delta (`GlobalMemoryStatusEx`) | Validation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen3.8-Flash-Next** (`--fast`, `BF16` KV + Vision + DFlash2) | **`1 × 65,536`** (native) | `65,536` (`4,096` pages) | `1.99 + 1.56 = 3.55 GiB` *(2×ΔDXCore `17.60 GiB`)* | **`13.23 GiB`** | `10.71 GiB` | `contaminado=False` |
| **Qwen3.8-Flash-Next** (`--fast`, `BF16` KV + Vision + DFlash2) | **`1 × 262,144`** (native) | `262,144` (`16,384` pages) | `7.02 + 1.56 = 8.58 GiB` *(2×ΔDXCore `28.29 GiB`)* | **`7.89 GiB`** | `16.69 GiB` | `contaminado=False` |
| **Qwen3.8-Flash-Next** (`--fast`, `BF16` KV + Vision) | **`4 × 65,536`** (native) | `262,144` (`16,384` pages) | `7.49 + 1.56 = 9.05 GiB` *(2×ΔDXCore `29.39 GiB`)* | **`7.34 GiB`** | `16.93 GiB` | `contaminado=False` |
| **Qwen3.8-Flash-Next** (`--fast`, `FP8` KV + Vision) | **`4 × 262,144`** (native) | **`786,432`** (`49,152` pages) | `11.30 + 1.56 = 12.86 GiB` *(2×ΔDXCore `37.09 GiB`)* | **`3.49 GiB`** | `21.29 GiB` | `δ = 0` native, `contaminado=False` |
| **Qwen3.8-Flash-Next** (`--fast`, `FP8` KV + Vision, `--yarn`) | **`4 × 524,288`** (`YaRN 2.0`, `mscale=1.069315`) | **`786,432`** (`49,152` pages) | `11.30 + 1.56 = 12.86 GiB` *(2×ΔDXCore `38.45 GiB`)* | **`2.81 GiB`** | `22.09 GiB` | Partial-rotary YaRN (`0..63`), atomic `pool_kv_cheio` reserve/release, `contaminado=False` |
| **Qwen4-35B-A3B** (`Normal`, `FP8` KV) | **`4 × 1,048,576`** (`1M` native, no YaRN) | **`2,097,152`** (`131,072` pages) | `24.21 + 1.91 = 26.12 GiB` | **`51.40 GiB`** | `0.90 GiB` | `pool_kv_cheio` verified (`900k+900k` active, 3rd refused cleanly), `contaminado=False` |

  - Prior `NIAH` validation on extended FP8/paged KV: **`8k / 32k / 64k` `3/3 PASS`** on GPU.
- **Optional NPU (`--no-npu` / `/DELAYLOAD:xrt_coreutil.dll`):** Confirmed via PE COFF import audit (`xrt_coreutil.dll` exclusively in `DelayImport` on `napkin-engine.dll`, absent from `napkin-resident.exe`); automatic `GPU_declarada` fallback and fail-loud refusal if `prefill_NPU` is forced without XRT.

- **Effective LPDDR5X-8000 Bandwidth at `85 W`:** `~192–212 GB/s` sustained across the unified memory fabric.
- **Cold Boot / Resident Weight Load:** `~31–40 s` for `Qwen3.8-Flash-Next` (`~31–33 s` warm NVMe / `~40 s` cold boot; streaming safetensors read + lossless `Delta-E8M0` GPU scale compression).
- **Windows Modern Standby Warning:** Locking the Windows 11 desktop session drops GPU throughput by `~3.7×` while keeping processes healthy; keep the desktop session unlocked during benchmarks.

### 12.5 v2.6.0 vs v2.5.0 (Windows 11, `85 W`)

Both versions ran on the same machine, in alternated pairs (`A, B, B, A, ...`), with a new engine process for each run. Conditions: `--fast`, `4` slots of `131,072` tokens (`65,536` on Qwen3.8-Flash-Next), `temperature 0.7`, `128` output tokens, one seed per pair, the same on both sides. The number of pairs was fixed before the first run. A measurement is not counted when other programs use more than `4` CPU cores; extra pairs ran only to reach the minimum number of valid pairs.

All the numbers are in **tokens per second**. The two versions show the median of the valid pairs. The difference is the mean of the pairs with its `95%` interval, so it is not exactly the difference of the medians; it is "not proven" when the interval contains zero. The raw measurements are in [benchmarks/results_v2.6.0_vs_v2.5.0_85w.json](benchmarks/results_v2.6.0_vs_v2.5.0_85w.json).

- **New prompt:** nothing in the prefix cache.
- **Conversation:** three turns after a `32k` prompt, each with about `3,000` new tokens. The prefill speed counts only the tokens that the engine computes.
- **Four requests together:** the tokens that the four produce, divided by the time of the whole group, with the prefill of the four prompts included.

**Prefill (`tok/s`)**

| Model | Case | v2.5.0 | v2.6.0 | Difference (`95%` interval) | Pairs |
| :--- | :--- | ---: | ---: | :--- | ---: |
| **Qwen3.8-Flash-Next** | New `32k` prompt | 1,462 | **1,495** | +40 (+26 to +55) | 4 |
| | Conversation, turn 1 (`35k`) | 1,267 | **1,330** | +70 (+50 to +89) | 7 |
| | Conversation, turn 2 (`38k`) | 1,199 | **1,301** | +97 (+78 to +116) | 7 |
| | Conversation, turn 3 (`41k`) | 1,247 | **1,291** | +48 (+28 to +69) | 6 |
| **Qwen4-35B-A3B** | New `32k` prompt | 2,640 | **2,852** | +211 (+189 to +234) | 6 |
| | New `4k` prompt, prose | 2,709 | **2,811** | +99 (+55 to +143) | 9 |
| | New `4k` prompt, code | 2,661 | **2,781** | +118 (+84 to +152) | 9 |
| | Conversation, turn 1 (`35k`) | 2,293 | **2,605** | +313 (+233 to +393) | 4 |
| | Conversation, turn 2 (`38k`) | 2,174 | **2,541** | +383 (+312 to +453) | 6 |
| | Conversation, turn 3 (`41k`) | 2,275 | **2,539** | +260 (+232 to +288) | 5 |
| **Mistral 5 Nano** | New `32k` prompt | 2,047 | 2,042 | −17 (−98 to +65), not proven | 6 |
| | New `4k` prompt, prose | 2,128 | 2,151 | +12 (−145 to +169), not proven | 8 |
| | New `4k` prompt, code | 2,091 | 2,097 | +35 (−56 to +126), not proven | 8 |
| | Conversation, turn 1 (`35k`) | 1,931 | 1,970 | +6 (−166 to +177), not proven | 6 |
| | Conversation, turn 2 (`38k`) | 1,922 | 1,961 | +32 (−10 to +74), not proven | 8 |
| | Conversation, turn 3 (`41k`) | 1,866 | **1,942** | +72 (+32 to +111) | 5 |

In a conversation, v2.6.0 also has less to read. It continues from a point nearer the end of the last prompt, so each turn computes about `3,000` to `3,100` tokens; v2.5.0 computes `3,200` to `4,300` for the same message. The two effects together give this prefill time, as the median over the three turns: `3,114` → `2,355 ms` on Qwen3.8-Flash-Next, `1,709` → `1,208 ms` on Qwen4-35B-A3B and `2,004` → `1,571 ms` on Mistral 5 Nano.

**Decode (`tok/s`)**

| Model | Case | v2.5.0 | v2.6.0 | Difference (`95%` interval) | Pairs |
| :--- | :--- | ---: | ---: | :--- | ---: |
| **Qwen3.8-Flash-Next** | Conversation, turn 1 (`35k`) | 37.0 | **45.1** | +7.3 (+5.5 to +9.1) | 7 |
| | Conversation, turn 2 (`38k`) | 42.9 | **65.8** | +10.2 (+1.5 to +18.8) | 7 |
| | Conversation, turn 3 (`41k`) | 92.0 | **109.0** | +14.0 (+7.9 to +20.2) | 6 |
| | `4` requests together, total | 68.9 | 72.1 | +1.9 (−1.6 to +5.4), not proven | 5 |
| **Qwen4-35B-A3B** | New `4k` prompt, prose | 61.4 | **81.0** | +18.6 (+16.5 to +20.7) | 9 |
| | New `4k` prompt, code | 67.1 | **84.9** | +20.3 (+15.2 to +25.4) | 9 |
| | Conversation, turn 1 (`35k`) | 56.5 | **78.1** | +21.9 (+15.2 to +28.6) | 4 |
| | Conversation, turn 2 (`38k`) | 60.5 | **81.4** | +20.6 (+11.7 to +29.5) | 6 |
| | Conversation, turn 3 (`41k`) | 154.2 | 209.4 | +22.3 (−60.3 to +104.9), not proven | 5 |
| | `4` requests together, total | 98.1 | **112.8** | +14.4 (+10.1 to +18.7) | 8 |
| **Mistral 5 Nano** | New `4k` prompt, prose | 71.9 | **86.1** | +11.4 (+6.0 to +16.8) | 8 |
| | New `4k` prompt, code | 78.3 | **88.8** | +10.3 (+5.1 to +15.5) | 8 |
| | Conversation, turn 1 (`35k`) | 66.8 | **80.0** | +12.8 (+7.6 to +18.1) | 6 |
| | Conversation, turn 2 (`38k`) | 132.0 | 147.4 | +6.6 (−27.4 to +40.7), not proven | 8 |
| | Conversation, turn 3 (`41k`) | 132.2 | **149.7** | +17.3 (+15.3 to +19.4) | 5 |
| | `4` requests together, total | 81.3 | **110.3** | +28.8 (+26.9 to +30.8) | 6 |

The decode speed depends on the text: when the answer repeats parts of the conversation, more drafted tokens are accepted. This is why turns 2 and 3 can be much faster than turn 1.

Normal mode, the HTTP server and the time with cold files are not in this comparison. Qwen3.8-Flash-Next was not measured with new `4k` prompts.

### 12.6 v2.7.0 vs v2.6.1, the two Qwen models (Windows 11, `85 W`)

**Qwen4-35B-A3B**

Conditions: `--fast`, `4` slots of `65,536` tokens, GPU only, `temperature 0`, one request, with the prefix cache off. The same prompts run on both versions, so the Engram rows are already in the file cache of Windows. The prompts have `3,782` and `7,703` tokens (essay) and `3,844` and `7,724` tokens (copy). The answer has `128` tokens, or `64` with one token per step. Each number is the median of two runs, in **tokens per second**, without a confidence interval, and the two versions ran in alternation. The speed of the machine can change by about `4%` between runs at different times, so read small differences as noise.

- **Essay:** the model writes new text. **Copy:** it repeats a part of the prompt, so almost all the drafted tokens are accepted.
- **One token per step** is the path of requests with `logprobs`. **Four** is the usual step. **Production** also uses steps of eight tokens when the drafts allow it.

| Tokens per step | Text | Prefill `4k` | Prefill `8k` | Decode `4k` | Decode `8k` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| One | Essay | 2,716 → **3,274** | 2,860 → **3,330** | 29.6 → **43.3** | 29.4 → **42.8** |
| One | Copy | 2,789 → **3,479** | 2,912 → **3,319** | 29.7 → **44.7** | 29.4 → **44.1** |
| Four | Essay | 2,718 → **3,212** | 2,851 → **3,325** | 75.3 → **98.9** | 82.9 → **107.8** |
| Four | Copy | 2,782 → **3,410** | 2,899 → **3,358** | 226.8 → **276.2** | 218.5 → **271.3** |
| Production | Essay | 2,717 → **3,306** | 2,881 → **3,334** | 76.7 → **101.8** | 83.6 → **109.8** |
| Production | Copy | 2,807 → **3,420** | 2,882 → **3,388** | 226.4 → **280.9** | 220.2 → **270.8** |

With four requests of `4k` at the same time, the four prefills take `6,186` and `6,206 ms` in v2.6.1 and `5,051` and `5,229 ms` in v2.7.0. The decode after them takes `1,947` and `1,931 ms` in v2.6.1 and `1,608` and `1,515 ms` in v2.7.0.

The text is the same with one, four and eight tokens per step, and with two or four requests at the same time. In v2.6.1, one token per step could write another text.

**Qwen3.8-Flash-Next**

This model uses a part of the same kernels. The conditions are the same, but the answer always has `128` tokens and the prefill with the NPU is measured alone. Each cell has the two runs of the version. The runs of v2.6.1 differ by up to `11%`, so read the size of the gain with care.

| Measure | Text | v2.6.1 | v2.7.0 |
| :--- | :--- | ---: | ---: |
| Prefill `4k`, GPU only | Essay | 1,298 and 1,393 | **1,629** and **1,575** |
| Prefill `4k`, GPU only | Copy | 1,323 and 1,416 | **1,656** and **1,583** |
| Prefill `4k`, with the NPU | Essay | 1,283 and 1,422 | **1,583** and **1,526** |
| Prefill `4k`, with the NPU | Copy | 1,289 and 1,424 | **1,615** and **1,618** |
| Prefill `32k`, with the NPU | Essay | 1,401 and 1,485 | **1,639** and **1,635** |
| Prefill `32k`, with the NPU | Copy | 1,398 and 1,486 | **1,631** and **1,613** |
| Decode `4k`, GPU only | Essay | 46.3 and 46.9 | **54.5** and **54.0** |
| Decode `4k`, GPU only | Copy | 123.9 and 124.2 | **133.8** and **133.7** |

On both models, the answers at `temperature 0` and at `temperature 0.7` with four seeds are the same as in v2.6.1.

### 12.7 v2.8.0, the three models in the same test (Windows 11, `93 W`)

These are the numbers of the README, in **tokens per second**. Every model answers the same prompts through the HTTP server, and the client measures the time. The raw measurements are in [benchmarks/results_v2.8.0_93w.json](benchmarks/results_v2.8.0_93w.json).

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| Prefill, 4k prompt | 1,527 | 3,140 | 2,256 |
| Prefill, 8k prompt | 1,570 | 3,298 | 2,263 |
| Prefill, 32k prompt | 1,549 | 3,336 | 2,175 |
| Prefill, 64k prompt | 1,504 | 3,221 | 2,131 |
| Prefill, 128k prompt | 1,444 | 2,970 | 1,970 |
| Prefill, 256k prompt | 1,367 | 2,648 | 1,699 |
| Decode, JSON | 110.0 | 189.8 | 134.6 |
| Decode, code | 76.0 | 180.1 | 102.9 |
| Decode, math | 74.5 | 167.9 | 104.2 |
| Decode, prose | 51.5 | 103.7 | 85.4 |
| Decode, after a 4k prompt | 53.8 | 109.7 | 99.6 |
| Decode, after an 8k prompt | 52.2 | 114.9 | 85.4 |
| Decode, after a 32k prompt | 47.9 | 103.0 | 82.5 |
| Decode, after a 64k prompt | 51.6 | 87.3 | 85.4 |
| Decode, after a 128k prompt | 47.9 | 104.4 | 76.6 |
| Decode, after a 256k prompt | 45.6 | 84.0 | 72.9 |
| Four requests together, total | 102.9 | 226.0 | 145.2 |

- **Conditions:** `--fast`, GPU only, `temperature 0`, thinking off. Power limits of `93 W` (SPL = sPPT = fPPT). Sections 1 to 12.6 are at `85 W`, so do not compare them directly with this table. One slot of `262,144` tokens for one request, and four slots of `65,536` for the four requests. Before each model, its files leave the file cache of Windows, so the Engram rows of the Qwen models come from the disk the first time.
- **Prefill:** the tokens of the prompt divided by the time to the first token, with the HTTP server included. The text comes from the prose corpus of Section 10, and nothing comes from the prefix cache. Up to `32k`, median of three prompts with different text; above it, one prompt. The two longest prompts repeat a part of the text of the shorter ones.
- **Decode:** the tokens after the first one divided by their time, in answers of up to `256` tokens. For JSON, code, math and prose, median of three requests with a short prompt. After a long prompt, the speed also depends on the text that the model writes: one of the three answers after `32k` reached `160.9` on Mistral 5 Nano and another `80.4`.
- **Four requests together:** JSON, code, math and prose at the same time. The tokens of the four answers divided by the time of the group, with the prefill included. Median of three groups.
- **Why some prefill numbers are not higher than in Section 12.6, at `85 W`:** there, the engine is measured without the server, and the Engram rows are already in the file cache.
- **Prompts that end 1 to 15 tokens after a multiple of 2,048** wait up to `0.34 s` more for the first token on Qwen4-35B-A3B, because the engine reads these last tokens one by one. The prompts of this test avoid that case.

### 12.8 v2.8.0, the new MTP weights of Qwen4-35B-A3B (Windows 11)

Qwen published new MTP weights on December 7 and 8 (`Qwen/Qwen4-35B-A3B`, commit `c93e56b8`). Two tests compare them with the ones in the checkpoint of AMD. The engine is the same, and only the `mtp.*` tensors change.

**The test of Section 12.7, at `93 W`.** One run with the new weights, and then one with the old ones, in **tokens per second**:

| | Old MTP | New MTP |
| :--- | ---: | ---: |
| Decode, JSON | 151.0 | **189.8** |
| Decode, code | 144.3 | **180.1** |
| Decode, math | 144.0 | **167.9** |
| Decode, prose | 96.0 | **103.7** |
| Decode, after a 32k prompt | 96.5 | **103.0** |
| Four requests together, total | 200.6 | **226.0** |

The new weights have the same size and shape, so the work of the prefill is the same. In this pair of runs, the prefill of the old weights was `2,900` with an `8k` prompt and the one of the new weights `3,298`; in the same pair at `85 W`, they were `3,171` and `3,184`. That is the variation of the machine between runs, not an effect of the weights.

**Alternated runs, at `85 W`.** Conditions: `--fast`, `4` slots of `65,536` tokens, GPU only, `temperature 0`, thinking off, answers of up to `256` tokens. Four runs in the order old, new, new, old, each one with the weights loaded again. Three prompts of each kind and two prompts of `4k`, each one sent twice. Decode in **tokens per second**, with the tokens and the time of all the answers added:

| | Old MTP | New MTP | Old, each run | New, each run |
| :--- | ---: | ---: | ---: | ---: |
| Code | 140.3 | **163.6** | 142.2, 138.4 | 167.5, 159.9 |
| JSON | 146.0 | **174.4** | 150.9, 141.3 | 177.8, 171.2 |
| Math | 135.0 | **159.9** | 138.0, 132.1 | 160.1, 159.7 |
| Prose | 91.0 | **94.3** | 93.1, 89.0 | 96.0, 92.6 |
| Text continuation, 4k prompt | 93.4 | **97.3** | 96.7, 90.3 | 98.9, 95.8 |
| Four requests together, total | 190.7 | **203.2** | median of six groups | median of six groups |

- **Drafted tokens accepted per step:** `1.24` with the old weights and `1.51` with the new ones.
- **Text:** the `112` answers with one request are the same with both weights.

---

## 13. Rendering This Report

`benchmarks/run_benchmarks.py` holds the exact prompts of the 6 workloads and renders the core 144-cell `Qwen3.8-Flash-Next` + `Qwen4` sections (Sections 1–12.2) from the recorded JSON. Write to a separate file, so Sections 12.3–12.8 and the header scope notes in `BENCHMARKS.md` are preserved. The live runner of the published campaign needed the pre-packaging `C:\mk395` harness and is in the v2.5.0 tag.

```powershell
python benchmarks\run_benchmarks.py --output-markdown benchmarks\BENCHMARKS_144.md
```
