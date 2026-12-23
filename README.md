<p align="center">
  <img src="brand/napkin-logo.png" alt="NAPKIN — NPU + APU Persistent Kernel INference" width="320">
</p>

<h3 align="center">NPU + APU Persistent Kernel INference for AMD Ryzen AI Max (Strix Halo, <code>gfx1151</code> + XDNA 2)</h3>

<p align="center">
  <strong>Custom Native <code>gfx1151</code> HIP Kernels (<code>0 B/lane</code> Spill) · Optional XDNA 2 NPU Prefill · Lossless <code>Delta-E8M0</code> · <code>DFlash2 T=8</code> · Native Vision Towers · OpenAI &amp; Anthropic API</strong><br>
  <em>Windows 11 &amp; Native Linux (ROCm) · Zero PyTorch · Zero <code>.hsaco</code> · Zero llama.cpp / vLLM Wrappers · ~50 GiB RAM Left Free on 128 GB Systems</em>
</p>

---

## Overview

**NAPKIN** is a standalone, ground-up LLM inference engine engineered from scratch for **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151` 40-CU RDNA 3.5 iGPU + optional XDNA 2 NPU + 128 GB unified LPDDR5X-8000)** on **Windows 11** and **Native Linux (ROCm, Phase 1A GPU-only, end-to-end validated on WSL2)**.

Rather than wrapping a generic serving framework, NAPKIN coordinates the **40 RDNA 3.5 CUs**, the optional **on-die XDNA 2 NPU** (via delay-loaded XRT on Windows, with automatic GPU fallback or `--no-npu`), and **128 GB unified memory** through **hand-tuned native HIP kernels** (`735` Windows COFF / `715` Linux ELF Flash-Next, `731` / `711` Qwen4, `165` Mistral 5 Nano + `4` resident kernels per model — **`0 B/lane` register spill** across all **1,643** Windows COFF and **1,603** Linux ELF compiled kernels) compiled into just **2 native binaries per model** (`napkin-engine.dll` / `libnapkin-engine.so` + `napkin-resident`, zero external `.hsaco`), captured into **static HIP Graphs per batch shape** on the Qwen models, paired with lossless `Delta-E8M0` SMEM weight scale compression, shared paged KV pooling with opt-in `--kv-cache fp8`, a 3-tier exact speculative decoding stack, `2,048`-token Radix KV prefix reuse, Engram/PLE host-RAM n-gram tables, and native GPU vision towers (Qwen ViT & Pixtral 30L WMMA):

- **Sustained Decode at `85 W` (`45–47 tok/s` Open Prose · `83–107 tok/s` Code/Editing `B=1` · `104–181 tok/s` `B=4`):** On **`Qwen3.8-Flash-Next`** (~63 GiB resident GPU weights, 48L, 512E Top-10, 262k context, Vision active) capped at **85 W** on Windows 11 (`temperature = 0.0`, Non-thinking), NAPKIN sustains **`45.0–47.0 tok/s`** on dense open prose and **`82.5–107.3 tok/s`** on code creation/editing/structured workloads in `B=1` (bursts up to **`140.6 tok/s`**), scaling to **`103.5–116.1 tok/s`** (prose) and **`147.2–180.6 tok/s`** (code/editing) aggregate at **`B=4`** (bursts up to **`235.6 tok/s`**) via **`DFlash2 T=8` (`γ=7`) + suffix-disambiguated `Prompt Lookup` + `MTP k=3`**. Opt-in `--fast` (`MK395_GDN_MXFP4=6`) improves median decode throughput over Normal `INT8` by **`+5.1%` at `B=1`**, **`+6.2%` at `B=2`**, and **`+13.1%` at `B=4`** across the 144-cell matrix.
- **100% Cold Prefill up to `1,489 tok/s` (Flash-Next) & `3,009 tok/s` (Qwen4-35B) on Windows 11:** Enforced `cached_tokens = 0` prefill hits **`1,417–1,479 tok/s` avg / `1,489 tok/s` peak** at `8k` — holding **`1,286–1,354 tok/s` avg / `1,453 tok/s` peak** even at **`32,768` cold tokens** — and reaches **`3,009 tok/s` (`4k`) / `2,731 tok/s` (`8k`)** on **`Qwen4-35B-A3B`**. When XRT is present on Windows, the **XDNA 2 NPU** runs asynchronously on prefill chunks **`>= 2,048` tokens**, handling **`37.3%`** (Flash-Next) or **`33.2%`** (Qwen4) of the **Layer-0 GDN input projection** overlapped with the GPU; all remaining layers, short prompts (`< 2,048` tokens), decode, and Linux Phase 1A run 100% on the `gfx1151` GPU.
- **Quantization & Lossless `Delta-E8M0` Scale Compression (`~50 GiB` RAM Free on 128 GB):** Routed MoE experts use the **official AMD Quark `MXFP4` weights** as shipped (zero re-quantization; on Qwen4-35B-A3B, `conversor_qwen4.py` also converts the shared expert BF16 → MXFP4 and n-gram table BF16 → FP8 in pure NumPy). Dense attention/GDN/MTP projections run in **`INT8` per-channel** in **Normal mode** (our `δ = 0` bit-exact baseline vs the unpruned reference kernel path) and move to **`MXFP4 W4A16`** only in opt-in **`--fast`** (`MK395_GDN_MXFP4=6`, never touching MoE experts, `lm_head`, or GDN gates). Separately, our **lossless `Delta-E8M0`** encoding compresses the MoE `E8M0` scale banks in RDNA 3.5 scalar `SMEM` cache with **exact `δ = 0` bit-for-bit equality**, saving **`2.88 GiB` VRAM** with zero `.mkg1` disk programs across all three models — bringing live `DXCore` footprint to **`76.18–76.99 GiB`** (`--fast`) / **`77.69–78.78 GiB`** (`Normal`) and leaving **`~50 GiB` free** on 128 GB systems.
- **Real GPU Stochastic Sampling (`temperature`, `top_p`, `top_k`, `seed`) + Bit-Exact `temperature = 0` Fast Path:** Both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) honor `temperature`, `top_p`, `top_k`, and `seed` directly on the GPU using deterministic **Philox-4x32-10** Gumbel-Max nucleus sampling (`uint64` fixed-point `top_p`, `0 B/lane` spill) and exact speculative rejection sampling (`q_k = delta`) across **both** `B=1` **`DFlash2 T=8` (`γ=7`) + `Prompt Lookup 7`** (via an on-demand stochastic `T=8` HIP Graph) and batched `M=4` (`k=3`) verification. Omitting `temperature` uses the standard API default `temperature = 0.7` with a random 64-bit seed; pass **`temperature: 0`** explicitly for deterministic `δ = 0` greedy decoding with 2-plane WMMA `lm_head` triage. Passing `seed` guarantees exact sampling from the target distribution `p` under any concurrency and bit-exact reproducibility under the same batch and draft trajectory (different draft trajectories across concurrency levels still sample from the exact same target distribution `p`).
- **Shared Paged KV Pool & Opt-In `--kv-cache fp8` (Up to `4×512k` Flash-Next / `4×1M` Qwen4 / `4×262k` Mistral 5):** A shared paged QSA KV pool (`GerenciadorPoolPaginasQSA`) with zero-copy Radix `page_id` sharing and `G/16 - 1` Copy-on-Write (`δ = 0` in BF16), a `128`-token ring-buffered `raw_key_cache`, live DXCore memory budgeting (bypassing ROCm 10.2 Windows `hipMemGetInfo` 2× over-reporting above 64 GiB), and opt-in OCP FP8 E4M3FN KV cache (`--kv-cache fp8`, validated `3/3 PASS` on 8k/32k/64k NIAH) unlock extended multi-slot profiles (`--kv-pool 786432` for Flash-Next `4×262k` native / `4×512k --yarn`; `--kv-pool 2097152` for Qwen4 `4×1M` native).
- **3 Catalog Models, with `Mistral 5 Nano` (`95B-A7B`) + Pixtral 30L Vision:** Alongside `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`, NAPKIN includes a native zero-`.mkg1` engine for **`Mistral 5 Nano`** (`NemoChonk-Nano-95B-A7B-Preview`, 44 physical blocks, `49.23 GiB` resident in `--fast`, pure-Python Tekken v15 tokenizer, and a 30-layer **Pixtral WMMA Vision Tower** validated on `1024×1024` and multi-image prompts).
- **Open-Source Engine + Transparent Release Artifacts (`claude-wrapper.ps1` / `claude-wrapper.sh`):** All `gfx1151` GPU HIP kernels, host runtime, converters, vision towers, and the OpenAI/Anthropic HTTP server (`:8080`, live dashboard, multimodal chat UI, `napkin config --weights-dir`, and [`claude-wrapper.ps1`](claude-wrapper.ps1) / [`claude-wrapper.sh`](claude-wrapper.sh)) are open source in this repository. Optional auxiliary release artifacts downloaded by `napkin pull` — the XDNA 2 Layer-0 NPU `.xclbin` binaries (compiled via MLIR-AIE/IRON, optional via `--no-npu`), the `draft-selection` top-32k vocabulary index, and the `DFlash2` drafter weights — are published as SHA-256-verified GitHub Release packages.

---

## Measured Production Benchmarks (Ryzen AI Max+ 395 · Verified 85 W · Windows 11)

Measured on quiet **ASUS ROG Flow Z13 (AMD Ryzen AI Max+ 395, 128 GB)** silicon on **Windows 11**, verified **High performance** plan and **85 W package limit** (`G-Helper mode 1`, `SPL = sPPT = fPPT = 85 W`), unlocked desktop session, greedy decoding (`temperature = 0.0`), Non-thinking (`enable_thinking = false`), **100% cold prefill** (`cached_tokens = 0`, long contexts padded from unwrapped Public-Domain scientific prose in [benchmarks/corpus/public_domain_scientific_prose.txt](benchmarks/corpus/public_domain_scientific_prose.txt)), XDNA 2 NPU prefill enabled, lossless `Delta-E8M0` MoE scale compression (`δ = 0`), and `DFlash2 T=8` (`γ=7`) + `Prompt Lookup` + `MTP k=3` speculative decoding.

### 1. Cold Prefill & Unified Memory — Qwen3.8-Flash-Next (100% Cold, 85 W)

All prefill figures are **100% cold** (`cached_tokens = 0`) in `tok/s` (6-workload average / measured peak) with XDNA 2 NPU prefill enabled:

| Mode | Total GPU Mem (DXCore) | Resident Weights | Free RAM (128 GB) | 4k Cold (avg / max) | 8k Cold (avg / max) | 32k Cold (avg / max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--fast`** (MXFP4 dense + Vision) | **76.2–77.0 GiB** | 63.2 GiB | **~51 GiB** | **1,386** / 1,428 | **1,431** / **1,486** | **1,319** / 1,438 |
| **Normal** (INT8 dense, δ = 0) | **77.7–78.8 GiB** | 64.4 GiB | **~50 GiB** | **1,420** / 1,487 | **1,454** / **1,489** | **1,314** / 1,453 |

### 2. Decode Throughput — Qwen3.8-Flash-Next (tok/s, Greedy T=0, Non-thinking)

Aggregate steady-state decode ranges (`avg tok/s` across `0`–`32k` contexts) and measured peak bursts (`max tok/s`):

| Mode | Batch Profile | Dense Prose | Code Creation | Code Edit | Repetitive Workloads | Peak Burst |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`--fast`** | **B=1** (1×262k) | 45.0–47.0 | 82.5–96.8 | 88.7–101.2 | **91.0–107.3** | **140.6 tok/s** |
| **`--fast`** | **B=2** (2×131k) | 67.2–70.1 | 100.2–109.2 | 102.2–107.4 | **99.9–112.2** | **139.1 tok/s** |
| **`--fast`** | **B=4** (4×65k) | 103.5–116.1 | 147.2–180.6 | 153.3–174.1 | **155.7–179.7** | **235.6 tok/s** |
| **Normal** | **B=1** (1×262k) | 42.7–44.6 | 80.0–89.7 | 80.4–89.7 | **85.9–102.5** | **127.9 tok/s** |
| **Normal** | **B=2** (2×131k) | 64.7–69.1 | 91.3–102.3 | 96.6–105.7 | **93.7–109.2** | **145.8 tok/s** |
| **Normal** | **B=4** (4×65k) | 95.8–102.2 | 129.6–156.9 | 137.2–160.6 | **137.6–159.4** | **194.6 tok/s** |

### 3. Secondary Catalog Model — Qwen4-35B-A3B (85 W A-B-B-A Validation, 4 × 131k)

Dedicated `85 W` validation figures (`tok/s`) matching Section 12 of [BENCHMARKS.md](BENCHMARKS.md), separated into Prefill and Decode tables:

**Cold Prefill (`tok/s`):**

| Mode | Resident Weights | 4k Cold | 8k Prose | 8k Code |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** (INT8 GDN) | 19.7 GiB | — | **2,534** *(2,551 @ 4×65k)* | **2,687** *(2,731 @ 4×65k)* |
| **`--fast`** (gdn_mxfp4=3) | ~19.6 GiB | **3,009** | **2,517** | **2,715** |

**Decode (`tok/s`):**

| Mode | B=1 Prose | B=1 Code | B=2 Total | B=4 Total | Radix Reuse (6k) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normal** (INT8 GDN) | 58.2 | **67.2** *(up to 75.8)* | **70.1** | **79.3** *(87.1 @ 4×65k)* | **6.22×** (δ = 0) |
| **`--fast`** (gdn_mxfp4=3) | 52.5 | **71.2** | **65.4** | **82.9** | δ = 0 |

### 4. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 85 W)

Native `gfx1151` port (`165` engine kernels + `4` resident kernels, `0 B/lane` spill audited on both Windows COFF and Linux ELF, zero `.mkg1` programs, native `FP8` KV cache, lossless `Delta-E8M0` SMEM compression, 1-bit `lm_head` triage with exact refinement, sparse `w2` in the Latent MoE + warp-parallel router + deduplicated verify `M=2..4`, CPU `Prompt Lookup` + MTP with adaptive depth `1–3`, attention split into `32` work-groups per token, tiled WMMA `128×256×64` + per-expert WMMA MoE + batched sparse DSA prefill in `4,096`-token blocks, pure-Python Tekken v15 tokenizer, and 30-layer **Pixtral WMMA Vision Tower**). Measured on the same **Ryzen AI Max+ 395 (`128 GB`, `85 W`, Windows 11)** with `GPU_RESOURCE_CACHE_SIZE=0`:

**Cold Prefill and Long-Context Decode (`--fast`, `B=1`, English prose, `tok/s`):**

| Prompt Tokens | Cold Prefill | Default Decode (`MTP` + `Prompt Lookup`) | `M=1` Decode |
| :--- | :---: | :---: | :---: |
| **`512`** | **1,434** *(was 1,292)* | **90.2** *(was 63.3)* | **77.9** *(was 56.1)* |
| **`4,096`** | **2,282** *(was 1,984)* | **84.4** *(was 54.7)* | **75.2** *(was 56.2)* |
| **`8,192`** | **2,340** *(was 1,956)* | **85.2** *(was 59.7)* | **76.2** *(was 56.0)* |

**Short-Prompt Decode (`--fast`, `B=1`, `tok/s`):**

| Regime | Prose | Code | Repetitive JSON | Repetitive Code | Code Edit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default** (`MTP` + `Prompt Lookup`) | **84.5** | **110.3** | **152.9** | **150.6** | **136.3** |
| **`M=1`** | **77.6** | **77.9** | **77.2** | **77.1** | **77.3** |

**Memory and Vision:**

| Mode | Resident GPU (DXCore) | Total DXCore (`1×65k`–`4×65k`) | Pixtral 30L Vision |
| :--- | :---: | :---: | :--- |
| **`--fast`** (`gdn_mxfp4=6`, `lm_head` INT8) | **49.23 GiB** | **54.5–55.7 GiB** *(3.13–3.17 GiB host delta)* | `1024×1024` image prompt (`1,431` tokens): prefill at **2,041 `tok/s`** |
| **Normal** (`INT8` dense, `lm_head` BF16) | **51.01 GiB** | **56.3–57.4 GiB** *(3.13–3.17 GiB host delta)* | same tower |

"Was" is NAPKIN v2.4.0 on the same machine and prompts, in alternated runs. The table is for `--fast`; Normal decodes a `4,096`-token prompt at **62.4 `tok/s`** *(was 35.8)*. Concurrent requests share each trunk pass: `2` and `4` requests reach **114** and **141 `tok/s`** in total in `--fast` *(was 62 and 76)*, and `4` reach **110 `tok/s`** in Normal *(was 47)*. Greedy output is identical between `M=1`, `M=4`, the default regime, and concurrent requests. Conditions and the full history are in Section 12.3 of [BENCHMARKS.md](BENCHMARKS.md).

See [BENCHMARKS.md](BENCHMARKS.md) for the complete **144-cell official benchmark tables** (dedicated Prefill and Decode `min / avg / max tok/s` tables across `Prose`, `Repetitive prose`, `Code creation`, `Repetitive code creation`, `Code edit`, and `Repetitive code edit` at `B=1, 2, 4` and `0, 4096, 8192, 32768` context tokens, raw data in [benchmarks/results_ryzen_ai_max_395_85w.json](benchmarks/results_ryzen_ai_max_395_85w.json), runner in [benchmarks/run_benchmarks.py](benchmarks/run_benchmarks.py)).

---

## Performance Visualizations

All 4 charts below are generated directly from the live measured JSON ([benchmarks/results_ryzen_ai_max_395_85w.json](benchmarks/results_ryzen_ai_max_395_85w.json)) via [benchmarks/gerar_graficos.py](benchmarks/gerar_graficos.py):

### 1. Decode Throughput Scaling (`B=1`, `B=2`, `B=4` · `--fast` vs `Normal` · Avg & Measured Peak Burst)

<p align="center">
  <img src="assets/charts/01_decode_scaling_b1_to_b4.png" alt="NAPKIN Decode Throughput Scaling B=1 to B=4 on Ryzen AI Max+ 395 at 85W" width="100%">
</p>

### 2. Long-Context Decode Stability (`0` → `4k` → `8k` → `32k` Authentic Public-Domain Contexts)

<p align="center">
  <img src="assets/charts/02_context_scaling_0_to_32k.png" alt="NAPKIN Long-Context Decode Stability 0 to 32k Tokens at 85W" width="100%">
</p>

### 3. 100% Cold Prefill Throughput (`cached_tokens = 0` · XDNA 2 NPU Active · Dual Model at 85 W)

<p align="center">
  <img src="assets/charts/03_cold_prefill_85w.png" alt="NAPKIN 100% Cold Prefill Throughput on Windows 11 at 85W" width="100%">
</p>

### 4. 128 GB Unified Memory Efficiency (`DXCore` Live) & `0 B/lane` Native `gfx1151` Compiler Attestation

<p align="center">
  <img src="assets/charts/04_unified_memory_and_kernels.png" alt="NAPKIN 128 GB Unified Memory Footprint and Native gfx1151 Kernel Attestation" width="100%">
</p>

---

## Core Architecture Highlights

1. **Zero-Spill Native `gfx1151` Kernels and HIP Graphs (Zero `.hsaco` · `0 B/lane` Spill):** On the Qwen models, every decode shape (`B=1, 2, 4`) and execution stage (verify, `DFlash2 T=8` draft, `MTP k=3` draft, re-draft, Engram publication) replays from pre-captured static **HIP Graphs** inside the engine library (`napkin-engine.dll` / `libnapkin-engine.so`) with zero per-token host launch bubbles and **no external `.hsaco` code object**. All `735` Windows COFF / `715` Linux ELF Flash-Next kernels, `731` / `711` Qwen4 kernels, `165` Mistral 5 Nano kernels (including `7` Pixtral 30L WMMA kernels, `lm_head` triage and fusions, deduplicated `M=2..4` MoE verify, GPU stochastic sampling including `B=1` `T=8` exact rejection sampling, and WMMA block prefill), and `4` resident GPU kernels per model are verified at **`0 B/lane` register spill**, using non-temporal streaming loads, wave32 register reductions, `WMMA 16×16×16` Split-K, and `lm_head` vocabulary pruning (2-plane `WMMA` in `cabeca_triagem_m16.h`, 1-bit in `cabeca_triagem_m5.h`). Mistral 5 Nano launches its kernels directly and, at `M=1`, queues the next step before the host reads the current token.
2. **3-Tier Exact Speculative Decoding (`B=1` `DFlash2 T=8` + `Prompt Lookup` + `MTP k=3`):** Single-stream `B=1` cascades suffix-disambiguated **Prompt Lookup** (counter-aware for incrementing identifiers), a fused 5-layer **`DFlash2 T=8` (`γ=7`) block-diffusion drafter** (with 1-step opening probe and exponential backoff hysteresis so dense prose never slows down), and native **`MTP k=3`**, verified in one target pass — using 2-plane WMMA `lm_head` triage at `temperature = 0` (`δ = 0`) and an on-demand stochastic `T=8` HIP Graph (`q_k = delta` exact rejection sampling) when `temperature > 0` (including the `0.7` API default). Concurrent `B=2`/`B=4` run unified `M=4` (`k=3`) exact speculative verification (greedy or stochastic rejection sampling) across `J1..J4` HIP Graphs.
3. **Lossless `Delta-E8M0` SMEM Compression (`-2.88 GiB`, `δ = 0`), Shared Dynamic KV Pool (`--kv-pool`) & `--kv-cache fp8`:** Compresses all MoE `E8M0` scale banks in-place inside `napkin-resident` into `256`-scale super-blocks decoded uniformly per Wave32 straight through RDNA 3.5 scalar `SMEM` cache (`address_space(4)`), freeing **`2.88 GiB`** on Flash-Next with **bit-exact `δ = 0` parity**. Paired with zero-`.mkg1` in-memory shape synthesis across all models, ring-buffered QSA raw keys (`128` tokens), shared dynamic paged QSA KV pools (`--kv-pool 786432` for Flash-Next `4×262k` native / `4×512k --yarn`; `--kv-pool 2097152`+ for Qwen4 `4×512k` / `4×1M` native) with Radix zero-copy `page_id` sharing + idle local prefix eviction + backpressure queue (zero HTTP 400), opt-in OCP FP8 E4M3FN KV cache (`--kv-cache fp8`), and live DXCore / `sysfs` memory budgeting.
4. **Heterogeneous GPU + Optional XDNA 2 NPU Prefill & `2,048`-Token Radix Prefix Cache:** Overlaps `M8B` `2,048`-token GPU prefill tiles with optional **XDNA 2 NPU** Layer-0 dense projections on Windows (`prefill_NPU=entrada`, linked via `/DELAYLOAD:xrt_coreutil.dll` with automatic `GPU_declarada` fallback or `--no-npu`) and asynchronous CPU Engram gather (with lock-free inline fallback under desktop CPU load), slicing long prompts adaptively at `2,048`-token boundaries when concurrent decode is active.
5. **Cross-Platform Windows 11 & Linux Runtime, Native Vision Towers & Persistent Weight Resident:** `napkin-resident` keeps model weights pinned in GPU memory over a persistent control channel (Win32 named pipe on Windows; `AF_UNIX` + `flock` + `SO_PEERCRED` in `<pw_dir>/.napkin-run` on Linux) so the engine library or batch profile can switch without reloading weights from disk. Native `gfx1151` Qwen ViT and **Pixtral 30L WMMA** vision towers handle multimodal images/PDFs over shared pixel sections (Win32 / POSIX `/dev/shm`) with automatic prefix-image cache skip (`fonte=prefixo`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete subsystem layout and weight precision map (`Normal` vs `--fast`).

---

## Repository Layout

```text
NAPKIN/
├── assets/charts/         # Official dark-theme benchmark visualizations embedded above
├── benchmarks/            # Official 144-cell English suite (`run_benchmarks.py`), chart generator, Public-Domain corpus & JSON results
├── brand/                 # Project logo & visual assets
├── kernels/
│   ├── host_win/          # Cross-platform host runtime (Win32 & POSIX), resident weight server, batch/Radix/paged-KV/DFlash2/Mistral5/vision executors
│   ├── native/gfx1151/    # Native RDNA 3.5 (gfx1151) HIP kernels: MoE, Delta-E8M0 SMEM, DFlash2, FP8 KV, XDNA 2 NPU bridge, Qwen ViT, Mistral 5 & Pixtral 30L
│   ├── referencias/       # Upstream quantization helper headers (GGML common definitions)
│   └── <model-id>/        # Engine build (`napkin build`) and engine package (`napkin package`) of a model (not in Git)
├── napkin/
│   ├── cli.py             # CLI (`napkin doctor|config|pull|build|package|resident|serve`)
│   ├── plataforma.py      # OS abstraction layer (Windows Win32 / Linux POSIX sockets, /dev/shm, sysfs, processes)
│   ├── build.py           # Native engine build (`napkin build` on Windows & Linux ROCm; 2 binaries, zero `.hsaco`/`.mkg1`)
│   ├── pacote.py          # Engine package install and the engine config of `napkin serve --model`
│   ├── release.py         # GitHub Releases parts of the engine package (one per OS) and their download in `napkin pull`
│   ├── requisitos_linux.py # glibc, libstdc++, HIP and ROCm checks for the prebuilt Linux engine
│   ├── residente.py       # GPU weight resident: load, registry, background run and stop
│   ├── troca.py           # Live model/profile switch from the chat, run by `napkin serve` (catalog and steps)
│   ├── server/            # Engine adapter, Tekken v15 tokenizer, vision, model switch and Windows metrics for the HTTP server
│   └── converters/        # Zero-PyTorch streaming converters (Qwen4, Flash-Next Vision Tower & Mistral 5 Pixtral 30L)
├── models/catalog.json    # Supported Strix Halo model catalog (Qwen3.8-Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano)
├── models/engines/        # Versioned engine package templates (engine argv, slot profiles, artifacts with SHA-256)
├── installer/
│   ├── install.ps1        # Windows 11 venv + ROCm SDK installer
│   └── install.sh         # Linux / WSL2 venv + optional ROCm wheel installer
├── napkin.cmd             # Windows CLI wrapper (activates .venv)
├── napkin.sh              # Linux / WSL2 CLI wrapper (activates .venv)
├── claude-wrapper.ps1     # One-command PowerShell launcher connecting Claude Code to local NAPKIN
├── claude-wrapper.sh      # One-command Bash launcher connecting Claude Code to local NAPKIN on Linux/WSL
└── tests/                 # CPU-only unit tests for the engine adapter, batching, vision & model switch
```

---

## Requirements

### Windows 11 (Full GPU + Optional XDNA 2 NPU)

| Component | Requirement | Checked by `napkin doctor` |
| :--- | :--- | :---: |
| **APU** | AMD Ryzen AI Max+ 395 (`gfx1151` Radeon 8060S + optional XDNA 2 NPU), 128 GB unified memory | ✓ |
| **OS** | Windows 11 (build 22000+) | ✓ |
| **Memory split** | 64 GB assigned to the iGPU (Variable Graphics Memory / UMA frame buffer) | ✓ |
| **Page file** | ≥ 64 GB | ✓ |
| **Drivers** | AMD Adrenalin graphics driver `>= 32.0.32029.2010` · Optional AMD NPU driver `>= 32.0.20102.4480` (XRT, `xrt-smi.exe`; if absent, NAPKIN falls back cleanly to GPU prefill) | ✓ |
| **Disk** | ~123 GB (Flash-Next) · ~42 GB (Qwen4) · ~60 GB (Mistral 5 Nano); movable to another drive via `napkin config --weights-dir` | ✓ |
| **Power** (for the published numbers) | High performance plan · 85 W SPL/sPPT/fPPT · CPU boost off | ✓ (warning only) |
| **Python** | Python 3.12 (`winget install -e --id Python.Python.3.12`) | ✓ |

`installer\install.ps1` installs everything else: the Python packages, the HTTP server included, inside `.venv`, and ROCm 10.3 (`10.3.0rc1`, from the AMD release-candidate index) once per user in `%LOCALAPPDATA%\NAPKIN\rocm-<version>`, shared by every clone. `napkin pull` downloads the prebuilt engine and, when that engine was compiled with another ROCm version, installs that version next to the first. See [Which ROCm NAPKIN Uses](#which-rocm-napkin-uses). Building the engine from source is optional and has extra requirements, listed in [Building Native Binaries](#building-native-binaries).

### Native Linux / WSL2 (ROCm · Phase 1A GPU-Only)

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **OS / Kernel** | Linux (WSL2 with ROCm GPU passthrough validated end-to-end; bare-metal `amdgpu` uses the same POSIX/ROCm code paths, not yet benchmarked independently) | Uses POSIX `AF_UNIX` (`<pw_dir>/.napkin-run`, `chmod 0700/0600`, `SO_PEERCRED`), `/dev/shm` pixel sections, `sysfs` `amdgpu` + `/proc/meminfo`, and `dlopen`/`dlclose` |
| **ROCm** | **ROCm 10.3** on both bare-metal Linux and WSL2: `amdrocm-core-sdk10.3-gfx1151` in `/opt/rocm` (AMD release-candidate repository, `https://rc.repo.amd.com/rocm/core/packages/`), or the wheels of `install.sh --install-rocm-wheel`, installed once in `~/.local/share/napkin/rocm-<version>`. Do not use ROCm 10.2 on WSL2: it hangs with several kernels queued ([TheRock#10097](https://github.com/ROCm/TheRock/issues/10097)) | Runs the prebuilt `libnapkin-engine.so` and `napkin-resident`, and compiles them with `napkin build` (**`0 B/lane` spill audited across all `1,603` Linux ELF kernels**: `715+4` `qwen3.8-flash-next`, `711+4` `qwen4-35b-a3b`, and `165+4` `mistral-5-nano`; **`1,643` Windows COFF kernels**: `735+4`, `731+4`, `165+4`) |
| **System libraries** (prebuilt engine) | glibc 2.38+ and the libstdc++ of GCC 13.2+ (for example Ubuntu 24.04), OpenSSL 3 | Checked by `napkin pull`; on an older system, compile the engine with `napkin build` |
| **NPU / XRT** | Not required in Phase 1A | Automatically uses GPU prefill (`GPU_declarada`); XRT is never linked on Linux |
| **Python** | Python 3.12+ (`numpy`, `pillow`, `huggingface-hub`) | Zero PyTorch required |

```bash
# 1. Create .venv and install NAPKIN (add --install-rocm-wheel if /opt/rocm is not installed)
./installer/install.sh
./napkin.sh doctor

# 2. Download the weights and the prebuilt Linux engine (no compiler needed)
./napkin.sh pull qwen4-35b-a3b           # or qwen3.8-flash-next / mistral-5-nano; without an id, a menu

# 3. Start resident and server on Linux (GPU-only)
./napkin.sh resident --fast --model qwen4-35b-a3b
./napkin.sh serve --model qwen4-35b-a3b --no-npu

# Alternative to the prebuilt engine: compile it on this machine, after the pull
./napkin.sh build qwen4-35b-a3b
```

`napkin pull` picks the engine package of the operating system it runs on. When the release has no Linux binaries, or they cannot run on this machine (older glibc or libstdc++, another HIP library version), it says why, installs the rest of the package and points to `napkin build`.

> **WSL2 Note:** If `dados/config.json` points to a Windows drive (e.g. `G:\NAPKIN\weights`), NAPKIN automatically translates it to `/mnt/g/NAPKIN/weights` under WSL2. If you load large models or host Engram tables inside WSL2, raise `[wsl2] memory=96GB` in `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`.

### Which ROCm NAPKIN Uses

The default is the same on Windows and Linux: ROCm 10.3, the newest AMD release or release candidate (`VERSAO` in `napkin/rocm.py`). If `ROCM_PATH` is set, NAPKIN uses that folder. Otherwise it looks in these places, and a ROCm 10.3 in any of them comes before another version:

1. `/opt/rocm`, on Linux.
2. The ROCm wheels inside `.venv`, where earlier versions of the installer put them. They keep working.
3. The shared folder: `%LOCALAPPDATA%\NAPKIN\rocm-<version>` on Windows; `~/.local/share/napkin/rocm-<version>` on Linux, or `$XDG_DATA_HOME/napkin/rocm-<version>` if that variable is set.

On Windows an engine only runs with the ROCm series it was compiled with, so `napkin resident` skips the folders of another series, `ROCM_PATH` included. A folder of a version you no longer use can be deleted.

---

## Quickstart

```powershell
# 0. Get the code and check this machine (works before installing anything; fix every FAIL line)
git clone https://github.com/mavizao/napkin.git C:\NAPKIN
cd C:\NAPKIN
.\napkin doctor

# 1. Install the Python environment and, once per user, ROCm (checks the machine again first)
#    If PowerShell answers "running scripts is disabled on this system" (Windows PowerShell 5.1 ships with the
#    Restricted policy), allow local scripts once for your user with:
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\installer\install.ps1

# 2. Download the weights and the engine (zero-PyTorch streaming converter for Qwen4)
#    The engine package (engine build, NPU kernels, draft selection; 1.2 GB on Flash-Next, about 20 MB on Qwen4 and
#    4 MB on Mistral 5 Nano) comes from GitHub Releases into kernels\<model-id>, with every part checked by SHA-256. Weights already in
#    weights\<model-id> are not downloaded again.
.\napkin pull                         # menu: Enter = recommended (Qwen3.8-Flash-Next), a number = one model, a = all
.\napkin pull all                     # every model that fits, without the menu
.\napkin pull qwen4-35b-a3b           # one model by id (Qwen4 is streamed & converted in NumPy)

# 3. Load the weights on the GPU (they stay there in the background) and start the OpenAI/Anthropic HTTP server
# Shortest path: .\napkin serve alone asks which downloaded model to run and its mode, loads it, then asks the slots
# (only those that fit the free memory; Enter = 1) and the KV cache (respecting each model's kv_cache_padrao: Enter =
# bf16 on Qwen3.8/Qwen4; automatically selects native fp8 without prompting on Mistral 5 Nano), and starts the server
# with the largest context that fits (with a resident already running, it serves that model and asks only slots and KV).
# --slots, --context or --kv-cache skip their question. Without --model, resident also asks when several are downloaded.
.\napkin resident --fast --model qwen3.8-flash-next   # ~31–40 s; unload later with .\napkin resident --stop
.\napkin serve --model qwen3.8-flash-next             # http://127.0.0.1:8080; Ctrl+C stops the server, the weights stay loaded
.\napkin serve --model qwen3.8-flash-next --slots 2 --context 131072   # pick slots x context yourself
```

`serve --model` reads the mode (normal or `--fast`) from the running resident and builds the engine configuration in `dados\motor\`. `--slots` (default 4 on Qwen3.8/Qwen4, 1 on Mistral 5 Nano) and `--context` (tokens per slot; default: the largest that fits) choose among the combinations the engine programs offer; each one has its GPU memory and RAM measured in `models\engines\<model-id>.json`, and a combination that does not fit this machine's free memory is refused with the numbers.

`--kv-cache` chooses the format of the attention KV cache. `bf16` is the default on Qwen3.8-Flash-Next and Qwen4-35B-A3B: bit-exact, and the format behind every published Qwen number. `fp8` (OCP FP8 E4M3FN) is opt-in on Qwen3.8/Qwen4 (~50% less KV memory so `2×262k`, `4×131k`, and `4×262k` fit, validated `3/3 PASS` on 8k/32k/64k NIAH) and is the native default (and only supported KV format) on Mistral 5 Nano — selected automatically by both `napkin serve --model mistral-5-nano` and the interactive `napkin serve` wizard.

`--no-npu` forces pure GPU prefill (`GPU_declarada`) even when an XDNA 2 NPU is installed; on machines without XRT/NPU (or on Linux Phase 1A), NAPKIN automatically falls back to `GPU_declarada` with a notice on `stderr`.

```powershell
.\napkin serve --model qwen4-35b-a3b --slots 4 --context 262144 --kv-cache fp8
.\napkin serve --model qwen3.8-flash-next --no-npu
```

### Mistral 5 Nano Quickstart (Zero `.mkg1` · Pixtral 30L Vision)

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, ~58.9 GiB weights, native `FP8` KV cache, zero `.mkg1` programs, and 30-layer Pixtral WMMA vision) runs through the exact same `napkin` commands on both Windows 11 and Linux/WSL:

```powershell
# 1. Download official checkpoint (~58.9 GiB) + extract Pixtral 30L vision shard (vision\torre_visao.safetensors)
.\napkin pull mistral-5-nano

# 2. Optional: build native binaries instead of using the prebuilt ones (165 + 4 kernels, 0 B/lane spill, zero .hsaco / .mkg1)
.\napkin build mistral-5-nano

# 3. Load weights resident (--fast = 49.23 GiB DXCore, INT8 lm_head + Delta-E8M0) and start server (native fp8 KV)
.\napkin resident --fast --model mistral-5-nano
.\napkin serve --model mistral-5-nano

# 4. Optional: launch Claude Code against Mistral 5 Nano
.\claude-wrapper.ps1 -Model Mistral-5-Nano -ContextTokens 65536
```

### Custom Weights Directory (`napkin config`)

Weights can live on another drive (e.g. `G:\NAPKIN\weights`) without modifying tracked repository files or breaking `git pull`. NAPKIN reads `NAPKIN_WEIGHTS_DIR` first, then the git-ignored local file `dados/config.json` (`{"weights_dir": "..."}`), falling back to `<repo>/weights`:

```powershell
.\napkin config --weights-dir G:\NAPKIN\weights   # saves to dados/config.json (ignored by git)
.\napkin config --show                            # prints active weights directory and source
.\napkin config --reset                           # restores default <repo>/weights
```

The OpenAI and Anthropic APIs, the dashboard and the web chat come from the [`llm-http-server`](https://pypi.org/project/llm-http-server/) package, which the installer adds to `.venv` from PyPI.

For benchmarks and evaluation, `POST /v1/completions` takes a prompt without the chat template, as text or as a list of token ids, and returns up to 20 log probabilities per token (`logprobs`, Qwen models only; these requests decode without speculative decoding). `ignore_eos: true` always generates `max_tokens` tokens, and `cache_prompt: false` computes the whole prompt instead of reusing a cached prefix.

The server listens on `127.0.0.1`. To reach it from another machine, pass `--host 0.0.0.0 --allow-external --allowed-hosts <names or addresses clients use>` and a token, in the file of `--token-file` or in `NAPKIN_API_TOKEN`. The dashboard and the chat then ask for the token.

The model and profile selectors at the top of the web chat (`http://127.0.0.1:8080/chat`) switch live, without leaving the browser. They offer every downloaded model with its engine installed, in normal and fast mode, with the slots x context combinations measured in its template; for the loaded model, only the combinations that fit the free memory. After you confirm, the server stops, and `napkin serve`, still in the same console, unloads the weights and loads the new ones when the model or mode changes, builds the new engine configuration, and starts the server again with the session KV cache (automatically adapting to the destination template's `kv_cache_padrao` — e.g. `fp8` for `mistral-5-nano` — when the destination does not support the current format, while preserving your original session preference when switching back). The dialog shows each step. Loading another model takes about as long as `napkin resident`. The memory of a model that is not loaded is checked only after it loads; if the chosen combination does not fit, the switch fails with the numbers, and `napkin serve` loads the previous model and profile again. A generation in progress blocks the switch. The switch needs a server started by `napkin serve`.

### Updating

```powershell
.\napkin resident --stop   # the engine binaries cannot be replaced while the resident uses them
git pull
.\installer\install.ps1    # installs the Python packages and the ROCm the new version needs; safe to run again
.\napkin pull all          # installs the engine packages of the new release; weights are not downloaded again
```

On Linux / WSL2, use `./napkin.sh` and `./installer/install.sh`, with `--install-rocm-wheel` if you installed ROCm that way. If `napkin serve` says that the `llm-http-server` package is not installed, the installer was not run after `git pull`. [CHANGELOG.md](CHANGELOG.md) lists what changes in each version.

A clone made before the final 1.0 commit (December 20, 2026) answers `git pull` with "refusing to merge unrelated histories". Update it once with `git fetch origin` and `git reset --hard origin/main`; from then on `git pull` works.

### Using Claude Code with NAPKIN (`claude-wrapper.ps1` / `claude-wrapper.sh`)

NAPKIN natively implements the Anthropic Messages API (`POST /v1/messages` with streaming SSE, tool calls, system prompts, and shared Radix Prefix Cache across turns). Use [claude-wrapper.ps1](claude-wrapper.ps1) on Windows 11 or [claude-wrapper.sh](claude-wrapper.sh) on Linux/WSL to launch the official **Claude Code CLI** (`@anthropic-ai/claude-code`) directly against your local NAPKIN server without colliding with the `claude` binary name:

```powershell
# Windows 11 — Launch Claude Code on http://127.0.0.1:8080 (advertises 262k context: match with --slots 1 on Qwen3.8-Flash-Next)
.\claude-wrapper.ps1

# If running the default 4-slot BF16 serve profile (65,536 tokens/slot), match -ContextTokens so auto-compact fires on time:
.\claude-wrapper.ps1 -ContextTokens 65536

# Switch models (Qwen4-35B-A3B or Mistral-5-Nano) or pass any extra Claude Code CLI arguments
.\claude-wrapper.ps1 -Model Qwen4-35B-A3B
.\claude-wrapper.ps1 -Model Mistral-5-Nano -ContextTokens 65536
.\claude-wrapper.ps1 -p "Audit this repository and summarize the main modules."

# Opt in to explicit reasoning (<think> / [THINK]) tokens when needed
.\claude-wrapper.ps1 -Thinking
```

```bash
# Linux / WSL2 — Same flags via Bash wrapper
./claude-wrapper.sh
./claude-wrapper.sh --context-tokens 65536
./claude-wrapper.sh --model Qwen4-35B-A3B
./claude-wrapper.sh --model Mistral-5-Nano --context-tokens 65536
./claude-wrapper.sh --thinking -p "Audit this repository and summarize the main modules."
```

`claude-wrapper.ps1` (and its POSIX twin `claude-wrapper.sh`) parses only its own long options (`-Model`/`--model`, `-Url`/`--url`, `-ContextTokens`/`--context-tokens`, `-Thinking`/`--thinking`, `--`) without `[CmdletBinding()]` so every short Claude Code flag (`-p`, `-r`, `-c`, `-d`, `-v`) forwards untouched, clears OAuth/API credentials and cloud provider overrides (`CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY`, `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY`, `ANTHROPIC_CUSTOM_HEADERS`) only inside the launched process (restoring your previous PowerShell environment variables on exit), routes every Claude Code model tier (`ANTHROPIC_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, Haiku/Sonnet/Opus defaults, and `CLAUDE_CODE_SUBAGENT_MODEL`) to the local NAPKIN model, advertises `262,144` context tokens by default (`80%` auto-compact threshold — launch `napkin serve --model qwen3.8-flash-next --slots 1` for a full `262k` single-slot window, or pass `-ContextTokens 65536` when serving the default `4×65k` BF16 profile), disables non-essential cloud traffic, and defaults to **Non-thinking** (`MAX_THINKING_TOKENS=0`, `CLAUDE_CODE_DISABLE_THINKING=1`) for maximum speculative decoding throughput.

If you prefer configuring a PowerShell session manually:

```powershell
Remove-Item Env:CLAUDE_CODE_OAUTH_TOKEN, Env:CLAUDE_CODE_USE_BEDROCK, Env:CLAUDE_CODE_USE_VERTEX, Env:CLAUDE_CODE_USE_FOUNDRY, Env:ANTHROPIC_CUSTOM_HEADERS -ErrorAction SilentlyContinue
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8080"
$env:ANTHROPIC_AUTH_TOKEN = "napkin"
$env:ANTHROPIC_API_KEY = ""
$env:ANTHROPIC_MODEL = "Qwen3.8-Flash-Next"
$env:ANTHROPIC_SMALL_FAST_MODEL = "Qwen3.8-Flash-Next"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "Qwen3.8-Flash-Next"
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = "Qwen3.8-Flash-Next"
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = "Qwen3.8-Flash-Next"
$env:CLAUDE_CODE_SUBAGENT_MODEL = "Qwen3.8-Flash-Next"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "262144"
$env:CLAUDE_CODE_AUTO_COMPACT_WINDOW = "262144"
$env:CLAUDE_AUTOCOMPACT_PCT_OVERRIDE = "80"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
$env:ENABLE_CLAUDEAI_MCP_SERVERS = "0"
$env:CLAUDE_CODE_AUTO_MODE_SERVER = "0"
$env:MAX_THINKING_TOKENS = "0"
$env:CLAUDE_CODE_DISABLE_THINKING = "1"
claude --model Qwen3.8-Flash-Next
```

### Running the Official Benchmark Suite

`benchmarks/run_benchmarks.py` live execution currently targets the maintainer's 85 W campaign harness (`NAPKIN_BENCH_ROOT`, default `C:\mk395`, which checks for the pre-packaging binary name `residente_pesos.exe` and `mk395_motor.dll` used in the published 144-cell `Qwen3.8-Flash-Next` run). On any `napkin pull` / `napkin build` checkout, use `--render-only` to regenerate the core 144-cell `Qwen3.8-Flash-Next` + `Qwen4` report (Sections 1–12.2) into a separate file so `BENCHMARKS.md` (which also carries Sections 12.3–12.4 and header scope notes) is not overwritten, and `gerar_graficos.py` to regenerate the 4 charts on CPU from the recorded JSON:

```powershell
# Re-render the core 144-cell report (Sections 1–12.2) from the recorded JSON into a separate file (CPU-only):
python benchmarks\run_benchmarks.py --render-only `
  --output-json benchmarks\results_ryzen_ai_max_395_85w.json `
  --output-markdown benchmarks\BENCHMARKS_144.md

# Regenerate the 4 dark-theme performance charts in assets/charts/
python benchmarks\gerar_graficos.py

# Maintainer 85 W live suite (requires the C:\mk395 campaign harness with residente_pesos.exe):
python -u benchmarks\run_benchmarks.py --modes fast,normal --manage-http-8080 --restore-production `
  --output-json benchmarks\results_ryzen_ai_max_395_85w.json `
  --output-markdown benchmarks\BENCHMARKS_144.md
```

### Building Your Own Engine

The prebuilt engine from `napkin pull` is all you need to run NAPKIN. To compile the engine yourself, keep this order:

```powershell
.\napkin pull qwen3.8-flash-next                     # 1. weights and the engine package (programs, NPU kernels, draft selection, DFlash2)
.\napkin build qwen3.8-flash-next                    # 2. replaces the two engine binaries in kernels\<model-id> with your build
.\napkin resident --fast --model qwen3.8-flash-next  # 3. loads the weights with your build
```

A later `napkin pull` keeps your build: when `kernels\<model-id>\build-receipt.tsv` comes from `napkin build` in this folder and its SHA-256 match the binaries, it only installs missing package files and says so. To go back to the prebuilt engine, delete `kernels\<model-id>\build-receipt.tsv` and run `napkin pull` again.

What you can rebuild from this repository, and what comes only from the release:

| Part of the engine | From this repository | How |
| :--- | :---: | :--- |
| `napkin-engine.dll` + `napkin-resident.exe` (Windows) · `libnapkin-engine.so` + `napkin-resident` (Linux) — zero `.hsaco`, zero `.mkg1` | ✓ | `napkin build` ([Building Native Binaries](#building-native-binaries)) |
| NPU kernels (`npu\`), draft selection (`draft-selection\`), DFlash2 drafter (`dflash2\`) — Qwen3.8/Qwen4 only (`mistral-5-nano` needs none) | — | only from the engine package of `napkin pull` |

### Building Native Binaries

NAPKIN compiles **2 native binaries per model** with **zero `.hsaco` and zero `.mkg1` files**:
- **Windows:** `napkin build` compiles `napkin-engine.dll` and `napkin-resident.exe` natively (no WSL) using `clang.exe` and `lld-link.exe` from ROCm. The installer leaves out the ROCm development files, which only the build needs: the first `napkin build` asks before installing them in the shared ROCm folder (`--yes` installs without asking) and unpacks them (~2 GB). `xrt_coreutil.dll` is linked via `/DELAYLOAD:xrt_coreutil.dll` so the same binaries run with or without an NPU driver.
- **Linux:** `napkin build` compiles `libnapkin-engine.so` and `napkin-resident` using system ROCm (`hipcc` / `clang++`) targeting `gfx1151`, with no MSVC or XRT dependency. Without any ROCm on the machine, it asks before installing the wheels in the shared folder.

Additional Windows build-from-source requirements:

| Requirement | How to get it | Found through |
| :--- | :--- | :--- |
| MSVC Build Tools + Windows SDK (`dxcore.lib`, `Gdi32.Lib`, `bcrypt.lib`, `delayimp.lib`) | `winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` | `INCLUDE`/`LIB` variables, or `vswhere` and the Windows Kits registry key |
| XRT SDK (`include\xrt`, `lib\xrt_coreutil.lib`; Windows NPU build only) | XRT SDK for Windows in `C:\Xilinx\XRT` | `XILINX_XRT`, or `C:\Xilinx\XRT` |

`napkin doctor` shows which of them is missing.

```powershell
# Print the compiler commands without compiling
.\napkin build qwen3.8-flash-next --dry-run

# Build napkin-engine.dll and napkin-resident.exe (or libnapkin-engine.so and napkin-resident on Linux)
# into kernels\<model-id> (with build-receipt.tsv: tool versions, commands and SHA-256; logs in build-logs\)
.\napkin build qwen3.8-flash-next
.\napkin build qwen4-35b-a3b
.\napkin build mistral-5-nano
```

The same sources give the same binaries in any clone folder, as long as the tools are the same: the ROCm version (and, on Linux, its folder, which is recorded in the binaries) and, on Windows, MSVC and the Windows SDK. To compare your build with the release, match the SHA-256 lines of `kernels\<model-id>\build-receipt.tsv` with `release` → `binarios` in `models\engines\<model-id>.json`.

### Running CPU-Only Tests

```bash
PYTHONPATH=. pytest -q tests/
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Model weights keep their original upstream licenses.
