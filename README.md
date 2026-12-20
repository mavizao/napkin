<p align="center">
  <img src="brand/napkin-logo.png" alt="NAPKIN — NPU + APU Persistent Kernel INference" width="320">
</p>

<h3 align="center">NPU + APU Persistent Kernel INference for AMD Ryzen AI Max (Strix Halo, <code>gfx1151</code> + XDNA 2)</h3>

<p align="center">
  <strong>v1.0 · Custom Native <code>gfx1151</code> HIP Kernels (<code>0 B/lane</code> Spill) · XDNA 2 NPU Prefill · Lossless <code>Delta-E8M0</code> · <code>DFlash2 T=8</code> · Native Vision Tower · OpenAI &amp; Anthropic API</strong><br>
  <em>Single-Machine Windows 11 Engine · Zero PyTorch · Zero llama.cpp / vLLM Wrappers · ~50 GiB RAM Left Free on 128 GB Systems</em>
</p>

---

## Overview

**NAPKIN** is a standalone, ground-up LLM inference engine engineered from scratch for **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151` 40-CU RDNA 3.5 iGPU + XDNA 2 NPU + 128 GB unified LPDDR5X-8000)** on **Windows 11**.

Rather than wrapping a generic serving framework or requiring Linux with `amd_iommu=off`, NAPKIN coordinates the **40 RDNA 3.5 CUs**, the **on-die XDNA 2 NPU** (via XRT), and **128 GB unified memory** through **1,432 hand-tuned native HIP kernels** (`0 B/lane` register spill across both model profiles) captured into **static HIP Graphs per batch shape**, paired with lossless `Delta-E8M0` SMEM weight scale compression, a 3-tier exact speculative decoding stack, `2,048`-token Radix KV prefix reuse, Engram/PLE host-RAM n-gram tables, and a native GPU vision tower:

- **Peak Decode Over `140 tok/s` (`B=1`) & `235 tok/s` (`B=4`) at Just `85 W`:** On **`Qwen3.8-Flash-Next`** (~63 GiB resident GPU weights, 48L, 512E Top-10, 262k context, Vision active) capped at **85 W** on Windows 11, NAPKIN peaks at **`140.6 tok/s` single-stream (`B=1`)** (`96–107.3 tok/s` sustained avg on code/editing/structured workloads; `45–47 tok/s` dense prose) and **`235.6 tok/s` concurrent (`B=4`)** (`165–180.6 tok/s` sustained aggregate), driven by **`DFlash2 T=8` (`γ=7`) + suffix-disambiguated `Prompt Lookup` + `MTP k=3`**.
- **100% Cold Prefill up to `1,489 tok/s` (Flash-Next) & `3,009 tok/s` (Qwen4-35B) on Windows 11:** Enforced `cached_tokens = 0` prefill hits **`1,417–1,479 tok/s` avg / `1,489 tok/s` peak** at `8k` — holding **`1,286–1,354 tok/s` avg / `1,453 tok/s` peak** even at **`32,768` cold tokens** — and reaches **`3,009 tok/s` (`4k`) / `2,731 tok/s` (`8k`)** on **`Qwen4-35B-A3B`**, powered by chunked `M8B` GPU tiles overlapped with **XDNA 2 NPU** Layer-0 dense prefill.
- **Official AMD Quark `MXFP4` + Lossless `Delta-E8M0` Compression (`~50 GiB` RAM Free on 128 GB):** Normal mode (`INT8` dense) is **token-exact (`δ = 0`)** to reference precision with zero lossy shortcuts. Custom lossless `Delta-E8M0` scale compression decoded directly in RDNA 3.5 scalar `SMEM` cache saves **`2.88 GiB` VRAM** (`δ = 0` bit-exact) plus **`250–866 MiB`** from inactive `.mkg1` scratch recycling, bringing total live `DXCore` footprint to **`76.18–76.99 GiB`** (`--fast`) / **`77.69–78.78 GiB`** (`Normal`) — leaving **`~50 GiB` free** to daily-drive Windows 11, Chrome, Office, IDEs, and **Claude Code** on the same machine. Opt-in `--fast` (`MK395_GDN_MXFP4=6`) never alters a single MoE expert, `lm_head`, or GDN gate — only dense `GDN/QSA/MTP` projections move to `MXFP4 W4A16`.
- **100% Open Source & Drop-In Claude Code Ready (`claude.ps1`):** Built-in OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages` with streaming SSE, tool calls, and shared Radix KV prefix cache) server on `:8080`, live dashboard & multimodal web chat UI, and a one-command [`claude.ps1`](claude.ps1) wrapper for the official **Claude Code CLI**.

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

1. **Zero-Spill Native `gfx1151` HIP Graphs (`1,432` Kernels · `0 B/lane` Spill):** Every decode shape (`B=1, 2, 4`) and execution stage (verify, `DFlash2 T=8` draft, `MTP k=3` draft, re-draft, Engram publication) replays from pre-captured static **HIP Graphs** driven by `.mkg1` programs with zero per-token Python/host launch bubbles. All `716` Flash-Next kernels, `712` Qwen4 kernels, and `4` resident GPU kernels are verified at **`0 B/lane` register spill**, using non-temporal streaming loads, wave32 register reductions, `WMMA 16×16×16` Split-K, and 2-plane `WMMA` `lm_head` vocabulary pruning (`cabeca_triagem_m16.h`).
2. **3-Tier Exact Speculative Decoding (`B=1` `DFlash2 T=8` + `Prompt Lookup` + `MTP k=3`):** Single-stream `B=1` cascades suffix-disambiguated **Prompt Lookup** (counter-aware for incrementing identifiers), a fused 5-layer **`DFlash2 T=8` (`γ=7`) block-diffusion drafter** (with 1-step opening probe and exponential backoff hysteresis so dense prose never slows down), and native **`MTP k=3`**, verified in one target pass. Concurrent `B=2` and `B=4` run sub-batch `MTP k=3` across `J1..J4` HIP Graphs.
3. **Lossless `Delta-E8M0` SMEM Scale Compression (`-2.88 GiB`, `δ = 0`) & Scratch Recycling:** Compresses all 144 MoE `E8M0` scale banks in-place inside `residente_pesos.exe` into `256`-scale super-blocks decoded uniformly per Wave32 straight through RDNA 3.5 scalar `SMEM` cache (`address_space(4)`), freeing **`2.88 GiB`** of physical unified memory with **bit-exact `δ = 0` parity**. Paired with inactive `.mkg1` scratch recycling (`scratchTempInativo`, saving **`250–866 MiB`**) and an Engram GPU hot tier (`10.5M–16M` rows) backed by host-RAM `FP8 E4M3FN` n-gram tables.
4. **Heterogeneous XDNA 2 NPU + GPU Chunked Prefill & `2,048`-Token Radix Prefix Cache:** Overlaps `M8B` `2,048`-token GPU prefill tiles with **XDNA 2 NPU** Layer-0 dense projections (`prefill_NPU=entrada`) and asynchronous CPU Engram gather, slicing long prompts adaptively at `2,048`-token boundaries when concurrent decode is active and persisting Radix KV checkpoints at every `2,048`-token boundary.
5. **Drop-In Production Server, Native Vision Tower & Persistent Weight Resident:** `residente_pesos.exe` keeps model weights pinned in GPU memory over a persistent Win32 control pipe so the engine DLL or batch profile (`1×262k`, `2×131k`, `4×65k`) can switch without reloading `63+ GiB` from disk. Native `gfx1151` ViT kernels (`torre_visao_hip.h`) handle multimodal images/PDFs over Win32 shared pixel sections with automatic prefix-image cache skip (`fonte=prefixo`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete subsystem layout and weight precision map (`Normal` vs `--fast`).

---

## Repository Layout

```text
NAPKIN/
├── assets/charts/         # Official dark-theme benchmark visualizations embedded above
├── benchmarks/            # Official 144-cell English suite (`run_benchmarks.py`), chart generator, Public-Domain corpus & JSON results
├── brand/                 # Project logo & visual assets
├── kernels/
│   ├── host_win/          # Windows host runtime, resident weight server, batch/Radix/DFlash2/vision executors
│   ├── native/gfx1151/    # Native RDNA 3.5 (gfx1151) HIP kernels, Delta-E8M0 SMEM, DFlash2, XDNA 2 NPU E3 bridge, vision tower
│   ├── referencias/       # Upstream quantization helper headers (GGML common definitions)
│   └── <model-id>/        # Engine build (`napkin build`) and engine package (`napkin package`) of a model (not in Git)
├── napkin/
│   ├── cli.py             # CLI (`napkin doctor|pull|build|programs|package|resident|serve`)
│   ├── build.py           # Native Windows engine build (`napkin build`, no WSL)
│   ├── programas.py       # CPU generation of the engine programs (`napkin programs`), checked against the template
│   ├── programas/gerador/ # Static program generator (task graph, per-layer emitters, batch juxtaposition)
│   ├── pacote.py          # Engine package install and the engine config of `napkin serve --model`
│   ├── release.py         # GitHub Releases parts of the engine package and their download in `napkin pull`
│   ├── residente.py       # GPU weight resident: load, registry, background run and stop
│   ├── troca.py           # Live model/profile switch from the chat, run by `napkin serve` (catalog and steps)
│   ├── server/            # OpenAI + Anthropic HTTP server, live dashboard & chat UI, vision & metrics
│   └── converters/        # Zero-PyTorch streaming converters (Qwen4 & Flash-Next Vision Tower)
├── models/catalog.json    # Supported Strix Halo model catalog (AMD Quark MXFP4)
├── models/engines/        # Versioned engine package templates (engine argv, slot profiles, artifacts with SHA-256)
├── installer/install.ps1  # Windows 11 venv + ROCm SDK installer
├── claude.ps1             # One-command PowerShell launcher connecting Claude Code to local NAPKIN
└── tests/                 # CPU-only unit tests for HTTP server, API translators, batching & vision
```

---

## Requirements

| Component | Requirement | Checked by `napkin doctor` |
| :--- | :--- | :---: |
| **APU** | AMD Ryzen AI Max+ 395 (`gfx1151` Radeon 8060S + XDNA 2 NPU), 128 GB unified memory | ✓ |
| **OS** | Windows 11 (build 22000+) | ✓ |
| **Memory split** | 64 GB assigned to the iGPU (Variable Graphics Memory / UMA frame buffer) | ✓ |
| **Page file** | ≥ 64 GB | ✓ |
| **Drivers** | AMD Adrenalin graphics driver `>= 32.0.32029.2010` · AMD NPU driver `>= 32.0.20102.4480` (XRT, `xrt-smi.exe`) | ✓ |
| **Disk** | ~123 GB free for Qwen3.8-Flash-Next weights | ✓ |
| **Power** (for the published numbers) | High performance plan · 85 W SPL/sPPT/fPPT · CPU boost off | ✓ (warning only) |
| **Python** | Python 3.12 (`winget install -e --id Python.Python.3.12`) | ✓ |

`installer\install.ps1` installs everything else (Python packages and the ROCm SDK for Windows) inside `.venv`, and `napkin pull` downloads the prebuilt engine. Building the engine from source is optional and has extra requirements, listed in [Building Native Binaries](#building-native-binaries).

---

## Quickstart

```powershell
# 0. Get the code and check this machine (works before installing anything; fix every FAIL line)
git clone https://github.com/mavizao/napkin.git C:\NAPKIN
cd C:\NAPKIN
.\napkin doctor

# 1. Install Python environment and ROCm SDK (checks the machine again first)
#    If PowerShell answers "running scripts is disabled on this system" (Windows PowerShell 5.1 ships with the
#    Restricted policy), allow local scripts once for your user with:
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\installer\install.ps1

# 2. Download the weights and the engine (zero-PyTorch streaming converter for Qwen4)
#    The engine package (engine build, engine programs, NPU kernels, draft selection; 1.2-2.6 GB per model) comes
#    from GitHub Releases into kernels\<model-id>, with every part checked by SHA-256. Weights already in
#    weights\<model-id> are not downloaded again.
.\napkin pull                         # menu: Enter = recommended (Qwen3.8-Flash-Next), a number = one model, a = all
.\napkin pull all                     # every model that fits, without the menu
.\napkin pull qwen4-35b-a3b           # one model by id (Qwen4 is streamed & converted in NumPy)

# 3. Load the weights on the GPU (they stay there in the background) and start the OpenAI/Anthropic HTTP server
# Shortest path: .\napkin serve alone asks which downloaded model to run and its mode, loads it, then asks the slots
# (only those that fit the free memory; Enter = 1) and the KV cache (Enter = bf16), and starts the server with the
# largest context that fits (with a resident already running, it serves that model and asks only slots and KV cache).
# --slots, --context or --kv-cache skip their question. Without --model, resident also asks when several are downloaded.
.\napkin resident --fast --model qwen3.8-flash-next   # ~40 s; unload later with .\napkin resident --stop
.\napkin serve --model qwen3.8-flash-next             # http://127.0.0.1:8080; Ctrl+C stops the server, the weights stay loaded
.\napkin serve --model qwen3.8-flash-next --slots 2 --context 131072   # pick slots x context yourself
```

`serve --model` reads the mode (normal or `--fast`) from the running resident and builds the engine configuration in `dados\motor\`. `--slots` (default 4) and `--context` (tokens per slot; default: the largest that fits) choose among the combinations the engine programs offer; each one has its GPU memory and RAM measured in `models\engines\<model-id>.json`, and a combination that does not fit this machine's free memory is refused with the numbers.

`--kv-cache` chooses the format of the attention KV cache. `bf16` is the default: bit-exact, and the format behind every published number. `fp8` (OCP FP8 E4M3FN) is opt-in and uses about 50% less KV memory, so a larger context or more slots fit; its speed has not been measured.

```powershell
.\napkin serve --model qwen4-35b-a3b --slots 4 --context 262144 --kv-cache fp8
```

The model and profile selectors at the top of the web chat (`http://127.0.0.1:8080/chat`) switch live, without leaving the browser. They offer every downloaded model with its engine installed, in normal and fast mode, with the slots x context combinations measured in its template; for the loaded model, only the combinations that fit the free memory. After you confirm, the server stops, and `napkin serve`, still in the same console, unloads the weights and loads the new ones when the model or mode changes, builds the new engine configuration, and starts the server again with the same KV cache. The dialog shows each step. Loading another model takes about as long as `napkin resident`. The memory of a model that is not loaded is checked only after it loads; if the chosen combination does not fit, the switch fails with the numbers, and `napkin serve` loads the previous model and profile again. A generation in progress blocks the switch. The switch needs a server started by `napkin serve`.

### Updating

```powershell
.\napkin resident --stop   # the engine binaries cannot be replaced while the resident uses them
git pull
.\napkin pull all          # installs the engine packages of the new release; weights are not downloaded again
```

A clone made before the final 1.0 commit (December 20, 2026) answers `git pull` with "refusing to merge unrelated histories". Update it once with `git fetch origin` and `git reset --hard origin/main`; from then on `git pull` works.

### Using Claude Code with NAPKIN (`claude.ps1`)

NAPKIN natively implements the Anthropic Messages API (`POST /v1/messages` with streaming SSE, tool calls, system prompts, and shared Radix Prefix Cache across turns). Use [claude.ps1](claude.ps1) on Windows 11 to launch the official **Claude Code CLI** (`@anthropic-ai/claude-code`) directly against your local NAPKIN server:

```powershell
# Launch Claude Code on http://127.0.0.1:8080 (Qwen3.8-Flash-Next, 262k context, Non-thinking default)
.\claude.ps1

# Switch to Qwen4-35B-A3B or pass any extra Claude Code CLI arguments
.\claude.ps1 -Model Qwen4-35B-A3B
.\claude.ps1 -p "Audit this repository and summarize the main modules."

# Opt in to explicit reasoning (<think>) tokens when needed
.\claude.ps1 -Thinking
```

`claude.ps1` parses only its own long options (`-Model`, `-Url`, `-ContextTokens`, `-Thinking`, `--`) without `[CmdletBinding()]` so every short Claude Code flag (`-p`, `-r`, `-c`, `-d`, `-v`) forwards untouched, clears OAuth/API credentials and cloud provider overrides (`CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY`, `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY`, `ANTHROPIC_CUSTOM_HEADERS`) only inside the launched process (restoring your previous PowerShell environment variables on exit), routes every Claude Code model tier (`ANTHROPIC_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, Haiku/Sonnet/Opus defaults, and `CLAUDE_CODE_SUBAGENT_MODEL`) to the local NAPKIN model, advertises `262,144` context tokens (`80%` auto-compact threshold), disables non-essential cloud traffic, and defaults to **Non-thinking** (`MAX_THINKING_TOKENS=0`, `CLAUDE_CODE_DISABLE_THINKING=1`) for maximum speculative decoding throughput.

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

```powershell
python -u benchmarks\run_benchmarks.py --modes fast,normal --manage-http-8080 --restore-production `
  --output-json benchmarks\results_ryzen_ai_max_395_85w.json `
  --output-markdown BENCHMARKS.md

# Regenerate the 4 dark-theme performance charts in assets/charts/
python benchmarks\gerar_graficos.py
```

### Building Your Own Engine

The prebuilt engine from `napkin pull` is all you need to run NAPKIN. To compile the engine yourself, keep this order:

```powershell
.\napkin pull qwen3.8-flash-next                     # 1. weights and the engine package (programs, NPU kernels, draft selection, DFlash2)
.\napkin build qwen3.8-flash-next                    # 2. replaces the three engine binaries in kernels\<model-id> with your build
.\napkin resident --fast --model qwen3.8-flash-next  # 3. loads the weights with your build
```

A later `napkin pull` keeps your build: when `kernels\<model-id>\build-receipt.tsv` comes from `napkin build` in this folder and its SHA-256 match the binaries, it only installs missing package files and says so. To go back to the prebuilt engine, delete `kernels\<model-id>\build-receipt.tsv` and run `napkin pull` again.

What you can rebuild from this repository, and what comes only from the release:

| Part of the engine | From this repository | How |
| :--- | :---: | :--- |
| `napkin.hsaco`, `napkin-engine.dll`, `napkin-resident.exe` | ✓ | `napkin build` ([Building Native Binaries](#building-native-binaries)) |
| Engine programs (`programs\b1-<context>`, `programs\batch-<context>`) | ✓ | `napkin programs` ([Generating the Engine Programs](#generating-the-engine-programs)) |
| NPU kernels (`npu\`), draft selection (`draft-selection\`), DFlash2 drafter (`dflash2\`) | — | only from the engine package of `napkin pull` |

### Building Native Binaries

`napkin build` compiles natively on Windows (no WSL): the GPU code object with `hipcc.exe` and `clang-offload-bundler.exe`, the engine DLL and the resident with `clang.exe` and `lld-link.exe`, all from the ROCm SDK that `installer\install.ps1` puts in `.venv` (the first build unpacks its development tools, ~2 GB). It also needs:

| Requirement | How to get it | Found through |
| :--- | :--- | :--- |
| MSVC Build Tools + Windows SDK (`dxcore.lib`, `Gdi32.Lib`, `bcrypt.lib`) | `winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` | `INCLUDE`/`LIB` variables, or `vswhere` and the Windows Kits registry key |
| XRT SDK (`include\xrt`, `lib\xrt_coreutil.lib`; the NPU driver ships only the DLL) | XRT SDK for Windows in `C:\Xilinx\XRT` | `XILINX_XRT`, or `C:\Xilinx\XRT` |

`napkin doctor` shows which of them is missing.

```powershell
# Print the compiler commands without compiling
.\napkin build qwen3.8-flash-next --dry-run

# Build napkin.hsaco, napkin-engine.dll and napkin-resident.exe into kernels\<model-id>
# (with build-receipt.tsv: tool versions, commands and SHA-256; logs in build-logs\)
.\napkin build qwen3.8-flash-next
.\napkin build qwen4-35b-a3b
```

### Generating the Engine Programs

The engine programs in the engine package (`programs\b1-<context>` for one slot and `programs\batch-<context>` for 2, 3 and 4 slots) are generated on the CPU from the generator in `napkin\programas\gerador`, which reads the model dimensions from the same `kernels\native\gfx1151` headers the build compiles. No GPU is used, and no Python package beyond the standard library is needed. Every generated file is checked against the SHA-256 recorded in `models\engines\<model-id>.json`.

```powershell
# One-slot programs of a context (40 files, a few minutes)
.\napkin programs qwen3.8-flash-next --context 262144 --output C:\temp\programs-flash

# One-slot and batch programs (adds 39 files; reuses programs\b1-<context> if it is already in --output)
.\napkin programs qwen3.8-flash-next --context 131072 --batch --output C:\temp\programs-flash
```

The output folder has the `programs\` layout that `napkin package --source` reads.

### Running CPU-Only Tests

```bash
PYTHONPATH=. pytest -q tests/
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Model weights keep their original upstream licenses.
