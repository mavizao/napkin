# NAPKIN v1.0 — Strix Halo (`gfx1151` + XDNA 2 NPU) Architecture Reference

> Engineering reference for **AMD Ryzen AI Max+ 395** (`gfx1151` RDNA 3.5, 40 CUs, XDNA 2 NPU, 128 GB unified LPDDR5X @ ~192–212 GB/s effective at 85 W, Windows 11).

---

## 1. Design Philosophy

NAPKIN targets the physical constraints of a single **Strix Halo** APU on Windows 11:
1. **Memory-Bandwidth Bound Decode & Zero Register Spill:** At 85 W package power, LPDDR5X bandwidth (~192–212 GB/s effective) dominates decode latency. MoE experts run in native **AMD Quark MXFP4 (`E2M1 + E8M0`, block 32)** with **lossless `Delta-E8M0` SMEM scale compression (`-2.88 GiB` VRAM, `δ = 0` bit-exact)**, while dense layers run in per-channel **INT8 (`W8A16`)** in Normal mode or opt-in **MXFP4 `W4A16`** (`MK395_GDN_MXFP4=6` on Flash-Next / `3` on Qwen4) in `--fast` mode. Every compiled kernel across both model profiles (`716` Flash-Next / `712` Qwen4) is audited at **`0 B/lane` register spill**.
2. **Zero-Overhead Graph Replay:** Every batch shape (`B=1, 2, 4`) and decode phase (verify, `DFlash2 T=8` block-diffusion draft, `MTP k=3` draft, re-draft, Engram publication) is captured into static **HIP Graphs** driven by pre-emitted `.mkg1` programs, eliminating host dispatch bubbles. Inactive persistent `.mkg1` scratch buffers are recycled (`scratchTempInativo`, saving `250–866 MiB` across `B=1..4`).
3. **3-Tier Exact Speculative Decoding:** Single-stream `B=1` coordinates **suffix-disambiguated `Prompt Lookup`**, the 5-layer **`DFlash2 T=8` (`γ=7`) block-diffusion drafter** (with 1-step opening probe and exponential cooldown hysteresis), and **`MTP k=3`**, verified in a single target pass via `WMMA` + 2-plane `lm_head` pruning (`cabeca_triagem_m16.h`). Concurrent `B=2` and `B=4` run sub-batch `MTP k=3` across `J1..J4` HIP Graphs.
4. **Heterogeneous GPU + NPU + CPU Execution:**
   - **GPU (`gfx1151`):** Large-block prefill (`M8B`, `2,048`-token macro-tiles with adaptive `2,048`-token slicing under concurrent decode and Radix KV prefix checkpoints at every `2,048`-token boundary), full decode graphs, sparse QSA attention, MoE, GDN, and native multimodal Vision Tower.
   - **NPU (`XDNA 2` via XRT):** Layer-0 GDN input dense projection (`prefill_NPU=entrada`, with multi-layer E3 routing support) running concurrently with GPU prefill tiles.
   - **CPU / Host RAM:** Engram / PLE n-gram table (`FP8 E4M3FN`) lookup overlapped asynchronously ahead of GPU layers (`prefill_CPU_modo=antecipado`) plus an in-VRAM hot tier (`10.5M–16M` rows).

---

## 2. Core Subsystems

| Subsystem | Location | Role |
| :--- | :--- | :--- |
| **Weight Resident** | `kernels/host_win/residente_pesos.hip` | Loads safetensors once into unified GPU memory, requantizes dense BF16 -> INT8/MXFP4 at load time, applies in-place lossless `Delta-E8M0` MoE scale compression (`-2.88 GiB` VRAM, freeing raw E8M0 buffers), and exposes a persistent Win32 control pipe so the engine DLL can swap or restart without reloading weights. |
| **Engine DLL** | `kernels/host_win/mk395_motor_hip.hip` | Executes batched decode (`servir_lote_justaposto.h`), chunked prefill (`executor_prefill_grande_hip.h`), `2,048`-token Radix prefix reuse (`radix_prefixo_hip.h`), `DFlash2 T=8` + `Prompt Lookup` + `MTP k=3` speculative verification (`executor_dflash2_hip.h`, `lookup_draft.h`, `executor_verify_adaptativo_hip.h`, `executor_verify_m16_hip.h`), and Vision Tower inference (`torre_visao_hip.h`). |
| **Native `gfx1151` Kernels** | `kernels/native/gfx1151/` | Hand-tuned Wave32 RDNA 3.5 kernels for MoE (`f3_moe`, `f4_moe_grande`), `Delta-E8M0` SMEM decoding (`mxfp4_delta_e8m0.h`), `DFlash2` (`dflash2/`), dense prefill (`prefill_denso/`, `prefill_grande/`), sparse QSA/GDN (`prefill_recorrencias/`, `lote_real_m16/`), and 2-plane `WMMA` `lm_head` pruning (`cabeca_triagem_m16.h`). |
| **Persistent Code Object** | `kernels/native/gfx1151/persistente.hip` | Standalone `persistente.hsaco` handling short prompt tails (`< 16` tokens) and single-token transitions. |
| **NPU E3 Bridge** | `kernels/native/gfx1151/npu_e3*/` | XRT session management and persistent NPU worker thread executing pre-compiled `.xclbin` + `.bin` kernels for Layer-0 dense prefill. |
| **Vision Tower** | `kernels/native/gfx1151/visao/`, `kernels/host_win/torre_visao*.h` | Native `gfx1151` ViT kernels reading images via Win32 shared pixel sections (`secao_pixels_win32.h`), skipping already-cached prefix images (`fonte=prefixo`). |
| **HTTP Server & UI** | `napkin/server/` | `ThreadingHTTPServer` exposing OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), SSE streaming, live model/profile switching, dashboard, and web chat. |
| **CLI, Benchmarks & Converters** | `napkin/`, `benchmarks/`, `claude.ps1` | `napkin` CLI (`doctor`, `pull`, `package`, `resident`, `serve`), pure-NumPy streaming converters (`conversor_qwen4.py`, `conversor_torre_visao.py`), official 144-cell benchmark runner (`run_benchmarks.py`), and the Claude Code PowerShell launcher (`claude.ps1`). |

---

## 3. Weight Precision Layout (Normal vs `--fast`)

Both modes read the exact same AMD Quark safetensors checkpoint on disk; conversion and lossless `Delta-E8M0` compression occur during `residente_pesos.exe` load:

- **MoE experts (`gate_up`, `down`, shared):** Official AMD Quark `MXFP4` (`E2M1 + E8M0`, block 32) with lossless `Delta-E8M0` SMEM scale compression (`-2.88 GiB` VRAM, `δ = 0` bit-exact) in both modes. Zero MoE experts are modified in `--fast`.
- **Engram / PLE n-gram table:** `FP8 E4M3FN` in host RAM + in-VRAM hot tier (`10.5M–16M` rows) in both modes.
- **Layer-0 GDN `in_proj`:** `INT8` per-channel in both modes (preserves XDNA 2 NPU prefill path).
- **GDN `in_proj` (`L1..N-1`) & `out_proj` (all GDN layers):** `INT8` (Normal) · `MXFP4 W4A16` on Flash-Next (`gdn_mxfp4=6`, keeping GDN `b|a` gates in `INT8`), while Qwen4 (`gdn_mxfp4=3`) converts only GDN `out_proj` and keeps `in_proj` in `INT8`.
- **QSA & MTP dense projections (`fc_embedding`, `fc_hidden`):** `INT8` per-channel (Normal) · `MXFP4 W4A16` on Flash-Next `--fast` (`gdn_mxfp4=6`), keeping `mtp.moe.*` in `INT8`.
- **Hyper-Connections, `embed_tokens`, `lm_head`, MTP head:** `INT8` per-channel in both modes.
- **Norms, RoPE, `conv1d`, GDN gates, router:** `FP32`.
