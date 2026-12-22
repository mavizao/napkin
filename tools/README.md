# NAPKIN Auxiliary Artifact Reconstruction Tools

This directory contains the standalone offline source scripts used to reconstruct the optional auxiliary release artifacts packaged by `napkin pull` for AMD Ryzen AI Max+ 395 (`gfx1151` + XDNA 2):

1. **[`npu_e3/`](npu_e3/)** — AMD XDNA 2 NPU Layer-0 dense prefill `.xclbin` & instruction generators (IRON / MLIR-AIE + AIE-MLv2 C++ microkernels).
2. **[`draft_selection/`](draft_selection/)** — Reproducible CPU vocabulary frequency selector for the pruned `65,536`-token MTP draft head (`draft-selection/ids.i32le` = `262,144` bytes + `manifesto.json`).

> **Note:** Neither tool is required to run NAPKIN. Prebuilt SHA-256-verified artifacts are downloaded automatically by `napkin pull`, and the XDNA 2 NPU is completely optional (`--no-npu` or automatic GPU fallback when XRT is not installed).

---

## 1. XDNA 2 NPU Layer-0 Prefill Kernels (`tools/npu_e3/`)

### Files

- [`gerar_densa_e3.py`](npu_e3/gerar_densa_e3.py) — Parametric shape planner, MLIR emitter, compiler orchestrator, and contract verifier for Layer-0 GDN input projections (`K = 2560`, NPU slice `6,144` channels overlapped with `10,336` GPU channels on `Qwen3.8-Flash-Next`; `K = 2048`, NPU slice `4,096` / `8,256` GPU channels on `Qwen4-35B-A3B` via `MK395_MODELO=qwen4-35b-a3b`).
- [`dimensoes_modelo.py`](npu_e3/dimensoes_modelo.py) — Single-source C++ header reader parsing `kernels/native/gfx1151/dimensoes_modelo.h` and `modelos/<model>.h` with `static_assert` verification.
- [`montar_programas_moe_e3.py`](npu_e3/montar_programas_moe_e3.py) — Shared tiling rule (`ladrilho_por_K`), `aiecc` compilation helper, and `.e3` contract metadata packager.
- [`gemm_e3_npu.py`](npu_e3/gemm_e3_npu.py) — Canonical IRON/MLIR-AIE GEMM generator (`4×8` array = 4 rows × 8 columns / 32 AIE tiles, asymmetric tile buffering, `k = 128`, `bfp16ebs8` / `x1bf16` microkernel dispatch). Derived from AMD `mlir-aie` `programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering` (**Apache-2.0 WITH LLVM-exception**). Supports standalone `compilar` (exit code `1` on any failure); its legacy `tempo`/`conferir` subcommands require an external XRT host harness not bundled here (validate compiled `.xclbin`/`.e3` artifacts end-to-end via `napkin serve`).
- [`mm_bfp_par_f32.cc`](npu_e3/mm_bfp_par_f32.cc), [`mm_e3.cc`](npu_e3/mm_e3.cc), [`mm_e3_x1bf16_16x128x128.cc`](npu_e3/mm_e3_x1bf16_16x128x128.cc), [`mm_e3_x1bf16_32x128x64.cc`](npu_e3/mm_e3_x1bf16_32x128x64.cc) — AIE-MLv2 C++ tile microkernels compiled by the Peano/IRON toolchain.

### Prerequisites (Windows 11)

- AMD Ryzen AI NPU driver + **XRT** (`C:\Xilinx\XRT\xclbinutil.exe`, or override with `AIE_XCLBINUTIL`)
- **AMD IRON / `mlir-aie`** Python environment (`ironenv`) with `aiecc.exe` and Peano (`llvm-aie`); set `MLIR_AIE_REPO` to your local `mlir-aie` checkout (and optionally `AIECC_PATH`, `PEANO_INSTALL_DIR`, `AIE_XCLBINUTIL` if installed outside standard paths)
- `numpy`

### Template Shapes Published in `models/engines/`

- **`qwen3.8-flash-next`** ([`models/engines/qwen3.8-flash-next.json`](../models/engines/qwen3.8-flash-next.json)): `npu/densa_M256_K2560_N6144.e3` and `npu/densa_M2048_K2560_N6144.e3` (`--projecoes entrada_GDN --M 256 2048`).
- **`qwen4-35b-a3b`** ([`models/engines/qwen4-35b-a3b.json`](../models/engines/qwen4-35b-a3b.json)): `npu/densa_M256_K2048_N4096.e3`, `npu/densa_M2048_K2048_N4096.e3`, `npu/densa_M1024_K4096_N1024.e3`, and `npu/densa_M2048_K4096_N1024.e3` (`--projecoes entrada_GDN saida --M 256 2048`, producing all 4 shapes in a single `plano_densas.json`; `saida` rounds `M=256` up to `M=1024` tiles).

### Reconstruction Workflow (`Qwen3.8-Flash-Next` default)

```powershell
# Point to your local AMD mlir-aie checkout (required by gerar_densa_e3.py and gemm_e3_npu.py):
$env:MLIR_AIE_REPO = "D:\src\mlir-aie"
Remove-Item Env:MK395_MODELO -ErrorAction SilentlyContinue

# 1. Inspect the parametric dense shapes without touching IRON or writing files:
python tools\npu_e3\gerar_densa_e3.py listar --projecoes entrada_GDN --M 256 2048

# 2. Prepare an isolated copy of the generator + C++ microkernels (--gerador writes variant wrappers beside itself):
New-Item -ItemType Directory -Force C:\napkin-npu-build\fontes | Out-Null
Copy-Item tools\npu_e3\gemm_e3_npu.py, tools\npu_e3\mm_e3.cc, tools\npu_e3\mm_bfp_par_f32.cc C:\napkin-npu-build\fontes\

# 3. Generate the MLIR-AIE source files for all Flash-Next template shapes (M=256 and M=2048):
python tools\npu_e3\gerar_densa_e3.py gerar --projecoes entrada_GDN --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\mlir

# 4. Compile .xclbin + instruction buffers and package the .e3 contract metadata:
python tools\npu_e3\gerar_densa_e3.py compilar --projecoes entrada_GDN --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out

# 5. Verify contract metadata and SHA-256 receipts of compiled artifacts:
python tools\npu_e3\gerar_densa_e3.py verificar --projecoes entrada_GDN --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out
```

To target **`Qwen4-35B-A3B`** in a separate step (remember to unset `MK395_MODELO` afterward when returning to Flash-Next):

```powershell
$env:MK395_MODELO = "qwen4-35b-a3b"
python tools\npu_e3\gerar_densa_e3.py listar --projecoes entrada_GDN saida --M 256 2048
python tools\npu_e3\gerar_densa_e3.py compilar --projecoes entrada_GDN saida --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out-qwen4
python tools\npu_e3\gerar_densa_e3.py verificar --projecoes entrada_GDN saida --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out-qwen4
Remove-Item Env:MK395_MODELO
```

---

## 2. Pruned MTP Draft Vocabulary Selection (`tools/draft_selection/`)

### Files

- [`selecao_cabeca_draft_395.py`](draft_selection/selecao_cabeca_draft_395.py) — Deterministic CPU frequency selector producing `ids.i32le` (`65,536 × int32` little-endian = `262,144` bytes by default, matching `draft-selection/ids.i32le` in `models/engines/qwen3.8-flash-next.json` and `models/engines/qwen4-35b-a3b.json`; `--capacidade 32768` is also supported) and `manifesto.json` with SHA-256 fingerprints. Never opens model weights — reads only the checkpoint `tokenizer.json` file and a single JSON calibration corpus file.

### Prerequisites (Windows or Linux, CPU-only)

- Python 3.12+ with `tokenizers` (already installed in NAPKIN's `.venv`)
- Checkpoint `tokenizer.json` file in your model weights directory
- A single public calibration corpus JSON file (`--corpus`) following this exact schema (at least 1 non-empty UTF-8 document `<= 64 KiB` in each of the 7 strata: `codigo_pt`, `codigo_en`, `conversa_pt`, `conversa_en`, `tecnico_pt`, `tecnico_en`, `repeticao`, up to 256 documents per stratum):

```json
{
  "uso": "calibracao_selecao",
  "separado_do_aceite": true,
  "documentos": [
    {
      "id": "doc-001",
      "estrato": "codigo_en",
      "origem": "public-source-url-or-name",
      "licenca": "MIT",
      "sintetico": false,
      "texto": "..."
    }
  ]
}
```

### Reconstruction Workflow

```bash
# View CLI options:
python3 tools/draft_selection/selecao_cabeca_draft_395.py --help

# Build a reproducible 65,536-ID draft vocabulary selection (262,144 bytes) into a fresh directory:
python3 tools/draft_selection/selecao_cabeca_draft_395.py \
  --tokenizador /path/to/weights/qwen3.8-flash-next/tokenizer.json \
  --corpus /path/to/calibration_corpus.json \
  --capacidade 65536 \
  --saida /tmp/draft-selection-out
```

> **Note on `--reserva-estrutural`:** Only pass `--reserva-estrutural` if your calibration corpus has fewer unique observed tokens than `--capacidade` (V1 frequency deficit); passing it when V1 already reaches `--capacidade` raises a fail-loud `ValueError`. Note also that the SHA-256 of `ids.i32le` depends on the exact calibration corpus supplied, while its format (`65,536 × int32` = `262,144` bytes) matches the `draft-selection/ids.i32le` contract in `models/engines/`.

---

## 3. Auxiliary Trained Weights (`DFlash2`)

The optional `DFlash2` block-diffusion drafter (`dflash2/model.safetensors` + `config.json` for `Qwen3.8-Flash-Next`) consists of trained neural weights (`5` sliding-attention layers, `H=2560`, `block_size=8`, `target_layer_ids=[5,15,25,35,45]`) rather than a compiled kernel. Its native `gfx1151` inference kernels live openly in [`kernels/native/gfx1151/dflash2/`](../kernels/native/gfx1151/dflash2/) and [`kernels/host_win/executor_dflash2_hip.h`](../kernels/host_win/executor_dflash2_hip.h), while the weight file is distributed as a SHA-256-verified GitHub Release asset via `napkin pull`.
