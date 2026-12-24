# Building NAPKIN

The engine that `napkin pull` installs is all you need to run NAPKIN. This page is for compiling it yourself.

## Compile the engine

```powershell
.\napkin pull qwen3.8-flash-next                     # 1. the weights and the files that are not compiled here
.\napkin build qwen3.8-flash-next                    # 2. replaces the two engine binaries with your build
.\napkin resident --fast --model qwen3.8-flash-next  # 3. loads the weights with your build
```

`napkin build <model> --dry-run` prints the compiler commands without running them. The binaries go to `kernels\<model id>`, with
`build-receipt.tsv` (tool versions, commands and SHA-256) and the logs in `build-logs\`.

| Part of the engine | Where it comes from |
| :--- | :--- |
| `napkin-engine.dll` and `napkin-resident.exe` on Windows, `libnapkin-engine.so` and `napkin-resident` on Linux | `napkin build` |
| NPU kernels, draft vocabulary and the DFlash2 drafter of the Qwen models | Only the package of `napkin pull`. [tools/](../tools/README.md) shows how the first two are made |

A later `napkin pull` keeps your build and says so. To go back to the published engine, delete `kernels\<model id>\build-receipt.tsv` and run
`napkin pull` again.

## What you need

**Linux.** ROCm 10.3, as in [Linux and WSL2](GUIDE.md#linux-and-wsl2). Without any ROCm on the machine, `napkin build` offers to install it.

**Windows.** The first build asks before it installs the ROCm development files (about 2 GB). You also need:

| Tool | How to get it |
| :--- | :--- |
| MSVC Build Tools and the Windows SDK | `winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` |
| XRT SDK, for the NPU | The XRT SDK for Windows in `C:\Xilinx\XRT`, or in the folder of `XILINX_XRT` |

`napkin doctor` shows what is missing. The binaries also run on machines without an NPU driver.

## Compare your build with the release

The same sources give the same binaries in any folder, if the tools are the same: the ROCm version (and its folder, on Linux), MSVC and the
Windows SDK. Compare the SHA-256 lines of `build-receipt.tsv` with `release` → `binarios` in `models\engines\<model id>.json`.

## Tests

The tests run on the CPU, without a model:

```bash
pip install pytest
PYTHONPATH=. pytest -q tests/
```

## Repository layout

| Folder | Content |
| :--- | :--- |
| `napkin/` | The `napkin` command: download, build, resident, server, and the weight converters |
| `napkin/server/` | The adapter between the engine and the HTTP server: batching, prefix cache, tokenizers, images |
| `kernels/native/gfx1151/` | GPU kernels |
| `kernels/host_win/` | Engine and resident code that runs on the CPU, for Windows and Linux |
| `models/` | Model catalog and, for each model, the engine package with its files and SHA-256 |
| `installer/` | Installers for Windows and Linux |
| `benchmarks/` | Recorded results, prompts, and the scripts that render the report and the charts |
| `tests/` | Tests that need no GPU |
| `tools/` | How the NPU kernels and the draft vocabulary are made |

## Render the benchmark report and the charts

```powershell
pip install matplotlib
python benchmarks\grafico_versoes.py                                                # the chart of the README
python benchmarks\gerar_graficos.py                                                 # the charts of BENCHMARKS.md
python benchmarks\run_benchmarks.py --output-markdown benchmarks\BENCHMARKS_144.md  # sections 1 to 12.2 of BENCHMARKS.md
```
