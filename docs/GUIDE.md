# NAPKIN Guide

Everything the [README](../README.md) leaves out. The commands are for Windows PowerShell; on Linux and WSL2, use `./napkin.sh`
instead of `.\napkin`.

- [Requirements](#requirements)
- [Linux and WSL2](#linux-and-wsl2)
- [Which ROCm NAPKIN uses](#which-rocm-napkin-uses)
- [Downloading models](#downloading-models)
- [Loading and serving](#loading-and-serving)
- [Slots, context and memory](#slots-context-and-memory)
- [Switching the model from the chat](#switching-the-model-from-the-chat)
- [API details](#api-details)
- [Network access](#network-access)
- [Claude Code](#claude-code)
- [Updating from an old clone](#updating-from-an-old-clone)

## Requirements

`napkin doctor` checks every item of this table and says what to fix. It works before you install anything.

| Component | Windows 11 |
| :--- | :--- |
| **Processor** | AMD Ryzen AI Max+ 395 (`gfx1151` GPU, optional XDNA 2 NPU) with 128 GB of memory |
| **Windows** | Windows 11, build 22000 or later |
| **Memory split** | 64 GB assigned to the GPU (Variable Graphics Memory, or UMA frame buffer in the BIOS) |
| **Page file** | 64 GB or more |
| **Graphics driver** | AMD Adrenalin `32.0.32029.2010` or later |
| **NPU driver** | Optional: `32.0.20102.4480` or later. Without it, the GPU reads the whole prompt |
| **Disk** | 123 GB for Qwen3.8-Flash-Next, 42 GB for Qwen4-35B-A3B, 60 GB for Mistral 5 Nano |
| **Python** | 3.12 (`winget install -e --id Python.Python.3.12`) |
| **Power**, only to repeat our numbers | High performance plan, 85 W for SPL, sPPT and fPPT, CPU boost off |

`installer\install.ps1` installs the rest: the Python packages inside `.venv`, and ROCm 10.3 once per user, in a folder that all the
clones share. You can run it again at any time.

Keep the Windows session unlocked while you measure: a locked session makes the GPU about 3.7 times slower.

## Linux and WSL2

NAPKIN runs on the GPU only on Linux. We test it on WSL2; bare-metal Linux uses the same code, but we have not measured it.

| Component | Requirement |
| :--- | :--- |
| **ROCm** | 10.3: `amdrocm-core-sdk10.3-gfx1151` in `/opt/rocm`, from the AMD [release-candidate repository](https://rc.repo.amd.com/rocm/core/packages/), or the wheels of `install.sh --install-rocm-wheel`. Do not use 10.2 on WSL2: it hangs with several kernels queued ([TheRock#10097](https://github.com/ROCm/TheRock/issues/10097)) |
| **System libraries** | glibc 2.38 and the libstdc++ of GCC 13.2, or later (Ubuntu 24.04 has both). On an older system, [compile the engine](BUILDING.md) |
| **Python** | 3.12 or later |

`napkin pull` installs the engine of the system it runs on. When the published engine cannot run on your machine, it says why, installs
the other files and points to `napkin build`.

On WSL2:

- If the weights folder is on a Windows drive, such as `G:\NAPKIN\weights`, NAPKIN finds it as `/mnt/g/NAPKIN/weights`.
- For the large models, set `memory=96GB` under `[wsl2]` in `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`.

## Which ROCm NAPKIN uses

The default is ROCm 10.3 on both systems. If `ROCM_PATH` is set, NAPKIN uses that folder. Otherwise it looks in these places, and a
ROCm 10.3 in any of them comes before another version:

1. `/opt/rocm`, on Linux.
2. The ROCm wheels inside `.venv`, where old versions of the installer put them.
3. The shared folder: `%LOCALAPPDATA%\NAPKIN\rocm-<version>` on Windows, and `~/.local/share/napkin/rocm-<version>` on Linux (or
   `$XDG_DATA_HOME/napkin/rocm-<version>`).

On Windows, an engine only runs with the ROCm series that compiled it, so `napkin resident` skips the folders of other series. You can
delete the folder of a version you no longer use.

## Downloading models

```powershell
.\napkin pull                     # menu: Enter = the recommended model, a number = one model, a = all
.\napkin pull qwen4-35b-a3b       # one model by id
.\napkin pull all                 # every model that fits this machine
```

`pull` downloads the weights from Hugging Face and the engine from [GitHub Releases](https://github.com/mavizao/napkin/releases), and
checks every engine file by SHA-256. It continues an interrupted download, and it does not download again what you already have. The
Qwen4-35B-A3B weights are converted during the download, with NumPy only.

When a release uses newer MTP weights, the list of `pull` says `MTP update available`, and `pull` downloads only them (1.7 GB on
Qwen4-35B-A3B). Load the weights again to use them. The MTP proposes the drafted tokens, and the model still checks each one.

The weights can be on another drive:

```powershell
.\napkin config --weights-dir G:\NAPKIN\weights
.\napkin config                                    # shows the folder in use
.\napkin config --reset                            # back to weights\ in the repository
```

The environment variable `NAPKIN_WEIGHTS_DIR` comes before this setting.

## Converting a fine-tune

`convert` takes a fine-tune of Qwen4-35B-A3B from Hugging Face and writes it in the format of the engine:

```powershell
.\napkin convert <owner>/<model> --check-only      # says if the engine can run it, without downloading the weights
.\napkin convert <owner>/<model>
.\napkin resident --fast --weights weights\<owner>--<model>
.\napkin serve --model qwen4-35b-a3b
```

- The repository needs the original safetensors in BF16. GGUF files, LoRA adapters and quantized weights are refused, and so is a
  model with other layers or dimensions: each engine is compiled for one architecture.
- The download is about 106 GiB, and the converted weights take 43 GiB. The original files are not kept on disk. The n-gram table is
  kept until it is converted, and `convert` checks the free space before it starts. Run the same command again to continue an
  interrupted conversion.
- When the model has no MTP weights or no vision tower, `convert` takes them from `Qwen/Qwen4-35B-A3B` and says so. The MTP of the
  original model may have fewer drafted tokens accepted.
- A fine-tune uses the engine of Qwen4-35B-A3B and the same id in the API. The weights that `napkin pull` downloaded do not change.
- `--revision` chooses a branch, a tag or a commit, and `--output` another folder.

## Loading and serving

```powershell
.\napkin serve                                     # asks for the model, the mode, the slots and the KV cache
```

Or in two steps, without questions:

```powershell
.\napkin resident --fast --model qwen3.8-flash-next
.\napkin serve --model qwen3.8-flash-next --slots 2 --context 131072
```

- `resident` loads the weights and leaves them in GPU memory, in the background. `resident --stop` frees them.
- `serve` starts the HTTP server. Ctrl+C stops the server; the weights stay loaded. It takes the mode, normal or `--fast`, from the
  resident.
- `--no-npu` makes the GPU read the whole prompt, even with an NPU installed.

## Slots, context and memory

A slot is one request in progress. `--slots` is 1, 2 or 4 (4 by default on the Qwen models, 1 on Mistral 5 Nano), and `--context` is the
number of tokens of each slot. Without `--context`, NAPKIN takes the largest that fits the free memory. A combination that does not fit is
refused, with the numbers.

Free memory that NAPKIN asks for before it starts each combination, with the weights already loaded and the default KV cache. On
Qwen3.8-Flash-Next it includes a safety margin, so the engine uses less than this:

| Slots × context | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| `1 × 65,536` | 17.6 GiB GPU, 10.7 GiB RAM | 6.1 GiB GPU, 0.7 GiB RAM | 5.3 GiB GPU, 3.1 GiB RAM |
| `1 × 131,072` | 22.0 GiB GPU, 12.7 GiB RAM | 7.9 GiB GPU, 0.6 GiB RAM | 5.2 GiB GPU, 3.1 GiB RAM |
| `1 × 262,144` | 28.3 GiB GPU, 16.7 GiB RAM | 11.5 GiB GPU, 0.5 GiB RAM | 6.0 GiB GPU, 3.1 GiB RAM |
| `2 × 131,072` | 29.6 GiB GPU, 16.9 GiB RAM | 11.5 GiB GPU, 0.7 GiB RAM | 6.2 GiB GPU, 3.2 GiB RAM |
| `4 × 65,536` | 29.4 GiB GPU, 16.9 GiB RAM | 12.1 GiB GPU, 0.9 GiB RAM | 6.5 GiB GPU, 3.2 GiB RAM |
| `4 × 131,072` | needs `fp8` | 18.6 GiB GPU, 0.7 GiB RAM | 8.2 GiB GPU, 3.2 GiB RAM |
| `4 × 262,144` | needs `fp8` | 31.7 GiB GPU, 0.7 GiB RAM | 11.1 GiB GPU, 3.2 GiB RAM |

**KV cache.** `--kv-cache bf16` is the default of the Qwen models. `--kv-cache fp8` halves the memory of the KV cache, so longer contexts
fit. Mistral 5 Nano always uses `fp8`.

**Longer contexts.** `--kv-pool` sets how many tokens all the slots share. A request waits for its turn when the pool is full.

```powershell
.\napkin serve --model qwen3.8-flash-next --slots 4 --context 262144 --kv-cache fp8 --kv-pool 786432
.\napkin serve --model qwen3.8-flash-next --slots 4 --context 524288 --kv-cache fp8 --kv-pool 786432 --yarn
.\napkin serve --model qwen4-35b-a3b --slots 4 --context 1048576 --kv-cache fp8 --kv-pool 2097152
```

`--yarn` extends Qwen3.8-Flash-Next beyond the 262,144 tokens it was trained for. Qwen4-35B-A3B goes to 1,048,576 without it.

## Switching the model from the chat

The selectors at the top of the chat page change the model, the mode, the slots and the context without leaving the browser. They list the
models you have downloaded. The server stops, `napkin serve` loads the new model and starts the server again, and the page shows each
step. If the new combination does not fit, the previous model comes back. A generation in progress blocks the switch.

## API details

The server is [`llm-http-server`](https://github.com/mavizao/llm-http-server). Its README describes the routes and the parameters. On
NAPKIN:

- `temperature`, `top_p`, `top_k` and `seed` work on the GPU. Without `temperature`, the default is `0.7`. With `temperature: 0`, the
  output is greedy.
- The same `seed` gives the same text only when the other requests in progress are also the same. The distribution does not depend on them.
- **Thinking levels.** The chat shows only the levels that the model has: `low`, `medium` and `xhigh` on Qwen3.8-Flash-Next, `low`, `high`
  and `xhigh` on Qwen4-35B-A3B, `low`, `high` and `max` on Mistral 5 Nano. In the OpenAI APIs,
  a `reasoning_effort` that the model does not have becomes the closest one; inside `chat_template_kwargs` it is an error. The Anthropic API
  ignores `output_config.effort` and uses the default level of the model.
- **Images and scanned PDF files.** A request takes up to 2,048 image tokens, for all the images of the conversation together. Each scanned
  page of a PDF becomes an image, which takes up to 1,400 tokens and at least about 500. Four pages fit when they come in the same file, with
  less detail in each one. Sent one at a time, a page has more detail, but only two fit in a conversation. In a PDF that also has pages with
  text, the text is always read, and a note tells the model which scanned pages it did not get. Mistral 5 Nano takes images only in user
  messages: in the result of a tool, a scanned page becomes a note.
- `thinking_budget`, `anti_loop`, `ignore_eos` and `cache_prompt` are supported. `cache_prompt: false` reads the whole prompt again.
- `POST /v1/completions` takes a prompt without the chat template, as text or as token ids. On the Qwen models it returns up to 20 log
  probabilities per token (`logprobs`); these requests do not use speculative decoding.
- The answer lists in the `x-ignored-parameters` header the parameters that NAPKIN does not support, such as `min_p`.

## Network access

The server listens on `127.0.0.1`. To reach it from other machines, name the hosts that clients use and set a token:

```powershell
.\napkin serve --host 0.0.0.0 --allow-external --allowed-hosts localhost,192.168.0.10 --token-file token.txt
```

The token can also be in the `NAPKIN_API_TOKEN` variable. The chat and the dashboard ask for it once. Traffic is plain HTTP: on a network you
do not trust, put a TLS proxy in front.

## Claude Code

`claude-wrapper.ps1` (Windows) and `claude-wrapper.sh` (Linux) start [Claude Code](https://claude.com/claude-code) on your local model:

```powershell
.\claude-wrapper.ps1                                                  # Qwen3.8-Flash-Next, 262,144 tokens of context
.\claude-wrapper.ps1 -Model Mistral-5-Nano -ContextTokens 65536
.\claude-wrapper.ps1 -Thinking -p "Summarize the modules of this repository."
```

```bash
./claude-wrapper.sh --model Qwen4-35B-A3B --context-tokens 131072
```

- **Give it the context of your slots.** Claude Code compacts the conversation at 80% of `-ContextTokens`. With the default of 262,144, start
  the server with `--slots 1`; with `4 × 65,536`, pass `-ContextTokens 65536`.
- Thinking is off by default, which is faster. `-Thinking` turns it on.
- Every other option goes to Claude Code as you typed it.
- The wrapper sets its variables only for the program it starts. Your Claude account and your other sessions do not change.

## Updating from an old clone

A clone made before December 20, 2026 answers `git pull` with "refusing to merge unrelated histories". Fix it once, and save your own changes
first, because the second command discards them:

```powershell
git fetch origin
git reset --hard origin/main
```

If `napkin serve` says that `llm-http-server` is not installed, run the installer again.
