<p align="center">
  <img src="brand/napkin-logo.png" alt="NAPKIN" width="260">
</p>

<h1 align="center">NAPKIN</h1>

<p align="center">
  <strong>Run large language models on an AMD Ryzen AI Max+ 395, on Windows 11 or Linux.</strong><br>
  A native inference engine written for one chip: its GPU, its NPU and its 128 GB of shared memory.
</p>

<p align="center">
  <a href="https://github.com/mavizao/napkin/releases/latest"><img src="https://img.shields.io/github/v/release/mavizao/napkin?label=release&color=f59e0b" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/Windows%2011%20%C2%B7%20Linux-475569" alt="Windows 11 and Linux">
</p>

<p align="center">
  <a href="#speed">Speed</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#models">Models</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="docs/GUIDE.md">Guide</a> ·
  <a href="BENCHMARKS.md">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

NAPKIN downloads a model, loads it into GPU memory and serves it on your machine, with an **OpenAI and Anthropic compatible
API**, a web chat and a live dashboard. It does not wrap llama.cpp, vLLM or PyTorch: the GPU kernels, the weight loader and the
scheduler are its own.

- **Fast in long conversations.** Each turn reads only what is new. Drafted tokens are checked by the model itself, so
  speculative decoding does not change the distribution of the output.
- **Up to four requests at the same time**, in one engine that shares the work between them.
- **Room for your other programs.** The largest model leaves about 50 GB of the 128 GB free.
- **Text and images**, tool calls and thinking, in the three models.
- **Works with Claude Code** and with any client of the two APIs.

## Speed

The three models in the same test, in **tokens per second**, measured on the client side of the HTTP server:

<p align="center">
  <img src="assets/charts/00_tok_s.png" alt="Tokens per second of NAPKIN on the three models: prefill by prompt size, decode by kind of text, and four requests together" width="100%">
</p>

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| **Prefill**, 4k prompt | 1,458 | 2,985 | 2,220 |
| **Prefill**, 32k prompt | 1,469 | 3,152 | 2,098 |
| **Prefill**, 256k prompt | 1,344 | 2,444 | 1,713 |
| **Decode**, JSON | 108.0 | 148.1 | 131.2 |
| **Decode**, code | 74.9 | 141.7 | 100.9 |
| **Decode**, prose | 48.7 | 96.2 | 83.9 |
| **Decode**, after a 32k prompt | 47.4 | 95.6 | 79.7 |
| **Four requests together**, total output | 100.7 | 192.3 | 143.3 |

<sub>NAPKIN v2.7.0 on a Ryzen AI Max+ 395 at 85 W, Windows 11, GPU only, <code>--fast</code>, <code>temperature 0</code>, thinking off. New text each time, with the
files of the model out of the file cache at the start. Median of three requests; one request above 32k. The method, every number and what changed since the
last version are in [BENCHMARKS.md](BENCHMARKS.md#127-v270-the-three-models-in-the-same-test-windows-11-85-w).</sub>

## Quickstart

You need a Ryzen AI Max+ 395 with 128 GB, 64 GB of it assigned to the GPU, and Python 3.12. `napkin doctor` checks this machine
and says what to fix.

**Windows 11** (PowerShell)

```powershell
git clone https://github.com/mavizao/napkin.git C:\NAPKIN
cd C:\NAPKIN
.\napkin doctor                # checks the machine; fix every FAIL line
.\installer\install.ps1        # Python packages and ROCm
.\napkin pull                  # choose a model and download it
.\napkin serve                 # choose the mode and the slots, and start
```

**Linux or WSL2** (GPU only)

```bash
git clone https://github.com/mavizao/napkin.git ~/napkin && cd ~/napkin
./installer/install.sh         # add --install-rocm-wheel if /opt/rocm is not installed
./napkin.sh doctor
./napkin.sh pull
./napkin.sh serve
```

Then open the chat at **<http://127.0.0.1:8080/chat>** or the dashboard at **<http://127.0.0.1:8080>**.

If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. To update an
installation, see [Updating](#updating).

## Models

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | :---: | :---: | :---: |
| **Id** | `qwen3.8-flash-next` | `qwen4-35b-a3b` | `mistral-5-nano` |
| **Download on disk** | 123 GB | 42 GB | 60 GB |
| **Weights in GPU memory**, `--fast` | about 63 GiB | about 20 GiB | about 49 GiB |
| **Weights in GPU memory**, Normal | about 64 GiB | about 20 GiB | about 51 GiB |
| **Longest context, one slot** | 262,144 | 262,144 | 262,144 |
| **Longest context, four slots**, default KV cache | 65,536 each | 262,144 each | 262,144 each |
| **Images and scanned PDF files** | yes | yes | yes |
| **Thinking levels** | low, medium, xhigh | low, high, xhigh | low, high, max |
| **NPU in the prefill** (Windows) | optional | optional | no |

- **Normal** keeps the dense layers in INT8. **`--fast`** moves part of them to a 4-bit format and is quicker. The experts, which
  are most of the model, are the same in both.
- With `--kv-cache fp8` and `--kv-pool`, the Qwen models take longer contexts. See
  [Slots, context and memory](docs/GUIDE.md#slots-context-and-memory).

## Use it

**Any OpenAI client**

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "Hello!"}]}'
```

**Claude Code**, on the local model:

```powershell
.\claude-wrapper.ps1 -Model Qwen4-35B-A3B -ContextTokens 131072      # Linux: ./claude-wrapper.sh --model ...
```

**Load a model yourself**, without the questions:

```powershell
.\napkin resident --fast --model mistral-5-nano                       # the weights stay loaded in the background
.\napkin serve --model mistral-5-nano --slots 4 --context 131072      # Ctrl+C stops the server, not the weights
.\napkin resident --stop                                              # frees the memory
```

| Route | What it is |
| :--- | :--- |
| `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models` | OpenAI API |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic API |
| `/chat` | Web chat, where you can also switch the model |
| `/` | Dashboard with live speed, memory and history |

The API, the chat and the dashboard come from [`llm-http-server`](https://github.com/mavizao/llm-http-server), our HTTP server for
local engines. It listens on this machine only; [the guide](docs/GUIDE.md#network-access) shows how to open it to your network.

## Updating

```powershell
.\napkin resident --stop
git pull
.\installer\install.ps1
.\napkin pull all              # the engines of the new version; the weights are not downloaded again
```

On Linux, use `./napkin.sh` and `./installer/install.sh`. The [changelog](CHANGELOG.md) says what changes in each version.

## How it works

<p align="center"><em>weights stay resident · kernels compiled for one GPU · GPU, NPU and CPU on the same prompt</em></p>

| Part | What it does |
| :--- | :--- |
| **Resident** | A small process loads the weights once and keeps them in GPU memory. The engine can restart or change its slots without reading them from disk again. |
| **Kernels** | HIP kernels written for `gfx1151`, compiled ahead of time into two native binaries per model. None of them uses scratch memory. |
| **Speculative decoding** | Prompt lookup, the model's own MTP layers and, on Qwen3.8-Flash-Next with one slot, a separate drafter propose tokens. The model checks them in one pass. |
| **Prefix cache** | The state of earlier prompts stays in memory, and slots share it. A new turn, or a second request with the same start, continues from there. |
| **Memory** | The scales of the MoE experts are compressed without loss, which frees 2.9 GiB on Qwen3.8-Flash-Next. |
| **NPU** | On Windows, the XDNA 2 NPU computes part of the first layer while the GPU reads long prompts. It is optional. |

[ARCHITECTURE.md](ARCHITECTURE.md) has the full description.

## Documentation

| | |
| :--- | :--- |
| [Guide](docs/GUIDE.md) | Requirements, Linux, ROCm, slots and memory, network, API details, Claude Code |
| [Building](docs/BUILDING.md) | Compile the engine yourself and run the tests |
| [Benchmarks](BENCHMARKS.md) | Every measurement and its conditions |
| [Architecture](ARCHITECTURE.md) | Subsystems and the precision of each layer |
| [Changelog](CHANGELOG.md) | What changed in each version |
| [Contributing](CONTRIBUTING.md) | Bug reports, ideas and pull requests |

## License

[Apache-2.0](LICENSE). The model weights have the licenses of their authors.
