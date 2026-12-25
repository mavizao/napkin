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

NAPKIN v2.7.0 makes the two Qwen models faster. In **tokens per second**, v2.6.1 → **v2.7.0**:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| :--- | ---: | ---: |
| **Prefill**, 4k prompt | 1,345 → **1,602** | 2,717 → **3,306** |
| **Prefill**, longer prompt | 1,443 → **1,637** (32k, with the NPU) | 2,881 → **3,334** (8k) |
| **Decode**, new text | 46.6 → **54.3** | 76.7 → **101.8** |
| **Decode**, text that repeats the prompt | 124.1 → **133.8** | 226.4 → **280.9** |

<sub>Ryzen AI Max+ 395 at 85 W, Windows 11, <code>--fast</code>, 4 slots, <code>temperature 0</code>, one request, median of two alternated runs. Every case is in
[BENCHMARKS.md](BENCHMARKS.md#126-v270-vs-v261-the-two-qwen-models-windows-11-85-w).</sub>

**The three models in long conversations**, measured on v2.6.0 with other prompts and settings, so do not compare the two tables:

<p align="center">
  <img src="assets/charts/00_v2.6.0_tok_s.png" alt="Tokens per second of NAPKIN v2.5.0 and v2.6.0 on the three models" width="100%">
</p>

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| **Prefill**, new 32k prompt | 1,495 | 2,852 | 2,042 |
| **Prefill**, new 4k prompt (code) | not measured | 2,781 | 2,097 |
| **Decode**, after a new 4k prompt (code) | not measured | 84.9 | 88.8 |
| **Decode**, in a 35k conversation | 45.1 | 78.1 | 80.0 |
| **Four requests together**, total output | 72.1 | 112.8 | 110.3 |

<sub>Ryzen AI Max+ 395 at 85 W, Windows 11, <code>--fast</code>, 4 slots, <code>temperature 0.7</code>, median of the valid runs. The conditions, the comparison with v2.5.0 and
every other measurement are in [BENCHMARKS.md](BENCHMARKS.md#125-v260-vs-v250-windows-11-85-w).</sub>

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
