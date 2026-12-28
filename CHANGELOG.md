# Changelog

Versions up to 2.2.0 are described in the [releases page](https://github.com/mavizao/napkin/releases).

## Unreleased

- `napkin convert <owner>/<model>` converts a fine-tune of Qwen4-35B-A3B from Hugging Face, from its BF16 safetensors. With
  `--check-only`, it says if the engine can run the model without downloading the weights. See the
  [guide](docs/GUIDE.md#converting-a-fine-tune).
- A switch of mode or model in `/chat` keeps the folder of `napkin resident --weights`. Before, it loaded the weights of the catalog.

## 2.8.0 (2026-12-25)

Qwen4-35B-A3B decodes faster with the MTP weights that Qwen published on December 7 and 8. The engines are the ones of 2.7.0,
and the other two models do not change.

### Before you update

- **Run `napkin pull all`, or `napkin pull qwen4-35b-a3b`, after `git pull`.** It downloads only the new MTP weights, 1.7 GB, and
  writes them over the old ones. Stop `napkin serve` and run `napkin resident --stop` first, and load the weights again
  afterwards. Without this step, the model works as in 2.7.0.

### Speed

Decode of Qwen4-35B-A3B in tokens per second, on Windows 11, `--fast`, `temperature 0`, 93 W. The rows with one request have one
slot of 262,144 tokens, and the last row has four slots of 65,536:

| | Old MTP | New MTP |
|---|---|---|
| JSON | 151.0 | 189.8 |
| Code | 144.3 | 180.1 |
| Math | 144.0 | 167.9 |
| Prose | 96.0 | 103.7 |
| After a 32k prompt | 96.5 | 103.0 |
| Four requests together, total | 200.6 | 226.0 |

A second test, with four slots, 85 W and alternated runs, also gives more speed in every row: 146.0 → 174.4 in JSON and 91.0 → 94.3 in
prose. The engine accepts 1.51 drafted tokens per step instead of 1.24, and the 112 answers with one request had the same text
with both weights. The prefill does not change. Both tests are in Section 12.8 of [BENCHMARKS.md](BENCHMARKS.md).

The table of the README is now measured at 93 W, the limit of the machine of the tests. The table of 2.7.0 was at 85 W, so part
of the difference between the two comes from the power and from the variation between runs.

### Download

- `napkin pull` takes the MTP of Qwen4-35B-A3B from `Qwen/Qwen4-35B-A3B`, because the checkpoint of AMD is from December 4 and has
  the earlier one. Everything else still comes from the checkpoint of AMD.
- On a model that is already downloaded, `napkin pull` says `MTP update available` and downloads only that part.
- If only this update fails, `napkin pull` finishes the rest, gives the reason at the end and exits with code 1. The model works
  with the MTP weights that it already has.

## 2.7.0 (2026-12-25)

The two Qwen models read and write faster. No weight, quantization or number of experts changed. Two engine packages are
new: `engine-qwen4-35b-a3b-v8` and `engine-qwen3.8-flash-next-v8`. Mistral 5 Nano keeps `engine-mistral-5-nano-v8` and its
speed.

### Before you update

- **Stop the resident, then run `git pull`, the installer and `napkin pull all`, and load the weights again.** Qwen4-35B-A3B
  has a new order of the expert weights in GPU memory, and the new engine refuses weights loaded by an older resident. The
  weights are not downloaded again. See [Updating](README.md#updating).

### Speed

Tokens per second on Windows 11, `--fast`, 4 slots, `temperature 0`, 85 W, one request, against 2.6.1 in alternated runs.
Each number is the median of two runs:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Prefill, 4k prompt | 1,345 → 1,602 | 2,717 → 3,306 |
| Prefill, longer prompt | 1,443 → 1,637 (32k, with the NPU) | 2,881 → 3,334 (8k) |
| Decode, new text | 46.6 → 54.3 | 76.7 → 101.8 |
| Decode, text that repeats the prompt | 124.1 → 133.8 | 226.4 → 280.9 |

With `logprobs`, Qwen4-35B-A3B decodes at 43.3 tokens per second, and 2.6.1 at 29.6. Every case, with its conditions, is in
Section 12.6 of [BENCHMARKS.md](BENCHMARKS.md).

In the tests, both models wrote the same text as 2.6.1, at `temperature 0` and at `temperature 0.7` with four seeds. The
exception is Qwen4-35B-A3B with `logprobs`: 2.6.1 could write a text different from the one without `logprobs`. Now the two
are the same.

### Engine

- **Prefill of the Qwen models:** new kernels for the experts, the GDN recurrence and the attention, dense tiles split by size,
  and more kernels that run at the same time.
- **Decode of the Qwen models:** the products of the experts run in one kernel. The `lm_head` triage reads 1-bit and then 2-bit
  weights before the exact logits. With one request, the step that checks the drafts waits on the GPU queue before the
  drafts end.
- **The CPU watches the end of each decode step** instead of sleeping, so the next one starts sooner. This keeps one CPU core
  busy for about 5% of the time while a request decodes.

### Server

- On the Qwen models, the server always asks the system for the Engram pages of a new prompt before the engine needs them. If
  the table cannot be opened, the server prints a warning and the request goes on.

## 2.6.1 (2026-12-24)

Scanned PDF files and the right thinking levels for each model. The engines did not change: the engine packages of 2.6.0
are still the current ones, and the weights stay as they are.

To update, run `git pull` and the installer, which adds `pypdfium2`, and start `napkin serve` again. The resident can stay
loaded.

- **The three models read scanned PDF files.** Each scanned page becomes an image. A file can have up to four scanned
  pages, and more pages means less detail in each one; the [guide](docs/GUIDE.md#api-details) has the limits. Before,
  NAPKIN refused these files.
- **The chat shows only the thinking levels that the model has**: `low`, `medium` and `xhigh` on Qwen3.8-Flash-Next, `low`,
  `high` and `xhigh` on Qwen4-35B-A3B, `low`, `high` and `max` on Mistral 5 Nano. In the OpenAI APIs, a
  `reasoning_effort` that the model does not have becomes the closest one.
- **Mistral 5 Nano can use the `max` level.** NAPKIN changed it to `high`.
- **Qwen4-35B-A3B can use the `high` level**, and `medium`, which it does not have, no longer ends in an error.

## 2.6.0 (2026-12-24)

The three models are faster, above all in long conversations and in decode. No weight and no quantization changed. The
kernels, options and probes that the engines did not use are gone: about 79,000 lines removed and 12,000 added. All three
engine packages are new: `engine-mistral-5-nano-v8`, `engine-qwen4-35b-a3b-v7` and `engine-qwen3.8-flash-next-v7`.

### Before you update

- **Stop the resident, run the installer after `git pull`, then `napkin pull all`, and load the weights again.** This version
  needs `llm-http-server` 1.3.0, which the installer adds. On the Qwen models the weights have a new layout in GPU memory,
  and the new engine refuses weights loaded by the 2.5.0 resident with an error. See [Updating](README.md#updating).
- `napkin serve --model` writes the engine configuration again. A configuration file that you keep by hand needs the new
  template of `models/engines/`, which has fewer keys.

### Speed

Tokens per second on Windows 11, `--fast`, 4 slots, `temperature 0.7`, 85 W, against 2.5.0 in alternated runs:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| Prefill, new 32k prompt | 1,462 → 1,495 | 2,640 → 2,852 | no proven change |
| Prefill, new 4k prompt (code) | not measured | 2,661 → 2,781 | no proven change |
| Prefill, turn of a 38k conversation | 1,199 → 1,301 | 2,174 → 2,541 | no proven change |
| Decode, after a new 4k prompt (code) | not measured | 67.1 → 84.9 | 78.3 → 88.8 |
| Decode, in a 35k conversation | 37.0 → 45.1 | 56.5 → 78.1 | 66.8 → 80.0 |
| Four requests together, total | no proven change | 98.1 → 112.8 | 81.3 → 110.3 |

In a conversation, each turn also reads fewer old tokens again, on the three models. Every case, with its interval and
conditions, is in Section 12.5 of [BENCHMARKS.md](BENCHMARKS.md).

### HTTP server

With `llm-http-server` [1.3.0](https://github.com/mavizao/llm-http-server/blob/main/CHANGELOG.md):

- `POST /v1/responses`, the OpenAI Responses API, without stored responses.
- The `x-ignored-parameters` header names the parameters of a request that NAPKIN does not support.
- The dashboard shows the versions of NAPKIN and of the HTTP server.
- A PDF that mixes pages with text and scanned pages says which pages were not read, instead of losing them in silence.

### Output that can change

- **With `temperature` above 0, the same `seed` can give another text than 2.5.0.** The sampler is new; the
  distribution is the same.
- **On the Qwen models, a request that reuses the start of an earlier prompt can give another text than 2.5.0.** The
  prompt is split at another point, so the sums are rounded in another order.
- **On Mistral 5 Nano, a new prompt that leaves 1 to 15 tokens in its last 4,096-token block can change a word**, for
  the same reason.
- In our tests at `temperature = 0`, all the other requests gave the same text as 2.5.0, except requests that run at the
  same time on Qwen3.8-Flash-Next, which could already change from one run to the next in 2.5.0.

### Fixes

- **The Qwen engines no longer stop when the Engram hot tier fills the GPU memory and a conversation needs more.** The
  hot tier now gives memory back.
- When there is not enough memory to start, the message says how much the engine needs, how much is free and what to
  do.
- The server and the engine now keep the same list of saved prefixes. Before, with more than six long prompts, the
  server could ask for a prefix that the engine had already dropped, and the prompt was read again.

### Documentation

- The README is new and short. What it had on requirements, Linux, ROCm, memory, network and Claude Code is in
  [docs/GUIDE.md](docs/GUIDE.md), and the build instructions are in [docs/BUILDING.md](docs/BUILDING.md).

### Removed

- `napkin resident`: `--no-keep-alive` and `--no-delta-e8m0`, which the server refused, and `--control`, `--headers`,
  `--model-config`, `--context`, `--batch` and `--tokens-per-step`, which repeated what the catalog decides.
- `napkin config --show`: use `napkin config`.
- The live runner of `benchmarks/run_benchmarks.py`, which needed a private folder. The script now only renders the
  report from the recorded results.
- The command lines of the weight converters. `napkin pull` still converts the weights.
- Environment variables that switched kernels or turned on profiles inside the engines.

### Known limits

- The engine does not see GPU memory in use by other programs on Windows. On Qwen4-35B-A3B it can start with less free
  memory than it needs. 2.5.0 has the same limit.

## 2.5.0 (2026-12-23)

Mistral 5 Nano decodes 42 to 95% faster, reads prompts faster, and serves up to four requests at the same time. The
Qwen models now fail with a clear error on logits that are not finite. All three engine packages are new:
`engine-mistral-5-nano-v7`, `engine-qwen4-35b-a3b-v6` and `engine-qwen3.8-flash-next-v6`.

### Before you update

- **Run `napkin pull all` after `git pull`**, with the resident stopped. The server and the Mistral 5 Nano engine changed
  together: do not keep the 2.4.0 engine with this version. If you compile the engine yourself, run `napkin build`
  again. See [Updating](README.md#updating).
- Coming from 2.4.0, there are no new Python packages and no new ROCm.

### Mistral 5 Nano

Windows 11, one slot, default mode, 85 W, against 2.4.0 in alternated runs:

| | 512 tokens | 4,096 tokens | 8,192 tokens |
|---|---|---|---|
| Cold prefill, `--fast` | 1,286 → 1,607 tok/s | 1,966 → 2,232 tok/s | 1,935 → 2,254 tok/s |
| Cold prefill, Normal | 1,126 → 1,448 tok/s | 1,734 → 2,183 tok/s | 1,704 → 2,174 tok/s |
| Decode, `--fast` | 63.3 → 90.2 tok/s | 54.7 → 84.4 tok/s | 59.7 → 85.2 tok/s |
| Decode, Normal | 36.6 → 71.3 tok/s | 35.8 → 62.4 tok/s | 35.9 → 62.2 tok/s |

- **Requests in different slots now run together** instead of taking turns. Four requests reach 141 tok/s in total in
  `--fast` (76 before) and 110 tok/s in Normal (47 before).
- Decode with `temperature` is 37 to 70% faster in the default mode.
- Saving the prompt for the next turn no longer adds a block to the prefill.
- **The weights take more GPU memory**: 49.23 GiB in `--fast` (48.56 before) and 51.01 GiB in Normal (50.58 before).
- Greedy output can differ from 2.4.0 in some words, because the order of the floating-point sums changed. Within 2.5.0
  it is the same with and without speculative decoding, and with other requests running.
- **With `temperature` above 0 and speculative decoding, the same `seed` can give another text when other requests run
  at the same time.** The number of drafts now depends on how many requests are active.

### Qwen models

- A request whose logits are not finite (NaN or infinity) fails with an error that says so, in prefill and in decode.
  Nothing of that request stays in the prefix cache.

### HTTP server

- When the engine stops with an error, the message now includes the cause.

## 2.4.0 (2026-12-23)

Log probabilities, raw prompts and fixed-length output for benchmarks, prompt reuse between turns on Mistral 5 Nano, and
ROCm 10.3 installed once per user. All three engine packages are new: `engine-qwen3.8-flash-next-v5`,
`engine-qwen4-35b-a3b-v5` and `engine-mistral-5-nano-v6`.

### Before you update

- **Run the installer again after `git pull`, then `napkin pull all`.** This version needs `llm-http-server` 1.2.0 and,
  on Windows, ROCm 10.3, which the installer adds. See [Updating](README.md#updating).

### ROCm and builds

- **ROCm is installed once per user, outside the clone.** A new clone or a recreated `.venv` no longer downloads it
  again. `ROCM_PATH` is now accepted on Windows as on Linux, and a ROCm already inside `.venv` keeps working. See
  [Which ROCm NAPKIN uses](docs/GUIDE.md#which-rocm-napkin-uses).
- **ROCm 10.3 is the default on Windows too**, and the Windows engines are now compiled with it.
- **The installers no longer install the ROCm development files.** `napkin build` asks before installing what it needs;
  `napkin build <model id> --yes` installs without asking.
- `napkin build` gives the same binaries in any folder, so you can compare your build with the SHA-256 of the release.

### Mistral 5 Nano

- **A follow-up in the same conversation reuses the prompt already computed**, in steps of 2,048 tokens. With a prompt of
  3,486 tokens, the first token came in 0.9 s instead of 2.0 s (Windows, `--fast`), with the same text as a full prefill.
- This uses about 30 MiB more GPU memory per slot. In exchange, a new prompt of about 3,400 tokens is read 5% slower than
  in 2.3.0 (2,021 → 1,914 tok/s on Linux); at 7,700 tokens the speed is the same.
- The generated text did not change from 2.3.0 in the prompts compared.

### Qwen models

- The Engram table is read from the SSD with up to 64 threads instead of 16.

### HTTP server

- `POST /v1/completions` sends the prompt to the model as written, without the chat template, and accepts it as text or
  as a list of token ids. Special tokens are left out of the returned text.
- `ignore_eos: true` generates up to `max_tokens` on both `/v1/completions` and `/v1/chat/completions`.
- `cache_prompt: false` computes the whole prompt instead of reusing a cached prefix.
- `/v1/completions` returns log probabilities with `logprobs: N`, or `logprobs: true` and `top_logprobs: N`, up to 20 per
  token, on Qwen4-35B-A3B and Qwen3.8-Flash-Next. They come from the model logits before temperature, `top_p` and
  `top_k`. These requests decode one token at a time, without speculative decoding.

## 2.3.0 (2026-12-22)

Mistral 5 Nano reads prompts about twice as fast and decodes 10 to 27% faster per step. Its engine package is new
(`engine-mistral-5-nano-v5`); the Qwen packages did not change.

### Mistral 5 Nano

Windows 11, `--fast`, one slot, 85 W, against 2.2.0 in the same session:

| | 512 tokens | 4,096 tokens | 8,192 tokens |
|---|---|---|---|
| Cold prefill | 555 → 1,225 tok/s | 875 → 1,804 tok/s | 846 → 1,750 tok/s |
| Decode, default mode | 34.6 → 30.5 ms/step | 35.2 → 30.1 ms/step | 35.5 → 30.7 ms/step |

- Prefill runs in blocks of 4,096 tokens. This uses about 0.38 GiB more GPU memory, already counted when NAPKIN picks
  slots and context.
- Greedy output can differ from 2.2.0 in some words, because the order of the floating-point sums changed. Within 2.3.0
  it is the same with and without speculative decoding.

### HTTP server

The HTTP server, the dashboard and the web chat now come from the `llm-http-server` package, shared with REDLINE.
`napkin serve` keeps its command, its options, the metrics history and the conversations saved in the browser.

#### Before you update

- **Run the installer again after `git pull`.** It adds the new package to `.venv`; without it, `napkin serve` stops and
  says what to run. See [Updating](README.md#updating).
- **Network access now needs a token.** If you start the server with `--host 0.0.0.0`, or any address outside
  `127.0.0.1`, it is refused until you also pass `--allow-external`, `--allowed-hosts` with the names or addresses the
  clients use, and a token in `--token-file` or `NAPKIN_API_TOKEN`. On an isolated machine, `--allow-no-token` replaces
  the token. The default, `127.0.0.1`, needs nothing.
- Behind a reverse proxy, list its host name in `--allowed-hosts`: a request with another `Host` header is refused.
- `python -m napkin.server`, if you call it directly, has English options only, the same as `napkin serve`.
- **The metrics file and the saved conversations are converted once.** It happens on the first start and on the
  first visit of each browser, and nothing is lost. An older version of NAPKIN cannot read them afterwards: keep a
  copy of the metrics file if you may go back.
- **The routes under `/api/` have English names**, and so do their fields. The OpenAI and Anthropic APIs did not
  change. If you have a script that calls the dashboard routes, use the table below.

#### New

- The chat accepts images when the loaded model reads them.
- Both APIs accept PDF files with a text layer.
- The Anthropic API accepts `search_result`, `tool_reference` and `compaction` blocks.
- The dashboard and the chat ask for the token on a login page when the server has one.
- `reasoning_effort` accepts `max`, the same as `xhigh`.

#### Changed

- System messages sent in the middle of a conversation keep their position.
- Attached text is no longer cut at 400,000 characters.
- Stopping the server waits up to 30 seconds for the responses in progress.
- A request must arrive within 60 seconds, and at most 256 connections are open at a time.
- Fields of the wrong type are refused with status 400 instead of being ignored.
- During a model switch, a streamed request gets status 503 (OpenAI) or 529 (Anthropic), not an error inside a 200.
- A client that disconnects while waiting leaves the queue.
- After a long cancelled request, the GPU is released when the idle time ends, even with the queue probe off.
- `run_benchmarks.py --manage-http-8080` no longer stops a server whose state it cannot read, for example one that asks
  for a token.

#### Renamed routes

| Before | Now |
|---|---|
| `GET /api/estado` | `GET /api/state` |
| `GET /api/metricas` (events `metricas` and `fim`) | `GET /api/metrics` (events `metrics` and `end`) |
| `GET /api/historico?janela=` | `GET /api/history?window=` |
| `GET /api/requisicoes?limite=` | `GET /api/requests?limit=` |
| `GET /api/modelos` | `GET /api/models` |
| `GET /api/modelo/troca` | `GET /api/model/switch` |
| `POST /api/modelo/trocar` (`modelo`, `perfil`) | `POST /api/model/switch` (`model`, `profile`) |
| `POST /api/motor/iniciar` | `POST /api/engine/start` |
| `POST /api/anexos/extrair` (`nome`, `conteudo_base64`, `tipo_mime`) | `POST /api/attachments/extract` (`name`, `content_base64`, `mime_type`) |
| header `X-Solicitacao-Local` | header `X-Local-Request` |

The changelog of the `llm-http-server` package has the complete list, with the renamed fields.
