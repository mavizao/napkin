# Changelog

Versions up to 2.2.0 are described in the [releases page](https://github.com/mavizao/napkin/releases).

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
  [Which ROCm NAPKIN Uses](README.md#which-rocm-napkin-uses).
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
