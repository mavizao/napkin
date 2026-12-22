# Changelog

Versions up to 2.2.0 are described in the [releases page](https://github.com/mavizao/napkin/releases).

## Unreleased

The HTTP server, the dashboard and the web chat now come from the `llm-http-server` package, shared with REDLINE.
`napkin serve` keeps its command, its options, the metrics history and the conversations saved in the browser.

### Before you update

- **Run the installer again after `git pull`.** It adds the new package to `.venv`; without it, `napkin serve` stops and
  says what to run. See [Updating](README.md#updating).
- **Network access now needs a token.** If you start the server with `--host 0.0.0.0`, or any address outside
  `127.0.0.1`, it is refused until you also pass `--allow-external`, `--allowed-hosts` with the names or addresses the
  clients use, and a token in `--token-file` or `NAPKIN_API_TOKEN`. On an isolated machine, `--allow-no-token` replaces
  the token. The default, `127.0.0.1`, needs nothing.
- Behind a reverse proxy, list its host name in `--allowed-hosts`: a request with another `Host` header is refused.
- `python -m napkin.server`, if you call it directly, has English options only, the same as `napkin serve`.

### New

- The chat accepts images when the loaded model reads them.
- Both APIs accept PDF files with a text layer.
- The Anthropic API accepts `search_result`, `tool_reference` and `compaction` blocks.
- The dashboard and the chat ask for the token on a login page when the server has one.
- `reasoning_effort` accepts `max`, the same as `xhigh`.

### Changed

- System messages sent in the middle of a conversation keep their position.
- Attached text is no longer cut at 400,000 characters.
- Stopping the server waits up to 30 seconds for the responses in progress.
- A request must arrive within 60 seconds, and at most 256 connections are open at a time.
- Fields of the wrong type are refused with status 400 instead of being ignored.
- During a model switch, a streamed request gets status 503 (OpenAI) or 529 (Anthropic), not an error inside a 200.
- A client that disconnects while waiting leaves the queue.

The changelog of the `llm-http-server` package has the complete list.
