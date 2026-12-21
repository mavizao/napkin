#!/usr/bin/env bash
# Atalho Linux/WSL para iniciar o Claude Code CLI conectado ao servidor local do NAPKIN.
#
# Responsabilidades:
# - analisar apenas as opções longas explícitas (`--model`, `--url`, `--context-tokens`, `--thinking` e `--`),
#   repassando intactas todas as demais flags curtas/longas do Claude Code (`-p`, `-r`, `-c`, `-d`, `-v`, etc.);
# - limpar credenciais OAuth/API e provedores de nuvem apenas no ambiente do processo filho;
# - apontar `ANTHROPIC_BASE_URL` e todas as faixas de modelo do Claude Code para o servidor NAPKIN local;
# - desligar o modo thinking por padrão (ou ativá-lo com `--thinking`) e invocar `claude` via `exec`.
#
# @package napkin
# @llmdoc Paridade exata com `claude-wrapper.ps1`. Nome `claude-wrapper.sh` evita qualquer colisão de PATH
#         com o binário `claude` do Claude Code. Mensagens ao usuário em inglês; identificadores internos em pt-BR.

set -euo pipefail

modelo="Qwen3.8-Flash-Next"
endereco="http://127.0.0.1:8080"
contexto_maximo=262144
raciocinio=0
argumentos_restantes=()

falhar() {
  # Imprime erro padronizado em stderr e encerra com código 1.
  # @param $1 Mensagem descritiva em inglês.
  # @llmdoc Fail-loud para argumentos inválidos ou binário `claude` ausente.
  printf 'NAPKIN claude-wrapper.sh: %s\n' "$1" >&2
  exit 1
}

validar_contexto() {
  # Valida inteiro decimal sem zeros à esquerda na faixa [4096, 1048576].
  # @param $1 Valor textual informado em `--context-tokens`.
  # @llmdoc Rejeita não-inteiros, zeros à esquerda (evitando octal no bash) e valores fora da faixa suportada.
  local bruto="$1"
  if [[ ! "$bruto" =~ ^[1-9][0-9]{0,6}$ ]] || (( 10#$bruto < 4096 || 10#$bruto > 1048576 )); then
    falhar "--context-tokens requires an integer between 4096 and 1048576, got '$bruto'."
  fi
  contexto_maximo="$bruto"
}

interpretar_booleano() {
  # Converte true/false/1/0 em 1/0.
  # @param $1 Valor associado a `--thinking=<val>`.
  # @llmdoc Fail-loud para valores fora de true/false/1/0.
  local v
  v="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    1|true) raciocinio=1 ;;
    0|false) raciocinio=0 ;;
    *) falhar "--thinking expects no value or true/false/1/0, got '$1'." ;;
  esac
}

while (( $# > 0 )); do
  atual="$1"
  shift
  case "$atual" in
    --)
      while (( $# > 0 )); do
        argumentos_restantes+=("$1")
        shift
      done
      break
      ;;
    --model|-Model)
      (( $# > 0 )) || falhar "--model requires a non-empty model ID (e.g. Qwen3.8-Flash-Next, Qwen4-35B-A3B, or Mistral-5-Nano)."
      [[ -n "${1// }" ]] || falhar "--model requires a non-empty model ID."
      modelo="$1"
      shift
      ;;
    --model=*|-Model=*|-Model:*)
      val="${atual#*[=:]}"
      [[ -n "${val// }" ]] || falhar "--model requires a non-empty model ID."
      modelo="$val"
      ;;
    --url|-Url)
      (( $# > 0 )) || falhar "--url requires a non-empty server URL (e.g. http://127.0.0.1:8080)."
      [[ -n "${1// }" ]] || falhar "--url requires a non-empty server URL."
      endereco="$1"
      shift
      ;;
    --url=*|-Url=*|-Url:*)
      val="${atual#*[=:]}"
      [[ -n "${val// }" ]] || falhar "--url requires a non-empty server URL."
      endereco="$val"
      ;;
    --context-tokens|-ContextTokens)
      (( $# > 0 )) || falhar "--context-tokens requires an integer between 4096 and 1048576."
      validar_contexto "$1"
      shift
      ;;
    --context-tokens=*|-ContextTokens=*|-ContextTokens:*)
      validar_contexto "${atual#*[=:]}"
      ;;
    --thinking|-Thinking)
      raciocinio=1
      ;;
    --thinking=*|-Thinking=*|-Thinking:*)
      interpretar_booleano "${atual#*[=:]}"
      ;;
    *)
      argumentos_restantes+=("$atual")
      ;;
  esac
done

binario_claude="$(command -v claude || true)"
if [[ -z "$binario_claude" ]]; then
  falhar 'Claude Code CLI ("claude") was not found in PATH. Install it first with: npm install -g @anthropic-ai/claude-code'
fi

unset CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_API_KEY CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX \
      CLAUDE_CODE_USE_FOUNDRY ANTHROPIC_CUSTOM_HEADERS ANTHROPIC_BEDROCK_BASE_URL ANTHROPIC_VERTEX_BASE_URL

export ANTHROPIC_BASE_URL="$endereco"
export ANTHROPIC_AUTH_TOKEN="napkin"
export ANTHROPIC_MODEL="$modelo"
export ANTHROPIC_SMALL_FAST_MODEL="$modelo"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$modelo"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$modelo"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$modelo"
export CLAUDE_CODE_SUBAGENT_MODEL="$modelo"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$contexto_maximo"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="$contexto_maximo"
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="80"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"
export ENABLE_CLAUDEAI_MCP_SERVERS="0"
export CLAUDE_CODE_AUTO_MODE_SERVER="0"

if (( raciocinio == 1 )); then
  unset MAX_THINKING_TOKENS CLAUDE_CODE_DISABLE_THINKING
else
  export MAX_THINKING_TOKENS="0"
  export CLAUDE_CODE_DISABLE_THINKING="1"
fi

exec "$binario_claude" --model "$modelo" "${argumentos_restantes[@]}"
