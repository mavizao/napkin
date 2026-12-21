<#
.SYNOPSIS
  Launches Claude Code connected to a local NAPKIN server on Windows 11.

.DESCRIPTION
  Responsabilidades:
  - analisar apenas as opções longas explícitas do atalho (`-Model`, `-Url`, `-ContextTokens`, `-Thinking` e `--`)
    sem `[CmdletBinding()]`, preservando todas as flags curtas/longas do Claude Code (`-p`, `-r`, `-c`, `-d`, `-v`,
    etc.) sem colisão por prefixo com parâmetros do PowerShell;
  - limpar credenciais OAuth/API e seletores de provedor de nuvem (`Bedrock`, `Vertex`, `Foundry`, cabeçalhos customizados)
    apenas no processo atual do PowerShell;
  - apontar a API Anthropic (`ANTHROPIC_BASE_URL`) e todas as faixas de modelo do Claude Code (principal, fast,
    Haiku, Sonnet, Opus e subagentes) para o modelo local servido pelo NAPKIN;
  - configurar a janela de contexto e desativar telemetria/servidores remotos desnecessários;
  - desligar o raciocínio por padrão para maximizar a velocidade de resposta e de aceite especulativo (ou ligá-lo
    quando `-Thinking` é informado);
  - invocar o binário `claude` repassando os argumentos restantes intactos e restaurando o ambiente anterior ao sair.

  @package napkin
  @llmdoc Não usa `[CmdletBinding()]` nem `param(...)` para impedir que o PowerShell capture flags curtas do `claude`
          (como `-p`, `-r`, `-c`, `-d`, `-v`) por prefixo de nome ou parâmetros comuns (`-PipelineVariable`, `-Debug`,
          `-Verbose`). Altera variáveis de ambiente somente na sessão atual do processo, restaurando os valores
          anteriores no `finally`. Textos para a pessoa e opções públicas em inglês; identificadores internos em pt-BR.
#>
$ErrorActionPreference = 'Stop'

$modelo = 'Qwen3.8-Flash-Next'
$endereco = 'http://127.0.0.1:8080'
$contextoMaximo = 262144
$raciocinio = $false
$argumentosRestantes = New-Object System.Collections.Generic.List[string]

function Converter-InteiroContexto([string]$textoBruto) {
  <#
    @param textoBruto Valor textual informado em `-ContextTokens`.
    @return int Inteiro validado na faixa `[4096, 1048576]`.
    @throws RuntimeException Se o valor não for inteiro ou estiver fora de `[4096, 1048576]`.
    @llmdoc Validação fail-loud equivalente a `[ValidateRange(4096, 1048576)]` sem usar `param(...)`.
  #>
  $numero = 0
  if (-not [int]::TryParse($textoBruto, [ref]$numero) -or $numero -lt 4096 -or $numero -gt 1048576) {
    throw "NAPKIN claude-wrapper.ps1: -ContextTokens requires an integer between 4096 and 1048576, got '$textoBruto'."
  }
  return $numero
}

function Converter-BooleanoThinking($valorBruto) {
  <#
    @param valorBruto Valor associado a `-Thinking:<val>` ou `--thinking=<val>`.
    @return bool Estado booleano de ativação do modo thinking.
    @throws RuntimeException Se o valor não puder ser interpretado como booleano.
    @llmdoc Aceita `$true`/`$false`, `true`/`false` e `1`/`0`.
  #>
  if ($valorBruto -is [bool]) {
    return [bool]$valorBruto
  }
  $texto = ([string]$valorBruto).Trim().ToLowerInvariant()
  if ($texto -in @('1', 'true', '$true')) {
    return $true
  }
  if ($texto -in @('0', 'false', '$false')) {
    return $false
  }
  throw "NAPKIN claude-wrapper.ps1: -Thinking expects no value or true/false/1/0, got '$valorBruto'."
}

for ($indice = 0; $indice -lt $args.Count; $indice++) {
  $atual = $args[$indice]
  if ($atual -isnot [string]) {
    $argumentosRestantes.Add([string]$atual)
    continue
  }
  if ($atual -ceq '--') {
    for ($resto = $indice + 1; $resto -lt $args.Count; $resto++) {
      $argumentosRestantes.Add([string]$args[$resto])
    }
    break
  }
  if ($atual -imatch '^(?:-Model|--model)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=' -or ($separador -eq ':' -and $capturado.Length -gt 0)) {
      $valorModelo = $capturado
    } elseif (($indice + 1) -lt $args.Count) {
      $indice++
      $valorModelo = [string]$args[$indice]
    } else {
      throw 'NAPKIN claude-wrapper.ps1: -Model requires a non-empty model ID (e.g. Qwen3.8-Flash-Next, Qwen4-35B-A3B, or Mistral-5-Nano).'
    }
    if ([string]::IsNullOrWhiteSpace($valorModelo)) {
      throw 'NAPKIN claude-wrapper.ps1: -Model requires a non-empty model ID.'
    }
    $modelo = $valorModelo
    continue
  }
  if ($atual -imatch '^(?:-Url|--url)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=' -or ($separador -eq ':' -and $capturado.Length -gt 0)) {
      $valorEndereco = $capturado
    } elseif (($indice + 1) -lt $args.Count) {
      $indice++
      $valorEndereco = [string]$args[$indice]
    } else {
      throw 'NAPKIN claude-wrapper.ps1: -Url requires a non-empty server URL (e.g. http://127.0.0.1:8080).'
    }
    if ([string]::IsNullOrWhiteSpace($valorEndereco)) {
      throw 'NAPKIN claude-wrapper.ps1: -Url requires a non-empty server URL.'
    }
    $endereco = $valorEndereco
    continue
  }
  if ($atual -imatch '^(?:-ContextTokens|--context-tokens)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=' -or ($separador -eq ':' -and $capturado.Length -gt 0)) {
      $textoContexto = $capturado
    } elseif (($indice + 1) -lt $args.Count) {
      $indice++
      $textoContexto = [string]$args[$indice]
    } else {
      throw 'NAPKIN claude-wrapper.ps1: -ContextTokens requires an integer between 4096 and 1048576.'
    }
    $contextoMaximo = Converter-InteiroContexto $textoContexto
    continue
  }
  if ($atual -imatch '^(?:-Thinking|--thinking)(?:([:=])(.*))?$') {
    $separador = if ($Matches.ContainsKey(1)) { $Matches[1] } else { '' }
    $capturado = if ($Matches.ContainsKey(2)) { $Matches[2] } else { '' }
    if ($separador -eq '=') {
      $raciocinio = Converter-BooleanoThinking $capturado
    } elseif ($separador -eq ':') {
      if ($capturado.Length -gt 0) {
        $raciocinio = Converter-BooleanoThinking $capturado
      } elseif (($indice + 1) -lt $args.Count) {
        $indice++
        $raciocinio = Converter-BooleanoThinking $args[$indice]
      } else {
        throw 'NAPKIN claude-wrapper.ps1: -Thinking: requires true/false/1/0.'
      }
    } elseif (($indice + 1) -lt $args.Count -and ($args[$indice + 1] -is [bool])) {
      $indice++
      $raciocinio = [bool]$args[$indice]
    } else {
      $raciocinio = $true
    }
    continue
  }
  $argumentosRestantes.Add($atual)
}

$comandoClaude = Get-Command claude -ErrorAction SilentlyContinue
if (-not $comandoClaude) {
  throw 'NAPKIN claude-wrapper.ps1: Claude Code CLI ("claude") was not found in PATH. Install it first with: npm install -g @anthropic-ai/claude-code'
}

$chavesAmbiente = @(
  'CLAUDE_CODE_OAUTH_TOKEN',
  'ANTHROPIC_API_KEY',
  'CLAUDE_CODE_USE_BEDROCK',
  'CLAUDE_CODE_USE_VERTEX',
  'CLAUDE_CODE_USE_FOUNDRY',
  'ANTHROPIC_CUSTOM_HEADERS',
  'ANTHROPIC_BEDROCK_BASE_URL',
  'ANTHROPIC_VERTEX_BASE_URL',
  'ANTHROPIC_BASE_URL',
  'ANTHROPIC_AUTH_TOKEN',
  'ANTHROPIC_MODEL',
  'ANTHROPIC_SMALL_FAST_MODEL',
  'ANTHROPIC_DEFAULT_HAIKU_MODEL',
  'ANTHROPIC_DEFAULT_SONNET_MODEL',
  'ANTHROPIC_DEFAULT_OPUS_MODEL',
  'CLAUDE_CODE_SUBAGENT_MODEL',
  'CLAUDE_CODE_MAX_CONTEXT_TOKENS',
  'CLAUDE_CODE_AUTO_COMPACT_WINDOW',
  'CLAUDE_AUTOCOMPACT_PCT_OVERRIDE',
  'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC',
  'ENABLE_CLAUDEAI_MCP_SERVERS',
  'CLAUDE_CODE_AUTO_MODE_SERVER',
  'MAX_THINKING_TOKENS',
  'CLAUDE_CODE_DISABLE_THINKING'
)

$anterior = @{}
foreach ($chave in $chavesAmbiente) {
  $item = Get-Item -Path "Env:$chave" -ErrorAction SilentlyContinue
  $anterior[$chave] = if ($null -ne $item) { $item.Value } else { $null }
}

$codigoSaida = 0
try {
  foreach ($chaveLimpar in @(
    'CLAUDE_CODE_OAUTH_TOKEN',
    'ANTHROPIC_API_KEY',
    'CLAUDE_CODE_USE_BEDROCK',
    'CLAUDE_CODE_USE_VERTEX',
    'CLAUDE_CODE_USE_FOUNDRY',
    'ANTHROPIC_CUSTOM_HEADERS',
    'ANTHROPIC_BEDROCK_BASE_URL',
    'ANTHROPIC_VERTEX_BASE_URL'
  )) {
    Remove-Item -Path "Env:$chaveLimpar" -ErrorAction SilentlyContinue
  }

  $env:ANTHROPIC_BASE_URL = $endereco
  $env:ANTHROPIC_AUTH_TOKEN = 'napkin'
  $env:ANTHROPIC_MODEL = $modelo
  $env:ANTHROPIC_SMALL_FAST_MODEL = $modelo
  $env:ANTHROPIC_DEFAULT_HAIKU_MODEL = $modelo
  $env:ANTHROPIC_DEFAULT_SONNET_MODEL = $modelo
  $env:ANTHROPIC_DEFAULT_OPUS_MODEL = $modelo
  $env:CLAUDE_CODE_SUBAGENT_MODEL = $modelo
  $env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = [string]$contextoMaximo
  $env:CLAUDE_CODE_AUTO_COMPACT_WINDOW = [string]$contextoMaximo
  $env:CLAUDE_AUTOCOMPACT_PCT_OVERRIDE = '80'
  $env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'
  $env:ENABLE_CLAUDEAI_MCP_SERVERS = '0'
  $env:CLAUDE_CODE_AUTO_MODE_SERVER = '0'

  if ($raciocinio) {
    Remove-Item Env:MAX_THINKING_TOKENS -ErrorAction SilentlyContinue
    Remove-Item Env:CLAUDE_CODE_DISABLE_THINKING -ErrorAction SilentlyContinue
  } else {
    $env:MAX_THINKING_TOKENS = '0'
    $env:CLAUDE_CODE_DISABLE_THINKING = '1'
  }

  $listaRepasse = $argumentosRestantes.ToArray()
  & $comandoClaude.Source --model $modelo @listaRepasse
  $codigoSaida = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
} finally {
  foreach ($chave in $chavesAmbiente) {
    if ($null -eq $anterior[$chave]) {
      Remove-Item -Path "Env:$chave" -ErrorAction SilentlyContinue
    } else {
      Set-Item -Path "Env:$chave" -Value $anterior[$chave]
    }
  }
}

exit $codigoSaida
