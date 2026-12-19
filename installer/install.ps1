<#
.SYNOPSIS
  Installs the NAPKIN toolchain on Windows 11 and checks the machine.

.DESCRIPTION
  Responsabilidades:
  - conferir o PowerShell, o Windows e o Python 3.12 (pelo lançador py);
  - criar o ambiente .venv do repositório com o Python 3.12, instalar nele todas as dependências do
    requirements.txt e o próprio NAPKIN em modo editável, para que `python -m napkin` funcione de qualquer pasta;
  - instalar no mesmo ambiente o ROCm SDK do índice oficial da AMD para Windows (whl-next), na versão com que o
    motor é compilado e medido, com as bibliotecas, o devel (compilador e cabeçalhos) e os kernels do gfx1151;
  - conferir o ROCm SDK instalado, rodar `napkin doctor` e mostrar o maior modelo do catálogo que cabe nesta
    máquina (`napkin pull --recommend-only`), sem baixar nada.

  @package napkin.installer
  @llmdoc Não altera BIOS, drivers, energia nem variáveis de ambiente do sistema: isso o doctor só aponta. O ROCm
          vem do índice https://stable.repo.amd.com/rocm/whl-next/ (o dos ROCm 10.x; o gfx1151 é escolhido pelo
          extra device-gfx1151, não por um índice próprio), fixado em $VersaoROCm, a versão do SDK com que o motor
          é compilado e testado (as wheels são py3-none, servem ao Python 3.12 deste ambiente). Aceita qualquer
          Windows 11 (build 22000 ou maior). O índice da AMD entra só no pip do ROCm (--index-url); as demais dependências vêm do PyPI.
          O NAPKIN entra com --editable e --no-deps: o código continua lido da pasta do repositório (as pastas
          weights\ e kernels\ seguem relativas a ela) e as dependências vêm só do requirements.txt.
          Falha com mensagem explícita em cada pré-requisito ausente. Textos para a pessoa em inglês;
          identificadores em português.
#>
[CmdletBinding()]
param(
  # Pasta do repositório (padrão: a pasta acima deste script).
  [string]$Raiz = (Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = 'Stop'

# Índice oficial da AMD para as wheels do ROCm 10.x no Windows e a versão do SDK com que o motor é compilado.
$IndiceROCm = 'https://stable.repo.amd.com/rocm/whl-next/'
$VersaoROCm = '10.2.0'

<#
  Interrompe a instalação com uma mensagem.
  @param Mensagem Texto para a pessoa.
  @return Nada (lança).
  @llmdoc Usado em cada pré-requisito ausente.
#>
function Parar([string]$Mensagem) {
  throw "NAPKIN installer: $Mensagem"
}

if ($PSVersionTable.PSVersion.Major -lt 5) { Parar 'PowerShell 5.1 or newer is required.' }
$so = Get-CimInstance Win32_OperatingSystem
if ([int]$so.BuildNumber -lt 22000) { Parar "Windows 11 is required (found build $($so.BuildNumber))." }

$lancador = Get-Command py -ErrorAction SilentlyContinue
if (-not $lancador) { Parar 'Python launcher (py) not found. Install Python 3.12 from python.org.' }
& py -3.12 -c "import sys" 2>$null
if ($LASTEXITCODE -ne 0) { Parar 'Python 3.12 not found. Install Python 3.12 from python.org.' }

$ambiente = Join-Path $Raiz '.venv'
if (-not (Test-Path $ambiente)) {
  Write-Host "Creating $ambiente (Python 3.12)"
  & py -3.12 -m venv $ambiente
  if ($LASTEXITCODE -ne 0) { Parar 'could not create the virtual environment.' }
}
$python = Join-Path $ambiente 'Scripts\python.exe'

Write-Host 'Installing Python dependencies'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Parar 'pip upgrade failed.' }
& $python -m pip install -r (Join-Path $Raiz 'requirements.txt')
if ($LASTEXITCODE -ne 0) { Parar 'pip install of requirements.txt failed.' }

Write-Host 'Installing NAPKIN into the environment (editable)'
& $python -m pip install --no-deps --editable $Raiz
if ($LASTEXITCODE -ne 0) { Parar 'pip install of NAPKIN failed.' }

Write-Host "Installing ROCm SDK $VersaoROCm for gfx1151 from $IndiceROCm"
& $python -m pip install --index-url $IndiceROCm "rocm[libraries,devel,device-gfx1151]==$VersaoROCm"
if ($LASTEXITCODE -ne 0) { Parar "ROCm SDK $VersaoROCm install from $IndiceROCm failed." }

$instalada = & $python -c "import importlib.metadata as m; print(m.version('rocm-sdk-core'))" 2>$null
if ($LASTEXITCODE -ne 0 -or $instalada -ne $VersaoROCm) {
  Parar "ROCm SDK $VersaoROCm not found after install (rocm-sdk-core reports '$instalada')."
}

Write-Host 'Checking this machine'
& $python -m napkin doctor
$codigoDoctor = $LASTEXITCODE

Write-Host 'Choosing the largest model that fits'
& $python -m napkin pull --recommend-only
if ($LASTEXITCODE -ne 0) { Parar 'no measured model fits this machine (see the doctor output above).' }
Write-Host "Download it with: .\napkin pull (from $Raiz; add $Raiz to PATH to run 'napkin' from any folder)"
exit $codigoDoctor
