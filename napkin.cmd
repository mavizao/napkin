@echo off
rem Comando `napkin` do Windows: roda `python -m napkin` com o .venv criado por installer\install.ps1.
rem Responsabilidades: localizar o .venv ao lado deste arquivo e repassar argumentos e código de saída; antes da
rem instalação, rodar só o `napkin doctor` com o Python 3.12 do sistema, para conferir os requisitos logo após o clone.
rem @package napkin
rem @llmdoc Funciona chamado da pasta do NAPKIN ou com ela no PATH (%~dp0 é a pasta deste arquivo). Sem o .venv,
rem         só `doctor` roda (o módulo dele usa apenas a biblioteca padrão), pelo lançador `py -3.12` e com a pasta
rem         do NAPKIN como diretório atual, porque o pacote ainda não está instalado; qualquer outro subcomando
rem         falha pedindo o instalador. Sem o Python 3.12, falha dizendo como instalá-lo. Depois da instalação,
rem         `.\napkin` acha antes o napkin.exe que o instalador copia para esta pasta (o Windows prefere .exe a .cmd),
rem         porque Ctrl+C num arquivo de lote faz o cmd perguntar "Terminate batch job (Y/N)?"; o ramo do .venv
rem         abaixo só roda se esse .exe faltar.
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" -m napkin %*
  exit /b %ERRORLEVEL%
)
if /i not "%~1"=="doctor" (
  echo napkin: NAPKIN is not installed yet. Check this machine with: napkin doctor 1>&2
  echo napkin: then install with: powershell -ExecutionPolicy Bypass -File "%~dp0installer\install.ps1" 1>&2
  exit /b 1
)
py -3.12 -c "import sys" >nul 2>&1
if errorlevel 1 (
  echo napkin: Python 3.12 not found. Install it with: winget install -e --id Python.Python.3.12 1>&2
  echo napkin: then open a new terminal and run napkin doctor again. 1>&2
  exit /b 1
)
pushd "%~dp0"
py -3.12 -m napkin %*
set codigo=%ERRORLEVEL%
popd
exit /b %codigo%
