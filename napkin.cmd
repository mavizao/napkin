@echo off
rem Comando `napkin` do Windows: roda `python -m napkin` com o .venv criado por installer\install.ps1.
rem Responsabilidades: localizar o .venv ao lado deste arquivo e repassar argumentos e código de saída.
rem @package napkin
rem @llmdoc Funciona chamado da pasta do NAPKIN ou com ela no PATH (%~dp0 é a pasta deste arquivo).
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo napkin: %~dp0.venv not found; run installer\install.ps1 first. 1>&2
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m napkin %*
exit /b %ERRORLEVEL%
