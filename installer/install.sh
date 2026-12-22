#!/usr/bin/env bash
# Instalador Linux/WSL do ambiente NAPKIN (Fase 1A GPU-only via ROCm, sem PyTorch).
#
# Responsabilidades:
# - conferir Linux e Python 3.12+ (`python3` + módulo `venv`);
# - criar `.venv` na raiz do repositório, instalar `requirements.txt` (com o servidor HTTP, `llm-http-server`, do
#   PyPI) e o próprio NAPKIN em modo editável
#   (`--no-deps --editable`), disponibilizando `.venv/bin/napkin` e `./napkin.sh`;
# - opcionalmente instalar os wheels Linux do ROCm SDK 10.3 (`--install-rocm-wheel`) quando ROCm de sistema
#   (`/opt/rocm`) ou `$ROCM_PATH` não estiverem presentes;
# - executar `napkin doctor` ao final e exibir os próximos passos: `./napkin.sh pull` baixa os pesos e o motor já
#   compilado, e `./napkin.sh build` é a alternativa para quem quer compilar.
#
# @package napkin.installer
# @llmdoc Não altera permissões do sistema nem instala pacotes apt como root. Funciona tanto em Linux bare-metal
#         (`/dev/kfd` + `/opt/rocm`) quanto em WSL2 (`/dev/dxg` + ROCm SDK). Mensagens ao usuário em inglês;
#         identificadores internos em pt-BR. Pode rodar de novo a cada atualização: o `.venv` existente é mantido.

set -euo pipefail

raiz="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
instalar_wheel_rocm=0
# ROCm 10.3 (índice de candidatas da AMD): o 10.2.0 trava no WSL2 (ROCm/TheRock#10097).
indice_rocm="https://rc.repo.amd.com/rocm/whl-next/"
versao_rocm="10.3.0rc1"

parar() {
  # Encerra a instalação com mensagem descritiva em stderr.
  # @param $1 Motivo da falha.
  printf 'NAPKIN installer: %s\n' "$1" >&2
  exit 1
}

while (( $# > 0 )); do
  case "$1" in
    --root)
      (( $# >= 2 )) || parar "--root requires a directory path."
      raiz="$2"
      shift 2
      ;;
    --install-rocm-wheel)
      instalar_wheel_rocm=1
      shift
      ;;
    -h|--help)
      printf 'Usage: %s [--root <repo-dir>] [--install-rocm-wheel]\n' "$0"
      exit 0
      ;;
    *)
      parar "unknown argument: $1"
      ;;
  esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
  parar "this installer targets Linux / WSL2 (found $(uname -s)). On Windows 11 use installer\\install.ps1."
fi

if ! command -v python3 >/dev/null 2>&1; then
  parar "python3 (>= 3.12) not found. Install Python 3.12+ and python3-venv first."
fi

if ! python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"; then
  ver="$(python3 -c 'import sys; print(sys.version.split()[0])')"
  parar "Python 3.12+ is required (found $ver)."
fi

ambiente="$raiz/.venv"
if [[ ! -d "$ambiente" ]]; then
  printf 'Creating %s\n' "$ambiente"
  python3 -m venv "$ambiente" || parar "could not create $ambiente (install python3-venv if missing)."
fi

py="$ambiente/bin/python"
printf 'Installing Python dependencies\n'
"$py" -m pip install --upgrade pip || parar "pip upgrade failed."
"$py" -m pip install -r "$raiz/requirements.txt" || parar "pip install of requirements.txt failed."

printf 'Installing NAPKIN into the environment (editable)\n'
"$py" -m pip install --no-deps --editable "$raiz" || parar "pip install of NAPKIN failed."

if (( instalar_wheel_rocm == 1 )); then
  printf 'Installing ROCm SDK %s for gfx1151 from %s\n' "$versao_rocm" "$indice_rocm"
  "$py" -m pip install --index-url "$indice_rocm" "rocm[libraries,devel,device-gfx1151]==$versao_rocm" \
    || parar "ROCm SDK $versao_rocm wheel install failed."
fi

chmod +x "$raiz/napkin.sh" "$raiz/claude-wrapper.sh" "$raiz/installer/install.sh" 2>/dev/null || true

printf 'Checking this machine\n'
set +e
"$py" -m napkin doctor
codigo_doctor=$?
set -e

printf '\nInstallation done. Next steps from %s:\n' "$raiz"
printf '  ./napkin.sh pull                       # menu: downloads the weights and the prebuilt engine\n'
printf '  ./napkin.sh resident --fast --model <model id>\n'
printf '  ./napkin.sh serve --model <model id> --no-npu\n'
printf 'After a git pull, run this installer again: a new version may need new Python packages.\n'
printf 'To compile the engine yourself, run ./napkin.sh build <model id> after the pull.\n'
exit "$codigo_doctor"
