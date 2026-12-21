#!/usr/bin/env bash
# Atalho `napkin.sh` para Linux/WSL: executa `python -m napkin` usando o `.venv` criado por `installer/install.sh`.
#
# Responsabilidades:
# - localizar o `.venv/bin/python` ao lado deste script e repassar argumentos e código de saída intactos;
# - antes da instalação, permitir apenas `./napkin.sh doctor` com o `python3` do sistema para conferir requisitos;
# - falhar com orientação clara para `installer/install.sh` em qualquer outro subcomando antes de instalar.
#
# @package napkin
# @llmdoc Espelho POSIX de `napkin.cmd`. Usa extensão `.sh` porque `napkin/` já é o diretório do pacote Python
#         na raiz do repositório; após `installer/install.sh`, `.venv/bin/napkin` também fica disponível.

set -euo pipefail

raiz="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -x "$raiz/.venv/bin/python" ]]; then
  exec "$raiz/.venv/bin/python" -m napkin "$@"
fi

if [[ "${1:-}" != "doctor" ]]; then
  printf 'napkin: NAPKIN is not installed yet. Check this machine with: %s/napkin.sh doctor\n' "$raiz" >&2
  printf 'napkin: then install with: %s/installer/install.sh\n' "$raiz" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  printf 'napkin: python3 (>= 3.12) not found. Install Python 3.12+ first.\n' >&2
  exit 1
fi

export PYTHONPATH="$raiz${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m napkin "$@"
