"""Ponto de entrada de `python -m napkin`.

Responsabilidades:
- Invocar `principal()` de `napkin.cli` e propagar o código de saída.

@package napkin
@llmdoc Permite executar `python -m napkin <subcomando>` a partir da raiz ou após instalação via pip.
"""

from __future__ import annotations

from .cli import principal

if __name__ == "__main__":
    raise SystemExit(principal())
