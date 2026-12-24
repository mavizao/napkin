"""Provas de CPU do cache JSON/Jinja2 e da detokenização incremental do montador.

Responsabilidades:
- Validar cache e invalidação por stat de ids_eos e montar_prompt;
- Validar o MontadorTexto em texto UTF-8 multibyte com paradas.

@package testes
@llmdoc Só CPU: nenhum teste abre o motor.
"""
from __future__ import annotations

import json
from pathlib import Path

from napkin.server import serve_395
from napkin.server.motor.montador import MontadorTexto


def test_cache_eos_e_template_invalida_ao_alterar(tmp_path: Path):
    """Cache reutiliza leitura e invalida automaticamente quando o arquivo muda no disco."""
    gen = tmp_path / "generation_config.json"
    tok = tmp_path / "tokenizer_config.json"
    gen.write_text(json.dumps({"eos_token_id": [1, 2]}))
    tok.write_text(json.dumps({"chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"}))

    assert serve_395.ids_eos(tmp_path) == frozenset({1, 2})
    assert serve_395.montar_prompt(tmp_path, [{"role": "user", "content": "oi"}]) == "user:oi|"

    # Altera conteúdo (tamanho e mtime diferentes) → deve invalidar cache
    gen.write_text(json.dumps({"eos_token_id": [7, 8, 9]}))
    tok.write_text(json.dumps({"chat_template": "NOVO:{% for m in messages %}{{ m.content }}{% endfor %}"}))
    assert serve_395.ids_eos(tmp_path) == frozenset({7, 8, 9})
    assert serve_395.montar_prompt(tmp_path, [{"role": "user", "content": "oi"}]) == "NOVO:oi"


def test_montador_texto_incremental_utf8_e_paradas():
    """MontadorTexto decodifica em O(1) amortizado com paridade exata em UTF-8 multibyte e paradas."""
    texto = "Olá, coração 🚀! FIM_AQUI ignorado"
    bruto = texto.encode("utf-8")
    mapa = {i + 1: bytes([b]) for i, b in enumerate(bruto)}

    class _Tok:
        def __init__(self):
            self.maior = 0

        def decodificar(self, ids: list[int]) -> str:
            self.maior = max(self.maior, len(ids))
            return b"".join(mapa[i] for i in ids).decode("utf-8", errors="replace")

    tok = _Tok()
    montador = MontadorTexto(tok, ["FIM_AQUI"])
    partes = []
    parou = False
    for idx in range(1, len(bruto) + 1):
        delta, parou = montador.adicionar(idx)
        partes.append(delta)
        if parou:
            break
    assert parou is True
    assert "".join(partes) == "Olá, coração 🚀! "
    assert tok.maior <= 6
