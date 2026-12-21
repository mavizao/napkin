"""Provas de CPU de A1.7a (detokenização incremental e cache JSON/Jinja2) e A1.7d (resiliência da sonda wsl.exe).

Responsabilidades:
- Validar paridade caractere a caractere de responder_IDs incremental vs legado em texto UTF-8 multibyte, PHP,
  emojis 4-byte e tokens especiais;
- Validar cache e invalidação por stat de ids_eos e montar_prompt;
- Validar retentativa transitória, fail-closed em código 2 e em esgotamento, e retorno imediato em motivo real na
  SondaFilaGPU.

@package testes
@llmdoc Parte das provas de CPU obrigatórias da Frente 1 (A1.7a + A1.7d).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from napkin.server import serve_395
from napkin.server.motor import cessao
from napkin.server.motor.montador import MontadorTexto
from napkin.server.motor.protocolo_lote import OPCOES_ROTA_NPU
from napkin.server.motor.real import ROTAS_LOTE


class _TokenizadorByteSimulado:
    """Tokenizador determinístico que divide bytes UTF-8 por token (inclusive multibyte quebrado).

    @llmdoc Simula fielmente a emissão de U+FFFD quando uma sequência UTF-8 multibyte fica incompleta.
    """

    def __init__(self, mapa_bytes: dict[int, bytes]):
        self._mapa = mapa_bytes
        self.chamadas_decode = 0
        self.maior_entrada = 0

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        self.chamadas_decode += 1
        self.maior_entrada = max(self.maior_entrada, len(ids))
        bruto = b"".join(self._mapa[i] for i in ids)
        return bruto.decode("utf-8", errors="replace")


class _HostSimulado:
    """Host mínimo de teste que emite uma lista fixa de tokens e aceita encerrar_requisicao."""

    def __init__(self, saida_ids: list[int]):
        self._saida = list(saida_ids)
        self._idx = 0
        self.encerrado = False
        self.usa_MTP = False
        self.prefill_m = 1

    def passo(self, token, posicao):
        del token, posicao
        if self._idx >= len(self._saida):
            return 999
        val = self._saida[self._idx]
        self._idx += 1
        return val

    def encerrar_requisicao(self):
        self.encerrado = True


def test_detokenizacao_incremental_paridade_utf8_e_o1():
    """Incremental produz exatamente a mesma string que o legado com tamanho de decode O(1)."""
    texto = "Olá, coração! Código PHP: <?php echo 'ação 🚀🎉'; ?> <think>raciocínio</think>"
    bruto = texto.encode("utf-8")
    # 1 byte por token para forçar múltiplos U+FFFD em caracteres de 2, 3 e 4 bytes!
    mapa = {i + 1: bytes([b]) for i, b in enumerate(bruto)}
    ids_gerados = list(range(1, len(bruto) + 1))

    tok_inc = _TokenizadorByteSimulado(mapa)
    tok_leg = _TokenizadorByteSimulado(mapa)
    saida_inc = "".join(serve_395.responder_IDs(_HostSimulado(ids_gerados), tok_inc, [10], frozenset({999}), len(ids_gerados) + 2, detokenizacao_incremental=True))
    saida_leg = "".join(serve_395.responder_IDs(_HostSimulado(ids_gerados), tok_leg, [10], frozenset({999}), len(ids_gerados) + 2, detokenizacao_incremental=False))

    assert saida_inc == texto
    assert saida_inc == saida_leg
    assert tok_inc.maior_entrada <= 6
    assert tok_leg.maior_entrada == len(ids_gerados)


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


def test_sonda_wsl_validacao_parametros():
    """Parâmetros inválidos na SondaFilaGPU lançam ValueError."""
    with pytest.raises(ValueError):
        cessao.SondaFilaGPU(tentativas=0)
    with pytest.raises(ValueError):
        cessao.SondaFilaGPU(espera_entre_tentativas_s=-0.1)
    with pytest.raises(ValueError):
        cessao.SondaFilaGPU(modo="invalido")


def test_sonda_wsl_recupera_de_timeout_transitorio():
    """Duas falhas transitórias seguidas de sucesso devolvem None sem ErroSonda."""
    sonda = cessao.SondaFilaGPU(tentativas=3, espera_entre_tentativas_s=0.0)
    res_ok = subprocess.CompletedProcess([], 0, stdout=b'{"motivo": null}\n', stderr=b"")
    efeitos = [subprocess.TimeoutExpired("wsl.exe", 15.0), subprocess.TimeoutExpired("wsl.exe", 15.0), res_ok]
    with mock.patch.object(cessao.os, "name", "nt"), \
         mock.patch.object(cessao, "caminho_no_wsl", return_value="/root/cessao.py"), \
         mock.patch.object(cessao.subprocess, "run", side_effect=efeitos) as mrun:
        assert sonda() is None
        assert mrun.call_count == 3
        assert sonda.falhas_transitorias == 2


def test_sonda_wsl_motivo_real_sem_retentativa():
    """Motivo real da fila retorna na 1ª chamada sem nenhuma retentativa."""
    sonda = cessao.SondaFilaGPU(tentativas=3, espera_entre_tentativas_s=0.0)
    res_motivo = subprocess.CompletedProcess([], 0, stdout=b'{"motivo": "manual request"}\n', stderr=b"")
    with mock.patch.object(cessao.os, "name", "nt"), \
         mock.patch.object(cessao, "caminho_no_wsl", return_value="/root/cessao.py"), \
         mock.patch.object(cessao.subprocess, "run", return_value=res_motivo) as mrun:
        assert sonda() == "manual request"
        assert mrun.call_count == 1
        assert sonda.falhas_transitorias == 0


def test_sonda_wsl_codigo2_falha_imediata():
    """Código 2 (ErroSonda interno do Linux) falha na 1ª tentativa sem retentativa."""
    sonda = cessao.SondaFilaGPU(tentativas=3, espera_entre_tentativas_s=0.0)
    res_err2 = subprocess.CompletedProcess([], 2, stdout=b"", stderr=b"ErroSonda: /proc ilegivel")
    with mock.patch.object(cessao.os, "name", "nt"), \
         mock.patch.object(cessao, "caminho_no_wsl", return_value="/root/cessao.py"), \
         mock.patch.object(cessao.subprocess, "run", return_value=res_err2) as mrun:
        with pytest.raises(cessao.ErroSonda):
            sonda()
        assert mrun.call_count == 1


def test_sonda_wsl_falha_persistente_fail_closed():
    """Três timeouts consecutivos falham com ErroSonda (fail-closed)."""
    sonda = cessao.SondaFilaGPU(tentativas=3, espera_entre_tentativas_s=0.0)
    with mock.patch.object(cessao.os, "name", "nt"), \
         mock.patch.object(cessao, "caminho_no_wsl", return_value="/root/cessao.py"), \
         mock.patch.object(cessao.subprocess, "run", side_effect=subprocess.TimeoutExpired("wsl.exe", 15.0)) as mrun:
        with pytest.raises(cessao.ErroSonda, match="3 attempts"):
            sonda()
        assert mrun.call_count == 3
        assert sonda.falhas_transitorias == 3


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


def test_opcoes_rota_npu_inclui_npu_entrada_e_politica_lote():
    """ROTAS_LOTE mantém NPU_entrada da produção e OPCOES_ROTA_NPU aceita prefill_NPU_politica_lote."""
    assert "NPU_entrada" in ROTAS_LOTE
    assert "prefill_NPU_politica_lote" in OPCOES_ROTA_NPU

