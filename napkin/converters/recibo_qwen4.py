"""Recibo da conversão do Qwen4 e registro de qual MTP está na pasta de pesos.

Responsabilidades:
- Ler `conversao-qwen4.json`, gravado por `conversor_qwen4.py`;
- Dizer se a pasta já tem o MTP que o catálogo pede e registrar uma troca.

@package napkin.converters.recibo_qwen4
@llmdoc Só biblioteca padrão: o `napkin pull` consulta o recibo antes de saber se o NumPy está instalado.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

NOME_RECIBO = "conversao-qwen4.json"
"""Nome do recibo dentro da pasta de pesos."""


def ler_recibo(pasta: Path) -> dict:
    """Lê o recibo da conversão.

    @param pasta Pasta dos pesos convertidos.
    @return dict Conteúdo do recibo, ou vazio sem o arquivo ou com um JSON inválido.
    @llmdoc Recibo ilegível só faz o MTP ser baixado de novo; os pesos não dependem dele.
    """
    try:
        recibo = json.loads((pasta / NOME_RECIBO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return recibo if isinstance(recibo, dict) else {}


def mtp_atualizado(pasta: Path, *, repositorio: str, revisao: str) -> bool:
    """Diz se a pasta já tem o MTP da revisão pedida.

    @param pasta Pasta dos pesos convertidos.
    @param repositorio Repositório de onde o MTP deve vir.
    @param revisao Commit SHA de 40 hex.
    @return bool Verdadeiro quando o recibo registra esse MTP.
    @llmdoc Pasta sem o registro tem o MTP que veio no checkpoint da AMD.
    """
    return ler_recibo(pasta).get("mtp") == {"repositorio": repositorio, "revisao": revisao}


def registrar_mtp(pasta: Path, *, repositorio: str, revisao: str) -> None:
    """Registra no recibo o MTP que acabou de ser gravado na pasta.

    @param pasta Pasta dos pesos convertidos.
    @param repositorio Repositório de origem do MTP.
    @param revisao Commit SHA de 40 hex.
    @return None
    @llmdoc Troca atômica do arquivo; o resto do recibo fica como está.
    """
    recibo = ler_recibo(pasta)
    recibo["mtp"] = {"repositorio": repositorio, "revisao": revisao}
    _gravar_recibo(pasta, recibo)


def esquecer_mtp(pasta: Path) -> None:
    """Tira do recibo o registro do MTP, antes de uma gravação que pode mudá-lo.

    @param pasta Pasta dos pesos convertidos.
    @return None
    @llmdoc Se a gravação parar no meio, a pasta conta como desatualizada e o próximo `napkin pull` troca o MTP de novo.
    """
    recibo = ler_recibo(pasta)
    if recibo.pop("mtp", None) is not None:
        _gravar_recibo(pasta, recibo)


def _gravar_recibo(pasta: Path, recibo: dict) -> None:
    """Grava o recibo com troca atômica do arquivo.

    @param pasta Pasta dos pesos convertidos.
    @param recibo Conteúdo inteiro.
    @return None
    @llmdoc Uma queda no meio deixa o recibo anterior.
    """
    provisorio = (pasta / NOME_RECIBO).with_suffix(".tmp")
    provisorio.write_text(json.dumps(recibo, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(provisorio, pasta / NOME_RECIBO)
