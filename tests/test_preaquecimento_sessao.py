"""Prova local da fronteira do n-grama no pré-aquecimento Engram de um sufixo.

Responsabilidades: conferir que o trabalhador pede só as páginas dos tokens do sufixo e que um plano maior que o
sufixo é recusado.

@package testes
@llmdoc Usa dublês do mapa e do pedido de páginas; não acessa Windows, pesos reais ou GPU.
"""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from napkin.server.motor import preaquecimento_engram as engram


def test_fronteira_absoluta_do_ngram():
    """Verifica as páginas pedidas pelo trabalhador real no primeiro pedaço do sufixo.

    @return None
    @llmdoc Os dois tokens guardados no KV entram no n-grama, mas o prefixo não tem páginas pedidas à parte.
    """
    tokens = [19, 27, 33, 45, 59]
    tamanhos = [251] * 16
    constantes = engram.ConstantesPLE([3, 11, 41], tamanhos, [251 * i for i in range(16)])
    recebeu = Event()
    mapa = SimpleNamespace(constantes=constantes, eos=0, faixas=Mock(return_value=([(0, 0, 4096)], 1)))
    pedido = Mock()
    pedido.pedir.side_effect = lambda _: recebeu.set() or 0
    aquecedor = engram.PreaquecimentoEngram.__new__(engram.PreaquecimentoEngram)
    aquecedor.mapa, aquecedor.pedido = mapa, pedido
    tarefa = aquecedor.iniciar(tokens, [3], base=2)
    try:
        assert recebeu.wait(2), "worker did not reach the page request"
    finally:
        recibo = tarefa.encerrar()
    assert recibo["error"] is None
    assert [(p["start"], p["end"]) for p in recibo["per_chunk"]] == [(2, 5)]
    ids = sorted({r for i in (2, 3, 4) for r in engram.ids_ngram_token(constantes, *tokens[i-2:i+1], eos=0)})
    mapa.faixas.assert_called_once()
    assert mapa.faixas.call_args.args[0].tolist() == ids
    with pytest.raises(ValueError, match="suffix"):
        aquecedor.iniciar(tokens, [5], base=2)
