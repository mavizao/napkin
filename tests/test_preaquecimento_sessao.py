"""Prova local dos ganchos do pré-aquecimento Engram na sessão aberta.

Responsabilidades: comparar as linhas do residente falso com a opção ligada e desligada,
conferir as bases do KV e a fronteira do n-grama, e verificar a limpeza em saídas antecipadas.

@package testes
@llmdoc Só usa o residente falso e arquivos temporários; não acessa Windows, pesos reais ou GPU.
"""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_motor_real as base
from napkin.server.motor import preaquecimento_engram as engram
from napkin.server.motor import real


@pytest.fixture
def bancada_falsa():
    """Prepara a órtese da E17 sem executar sua suíte novamente.

    @return Iterator[TestesMotorReal] residente falso e trava temporária.
    @llmdoc A finalização pertence à órtese autenticada da E17.
    """
    bancada = base.TestesMotorReal()
    bancada.setUp()
    try:
        yield bancada
    finally:
        bancada.tearDown()


def test_protocolo_e_sufixo_com_kv(bancada_falsa, monkeypatch):
    """Compara protocolo e saída de quatro turnos; só B toca as páginas.

    @param bancada_falsa órtese do residente.
    @param monkeypatch substituição local do acesso à PLE.
    @return None
    @llmdoc O turno 8199 reaproveita 8192 e envia apenas passos, sem abrir outro pré-aquecimento.
    """
    mapa = Mock()
    faixa = Mock()
    faixa.encerrar.return_value = {"erro": None}
    mapa.iniciar.return_value = faixa
    fabrica = Mock(return_value=mapa)
    monkeypatch.setattr(real, "PreaquecimentoEngram", fabrica)
    totais = (8232, 8199, 16684, 30000)
    execucoes = []
    for ligado in (False, True):
        motor = bancada_falsa.criar_262k(base.ARGV_SESSAO_KV_262K, configuracao={"preaquecer_engram": ligado})
        motor.diretorio_trocas /= str(ligado)
        tokenizar = motor._tokenizador.ids_prompt
        motor._tokenizador.ids_prompt = lambda *a, **kw: [123] * len(tokenizar(*a, **kw))
        eventos = bancada_falsa.conversa(motor, totais)
        assert all(lista[-1]["tipo"] == "fim" for lista in eventos), [lista[-1] for lista in eventos]
        assert [lista[-1]["motor_real"]["tokens_reaproveitados"] for lista in eventos] == [0, 8192, 8192, 16384]
        assert motor.desligar()["contaminado"] is False
        execucoes.append((bancada_falsa.residente.trocas[-1], eventos))
        if not ligado:
            fabrica.assert_not_called()
    (troca_A, eventos_A), (troca_B, eventos_B) = execucoes
    assert troca_A["argv"] == troca_B["argv"]
    assert troca_A["linhas"] == troca_B["linhas"]
    assert [base.texto_de(e) for e in eventos_A] == [base.texto_de(e) for e in eventos_B]
    assert all("preaquecimento_engram" not in e[-1]["motor_real"] for e in eventos_A)
    assert eventos_B[1][-1]["motor_real"]["preaquecimento_engram"] is None
    chamadas = mapa.iniciar.call_args_list
    assert [(len(c.args[0]), c.args[1], c.kwargs["base"]) for c in chamadas] == [
        (8232, [8192, 40], 0), (16684, [8192, 300], 8192), (30000, [8192, 4096, 1328], 16384)]
    assert [c.args[0] for c in faixa.liberar_para_envio.call_args_list] == [0, 1, 0, 1, 0, 1, 2]
    assert faixa.encerrar.call_count == 3
    mapa.fechar.assert_called_once()


@pytest.mark.parametrize("recusa", [True, False])
def test_limpeza_da_conducao(bancada_falsa, monkeypatch, recusa):
    """Junta a thread uma vez após recusa do cabeçalho ou cancelamento no prefill.

    @param bancada_falsa órtese do residente.
    @param monkeypatch substituição local do acesso à PLE.
    @param recusa se força recusa limpa em vez de cancelamento pelo cliente.
    @return None
    @llmdoc O próximo turno ainda é aceito na mesma sessão; o fechamento final é autenticado e limpo.
    """
    mapa = Mock()
    monkeypatch.setattr(real, "PreaquecimentoEngram", Mock(return_value=mapa))
    motor = bancada_falsa.criar_262k(base.ARGV_SESSAO_KV_262K, configuracao={"preaquecer_engram": True})
    if recusa:
        bancada_falsa.residente.recusar_cabecalho = True
    geracao = motor.gerar(bancada_falsa.pedido_com_total(motor, 8232))
    if recusa:
        assert list(geracao)[-1]["pedido_invalido"] is True
        bancada_falsa.residente.recusar_cabecalho = False
        mapa.iniciar.return_value.liberar_para_envio.assert_not_called()
    else:
        for evento in geracao:
            if evento["tipo"] == "fase" and evento.get("progresso", 0) > 0:
                break
        geracao.close()
        assert bancada_falsa.residente.trocas[0]["requisicoes"] == [8232]
    mapa.iniciar.return_value.encerrar.assert_called_once()
    assert bancada_falsa.conversa(motor, (9000,))[0][-1]["tipo"] == "fim"
    assert len(bancada_falsa.residente.trocas) == 1
    assert motor.desligar()["contaminado"] is False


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
        assert recebeu.wait(2), "trabalhador não chegou ao pedido de páginas"
    finally:
        recibo = tarefa.encerrar()
    assert recibo["erro"] is None
    assert [(p["inicio"], p["fim"]) for p in recibo["por_pedaco"]] == [(2, 5)]
    ids = sorted({r for i in (2, 3, 4) for r in engram.ids_ngram_token(constantes, *tokens[i-2:i+1], eos=0)})
    mapa.faixas.assert_called_once_with(ids)
    with pytest.raises(ValueError, match="sufixo"):
        aquecedor.iniciar(tokens, [5], base=2)


def test_opcao_recusa_configuracao_invalida(bancada_falsa):
    """Recusa texto no lugar de booleano e o modo sem sessão aberta M8B.

    @param bancada_falsa órtese do residente.
    @return None
    @llmdoc A configuração inválida não pode tomar a trava nem abrir troca.
    """
    with pytest.raises(ValueError, match="booleano"):
        bancada_falsa.criar_262k(base.ARGV_SESSAO_KV_262K, configuracao={"preaquecer_engram": "true"})
    with pytest.raises(ValueError, match="sessão aberta M8B"):
        bancada_falsa.criar_262k(configuracao={"preaquecer_engram": True})
    assert bancada_falsa.trava_livre() and not bancada_falsa.residente.trocas
