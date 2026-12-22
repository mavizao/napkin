"""Testes do pré-aquecimento Engram (E16) no lote de vagas da B4 adaptativa, sem GPU e com dublês.

Responsabilidades:
- Conferir pelo MotorReal em lote, no perfil da produção (4 vagas, 65536 por vaga, prefixo por vaga), contra o
  residente falso em lote, que o argv e as linhas da troca são idênticos com a opção ligada e desligada, o texto de cada
  requisição também, e que só o braço ligado pede páginas: a requisição que abre a troca começa o pré-aquecimento
  antes de a troca ser pedida (base 0), a continuação começa na admissão com a base do prefixo da vaga e a requisição
  diferente começa na admissão da outra vaga com base 0; o recibo sai no `motor_real` do `fim`.
- Conferir a falha ao abrir o mapa (erro antes do `inicio`, motor em `erro`, nenhuma troca e reabertura na requisição
  seguinte), a saída antes da admissão (o antecipado é juntado, nenhuma linha sai) e a configuração inválida.
- Conferir o condutor direto: `preaquecer` recebe a base e o plano efetivos antes de qualquer linha, cada `bloco` é
  precedido do aviso ao pré-aquecimento com o índice do pedaço, as linhas são as mesmas sem ele e a falha do
  `preaquecer` não muda o estado do condutor.
- Conferir `_PreaquecimentoVaga`: aproveita o antecipado só com base 0 e o plano da base 0, junta o descartado fora da
  admissão e o recibo é idempotente.
- Conferir a S1 (`FilaMultiplexada._concluir`): o recibo `preaquecimento_engram` do `motor_real` do `fim` vai para os
  extras da linha do Registro só quando existe (ausente e None não criam a chave), sem virar métrica publicada e sem
  mudar o resto da linha; pelo MotorReal em lote, só o braço ligado leva o recibo, igual ao do `fim`.

@package testes
@llmdoc Testes unittest (biblioteca padrão), rodados pelo pytest do servidor junto com `test_lote.py` e
        `test_lote_prefixo.py`, de onde vêm o residente falso em lote, os perfis temporários e os auxiliares do
        condutor. O `PreaquecimentoEngram` do motor é trocado por um dublê (`unittest.mock`): nada aqui abre pesos,
        vistas do Windows, GPU ou residente real. A prova de que o pedido de páginas real não toca o protocolo está em
        `test_preaquecimento_engram.py`.
"""

from __future__ import annotations

import unittest
from unittest import mock

import test_lote as tl
import test_lote_prefixo as tlp
from napkin.server.motor import real
from napkin.server.motor.condutor_lote import CondutorLote
from napkin.server.motor.lote_simulado import EOS_SIMULADO, ResidenteLoteSimulado
from napkin.server.motor.prefixo_kv import plano_prefill_reaproveitado
from napkin.server.motor.protocolo_lote import linha_bloco
from napkin.server.motor.real import mensagens_chatml
from llm_http_server.contract import Capacidades, Motor
from llm_http_server.core.queue import FilaMultiplexada

PEDACO = 8192
CAMPOS_FIXOS_LINHA = ("status", "prompt", "reaproveitado", "saida", "vaga", "motivo")


def plano_desde(total: int, base: int) -> list[int]:
    """Plano de prefill do lote com o prefixo por vaga a partir de uma base.

    @param total tokens do prompt. @param base base efetiva.
    @return list[int] tamanhos das linhas.
    @llmdoc O mesmo cálculo do condutor na admissão (pedaço 8192 do perfil).
    """
    return [n for _p, n in plano_prefill_reaproveitado(total, base, PEDACO)]


class AquecedorFalso:
    """Dublê do `PreaquecimentoEngram` do motor: grava cada `iniciar` e devolve um pré-aquecimento falso.

    @llmdoc `trocas` é uma função sem argumentos (o número de trocas do residente falso no instante da chamada), para
            provar se o pré-aquecimento começou antes de a troca ser pedida.
    """

    def __init__(self, trocas=lambda: 0):
        """Zera os registros.

        @param trocas função que conta as trocas do residente falso.
        @return None
        @llmdoc `fechar` só conta.
        """
        self._trocas = trocas
        self.chamadas: list[dict] = []
        self.fechado = 0

    def iniciar(self, tokens: list[int], plano: list[int], *, base: int = 0):
        """Grava a chamada e devolve um pré-aquecimento falso.

        @param tokens prompt. @param plano plano desde a base. @param base base.
        @return mock.Mock com `liberar_para_envio` e `encerrar` (recibo `{"erro": None}`).
        @llmdoc Mesma assinatura do `PreaquecimentoEngram.iniciar`.
        """
        faixa = mock.Mock()
        faixa.encerrar.return_value = {"erro": None}
        self.chamadas.append({"total": len(tokens), "plano": list(plano), "base": base, "trocas": self._trocas(),
                              "faixa": faixa})
        return faixa

    def fechar(self) -> None:
        """Conta o fechamento das vistas.

        @return None
        @llmdoc Auxiliar.
        """
        self.fechado += 1


class TestesMotorRealPreaquecimentoLote(tl.TestesMotorRealLote):
    """MotorReal em lote com `preaquecer_engram`, no perfil da produção.

    @llmdoc Herda o preparo do `TestesMotorRealLote`; os testes herdados são desligados no fim do módulo.
    """

    def criar_producao(self, ligado: bool, rotulo: str) -> object:
        """MotorReal com 4 vagas, 65536 por vaga e prefixo por vaga, com a opção pedida.

        @param ligado valor de `preaquecer_engram`. @param rotulo subpasta das trocas deste motor.
        @return MotorReal
        @llmdoc A subpasta evita colisão do rótulo da troca (que só tem segundos) entre motores do mesmo teste.
        """
        perfis = {"4": tl.gravar_perfil(self.pasta, 4, 65536, prefixo="vaga")}
        motor = self.criar(tl.tmr.ARGV_SESSAO_KV_262K, vagas=4, perfis_vagas=perfis,
                           configuracao={"preaquecer_engram": ligado})
        motor.diretorio_trocas /= rotulo
        return motor

    @staticmethod
    def pedidos() -> list[dict]:
        """Três pedidos: um de 8040 tokens, a continuação dele e um sem relação.

        @return list[dict]
        @llmdoc O primeiro tem o tamanho do P8 da prova de carga (guarda 6144); a continuação reaproveita 6144 na
                vaga 0; o terceiro vai à vaga 1 com base 0.
        """
        a = "a" * 8023
        primeiro = tl.tmr.pedido(a, id="p1")
        segundo = tl.tmr.pedido(a, id="p2")
        segundo["mensagens"] = [{"papel": "user", "conteudo": a}, {"papel": "assistant", "conteudo": "r" * 10},
                                {"papel": "user", "conteudo": "b" * 3000}]
        terceiro = tl.tmr.pedido("c" * 3000, id="p3")
        return [primeiro, segundo, terceiro]

    @staticmethod
    def total(pedido: dict) -> int:
        """Tamanho do prompt de um pedido pelo tokenizador falso.

        @param pedido pedido do contrato.
        @return int
        @llmdoc Mesmo caminho do `_preparar_prompt`.
        """
        return len(tl.tmr.TokenizadorFalso().ids_prompt(mensagens_chatml(pedido)))

    def test_linhas_identicas_e_ganchos_nas_tres_situacoes(self):
        """Desligado e ligado: argv, linhas e textos iguais; só o ligado pede páginas, nos três pontos certos."""
        aquecedor = AquecedorFalso(lambda: len(self.residente.trocas))
        fabrica = mock.Mock(return_value=aquecedor)
        bracos = []
        with mock.patch.object(real, "PreaquecimentoEngram", fabrica):
            for ligado in (False, True):
                motor = self.criar_producao(ligado, str(ligado))
                antes = len(self.residente.trocas)
                eventos = [list(motor.gerar(p)) for p in self.pedidos()]
                self.assertTrue(all(e[-1]["tipo"] == "fim" for e in eventos), [e[-1] for e in eventos])
                self.assertEqual([e[-1]["motor_real"]["tokens_reaproveitados"] for e in eventos], [0, 6144, 0])
                self.assertEqual([e[-1]["lote"]["vaga"] for e in eventos], [0, 0, 1])
                final = motor.desligar()
                self.assertEqual((final["codigo"], final["contaminado"]), (0, False))
                self.assertEqual(len(self.residente.trocas), antes + 1)
                bracos.append((antes, self.residente.trocas[antes], eventos))
                if not ligado:
                    fabrica.assert_not_called()
                    self.assertEqual(aquecedor.chamadas, [])
        (_, troca_A, eventos_A), (antes_B, troca_B, eventos_B) = bracos
        self.assertEqual(troca_A["argv"], troca_B["argv"])
        self.assertEqual(troca_A["linhas"], troca_B["linhas"])
        self.assertEqual([tl.tmr.texto_de(e) for e in eventos_A], [tl.tmr.texto_de(e) for e in eventos_B])
        self.assertTrue(all("preaquecimento_engram" not in e[-1]["motor_real"] for e in eventos_A))
        fabrica.assert_called_once()
        totais = [self.total(p) for p in self.pedidos()]
        self.assertEqual(totais[0], 8040)
        esperado = [(totais[0], plano_desde(totais[0], 0), 0, antes_B),
                    (totais[1], plano_desde(totais[1], 6144), 6144, antes_B + 1),
                    (totais[2], plano_desde(totais[2], 0), 0, antes_B + 1)]
        self.assertEqual([(c["total"], c["plano"], c["base"], c["trocas"]) for c in aquecedor.chamadas], esperado)
        self.assertEqual(esperado[0][1], [6144, 1896])
        for chamada in aquecedor.chamadas:
            indices = [i for i, n in enumerate(chamada["plano"]) if n > 1]
            self.assertEqual([c.args[0] for c in chamada["faixa"].liberar_para_envio.call_args_list], indices)
            chamada["faixa"].encerrar.assert_called_once()
        self.assertEqual([e[-1]["motor_real"]["preaquecimento_engram"] for e in eventos_B], [
            {"erro": None, "antecipado": True, "antecipado_descartado": False},
            {"erro": None, "antecipado": False, "antecipado_descartado": False},
            {"erro": None, "antecipado": False, "antecipado_descartado": False}])
        self.assertEqual(aquecedor.fechado, 1)

    def test_falha_ao_abrir_o_mapa_e_erro_antes_da_troca(self):
        """Mapa recusado: `erro` como único evento, motor em `erro`, nenhuma troca; a requisição seguinte reabre."""
        aquecedor = AquecedorFalso(lambda: len(self.residente.trocas))
        fabrica = mock.Mock(side_effect=[OSError("views refused"), aquecedor])
        with mock.patch.object(real, "PreaquecimentoEngram", fabrica):
            motor = self.criar_producao(True, "falha")
            eventos = list(motor.gerar(self.pedidos()[0]))
            self.assertEqual(eventos, [{"tipo": "erro", "mensagem": "Engram prewarm: views refused"}])
            self.assertEqual(motor.estado()["estado"], "erro")
            self.assertEqual(self.residente.trocas, [])
            self.assertEqual(list(motor.gerar(self.pedidos()[0]))[-1]["tipo"], "fim")
        self.assertEqual(fabrica.call_count, 2)
        self.assertEqual([c["base"] for c in aquecedor.chamadas], [0])

    def test_saida_antes_da_admissao_junta_o_antecipado(self):
        """Cliente que desiste depois do `inicio`: o antecipado é juntado uma vez e nenhuma troca é pedida."""
        aquecedor = AquecedorFalso(lambda: len(self.residente.trocas))
        with mock.patch.object(real, "PreaquecimentoEngram", mock.Mock(return_value=aquecedor)):
            motor = self.criar_producao(True, "saida")
            geracao = motor.gerar(self.pedidos()[0])
            self.assertEqual(next(geracao)["tipo"], "inicio")
            geracao.close()
            self.assertEqual(len(aquecedor.chamadas), 1)
            faixa = aquecedor.chamadas[0]["faixa"]
            faixa.encerrar.assert_called_once()
            faixa.liberar_para_envio.assert_not_called()
            self.assertEqual(self.residente.trocas, [])
            self.assertEqual(list(motor.gerar(self.pedidos()[0]))[-1]["tipo"], "fim")
            self.assertEqual(len(self.residente.trocas), 1)

    def test_configuracao_invalida_recusada_sem_trava(self):
        """Texto no lugar de booleano é recusado no construtor; ligado no lote não abre o mapa no construtor."""
        perfis = {"4": tl.gravar_perfil(self.pasta, 4, 65536, prefixo="vaga")}
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.criar(tl.tmr.ARGV_SESSAO_KV_262K, vagas=4, perfis_vagas=perfis,
                       configuracao={"preaquecer_engram": "true"})
        self.assertTrue(self.trava_livre())
        fabrica = mock.Mock()
        with mock.patch.object(real, "PreaquecimentoEngram", fabrica):
            motor = self.criar_producao(True, "construtor")
        self.assertTrue(motor.preaquecer_engram)
        fabrica.assert_not_called()
        self.assertEqual(self.residente.pedidos, [])

    def test_recibo_nos_extras_da_linha_pela_fila(self):
        """S1: pela fila, só o braço ligado leva o recibo do `fim` na linha; as chaves e campos fixos são os mesmos."""
        aquecedor = AquecedorFalso(lambda: len(self.residente.trocas))
        registros, finais = [], []
        with mock.patch.object(real, "PreaquecimentoEngram", mock.Mock(return_value=aquecedor)):
            for ligado in (False, True):
                motor = self.criar_producao(ligado, "fila-%s" % ligado)
                registro = tl.RegistroMemoria()
                fila = FilaMultiplexada(motor, registro)
                finais.append([list(fila.gerar(p))[-1] for p in self.pedidos()])
                final = motor.desligar()
                self.assertEqual((final["codigo"], final["contaminado"]), (0, False))
                registros.append(registro)
        (registro_A, registro_B), (finais_A, finais_B) = registros, finais
        for pedido, fim_A, fim_B in zip(self.pedidos(), finais_A, finais_B):
            self.assertEqual((fim_A["tipo"], fim_B["tipo"]), ("fim", "fim"))
            linha_A, linha_B = registro_A.por_id(pedido["id"]), registro_B.por_id(pedido["id"])
            self.assertNotIn("preaquecimento_engram", linha_A)
            self.assertIsNotNone(fim_B["motor_real"]["preaquecimento_engram"])
            self.assertEqual(linha_B["preaquecimento_engram"], fim_B["motor_real"]["preaquecimento_engram"])
            self.assertEqual(set(linha_B) - {"preaquecimento_engram"}, set(linha_A))
            self.assertEqual({k: linha_B[k] for k in CAMPOS_FIXOS_LINHA}, {k: linha_A[k] for k in CAMPOS_FIXOS_LINHA})
        self.assertEqual(sorted(n for n, _v in registro_A.metricas), sorted(n for n, _v in registro_B.metricas))


class MotorFimFalso(Motor):
    """Motor dublê da fila: devolve um `inicio` e um `fim` com métricas fixas e o `motor_real` dado.

    @llmdoc `duracao_ms` fixa deixa a linha igual entre chamadas.
    """

    capacidades = Capacidades(vagas=1, contexto_max=4096)

    def __init__(self, motor_real: dict | None):
        """Guarda o bloco `motor_real` do `fim`.

        @param motor_real bloco do `fim`, ou None para um `fim` sem o bloco.
        @return None
        @llmdoc Auxiliar.
        """
        self.motor_real = motor_real

    def conferir_pedido(self, pedido: dict) -> None:
        """Aceita o pedido.

        @param pedido pedido do contrato.
        @return None
        @llmdoc Contrato do motor.
        """

    def contar_tokens(self, pedido: dict) -> int:
        """Contagem fixa.

        @param pedido pedido do contrato.
        @return int 7.
        @llmdoc Contrato do motor.
        """
        return 7

    def estado(self) -> dict:
        """Estado ocioso.

        @return dict
        @llmdoc Contrato do motor.
        """
        return {"estado": "ocioso"}

    def gerar(self, pedido: dict):
        """Gera o `inicio` e o `fim`.

        @param pedido pedido do contrato (só o `id` importa).
        @return Iterator[dict] os dois eventos.
        @llmdoc Mesma forma dos eventos do motor real que a fila lê.
        """
        yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 7, "tokens_reaproveitados": 0}
        fim = {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": 3,
               "metricas": {"ttft_ms": 10.0, "decode_tok_s": 5.0, "duracao_ms": 30.0}}
        if self.motor_real is not None:
            fim["motor_real"] = self.motor_real
        yield fim


def linha_sem_recibo(linha: dict) -> dict:
    """Linha do Registro sem a hora, o ID e o recibo, para comparar o resto.

    @param linha linha gravada pela fila.
    @return dict cópia sem `hora`, `id` e `preaquecimento_engram`.
    @llmdoc Auxiliar das asserções da S1.
    """
    return {k: v for k, v in linha.items() if k not in ("hora", "id", "preaquecimento_engram")}


class TestesReciboNaFila(unittest.TestCase):
    """S1: `FilaMultiplexada._concluir` com o recibo do pré-aquecimento no `motor_real`.

    @llmdoc Sem MotorReal: o dublê devolve o `fim` pronto.
    """

    def test_recibo_so_quando_existe_e_metricas_iguais(self):
        """Sem bloco e recibo None: sem chave; recibo presente: na linha, fora das métricas, resto igual."""
        recibo = {"pedacos": 2, "pedacos_feitos": 2, "cancelado": False, "erro": None, "antecipado": True,
                  "antecipado_descartado": False}
        casos = {"sem": None, "nulo": {"preparo_ms": 20.0, "preaquecimento_engram": None},
                 "com": {"preparo_ms": 20.0, "preaquecimento_engram": recibo}}
        linhas, metricas = {}, {}
        for nome, detalhe in casos.items():
            registro = tl.RegistroMemoria()
            eventos = list(FilaMultiplexada(MotorFimFalso(detalhe), registro).gerar({"id": nome}))
            self.assertEqual(eventos[-1]["tipo"], "fim")
            linhas[nome], metricas[nome] = registro.por_id(nome), registro.metricas
        self.assertNotIn("preaquecimento_engram", linhas["sem"])
        self.assertNotIn("preaquecimento_engram", linhas["nulo"])
        self.assertEqual(linhas["com"]["preaquecimento_engram"], recibo)
        self.assertEqual(linha_sem_recibo(linhas["com"]), linha_sem_recibo(linhas["nulo"]))
        self.assertEqual(linhas["com"]["preparo_ms"], 20.0)
        self.assertEqual(metricas["com"], metricas["nulo"])
        self.assertNotIn("preaquecimento_engram", [n for n, _v in metricas["com"]])


class FaixaGravadora:
    """Pré-aquecimento falso que grava cada aviso numa lista de eventos compartilhada com o canal.

    @llmdoc Permite conferir a ordem entre o aviso e a linha enviada.
    """

    def __init__(self, eventos: list):
        """Guarda a lista de eventos.

        @param eventos lista compartilhada.
        @return None
        @llmdoc Auxiliar.
        """
        self.eventos = eventos

    def liberar_para_envio(self, indice: int) -> None:
        """Grava o aviso.

        @param indice índice do pedaço.
        @return None
        @llmdoc Mesma assinatura do `PreaquecimentoRequisicao.liberar_para_envio`.
        """
        self.eventos.append(("liberar", indice))


class TestesCondutorPreaquecimento(unittest.TestCase):
    """Condutor com o prefixo por vaga e o `preaquecer` da admissão, sobre o dublê do HOST.

    @llmdoc Duas vagas, pedaço 8192, respostas de 5 tokens.
    """

    FAIXA = (5, 5)

    def montar(self) -> tuple[ResidenteLoteSimulado, CondutorLote, list]:
        """Dublê, condutor e lista de eventos (linhas e avisos, na ordem).

        @return tuple (dublê do HOST, condutor, eventos).
        @llmdoc O condutor é parado no `tearDown` pela lista `condutores`.
        """
        simulado = ResidenteLoteSimulado(2, self.FAIXA, prefixo_vaga=True)
        eventos = []

        def canal(linha: str) -> str:
            """Grava a linha e repassa ao dublê.

            @param linha linha do protocolo.
            @return str resposta do dublê.
            @llmdoc Auxiliar.
            """
            eventos.append(("linha", linha))
            return simulado.comando(linha)

        condutor = CondutorLote(canal, 2, {EOS_SIMULADO}, prefixo_por_vaga=True, capacidade_linha=PEDACO)
        self.condutores.append(condutor)
        return simulado, condutor, eventos

    def setUp(self):
        """Lista de condutores a parar.

        @return None
        @llmdoc Auxiliar.
        """
        self.condutores = []

    def tearDown(self):
        """Para os condutores.

        @return None
        @llmdoc Sem vaga ocupada ao fim de cada teste.
        """
        for condutor in self.condutores:
            condutor.parar(tl.PRAZO_S)

    def test_aviso_antes_de_cada_bloco_e_linhas_iguais(self):
        """`preaquecer(0, [6144, 1896])` antes do `entrar`; aviso 0 antes do bloco 0 e 1 antes do bloco 1."""
        ids = tlp.ids_de(1, 8040)
        plano0 = plano_desde(8040, 0)
        _simulado_sem, condutor_sem, eventos_sem = self.montar()
        seq_sem = condutor_sem.admitir("s", ids, plano0, 50)
        tlp.ate_o_fim(seq_sem)
        _simulado, condutor, eventos = self.montar()
        recebidos = []

        def preaquecer(base: int, plano: list[int]):
            """Grava a chamada e devolve a faixa gravadora.

            @param base base efetiva. @param plano plano efetivo.
            @return FaixaGravadora
            @llmdoc Auxiliar.
            """
            recebidos.append((base, plano, len(eventos)))
            return FaixaGravadora(eventos)

        sequencia = condutor.admitir("c", ids, plano0, 50, preaquecer)
        itens = tlp.ate_o_fim(sequencia)
        self.assertEqual(itens[-1][0], "concluida")
        self.assertEqual(recebidos, [(0, [6144, 1896], 0)])
        linhas = [e[1] for e in eventos if e[0] == "linha"]
        self.assertEqual(linhas, [e[1] for e in eventos_sem])
        self.assertEqual(eventos[:5], [("linha", "entrar 0 8040 50"), ("liberar", 0),
                                       ("linha", linha_bloco(0, 0, ids[:6144])), ("liberar", 1),
                                       ("linha", linha_bloco(0, 6144, ids[6144:]))])
        self.assertEqual(sum(1 for e in eventos if e[0] == "liberar"), 2)

    def test_falha_do_preaquecer_nao_muda_o_condutor(self):
        """`preaquecer` que levanta: a exceção sobe, nenhuma vaga é ocupada e a admissão seguinte é a primeira."""
        _simulado, condutor, eventos = self.montar()
        ids = tlp.ids_de(2, 5000)

        def recusar(_base: int, _plano: list[int]):
            """Levanta sempre.

            @param _base base. @param _plano plano.
            @return None
            @throws ValueError sempre.
            @llmdoc Auxiliar.
            """
            raise ValueError("plan refused by the test double")

        with self.assertRaisesRegex(ValueError, "test double"):
            condutor.admitir("x", ids, plano_desde(5000, 0), 50, recusar)
        self.assertEqual((condutor.ocupadas(), eventos), (0, []))
        sequencia = condutor.admitir("y", ids, plano_desde(5000, 0), 50)
        self.assertEqual((sequencia.vaga, sequencia.base, sequencia.ordem), (0, 0, 1))
        self.assertEqual(tlp.ate_o_fim(sequencia)[-1][0], "concluida")


class TestesPreaquecimentoVaga(unittest.TestCase):
    """`_PreaquecimentoVaga` com o aquecedor falso.

    @llmdoc Sem threads reais: o aquecedor falso devolve mocks.
    """

    def test_aproveita_o_antecipado_com_base_zero(self):
        """Base 0 na admissão: o antecipado vira o ativo, sem outro `iniciar`; o recibo diz `antecipado`.

        @return None
        @llmdoc Só a base decide o aproveitamento: com base 0 o plano efetivo é sempre o da base 0 (o caso de base
                diferente está em `test_base_diferente_descarta_o_antecipado_fora_da_admissao`).
        """
        aquecedor = AquecedorFalso()
        vaga = real._PreaquecimentoVaga(aquecedor, list(range(8040)), [6144, 1896])
        vaga.antecipar()
        self.assertIs(vaga.admitir(0, [6144, 1896]), aquecedor.chamadas[0]["faixa"])
        self.assertEqual(len(aquecedor.chamadas), 1)
        recibo = vaga.encerrar()
        self.assertEqual(recibo, {"erro": None, "antecipado": True, "antecipado_descartado": False})
        self.assertIs(vaga.encerrar(), recibo)
        aquecedor.chamadas[0]["faixa"].encerrar.assert_called_once()

    def test_base_diferente_descarta_o_antecipado_fora_da_admissao(self):
        """Base 6144 na admissão: inicia outro com a base e o plano efetivos; o antecipado só é juntado em `encerrar`."""
        aquecedor = AquecedorFalso()
        vaga = real._PreaquecimentoVaga(aquecedor, list(range(9000)), [6144, 2856])
        vaga.antecipar()
        ativo = vaga.admitir(6144, [2048, 808])
        antecipado = aquecedor.chamadas[0]["faixa"]
        antecipado.encerrar.assert_not_called()
        self.assertEqual([(c["base"], c["plano"]) for c in aquecedor.chamadas], [(0, [6144, 2856]), (6144, [2048, 808])])
        self.assertIs(ativo, aquecedor.chamadas[1]["faixa"])
        recibo = vaga.encerrar()
        antecipado.encerrar.assert_called_once()
        self.assertEqual(recibo, {"erro": None, "antecipado": False, "antecipado_descartado": True})

    def test_sem_antecipado_e_sem_bloco(self):
        """Sem `antecipar`, o pré-aquecimento nasce na admissão; plano sem `bloco` (iniciar None) dá recibo None."""
        aquecedor = AquecedorFalso()
        vaga = real._PreaquecimentoVaga(aquecedor, list(range(5000)), [4096, 904])
        vaga.admitir(0, [4096, 904])
        self.assertEqual(vaga.encerrar()["antecipado"], False)
        sem_bloco = mock.Mock()
        sem_bloco.iniciar.return_value = None
        vazia = real._PreaquecimentoVaga(sem_bloco, list(range(5000)), [4096, 904])
        self.assertIsNone(vazia.admitir(4096, [1] * 904))
        self.assertIsNone(vazia.encerrar())


for _nome in [n for n in dir(tl.TestesMotorRealLote) if n.startswith("test_")]:
    if _nome not in vars(TestesMotorRealPreaquecimentoLote):
        setattr(TestesMotorRealPreaquecimentoLote, _nome, None)


if __name__ == "__main__":
    unittest.main()
