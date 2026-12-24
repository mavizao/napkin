"""Testes das vagas no start (lote justaposto) sobre o servidor E17, sem GPU (motores simulados e residente falso).

Responsabilidades:
- Conferir o texto do protocolo LOTE-MUX v1 (`protocolo_lote.py`): linhas, leitura conferida das respostas, argv da
  troca, prontidão com `lote=<N>` e o plano em pedaços (o `plano_prefill` da E17 com pedaço).
- Conferir o motor falso da D15 (recusas listadas, erro de plano limpo só na primeira linha, stderr por vaga) e o
  condutor (prefill intercalado, recusa por sequência, desconexão, parada, `max_tokens`, falha fatal, telemetria).
- Conferir a fila do núcleo (`MultiplexedQueue`): N vagas, ordem de chegada e espera sem 400 com as vagas ocupadas,
  inclusive pelo HTTP com três clientes.
- Conferir o `MotorReal` com `vagas` 1, 2 e 4: perfil de uma vaga idêntico à E17-R2 (argv e DLL da configuração e do
  manifesto de produção), argv dos perfis 2 e 4, perfil com as chaves SHA256_* antigas aceito sem ler o SHA-256,
  contexto por vaga tirado só do `contexto=` do manifesto do perfil (sem ele, ou fora da lista, recusado no start),
  `vagas` fora de 1, 2 e 4 recusado, recusas
  `saida_excedida`, `context_exceeded` (citando o contexto por vaga) e `engine_refusal` da vaga, cessão que espera a
  vaga ocupada e cache de prefixo indisponível no lote sem a chave `lote_prefixo_reaproveitado`.
- Servir de base aos testes do prefixo por vaga (`test_lote_prefixo.py`): o residente falso em lote e o
  `gravar_perfil` aceitam a opção.
- Rota NPU do lote (NPU-LOTE-B4): o argv da troca com `lote_rota=NPU_entrada` mantém as opções NPU e exige as três
  chaves de OPCOES_ROTA_NPU; o perfil com a
  rota NPU sobe com elas no argv; e o condutor nunca intercala linhas de dois prompts em
  leitura (só `mtp_lote` entre elas), o contrato de serialização do prefill que o HOST passa a exigir.

@package testes
@llmdoc Testes unittest (biblioteca padrão), rodados pelo pytest do servidor. Nada aqui abre GPU, residente real ou
        pipe nomeado; tempo simulado só para dar ordem às linhas (nada é medido nem estimado).
"""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from apoio_servidor import montar_servidor
from napkin.server.motor import criar_motor
from napkin.server.motor.condutor_lote import CondutorLote
from napkin.server.motor.lote_simulado import (EOS_SIMULADO, MotorLoteSimulado, ResidenteLoteSimulado,
                                                TokenizadorSimuladoLote, resposta_da_sequencia)
from napkin.server.motor.protocolo_lote import (ROTA_LOTE_GPU, ROTA_LOTE_NPU, ErroProtocoloLote, RecusaLinha,
                                                 RecusaSequencia, argv_troca_lote, conferir_prontidao_lote,
                                                 ler_aceitos_lote, ler_argmax, ler_entrada, ler_fim, linha_mtp_lote)
from napkin.server.motor.real import MotorReal, extrair_metricas_stderr
from llm_http_server.mock import serialize_prompt
from llm_http_server.core.queue import MultiplexedQueue

PRAZO_S = 20.0


class RegistroMemoria:
    """Registro de teste em memória: métricas publicadas e linhas de requisição.

    @llmdoc Mesma interface usada pela fila (`publicar`, `record_request`).
    """

    def __init__(self) -> None:
        """Zera as listas.

        @return None
        @llmdoc Uma trava protege as listas (a fila grava de várias threads).
        """
        self.metricas, self.linhas = [], []
        self._trava = threading.Lock()

    def publish(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Guarda uma métrica.

        @param nome nome. @param valor valor. @param instante instante (ignorado).
        @return None
        @llmdoc Contrato do Registro.
        """
        with self._trava:
            self.metricas.append((nome, valor))

    def record_request(self, linha: dict) -> None:
        """Guarda a linha de uma requisição.

        @param linha dict da fila.
        @return None
        @llmdoc Contrato do Registro.
        """
        with self._trava:
            self.linhas.append(dict(linha))

    def por_id(self, id_requisicao: str) -> dict:
        """Linha de um pedido.

        @param id_requisicao ID.
        @return dict linha.
        @throws AssertionError nenhuma ou mais de uma linha com o ID.
        @llmdoc Auxiliar das asserções.
        """
        achadas = [linha for linha in self.linhas if linha["id"] == id_requisicao]
        assert len(achadas) == 1, "expected one line for %s, got %d" % (id_requisicao, len(achadas))
        return achadas[0]


def pedido_lote(conteudo: str, id_requisicao: str, **extra) -> dict:
    """Pedido do contrato com uma mensagem do usuário.

    @param conteudo texto. @param id_requisicao ID do pedido. @param extra campos substitutos.
    @return dict pedido.
    @llmdoc `max_tokens` padrão 4000 (acima das respostas simuladas).
    """
    base = {"id": id_requisicao, "system": "", "messages": [{"role": "user", "content": conteudo}],
            "max_tokens": 4000, "temperature": 0.0, "model": "mk395"}
    base.update(extra)
    return base


def texto_de(eventos: list[dict]) -> str:
    """Concatena os deltas de texto.

    @param eventos eventos de `generate`.
    @return str texto.
    @llmdoc Auxiliar.
    """
    return "".join(e["delta"] for e in eventos if e["type"] == "text")


def texto_referencia(pedido: dict, tokens_resposta: tuple[int, int], maximo: int | None = None) -> str:
    """Texto que o motor simulado gera para o pedido servido sozinho (referência de uma vaga).

    @param pedido pedido do contrato. @param tokens_resposta faixa usada pelo motor. @param maximo corte ou None.
    @return str texto esperado.
    @llmdoc Recalcula pela função do motor falso: só o prompt entra na conta.
    """
    ids = TokenizadorSimuladoLote.ids_prompt(serialize_prompt(pedido["messages"], pedido.get("system") or ""))
    resposta = resposta_da_sequencia(ids, tokens_resposta)
    corte = resposta.index(EOS_SIMULADO)
    if maximo is not None:
        corte = min(corte, maximo)
    return TokenizadorSimuladoLote.decodificar(resposta[:corte])


def entradas_por_total(linhas: list[str]) -> dict[int, list[tuple[int, int, int]]]:
    """Entradas (âncora, posição, limite) do `mtp_lote` de cada sequência, identificada pelo tamanho do prompt.

    @param linhas linhas recebidas pelo motor falso, em ordem.
    @return dict total do prompt -> lista de (ancora, posicao, limite) na ordem dos passos.
    @llmdoc Usa o `entrar <s> <total>` para saber qual sequência ocupa a vaga; os testes usam tamanhos distintos.
    """
    vaga_para_total, saida = {}, {}
    for linha in linhas:
        partes = linha.split()
        if partes[0] == "entrar":
            vaga_para_total[int(partes[1])] = int(partes[2])
            saida.setdefault(int(partes[2]), [])
        elif partes[0] == "mtp_lote":
            numeros = list(map(int, partes[1:]))
            for i in range(0, len(numeros), 4):
                vaga, ancora, posicao, limite = numeros[i:i + 4]
                saida[vaga_para_total[vaga]].append((ancora, posicao, limite))
    return saida


def consumir_em_thread(gerador, destino: dict, chave: str) -> threading.Thread:
    """Consome um gerador numa thread e guarda os eventos.

    @param gerador gerador de eventos. @param destino dict de destino. @param chave chave do destino.
    @return threading.Thread já iniciada.
    @llmdoc Exceção do gerador fica guardada como evento sintético `excecao`.
    """
    def correr():
        """Consome tudo.

        @return None
        @llmdoc Corpo da thread.
        """
        eventos = []
        try:
            for evento in gerador:
                eventos.append(evento)
        except BaseException as erro:
            eventos.append({"type": "excecao", "error": repr(erro)})
        destino[chave] = eventos

    fio = threading.Thread(target=correr, daemon=True)
    fio.start()
    return fio


def esperar(condicao, prazo: float = PRAZO_S, mensagem: str = "condition not met") -> None:
    """Espera uma condição ficar verdadeira.

    @param condicao função sem argumentos. @param prazo segundos máximos. @param mensagem texto da falha.
    @return None
    @throws AssertionError prazo esgotado.
    @llmdoc Sondagem a cada 5 ms.
    """
    limite = time.monotonic() + prazo
    while not condicao():
        if time.monotonic() > limite:
            raise AssertionError(mensagem)
        time.sleep(0.005)


class TestesProtocolo(unittest.TestCase):
    """Texto e leitura do protocolo LOTE-MUX v1.

    @llmdoc Funções puras de protocolo_lote.py e o plano em pedaços de real.py.
    """

    def test_mtp_lote_ida_e_volta(self):
        """Montagem do `mtp_lote` e leitura do `aceitos_lote` na ordem do pedido."""
        entradas = [(1, 50, 100, 4), (0, 60, 200, 2)]
        self.assertEqual(linha_mtp_lote(entradas), "mtp_lote 1 50 100 4 0 60 200 2")
        self.assertEqual(ler_aceitos_lote("aceitos_lote 1 3 7 8 9 0 1 5", entradas), [[7, 8, 9], [5]])

    def test_aceitos_lote_fora_do_contrato(self):
        """Ordem trocada, contagem acima do limite, campo sobrando e vaga repetida são recusados."""
        entradas = [(1, 50, 100, 4), (0, 60, 200, 2)]
        for resposta in ("aceitos_lote 0 1 5 1 3 7 8 9", "aceitos_lote 1 3 7 8 9 0 3 5 6 7",
                         "aceitos_lote 1 3 7 8 9 0 1 5 99", "aceitos 3 7 8 9"):
            with self.subTest(resposta=resposta), self.assertRaises(ErroProtocoloLote):
                ler_aceitos_lote(resposta, entradas)
        with self.assertRaises(ValueError):
            linha_mtp_lote([(0, 1, 2, 4), (0, 3, 4, 4)])

    def test_entrada_recusada_e_argmax(self):
        """`recusado_seq` vira RecusaSequencia; resposta de outra vaga é fatal."""
        ler_entrada("entrou 1", 1)
        with self.assertRaises(RecusaSequencia) as recusa:
            ler_entrada("recusado_seq 1 prompt too large", 1)
        self.assertEqual(recusa.exception.motivo, "prompt too large")
        for resposta in ("entrou 0", "recusado_seq 0 x", "fim 1"):
            with self.subTest(resposta=resposta), self.assertRaises(ErroProtocoloLote):
                ler_entrada(resposta, 1)
        self.assertEqual(ler_argmax("argmax 1 42", 1), 42)
        with self.assertRaises(ErroProtocoloLote):
            ler_argmax("argmax 0 42", 1)

    def test_argv_e_prontidao(self):
        """O argv da troca ganha `serve_lote=N` e o prefixo por vaga; a prontidão tem de declarar os dois."""
        argv = ["h.exe", "modo=serve", "prefill_grande=2048"]
        for vagas in (1, 2):
            self.assertEqual(argv_troca_lote(argv, vagas, ROTA_LOTE_GPU),
                             argv + ["serve_lote=%d" % vagas, "lote_prefixo_reaproveitado=vaga"])
        for ruim in (argv + ["serve_lote=2"], argv + ["lote_prefixo_reaproveitado=vaga"]):
            with self.subTest(argv=ruim), self.assertRaises(ValueError):
                argv_troca_lote(ruim, 2, ROTA_LOTE_GPU)
        with self.assertRaises(ValueError):
            argv_troca_lote(argv, 0, ROTA_LOTE_GPU)
        conferir_prontidao_lote("serve MTP pronto k=3 prefill_formas=0 cap=16 lote=2 prefixo=vaga", 2)
        for linha in ("serve MTP pronto k=3 prefill_formas=0 cap=16", "serve MTP pronto k=3 lote=4 prefixo=vaga",
                      "serve MTP pronto k=3 cap=16 lote=2", "serve MTP pronto k=3 cap=16 prefixo=vaga lote=2",
                      "serve MTP pronto k=3 cap=16 lote=2 prefixo=sessao",
                      "serve MTP pronto k=3 cap=16 lote=2 prefixo=vaga prefixo=vaga"):
            with self.subTest(linha=linha), self.assertRaises(ErroProtocoloLote):
                conferir_prontidao_lote(linha, 2)

    def test_recusas_na_leitura(self):
        """`recusado` vira RecusaLinha; `recusado_seq` vira RecusaSequencia por vaga e é fatal no `aceitos_lote`."""
        with self.assertRaises(RecusaLinha) as recusa:
            ler_argmax("recusado unknown command", 1)
        self.assertEqual(recusa.exception.motivo, "unknown command")
        with self.assertRaises(RecusaSequencia) as recusa_seq:
            ler_argmax("recusado_seq 1 prefill outside the plan", 1)
        self.assertEqual((recusa_seq.exception.vaga, recusa_seq.exception.motivo), (1, "prefill outside the plan"))
        with self.assertRaises(RecusaSequencia):
            ler_fim("recusado_seq 0 fim before consuming the prompt", 0)
        entradas = [(0, 5, 10, 4)]
        with self.assertRaises(RecusaLinha):
            ler_aceitos_lote("recusado slot 0 with an incomplete prompt in mtp_lote", entradas)
        for resposta in ("recusado_seq 0 x", "recusado_seq 1 x"):
            with self.subTest(resposta=resposta), self.assertRaises(ErroProtocoloLote):
                ler_aceitos_lote(resposta, entradas)

    def test_argv_lote_com_M8B(self):
        """Com `prefill_M8B=sim`, o lote exige `prefill_pedaco_M8B` válido."""
        argv = ["h.exe", "modo=serve", "prefill_grande=2048", "prefill_M8B=sim"]
        self.assertEqual(argv_troca_lote(argv + ["prefill_pedaco_M8B=8192"], 2, ROTA_LOTE_GPU)[-2], "serve_lote=2")
        for ruim in (argv, argv + ["prefill_pedaco_M8B=3000"]):
            with self.subTest(argv=ruim[4:]), self.assertRaises(ValueError):
                argv_troca_lote(ruim, 2, ROTA_LOTE_GPU)

    def test_argv_lote_rota_NPU(self):
        """Rota NPU_entrada: as opções NPU ficam na ordem; sem uma das três chaves exigidas, ou com uma opção
        `prefill_NPU*` desconhecida, recusa."""
        base = ["h.exe", "modo=serve", "prefill_grande=2048", "prefill_NPU=entrada", "prefill_NPU_camadas=0",
                "prefill_NPU_diretorio=C:\\npu", "prefill_M8B=sim"]
        npu = argv_troca_lote(base, 4, ROTA_LOTE_NPU, 8192)
        finais = ["prefill_pedaco_M8B=8192", "serve_lote=4", "lote_prefixo_reaproveitado=vaga"]
        self.assertEqual(npu, base + finais)
        gpu = argv_troca_lote(base, 4, ROTA_LOTE_GPU, 8192)
        self.assertEqual(gpu, ["h.exe", "modo=serve", "prefill_grande=2048", "prefill_M8B=sim"] + finais)
        for i in range(3, 6):
            with self.subTest(sem=base[i]), self.assertRaises(ValueError):
                argv_troca_lote(base[:i] + base[i + 1:], 4, ROTA_LOTE_NPU, 8192)
        for argv, rota in ((base + ["prefill_NPU_tokens=4096"], ROTA_LOTE_NPU), (base, "NPU")):
            with self.subTest(rota=rota, ultimo=argv[-1]), self.assertRaises(ValueError):
                argv_troca_lote(argv, 4, rota, 8192)

    def test_metricas_do_stderr_por_vaga(self):
        """Com `seq`, só contam as linhas que terminam em ` seq=<s>`."""
        texto = ("mtp verificado posicao=10 drafts_aceitos=2 comprometidos=3 limite=4 seq=0\n"
                 "mtp verificado posicao=20 drafts_aceitos=3 comprometidos=4 limite=4 seq=1\n"
                 "engram_leitura_linhas requisicao=0 posicao=0 faltas=7 fatias=16 seq=1\n"
                 "mtp verificado posicao=13 drafts_aceitos=1 comprometidos=2 limite=4 seq=0\n")
        vaga0, vaga1 = extrair_metricas_stderr(texto, 0), extrair_metricas_stderr(texto, 1)
        self.assertEqual((vaga0["mtp_drafts_aceitos"], vaga0["mtp_verificacoes"], vaga0["engram_faltas"]),
                         (3, 2, None))
        self.assertEqual((vaga1["mtp_drafts_aceitos"], vaga1["mtp_verificacoes"], vaga1["engram_faltas"]), (3, 1, 7))


class TestesMotorFalsoD15(unittest.TestCase):
    """Recusas e plano do motor falso, conforme a RESPOSTA-D15.md.

    @llmdoc Linhas mandadas direto ao `ResidenteLoteSimulado`, sem condutor.
    """

    def setUp(self):
        """Motor falso de 2 vagas com stderr em lista e contexto 100.

        @return None
        @llmdoc Contexto 100 para testar o limite `total + maximo`.
        """
        self.stderr = []
        self.motor = ResidenteLoteSimulado(2, (5, 5), contexto=100, stderr=self.stderr.append)

    def test_recusas_listadas(self):
        """Cada caso do item 5 e da divergência 3 responde a recusa certa, sem derrubar o motor."""
        m = self.motor
        casos = [("entrar x 10 5", "recusado "), ("entrar 2 10 5", "recusado "), ("xyz 0", "recusado "),
                 ("", "recusado "), ("entrar 0 10", "recusado_seq 0 "), ("entrar 0 0 5", "recusado_seq 0 "),
                 ("entrar 0 90 20", "recusado_seq 0 "), ("bloco 1 0 5 6", "recusado_seq 1 "),
                 ("passo 1 5 0", "recusado_seq 1 "), ("fim 1", "recusado_seq 1 ")]
        for linha, prefixo in casos:
            with self.subTest(linha=linha):
                self.assertTrue(m.comando(linha).startswith(prefixo), m.recusas[-1])
        self.assertEqual(m.comando("entrar 0 20 5"), "entrou 0")
        self.assertTrue(m.comando("entrar 0 20 5").startswith("recusado_seq 0 slot occupied"))
        self.assertEqual(m.comando("fim 0"), "recusado_seq 0 fim before consuming the prompt")
        self.assertTrue(m.comando("mtp_lote 0 1 20 4").startswith("recusado "))
        self.assertIsNone(m.morto)
        self.assertTrue(any(l.startswith("recusa_protocolo estado=sem_mudanca seq=0 ") for l in self.stderr))

    def test_erro_de_plano_so_na_primeira_linha_e_limpo(self):
        """Erro de plano na primeira linha devolve a vaga a livre; da segunda em diante derruba o motor."""
        m = self.motor
        ids = " ".join(str(i) for i in range(1, 21))
        self.assertEqual(m.comando("entrar 0 20 5"), "entrou 0")
        self.assertTrue(m.comando("bloco 0 0 " + ids[:20]).startswith("recusado_seq 0 prefill outside the plan"))
        self.assertTrue(m.comando("bloco 0 0 " + ids).startswith("recusado_seq 0 free slot"))
        grande = ResidenteLoteSimulado(1, (5, 5))
        self.assertEqual(grande.comando("entrar 0 2050 5"), "entrou 0")
        self.assertTrue(grande.comando("bloco 0 0 " + " ".join(["7"] * 2048)).startswith("argmax 0 "))
        with self.assertRaises(ErroProtocoloLote):
            grande.comando("bloco 0 2048 7 7")
        self.assertIsNotNone(grande.morto)


class TestesLoteSimulado(unittest.TestCase):
    """Condutor e fila sobre o motor simulado em lote.

    @llmdoc Respostas curtas salvo onde o teste precisa de decode longo.
    """

    FAIXA = (30, 90)

    def criar(self, capacidade: int = 2, **extra) -> MotorLoteSimulado:
        """Motor simulado em lote.

        @param capacidade vagas. @param extra parâmetros do construtor.
        @return MotorLoteSimulado
        @llmdoc Faixa de resposta padrão `FAIXA`.
        """
        extra.setdefault("tokens_resposta", self.FAIXA)
        return MotorLoteSimulado(capacidade=capacidade, **extra)

    def test_bits_por_sequencia_iguais_a_uma_vaga(self):
        """Três sequências juntas: mesmas entradas MTP e mesmo texto que cada uma servida sozinha."""
        pedidos = [pedido_lote("Pergunta número %d %s" % (i, "x" * i), "s%d" % i) for i in range(6)]
        lote = self.criar(3, escala_tempo=0.02)
        resultados, fios = {}, []
        for pedido in pedidos:
            fios.append(consumir_em_thread(lote.generate(pedido), resultados, pedido["id"]))
            if len(fios) % 3 == 0:
                for fio in fios[-3:]:
                    fio.join(PRAZO_S)
        sozinho = self.criar(1)
        for pedido in pedidos:
            eventos_sozinho = list(sozinho.generate(pedido))
            with self.subTest(pedido=pedido["id"]):
                self.assertEqual(resultados[pedido["id"]][-1]["type"], "end")
                self.assertEqual(texto_de(resultados[pedido["id"]]), texto_de(eventos_sozinho))
                self.assertEqual(texto_de(eventos_sozinho), texto_referencia(pedido, self.FAIXA))
        self.assertEqual(entradas_por_total(lote.residente.linhas), entradas_por_total(sozinho.residente.linhas))
        self.assertEqual(max(lote.residente.tamanhos_mtp), 3, "no step served the three sequences together")

    def test_recusa_por_sequencia_nao_afeta_as_outras(self):
        """`recusado_seq` vira 400 `engine_refusal` só para o pedido recusado; o outro termina normalmente."""
        motor = self.criar(2, recusar_acima=200)
        registro = RegistroMemoria()
        fila = MultiplexedQueue(motor, registro)
        resultados = {}
        fios = [consumir_em_thread(fila.generate(pedido_lote("curto", "ok")), resultados, "ok"),
                consumir_em_thread(fila.generate(pedido_lote("y" * 400, "grande")), resultados, "grande")]
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual(resultados["ok"][-1]["type"], "end")
        ultimo = resultados["grande"][-1]
        self.assertEqual((ultimo["type"], ultimo.get("invalid_request"), ultimo.get("refusal")),
                         ("error", True, "engine_refusal"))
        self.assertEqual((registro.por_id("grande")["status"], registro.por_id("ok")["status"]), (400, 200))
        self.assertEqual(motor.condutor.ocupadas(), 0)

    def test_fila_com_vagas_ocupadas_espera_em_ordem_sem_400(self):
        """Com 2 vagas e 4 clientes, só 2 geram ao mesmo tempo; os outros esperam na ordem de chegada, sem 400."""
        motor = self.criar(2)
        registro = RegistroMemoria()
        fila = MultiplexedQueue(motor, registro)
        abertos = [fila.generate(pedido_lote("cliente %d" % i, "c%d" % i)) for i in range(2)]
        for gerador in abertos:
            next(gerador)
        resultados, fios = {}, []
        for i in (2, 3):
            fios.append(consumir_em_thread(fila.generate(pedido_lote("cliente %d" % i, "c%d" % i)), resultados,
                                           "c%d" % i))
            esperar(lambda: fila.state()["queue"] == i - 1)
        self.assertEqual(fila.state()["slots"], 2)
        list(abertos[0])
        list(abertos[1])
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual({k: v[-1]["type"] for k, v in resultados.items()}, {"c2": "end", "c3": "end"})
        self.assertLessEqual(registro.por_id("c2")["time"], registro.por_id("c3")["time"])
        self.assertEqual(sorted(linha["status"] for linha in registro.linhas), [200, 200, 200, 200])
        self.assertEqual(fila.state()["queue"], 0)

    def test_desconexao_conclui_a_vaga_em_segundo_plano(self):
        """Fechar o gerador no meio pede o encerramento: a vaga sai com `fim <s>` e fica livre."""
        motor = self.criar(2, tokens_resposta=(1500, 1500), escala_tempo=0.02)
        gerador = motor.generate(pedido_lote("desiste", "a"))
        for evento in gerador:
            if evento["type"] == "text":
                break
        gerador.close()
        esperar(lambda: motor.condutor.ocupadas() == 0)
        self.assertEqual(motor.residente.linhas[-1], "fim 0")
        self.assertEqual(list(motor.generate(pedido_lote("depois", "b")))[-1]["type"], "end")

    def test_parada_e_max_tokens(self):
        """Parada corta o texto antes dela; `max_tokens` corta na contagem certa e limita o passo MTP."""
        motor = self.criar(2)
        referencia = texto_referencia(pedido_lote("parada", "p"), self.FAIXA)
        parada = referencia[10:14]
        eventos = list(motor.generate(pedido_lote("parada", "p", stop=[parada])))
        self.assertEqual((eventos[-1]["type"], eventos[-1]["reason"]), ("end", "stop_sequence"))
        self.assertEqual(texto_de(eventos), referencia[:referencia.find(parada)])
        eventos = list(motor.generate(pedido_lote("corte", "m", max_tokens=6)))
        self.assertEqual((eventos[-1]["reason"], eventos[-1]["output_tokens"]), ("max_tokens", 6))
        self.assertEqual(motor.condutor.ocupadas(), 0)

    def test_falha_fatal_chega_a_todas_as_sequencias(self):
        """Falha do motor no `mtp_lote` derruba o condutor: todas as sequências recebem erro e o estado é erro."""
        motor = self.criar(2, residente=ResidenteLoteSimulado(2, self.FAIXA, falhar_em="mtp_lote"))
        resultados = {}
        fios = [consumir_em_thread(motor.generate(pedido_lote("um", "a")), resultados, "a"),
                consumir_em_thread(motor.generate(pedido_lote("dois", "b")), resultados, "b")]
        for fio in fios:
            fio.join(PRAZO_S)
        for chave in ("a", "b"):
            with self.subTest(chave=chave):
                self.assertEqual(resultados[chave][-1]["type"], "error")
                self.assertIn("failure injected", resultados[chave][-1]["message"])
        self.assertEqual(motor.state()["state"], "error")

    def test_telemetria_por_sequencia(self):
        """Durante a geração o estado traz cada vaga ocupada; no fim, a vaga vai à linha do Registro."""
        motor = self.criar(2, tokens_resposta=(600, 600), escala_tempo=0.02)
        registro = RegistroMemoria()
        fila = MultiplexedQueue(motor, registro)
        resultados = {}
        fios = [consumir_em_thread(fila.generate(pedido_lote("telemetria %d" % i, "t%d" % i)), resultados, "t%d" % i)
                for i in range(2)]
        esperar(lambda: len([s for s in fila.state()["sequences"] if s["output_tokens"] > 5]) == 2)
        estado = fila.state()
        self.assertEqual((estado["state"], estado["slots"], estado["queue"]), ("generating", 2, 0))
        self.assertEqual(sorted(s["slot"] for s in estado["sequences"]), [0, 1])
        for fio in fios:
            fio.join(PRAZO_S)
        for chave in ("t0", "t1"):
            self.assertEqual(resultados[chave][-1]["type"], "end")
            self.assertIn(registro.por_id(chave)["slot"], (0, 1))
        self.assertEqual(fila.state()["sequences"], [])


class TestesHTTPLote(unittest.TestCase):
    """Servidor HTTP inteiro com o motor simulado em lote e três clientes ao mesmo tempo.

    @llmdoc Registro real em SQLite temporário; tradutores reais; motor de `criar_motor("simulado", 2)`.
    """

    def setUp(self):
        """Sobe o servidor numa porta livre.

        @return None
        @llmdoc Motor com 2 vagas, pela mesma fábrica do `--vagas 2`.
        """
        from llm_http_server.metrics.registry import Registry

        self._pasta = tempfile.TemporaryDirectory()
        self.registro = Registry(str(Path(self._pasta.name) / "metricas.sqlite"), automatic_writes=False)
        self.motor = criar_motor("simulado", 2, tokens_resposta=(200, 200), escala_tempo=0.01)
        self.servidor = montar_servidor(self.motor, self.registro)
        self.porta = self.servidor.server_address[1]
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()

    def tearDown(self):
        """Desliga o servidor e o registro.

        @return None
        @llmdoc Pasta temporária apagada.
        """
        self.servidor.shutdown()
        self.servidor.server_close()
        self.registro.close()
        self._pasta.cleanup()

    def pedir(self, metodo: str, caminho: str, corpo: dict | None = None) -> tuple[int, object]:
        """Faz uma requisição JSON.

        @param metodo método HTTP. @param caminho caminho. @param corpo corpo JSON ou None.
        @return tuple (status, corpo decodificado).
        @llmdoc Uma conexão por chamada.
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=PRAZO_S)
        try:
            conexao.request(metodo, caminho, body=json.dumps(corpo) if corpo is not None else None,
                            headers={"Content-Type": "application/json"})
            resposta = conexao.getresponse()
            return resposta.status, json.loads(resposta.read() or b"null")
        finally:
            conexao.close()

    def test_tres_clientes_duas_vagas(self):
        """Três POST /v1/messages simultâneos: 200 com o texto de cada um; o estado mostra as vagas."""
        respostas = {}

        def cliente(i: int):
            """Um cliente Anthropic.

            @param i número do cliente.
            @return None
            @llmdoc Guarda status e corpo.
            """
            respostas[i] = self.pedir("POST", "/v1/messages", {
                "model": "Qwen3.8-Flash-Next", "max_tokens": 500, "messages": [{"role": "user", "content": "cliente %d" % i}]})

        fios = [threading.Thread(target=cliente, args=(i,), daemon=True) for i in range(3)]
        for fio in fios:
            fio.start()
        estados = []
        limite = time.monotonic() + PRAZO_S
        while any(f.is_alive() for f in fios) and time.monotonic() < limite:
            estados.append(self.pedir("GET", "/api/state")[1])
            time.sleep(0.02)
        for fio in fios:
            fio.join(PRAZO_S)
        for i, (status, corpo) in sorted(respostas.items()):
            with self.subTest(cliente=i):
                self.assertEqual(status, 200)
                self.assertEqual(corpo["content"][0]["text"],
                                 texto_referencia(pedido_lote("cliente %d" % i, "x"), (200, 200)))
        self.assertEqual(sorted(respostas), [0, 1, 2])
        self.assertTrue(all(e["slots"] == 2 for e in estados))
        self.assertTrue(all(len(e["sequences"]) <= 2 for e in estados))
        self.assertEqual([linha["status"] for linha in self.registro.requests(10)], [200, 200, 200])


class TestesCondutorDireto(unittest.TestCase):
    """Guardas do condutor que não dependem de motor.

    @llmdoc Canal falso por função.
    """

    @staticmethod
    def _ate_o_fim(sequencia) -> list:
        """Itens da caixa até `concluida`, `recusa` ou `erro`.

        @param sequencia sequência admitida.
        @return list itens na ordem.
        @llmdoc Auxiliar com prazo por item.
        """
        itens = []
        while not itens or itens[-1][0] not in ("concluida", "recusa", "erro"):
            itens.append(sequencia.caixa.get(timeout=PRAZO_S))
        return itens

    def test_recusa_na_primeira_linha_do_prompt_so_afeta_a_vaga(self):
        """`recusado_seq` à primeira linha do prompt libera a vaga; a outra sequência termina e o condutor segue."""
        motor = ResidenteLoteSimulado(2, (5, 5))
        cortadas = []

        def canal(linha: str) -> str:
            """Corta a primeira linha `bloco` antes de mandá-la ao motor, que a recusa por estar fora do plano.

            @param linha linha do protocolo.
            @return str resposta do motor falso.
            """
            if linha.startswith("bloco ") and not cortadas:
                cortadas.append(linha)
                linha = " ".join(linha.split()[:-10])
            return motor.comando(linha)

        condutor = CondutorLote(canal, 2, {EOS_SIMULADO}, capacidade_linha=8192, lugares_radix=6)
        ids = TokenizadorSimuladoLote.ids_prompt("abc" * 10)
        errada = condutor.admitir("errada", ids, 100)
        certa = condutor.admitir("certa", ids[:20], 100)
        self.assertEqual(self._ate_o_fim(errada)[-1][0], "recusa")
        self.assertEqual(self._ate_o_fim(certa)[-1][0], "concluida")
        esperar(lambda: condutor.ocupadas() == 0)
        self.assertIsNone(condutor.falha)
        condutor.parar(PRAZO_S)

    def test_dois_prompts_em_leitura_nunca_intercalam_bloco(self):
        """Dois prompts longos em leitura ao mesmo tempo: as linhas de um nunca intercalam as do outro, só `mtp_lote`."""
        motor = ResidenteLoteSimulado(3, (200, 200))
        liberar = threading.Event()
        linhas = []

        def canal(linha: str) -> str:
            """Segura a primeira linha até as três sequências serem admitidas e grava a ordem das linhas.

            @param linha linha do protocolo.
            @return str resposta do motor falso.
            @llmdoc Com as três admitidas antes do primeiro `entrar`, os dois prompts longos ficam em leitura juntos.
            """
            if not liberar.wait(PRAZO_S):
                raise AssertionError("the sequences were not admitted in time")
            linhas.append(linha)
            return motor.comando(linha)

        condutor = CondutorLote(canal, 3, {EOS_SIMULADO}, capacidade_linha=8192, lugares_radix=6)
        sequencias = []
        for nome, texto, maximo in (("curta", "c" * 30, 200), ("longa_a", "a" * 20000, 100),
                                    ("longa_b", "b" * 20000, 100)):
            sequencias.append(condutor.admitir(nome, TokenizadorSimuladoLote.ids_prompt(texto), maximo))
        liberar.set()
        for sequencia in sequencias:
            self.assertEqual(self._ate_o_fim(sequencia)[-1][0], "concluida")
        esperar(lambda: condutor.ocupadas() == 0)
        self.assertIsNone(condutor.falha)
        condutor.parar(PRAZO_S)
        entradas = {int(l.split()[1]): (i, int(l.split()[2])) for i, l in enumerate(linhas) if l.startswith("entrar ")}
        longas = sorted(v for v, (_, total) in entradas.items() if total == 20000)
        prompt = [(i, int(l.split()[1])) for i, l in enumerate(linhas) if l.split()[0] in ("bloco", "passo")]
        primeira_longa = min(i for i, v in prompt if v in longas)
        self.assertEqual(len(longas), 2)
        self.assertTrue(all(entradas[v][0] < primeira_longa for v in longas), "the two long prompts were not read together")
        ordem = [v for _, v in prompt]
        corridas = [v for j, v in enumerate(ordem) if j == 0 or ordem[j - 1] != v]
        self.assertEqual(len(corridas), len(set(corridas)), "interleaved prompt lines: %r" % ordem)
        for vaga in longas:
            indices = [i for i, v in prompt if v == vaga]
            self.assertEqual(len(indices), 4)
            self.assertTrue(any(linhas[k].startswith("mtp_lote ") for k in range(indices[0], indices[-1])),
                            "no decode between the prompt lines of slot %d" % vaga)

    def test_mtp_lote_recusado_encerra_as_vagas_da_linha(self):
        """`recusado` ao `mtp_lote` entrega a recusa às sequências da linha e as conclui com `fim <s>`."""
        motor = ResidenteLoteSimulado(1, (50, 50))
        injetada = []

        def canal(linha: str) -> str:
            """Recusa o primeiro `mtp_lote` sem repassá-lo ao motor.

            @param linha linha do protocolo.
            @return str resposta.
            @llmdoc Simula a recusa da linha inteira da divergência 3.
            """
            if linha.startswith("mtp_lote ") and not injetada:
                injetada.append(linha)
                return "recusado slot 0 repeated in mtp_lote"
            return motor.comando(linha)

        condutor = CondutorLote(canal, 1, {EOS_SIMULADO}, capacidade_linha=8192, lugares_radix=6)
        sequencia = condutor.admitir("x", TokenizadorSimuladoLote.ids_prompt("abc" * 10), 100)
        self.assertEqual(self._ate_o_fim(sequencia)[-1][0], "recusa")
        esperar(lambda: condutor.ocupadas() == 0)
        self.assertEqual(motor.linhas[-1], "fim 0")
        condutor.parar(PRAZO_S)


def _carregar_motor_real():
    """Importa o módulo de testes do motor real (residente falso, transporte TCP, tokenizador falso).

    @return module test_motor_real.
    @llmdoc Os testes ficam na mesma pasta; o pytest a põe no caminho de importação.
    """
    import test_motor_real

    return test_motor_real


tmr = _carregar_motor_real()


class TestesMotorRealLote(tmr.TestesMotorReal):
    """MotorReal com 1, 2 e 4 vagas contra o residente falso com respostas sorteadas."""

    def setUp(self):
        """Prepara como no motor real, com o residente de respostas sorteadas no lugar do de resposta fixa.

        @return None
        """
        super().setUp()
        self.trocar_residente()

    def trocar_residente(self, **opcoes) -> None:
        """Substitui o residente falso por outro com opções.

        @param opcoes opções de `test_motor_real.ResidenteFalso`.
        @return None
        @llmdoc Mesmo controle e identidade (o registro continua valendo).
        """
        self.residente.fechar()
        self.residente = tmr.ResidenteFalso(**opcoes)

    def criar_lote(self, vagas: int = 2, contexto: int = 131072, **extra) -> MotorReal:
        """MotorReal com o perfil de lote de `vagas` gravado em temporários.

        @param vagas N do perfil. @param contexto T por vaga. @param extra parâmetros do construtor.
        @return MotorReal
        """
        return self.criar({str(vagas): tmr.gravar_perfil(self.pasta, vagas, contexto)}, vagas=vagas, **extra)

    def test_argv_dos_perfis_2_e_4(self):
        """O argv da troca é `argv_troca_lote(manifesto do perfil, N, ...)`; DLL e contexto vêm do perfil."""
        for vagas, contexto in ((2, 131072), (4, 65536)):
            with self.subTest(vagas=vagas):
                motor = self.criar_lote(vagas, contexto)
                self.assertEqual(motor.argv_lote, tmr.argv_lote_base(contexto) + [
                    "prefill_pedaco_M8B=8192", "serve_lote=%d" % vagas, "lote_prefixo_reaproveitado=vaga"])
                self.assertEqual(motor.motor_dll_lote, str(self.pasta / ("lote-%d.dll" % vagas)))
                self.assertEqual((motor.capacidade, motor.contexto_max, motor.pedaco_lote), (vagas, contexto, 8192))
                motor.shut_down()

    def test_perfil_de_uma_vaga_vai_pelo_lote(self):
        """`vagas` 1 com o perfil "1": argv com `serve_lote=1`, DLL do perfil e o pedido servido na vaga 0 de uma troca
        só, que fecha limpa."""
        perfil = tmr.gravar_perfil(self.pasta, 1, 262144)
        motor = self.criar({"1": perfil}, vagas=1)
        self.assertEqual(motor.argv_lote, tmr.argv_lote_base(262144) + [
            "prefill_pedaco_M8B=8192", "serve_lote=1", "lote_prefixo_reaproveitado=vaga"])
        self.assertEqual((motor.capacidade, motor.contexto_max, motor.motor_dll_lote), (1, 262144, perfil["motor_dll"]))
        eventos = list(motor.generate(tmr.pedido("Oi", id="a")))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        pedido_motor = next(p for p in self.residente.pedidos if p["comando"] == "motor")
        self.assertEqual((pedido_motor["dll"], pedido_motor["argv"]), (perfil["motor_dll"], motor.argv_lote))
        self.assertEqual((len(self.residente.trocas), motor.state()["slots"]), (1, 1))
        final = motor.shut_down()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))

    def test_perfil_com_rota_NPU_mantem_as_opcoes_NPU(self):
        """`lote_rota=NPU_entrada`: o argv da troca mantém as opções NPU do manifesto; sem o diretório, erro no start."""
        def perfil_NPU(sem: str = " ") -> dict:
            """Perfil "4" com a rota NPU.

            @param sem prefixo das opções que saem do manifesto (padrão: nenhuma).
            @return dict `perfis_vagas`.
            """
            argv = [a for a in tmr.ARGV_NPU if not a.startswith(sem)]
            return {"4": dict(tmr.gravar_perfil(self.pasta, 4, 65536, argv), lote_rota="NPU_entrada")}

        motor = self.criar(perfil_NPU(), vagas=4)
        self.assertEqual(motor.argv_lote, tmr.ARGV_NPU + ["prefill_pedaco_M8B=8192", "serve_lote=4",
                                                          "lote_prefixo_reaproveitado=vaga"])
        self.assertEqual((motor.rota_lote, motor._opcoes_retiradas_lote), ("NPU_entrada", []))
        motor.shut_down()
        with self.assertRaises(ValueError):
            self.criar(perfil_NPU("prefill_NPU_diretorio="), vagas=4)

    def test_duas_requisicoes_numa_troca_em_lote_com_a_DLL_do_perfil(self):
        """Duas requisições simultâneas numa troca só, cada uma com o texto que teria sozinha."""
        motor = self.criar_lote()
        resultados = {}
        fios = [consumir_em_thread(motor.generate(tmr.pedido("Primeira pergunta", id="a")), resultados, "a"),
                consumir_em_thread(motor.generate(tmr.pedido("Segunda, mais longa", id="b")), resultados, "b")]
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual(len(self.residente.trocas), 1)
        pedido_motor = next(p for p in self.residente.pedidos if p["comando"] == "motor")
        self.assertEqual(pedido_motor["dll"], str(self.pasta / "lote-2.dll"))
        self.assertEqual(pedido_motor["argv"], motor.argv_lote)
        tokenizador = tmr.TokenizadorFalso()
        for chave, conteudo in (("a", "Primeira pergunta"), ("b", "Segunda, mais longa")):
            with self.subTest(chave=chave):
                self.assertEqual(resultados[chave][-1]["type"], "end")
                ids = tokenizador.ids_prompt([{"role": "user", "content": conteudo}])
                resposta = resposta_da_sequencia(ids, (30, 60))
                self.assertEqual(tmr.texto_de(resultados[chave]),
                                 tokenizador.decodificar(resposta[:resposta.index(EOS_SIMULADO)]))
                self.assertEqual(resultados[chave][-1]["batch"]["fonte_mtp_aceitacao"], "stderr")
        final = motor.shut_down()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))
        self.assertTrue(self.trava_livre())

    def test_estado_com_vagas(self):
        """O estado publica vagas, contexto por vaga, as vagas ocupadas, modo lote e o cache por vaga."""
        self.trocar_residente(tokens_resposta=(400, 400), escala_tempo=0.02)
        motor = self.criar_lote()
        resultados = {}
        fio = consumir_em_thread(motor.generate(tmr.pedido("state", id="e")), resultados, "e")
        esperar(lambda: any(s["output_tokens"] > 2 for s in motor.state()["sequences"]))
        estado = motor.state()
        self.assertEqual((estado["state"], estado["slots"], estado["max_context"]), ("generating", 2, 131072))
        self.assertEqual([s["slot"] for s in estado["sequences"]], [0])
        self.assertEqual(estado["real_engine"]["mode"], "batch")
        self.assertTrue(estado["prefix_cache"]["available"])
        fio.join(PRAZO_S)
        self.assertEqual(resultados["e"][-1]["type"], "end")
        self.assertFalse(any(linha.startswith("requisicao") for linha in self.residente.trocas[0]["linhas"]))

    def test_prontidao_sem_lote_nao_recebe_nenhuma_linha(self):
        """DLL que não declara `lote=2`: nenhuma linha sai, a troca fecha limpa e o pedido vira erro."""
        self.trocar_residente(prontidao="serve MTP pronto k=3 cap=16")
        motor = self.criar_lote()
        eventos = list(motor.generate(tmr.pedido("Oi", id="a")))
        self.assertEqual(eventos[-1]["type"], "error")
        self.assertIn("lote=2", eventos[-1]["message"])
        esperar(lambda: self.residente.trocas and self.residente.trocas[0]["codigo"] is not None)
        self.assertEqual(self.residente.trocas[0]["linhas"], [])
        self.assertEqual((self.residente.trocas[0]["codigo"], self.residente.contaminado), (0, False))

    def test_tres_recusas_do_lote(self):
        """`max_tokens` > 32000 sofre clamp seguro; `context_exceeded` quando prompt lota a vaga e `engine_refusal` só da vaga."""
        self.trocar_residente(recusar_acima=60)
        motor = self.criar_lote()
        # Prompt que ocupa toda a vaga (>= 131072) continua recusado com contexto_excedido antes de abrir troca
        contexto = list(motor.generate(tmr.pedido("z" * 131080, id="c", max_tokens=32000)))[-1]
        self.assertEqual(contexto.get("refusal"), "context_exceeded")
        self.assertIn("per-slot context of 131072 tokens with 2 slots", contexto["message"])
        self.assertEqual(self.residente.trocas, [])
        # max_tokens=32001 em prompt curto sofre clamp seguro e conclui normalmente
        clampado = list(motor.generate(tmr.pedido("Oi", id="s", max_tokens=32001)))
        self.assertEqual(clampado[-1]["type"], "end")
        recusada = list(motor.generate(tmr.pedido("z" * 80, id="grande")))[-1]
        self.assertEqual((recusada.get("invalid_request"), recusada.get("refusal")), (True, "engine_refusal"))
        self.assertIn("batch slot 0 (the exchange continues)", recusada["message"])
        seguinte = list(motor.generate(tmr.pedido("ok", id="ok", max_tokens=20)))
        self.assertEqual((seguinte[-1]["type"], len(self.residente.trocas)), ("end", 1))
        final = motor.shut_down()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))

    def test_fila_cheia_espera_sem_400(self):
        """Três clientes com duas vagas: o terceiro espera na fila do núcleo e todos terminam com 200."""
        self.trocar_residente(tokens_resposta=(400, 400), escala_tempo=0.05)
        motor = self.criar_lote()
        registro = RegistroMemoria()
        fila = MultiplexedQueue(motor, registro)
        resultados = {}
        fios = [consumir_em_thread(fila.generate(tmr.pedido("cliente %d" % i, id="c%d" % i)), resultados, "c%d" % i)
                for i in range(3)]
        esperar(lambda: fila.state()["queue"] == 1)
        self.assertLessEqual(len(fila.state()["sequences"]), 2)
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual({k: v[-1]["type"] for k, v in resultados.items()}, {"c0": "end", "c1": "end", "c2": "end"})
        self.assertEqual(sorted(linha["status"] for linha in registro.linhas), [200, 200, 200])
        self.assertLessEqual(max(self.residente.motores_lote[0].tamanhos_mtp), 2)
        self.assertEqual(len(self.residente.trocas), 1)

    def test_cessao_espera_a_vaga_ocupada(self):
        """Com a fila da GPU pedindo e uma vaga ocupada a cessão espera; com as vagas livres, ela fecha a troca."""
        self.trocar_residente(tokens_resposta=(400, 400), escala_tempo=0.02)
        sinais = [None]
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=lambda: sinais[-1])
        resultados = {}
        fio = consumir_em_thread(motor.generate(tmr.pedido("longa", id="l")), resultados, "l")
        esperar(lambda: any(s["output_tokens"] > 2 for s in motor.state()["sequences"]))
        sinais.append("manual bench request (test)")
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(motor.state()["real_engine"]["session"], "ready")
        fio.join(PRAZO_S)
        self.assertEqual(resultados["l"][-1]["type"], "end")
        esperar(lambda: motor._condutor.ocupadas() == 0)
        self.assertEqual(motor._ceder_se_preciso(), "manual bench request (test)")
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")
        self.assertIn("test", motor.state()["real_engine"]["yield"]["reason"])
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())

    def test_abertura_do_lote_com_falha_unica_da_sonda_abre_a_troca(self):
        """Abertura da troca em lote (`_abrir_lote`): falha uma vez e a releitura responde sem pedido, então a troca
        abre e o pedido sai; com a falha repetida, o pedido recebe BancadaOcupada e o motor não fica em erro."""
        from napkin.server.motor.bancada_windows import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired"), None])
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.generate(tmr.pedido("Oi", id="a")))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 1))
        self.assertEqual(motor.shut_down()["codigo"], 0)
        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired 1"), ErroSonda("TimeoutExpired 2")])
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.generate(tmr.pedido("Oi", id="b")))
        self.assertEqual(eventos[-1]["type"], "error", eventos[-1])
        self.assertTrue(eventos[-1]["message"].startswith(
            "bench yielded to the GPU queue: queue probe failed twice in a row"), eventos[-1]["message"])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 1))
        self.assertNotEqual(motor.state()["state"], "error")
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")

    def lote_ocioso_com_sonda(self, respostas: list) -> tuple:
        """Abre uma troca em lote, atende um pedido e espera as vagas livres, com a sonda roteirizada.

        @param respostas roteiro da sonda; a primeira resposta é a da abertura da troca (tem de deixar abrir).
        @return tuple (MotorReal com a troca em lote pronta e ociosa, lista das respostas usadas pela sonda).
        @llmdoc Vigia com intervalo de 60 s: só a chamada direta de `_ceder_se_preciso` consulta a sonda depois da
                abertura durante o teste.
        """
        sonda, chamadas = self.sonda_roteirizada(respostas)
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=sonda)
        self.assertEqual(list(motor.generate(tmr.pedido("Oi", id="a")))[-1]["type"], "end")
        esperar(lambda: motor._condutor.ocupadas() == 0)
        self.assertEqual(motor.state()["real_engine"]["session"], "ready")
        return motor, chamadas

    def test_vigia_do_lote_com_falha_unica_da_sonda_rele_e_nao_cede(self):
        """Lote ocioso, sonda falha uma vez e a releitura responde sem pedido: a troca em lote fica, sem cessão."""
        from napkin.server.motor.bancada_windows import ErroSonda

        motor, chamadas = self.lote_ocioso_com_sonda([None, ErroSonda("TimeoutExpired"), None])
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(len(chamadas), 3)
        detalhe = motor.state()["real_engine"]
        self.assertEqual((detalhe["session"], detalhe["gpu_lock"], detalhe["yield"]), ("ready", True, None))
        self.assertEqual(self.residente.trocas[0]["codigo"], None)

    def test_vigia_do_lote_com_falha_unica_e_releitura_com_pedido_cede_pelo_pedido(self):
        """Lote ocioso, sonda falha uma vez e a releitura vê a fila pedindo: cede com o motivo da releitura."""
        from napkin.server.motor.bancada_windows import ErroSonda

        motor, chamadas = self.lote_ocioso_com_sonda([None, ErroSonda("TimeoutExpired"),
                                                      "manual bench request (t)"])
        self.assertEqual(motor._ceder_se_preciso(), "manual bench request (t)")
        self.assertEqual(len(chamadas), 3)
        self.assertEqual(motor.state()["real_engine"]["yield"]["reason"], "manual bench request (t)")
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())

    def test_perfil_com_DLL_de_lote_ausente_recusado_no_start(self):
        """DLL do perfil apagada: OSError no start, sem nenhum pedido ao residente."""
        perfil = tmr.gravar_perfil(self.pasta, 2, 131072)
        Path(perfil["motor_dll"]).unlink()
        with self.assertRaises(OSError):
            self.criar({"2": perfil}, vagas=2)
        self.assertEqual(self.residente.pedidos, [])

    def test_perfil_fora_do_contrato_recusado_no_start(self):
        """`vagas` fora de 1, 2 e 4, perfil ausente, chave desconhecida e manifesto fora da regra: erro no start.

        @return None
        @llmdoc O T por vaga sai só do `contexto=` do manifesto do perfil: manifesto sem ele ou com valor fora de
                CONTEXTOS_PERFIL_LOTE é recusado. Cada manifesto alterado vai numa subpasta própria, porque
                `gravar_perfil` grava o manifesto pelo N do perfil e sobrescreveria o dos outros casos.
        """
        perfil = tmr.gravar_perfil(self.pasta, 2, 131072)
        casos = [(v, {"2": perfil}) for v in (0, 3, 8, True, "2", 4)]
        casos += [(2, {"2": dict(perfil, **mudanca)})
                  for mudanca in ({"SHA256_lote_programas": "0" * 64}, {"lote_rota": "NPU"}, {"lote_pedaco_M8B": 2048})]
        casos += [(1, {"3": perfil})]
        for nome, argv in (("contexto-fora", tmr.argv_lote_base(32768)),
                           ("sem-contexto", [a for a in tmr.argv_lote_base(131072) if not a.startswith("contexto=")])):
            subpasta = self.pasta / nome
            subpasta.mkdir()
            casos += [(2, {"2": tmr.gravar_perfil(subpasta, 2, 131072, argv)})]
        for vagas, perfis in casos:
            with self.subTest(vagas=vagas), self.assertRaises(ValueError):
                self.criar(perfis, vagas=vagas)
        self.assertEqual(self.residente.pedidos, [])
        with self.assertRaises(ValueError):
            criar_motor("real", 3, configuracao={})

    def test_contexto_por_vaga_sai_do_manifesto(self):
        """O `contexto_max` do lote é o `contexto=` do manifesto do perfil, o mesmo valor com que o motor da troca roda."""
        motor = self.criar_lote(2, 131072)
        self.assertEqual((motor.contexto_max, motor.model_metadata()["max_context"]), (131072, 131072))


for _nome in [n for n in dir(tmr.TestesMotorReal) if n.startswith("test_")]:
    setattr(TestesMotorRealLote, _nome, None)


if __name__ == "__main__":
    unittest.main()
