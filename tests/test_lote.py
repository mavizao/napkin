"""Testes das vagas no start (lote justaposto) sobre o servidor E17, sem GPU (motores simulados e residente falso).

Responsabilidades:
- Conferir o texto do protocolo LOTE-MUX v1 (`protocolo_lote.py`): linhas, leitura conferida das respostas, argv da
  troca, prontidão com `lote=<N>` e o plano em pedaços (o `plano_prefill` da E17 com pedaço).
- Conferir o motor falso da D15 (recusas listadas, erro de plano limpo só na primeira linha, stderr por vaga) e o
  condutor (prefill intercalado, recusa por sequência, desconexão, parada, `max_tokens`, falha fatal, telemetria).
- Conferir a fila do núcleo (`FilaMultiplexada`): N vagas, ordem de chegada e espera sem 400 com as vagas ocupadas,
  inclusive pelo HTTP com três clientes.
- Conferir o `MotorReal` com `vagas` 1, 2 e 4: perfil de uma vaga idêntico à E17-R2 (argv e DLL da configuração e do
  manifesto de produção), argv dos perfis 2 e 4, perfil com as chaves SHA256_* antigas aceito sem ler o SHA-256,
  contexto por vaga tirado só do `contexto=` do manifesto do perfil (sem ele, ou fora da lista, recusado no start),
  `vagas` fora de 1, 2 e 4 recusado, recusas
  `saida_excedida`, `contexto_excedido` (citando o contexto por vaga) e `recusa_motor` da vaga, cessão que espera a
  vaga ocupada e cache de prefixo indisponível no lote sem a chave `lote_prefixo_reaproveitado`.
- Servir de base aos testes do prefixo por vaga (`test_lote_prefixo.py`): o residente falso em lote e o
  `gravar_perfil` aceitam a opção.
- Rota NPU do lote (NPU-LOTE-B4): o argv da troca com `lote_rota=NPU_entrada` mantém as opções NPU e exige as três
  chaves de CHAVES_ROTA_NPU_EXIGIDAS (sem `prefill_NPU_fontes`, que é só registro, o argv é aceito); o perfil com a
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

from napkin.server.motor import criar_motor
from napkin.server.motor.condutor_lote import CondutorLote
from napkin.server.motor.lote_simulado import (EOS_SIMULADO, MotorLoteSimulado, ResidenteLoteSimulado,
                                                TokenizadorSimuladoLote, resposta_da_sequencia)
from napkin.server.motor.protocolo_lote import (ROTA_LOTE_GPU, ROTA_LOTE_NPU, ErroProtocoloLote, RecusaLinha,
                                                 RecusaSequencia, argv_troca_lote, conferir_prontidao_lote,
                                                 ler_aceitos_lote, ler_argmax, ler_entrada, ler_fim,
                                                 ler_programas_justapostos, linha_mtp_lote, linhas_imagem_max)
from napkin.server.motor.real import MotorReal, TravaGPU, extrair_metricas_stderr, plano_prefill
from napkin.server.motor.simulado import serializar_prompt
from napkin.server.nucleo.fila import FilaMultiplexada

PRAZO_S = 20.0


class RegistroMemoria:
    """Registro de teste em memória: métricas publicadas e linhas de requisição.

    @llmdoc Mesma interface usada pela fila (`publicar`, `registrar_requisicao`).
    """

    def __init__(self) -> None:
        """Zera as listas.

        @return None
        @llmdoc Uma trava protege as listas (a fila grava de várias threads).
        """
        self.metricas, self.linhas = [], []
        self._trava = threading.Lock()

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Guarda uma métrica.

        @param nome nome. @param valor valor. @param instante instante (ignorado).
        @return None
        @llmdoc Contrato do Registro.
        """
        with self._trava:
            self.metricas.append((nome, valor))

    def registrar_requisicao(self, linha: dict) -> None:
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
        assert len(achadas) == 1, "esperada uma linha de %s, vieram %d" % (id_requisicao, len(achadas))
        return achadas[0]


def pedido_lote(conteudo: str, id_requisicao: str, **extra) -> dict:
    """Pedido do contrato com uma mensagem do usuário.

    @param conteudo texto. @param id_requisicao ID do pedido. @param extra campos substitutos.
    @return dict pedido.
    @llmdoc `max_tokens` padrão 4000 (acima das respostas simuladas).
    """
    base = {"id": id_requisicao, "sistema": "", "mensagens": [{"papel": "user", "conteudo": conteudo}],
            "max_tokens": 4000, "temperatura": 0.0, "modelo": "mk395"}
    base.update(extra)
    return base


def texto_de(eventos: list[dict]) -> str:
    """Concatena os deltas de texto.

    @param eventos eventos de `gerar`.
    @return str texto.
    @llmdoc Auxiliar.
    """
    return "".join(e["delta"] for e in eventos if e["tipo"] == "texto")


def texto_referencia(pedido: dict, tokens_resposta: tuple[int, int], maximo: int | None = None) -> str:
    """Texto que o motor simulado gera para o pedido servido sozinho (referência de uma vaga).

    @param pedido pedido do contrato. @param tokens_resposta faixa usada pelo motor. @param maximo corte ou None.
    @return str texto esperado.
    @llmdoc Recalcula pela função do motor falso: só o prompt entra na conta.
    """
    ids = TokenizadorSimuladoLote.ids_prompt(serializar_prompt(pedido["mensagens"], pedido.get("sistema") or ""))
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
            eventos.append({"tipo": "excecao", "erro": repr(erro)})
        destino[chave] = eventos

    fio = threading.Thread(target=correr, daemon=True)
    fio.start()
    return fio


def esperar(condicao, prazo: float = PRAZO_S, mensagem: str = "condição não atingida") -> None:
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
            ler_entrada("recusado_seq 1 prompt grande demais", 1)
        self.assertEqual(recusa.exception.motivo, "prompt grande demais")
        for resposta in ("entrou 0", "recusado_seq 0 x", "fim 1"):
            with self.subTest(resposta=resposta), self.assertRaises(ErroProtocoloLote):
                ler_entrada(resposta, 1)
        self.assertEqual(ler_argmax("argmax 1 42", 1), 42)
        with self.assertRaises(ErroProtocoloLote):
            ler_argmax("argmax 0 42", 1)

    def test_argv_e_prontidao(self):
        """O argv da troca ganha `serve_lote=N`; a prontidão tem de declarar o mesmo N."""
        argv = ["h.exe", "x.hsaco", "modo=serve", "prefill_grande=2048"]
        self.assertEqual(argv_troca_lote(argv, 2)[-1], "serve_lote=2")
        for ruim in (argv + ["serve_lote=2"], argv + ["prefill_prompt_tokens=10"]):
            with self.subTest(argv=ruim), self.assertRaises(ValueError):
                argv_troca_lote(ruim, 2)
        self.assertEqual(argv_troca_lote(argv, 1)[-1], "serve_lote=1")
        with self.assertRaises(ValueError):
            argv_troca_lote(argv, 0)
        conferir_prontidao_lote("serve MTP pronto k=3 prefill_formas=0 cap=16 lote=2", 2)
        for linha in ("serve MTP pronto k=3 prefill_formas=0 cap=16", "serve MTP pronto k=3 lote=4"):
            with self.subTest(linha=linha), self.assertRaises(ErroProtocoloLote):
                conferir_prontidao_lote(linha, 2)

    def test_recusas_na_leitura(self):
        """`recusado` vira RecusaLinha; `recusado_seq` vira RecusaSequencia por vaga e é fatal no `aceitos_lote`."""
        with self.assertRaises(RecusaLinha) as recusa:
            ler_argmax("recusado comando desconhecido", 1)
        self.assertEqual(recusa.exception.motivo, "comando desconhecido")
        with self.assertRaises(RecusaSequencia) as recusa_seq:
            ler_argmax("recusado_seq 1 prefill fora do plano", 1)
        self.assertEqual((recusa_seq.exception.vaga, recusa_seq.exception.motivo), (1, "prefill fora do plano"))
        with self.assertRaises(RecusaSequencia):
            ler_fim("recusado_seq 0 fim antes de consumir o prompt", 0)
        entradas = [(0, 5, 10, 4)]
        with self.assertRaises(RecusaLinha):
            ler_aceitos_lote("recusado vaga 0 com prompt incompleto no mtp_lote", entradas)
        for resposta in ("recusado_seq 0 x", "recusado_seq 1 x"):
            with self.subTest(resposta=resposta), self.assertRaises(ErroProtocoloLote):
                ler_aceitos_lote(resposta, entradas)

    def test_argv_lote_com_M8B(self):
        """Com `prefill_M8B=sim`, o lote exige `prefill_pedaco_M8B` válido e recusa `prefill_NPU*` sem rota."""
        argv = ["h.exe", "x.hsaco", "modo=serve", "prefill_grande=2048", "prefill_M8B=sim"]
        self.assertEqual(argv_troca_lote(argv + ["prefill_pedaco_M8B=8192"], 2)[-1], "serve_lote=2")
        for ruim in (argv, argv + ["prefill_pedaco_M8B=3000"], argv + ["prefill_pedaco_M8B=8192",
                                                                         "prefill_NPU=entrada"]):
            with self.subTest(argv=ruim[4:]), self.assertRaises(ValueError):
                argv_troca_lote(ruim, 2)

    def test_argv_lote_rota_NPU(self):
        """Rota NPU_entrada: as opções NPU ficam na ordem; sem uma das três chaves exigidas, ou com prefill_NPU_tokens,
        recusa; sem `prefill_NPU_fontes`, que é só registro, aceita."""
        base = ["h.exe", "x.hsaco", "modo=serve", "prefill_grande=2048", "prefill_NPU=entrada", "prefill_NPU_camadas=0",
                "prefill_NPU_diretorio=C:\\npu", "prefill_NPU_fontes=abc", "prefill_preparo_B=antecipado_faixa_apos_X",
                "prefill_M8B=sim"]
        npu = argv_troca_lote(base, 4, "C:\\J4", ROTA_LOTE_NPU, 8192)
        self.assertEqual(npu, base + ["prefill_pedaco_M8B=8192", "serve_lote=4", "lote_programas=C:\\J4"])
        gpu = argv_troca_lote(base, 4, "C:\\J4", ROTA_LOTE_GPU, 8192)
        self.assertEqual(gpu, ["h.exe", "x.hsaco", "modo=serve", "prefill_grande=2048", "prefill_M8B=sim",
                               "prefill_pedaco_M8B=8192", "serve_lote=4", "lote_programas=C:\\J4"])
        for i in range(4, 7):
            with self.subTest(sem=base[i]), self.assertRaises(ValueError):
                argv_troca_lote(base[:i] + base[i + 1:], 4, "C:\\J4", ROTA_LOTE_NPU, 8192)
        sem_fontes = base[:7] + base[8:]
        self.assertEqual(argv_troca_lote(sem_fontes, 4, "C:\\J4", ROTA_LOTE_NPU, 8192),
                         sem_fontes + ["prefill_pedaco_M8B=8192", "serve_lote=4", "lote_programas=C:\\J4"])
        for argv, rota in ((base + ["prefill_NPU_tokens=4096"], ROTA_LOTE_NPU), (base, None), (base, "NPU")):
            with self.subTest(rota=rota, ultimo=argv[-1]), self.assertRaises(ValueError):
                argv_troca_lote(argv, 4, "C:\\J4", rota, 8192)

    def test_plano_em_pedacos(self):
        """Prefixo maior que 2048 em linhas de até P; cauda menor que 16 em `passo`; até 2048, a rota de 2048."""
        self.assertEqual(plano_prefill(20000, 2048, True, 8192), [8192, 8192, 3616])
        self.assertEqual(plano_prefill(18440, 2048, True, 8192), [8192, 8192, 2048] + [1] * 8)
        self.assertEqual(plano_prefill(3000, 2048, True, 8192), [3000])
        self.assertEqual(plano_prefill(2050, 2048, True, 8192), [2048, 1, 1])
        self.assertEqual(plano_prefill(10, 2048, True, 8192), [1] * 10)
        for pedaco in (1024, 3000):
            with self.subTest(pedaco=pedaco), self.assertRaises(ValueError):
                plano_prefill(100, 2048, True, pedaco)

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
        self.assertEqual(extrair_metricas_stderr(texto)["mtp_verificacoes"], 3)

    def test_programas_justapostos_do_stderr(self):
        """A linha do decode em lote dá K; ausente dá None; capacidade diferente, campo ausente ou repetição falham."""
        linha = "serve decode_mtp modo=lote drafts_unidos=1 lote_justaposto=2 programas_justapostos=20"
        self.assertEqual(ler_programas_justapostos("x\n%s\nserve MTP pronto k=3 lote=2\n" % linha, 2), 20)
        self.assertIsNone(ler_programas_justapostos("serve MTP pronto k=3 lote=2\n", 2))
        for texto in (linha.replace("=2 ", "=4 "), linha.replace(" programas_justapostos=20", ""),
                      linha + "\n" + linha):
            with self.subTest(texto=texto[-30:]), self.assertRaises(ErroProtocoloLote):
                ler_programas_justapostos(texto, 2)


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
        self.assertTrue(m.comando("entrar 0 20 5").startswith("recusado_seq 0 vaga ocupada"))
        self.assertEqual(m.comando("fim 0"), "recusado_seq 0 fim antes de consumir o prompt")
        self.assertTrue(m.comando("mtp_lote 0 1 20 4").startswith("recusado "))
        self.assertIsNone(m.morto)
        self.assertTrue(any(l.startswith("recusa_protocolo estado=sem_mudanca seq=0 ") for l in self.stderr))

    def test_erro_de_plano_so_na_primeira_linha_e_limpo(self):
        """Erro de plano na primeira linha devolve a vaga a livre; da segunda em diante derruba o motor."""
        m = self.motor
        ids = " ".join(str(i) for i in range(1, 21))
        self.assertEqual(m.comando("entrar 0 20 5"), "entrou 0")
        self.assertTrue(m.comando("bloco 0 0 " + ids[:20]).startswith("recusado_seq 0 prefill fora do plano"))
        self.assertTrue(m.comando("bloco 0 0 " + ids).startswith("recusado_seq 0 vaga livre"))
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
            fios.append(consumir_em_thread(lote.gerar(pedido), resultados, pedido["id"]))
            if len(fios) % 3 == 0:
                for fio in fios[-3:]:
                    fio.join(PRAZO_S)
        sozinho = self.criar(1)
        for pedido in pedidos:
            eventos_sozinho = list(sozinho.gerar(pedido))
            with self.subTest(pedido=pedido["id"]):
                self.assertEqual(resultados[pedido["id"]][-1]["tipo"], "fim")
                self.assertEqual(texto_de(resultados[pedido["id"]]), texto_de(eventos_sozinho))
                self.assertEqual(texto_de(eventos_sozinho), texto_referencia(pedido, self.FAIXA))
        self.assertEqual(entradas_por_total(lote.residente.linhas), entradas_por_total(sozinho.residente.linhas))
        self.assertEqual(max(lote.residente.tamanhos_mtp), 3, "nenhum passo serviu as três sequências juntas")

    def test_recusa_por_sequencia_nao_afeta_as_outras(self):
        """`recusado_seq` vira 400 `recusa_motor` só para o pedido recusado; o outro termina normalmente."""
        motor = self.criar(2, recusar_acima=200)
        registro = RegistroMemoria()
        fila = FilaMultiplexada(motor, registro)
        resultados = {}
        fios = [consumir_em_thread(fila.gerar(pedido_lote("curto", "ok")), resultados, "ok"),
                consumir_em_thread(fila.gerar(pedido_lote("y" * 400, "grande")), resultados, "grande")]
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual(resultados["ok"][-1]["tipo"], "fim")
        ultimo = resultados["grande"][-1]
        self.assertEqual((ultimo["tipo"], ultimo.get("pedido_invalido"), ultimo.get("recusa")),
                         ("erro", True, "recusa_motor"))
        self.assertEqual((registro.por_id("grande")["status"], registro.por_id("ok")["status"]), (400, 200))
        self.assertEqual(motor.condutor.ocupadas(), 0)

    def test_fila_com_vagas_ocupadas_espera_em_ordem_sem_400(self):
        """Com 2 vagas e 4 clientes, só 2 geram ao mesmo tempo; os outros esperam na ordem de chegada, sem 400."""
        motor = self.criar(2)
        registro = RegistroMemoria()
        fila = FilaMultiplexada(motor, registro)
        abertos = [fila.gerar(pedido_lote("cliente %d" % i, "c%d" % i)) for i in range(2)]
        for gerador in abertos:
            next(gerador)
        resultados, fios = {}, []
        for i in (2, 3):
            fios.append(consumir_em_thread(fila.gerar(pedido_lote("cliente %d" % i, "c%d" % i)), resultados,
                                           "c%d" % i))
            esperar(lambda: fila.estado()["fila"] == i - 1)
        self.assertEqual(fila.estado()["vagas"], 2)
        list(abertos[0])
        list(abertos[1])
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual({k: v[-1]["tipo"] for k, v in resultados.items()}, {"c2": "fim", "c3": "fim"})
        self.assertLessEqual(registro.por_id("c2")["hora"], registro.por_id("c3")["hora"])
        self.assertEqual(sorted(linha["status"] for linha in registro.linhas), [200, 200, 200, 200])
        self.assertEqual(fila.estado()["fila"], 0)

    def test_desconexao_conclui_a_vaga_em_segundo_plano(self):
        """Fechar o gerador no meio pede o encerramento: a vaga sai com `fim <s>` e fica livre."""
        motor = self.criar(2, tokens_resposta=(1500, 1500), escala_tempo=0.02)
        gerador = motor.gerar(pedido_lote("desiste", "a"))
        for evento in gerador:
            if evento["tipo"] == "texto":
                break
        gerador.close()
        esperar(lambda: motor.condutor.ocupadas() == 0)
        self.assertEqual(motor.residente.linhas[-1], "fim 0")
        self.assertEqual(list(motor.gerar(pedido_lote("depois", "b")))[-1]["tipo"], "fim")

    def test_parada_e_max_tokens(self):
        """Parada corta o texto antes dela; `max_tokens` corta na contagem certa e limita o passo MTP."""
        motor = self.criar(2)
        referencia = texto_referencia(pedido_lote("parada", "p"), self.FAIXA)
        parada = referencia[10:14]
        eventos = list(motor.gerar(pedido_lote("parada", "p", parar=[parada])))
        self.assertEqual((eventos[-1]["tipo"], eventos[-1]["motivo"]), ("fim", "parada"))
        self.assertEqual(texto_de(eventos), referencia[:referencia.find(parada)])
        eventos = list(motor.gerar(pedido_lote("corte", "m", max_tokens=6)))
        self.assertEqual((eventos[-1]["motivo"], eventos[-1]["tokens_saida"]), ("max_tokens", 6))
        self.assertEqual(motor.condutor.ocupadas(), 0)

    def test_falha_fatal_chega_a_todas_as_sequencias(self):
        """Falha do motor no `mtp_lote` derruba o condutor: todas as sequências recebem erro e o estado é erro."""
        motor = self.criar(2, residente=ResidenteLoteSimulado(2, self.FAIXA, falhar_em="mtp_lote"))
        resultados = {}
        fios = [consumir_em_thread(motor.gerar(pedido_lote("um", "a")), resultados, "a"),
                consumir_em_thread(motor.gerar(pedido_lote("dois", "b")), resultados, "b")]
        for fio in fios:
            fio.join(PRAZO_S)
        for chave in ("a", "b"):
            with self.subTest(chave=chave):
                self.assertEqual(resultados[chave][-1]["tipo"], "erro")
                self.assertIn("falha injetada", resultados[chave][-1]["mensagem"])
        self.assertEqual(motor.estado()["estado"], "erro")

    def test_telemetria_por_sequencia(self):
        """Durante a geração o estado traz cada vaga ocupada; no fim, a vaga vai à linha do Registro."""
        motor = self.criar(2, tokens_resposta=(600, 600), escala_tempo=0.02)
        registro = RegistroMemoria()
        fila = FilaMultiplexada(motor, registro)
        resultados = {}
        fios = [consumir_em_thread(fila.gerar(pedido_lote("telemetria %d" % i, "t%d" % i)), resultados, "t%d" % i)
                for i in range(2)]
        esperar(lambda: len([s for s in fila.estado()["sequencias"] if s["tokens_saida"] > 5]) == 2)
        estado = fila.estado()
        self.assertEqual((estado["estado"], estado["vagas"], estado["fila"]), ("gerando", 2, 0))
        self.assertEqual(sorted(s["vaga"] for s in estado["sequencias"]), [0, 1])
        for fio in fios:
            fio.join(PRAZO_S)
        for chave in ("t0", "t1"):
            self.assertEqual(resultados[chave][-1]["tipo"], "fim")
            self.assertIn(registro.por_id(chave)["vaga"], (0, 1))
        self.assertEqual(fila.estado()["sequencias"], [])


class TestesHTTPLote(unittest.TestCase):
    """Servidor HTTP inteiro com o motor simulado em lote e três clientes ao mesmo tempo.

    @llmdoc Registro real em SQLite temporário; tradutores reais; motor de `criar_motor("simulado", 2)`.
    """

    def setUp(self):
        """Sobe o servidor numa porta livre.

        @return None
        @llmdoc Motor com 2 vagas, pela mesma fábrica do `--vagas 2`.
        """
        from napkin.server.metricas.registro import Registro
        from napkin.server.nucleo.rotas import Rotas
        from napkin.server.nucleo.servidor import criar_servidor
        from napkin.server.tradutores import anthropic, openai

        self._pasta = tempfile.TemporaryDirectory()
        self.registro = Registro(str(Path(self._pasta.name) / "metricas.sqlite"), gravacao_automatica=False)
        rotas = Rotas()
        anthropic.registrar_rotas(rotas)
        openai.registrar_rotas(rotas)
        self.motor = criar_motor("simulado", 2, tokens_resposta=(200, 200), escala_tempo=0.01)
        self.servidor = criar_servidor("127.0.0.1", 0, self.motor, self.registro, rotas, silencioso=True)
        self.porta = self.servidor.server_address[1]
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()

    def tearDown(self):
        """Desliga o servidor e o registro.

        @return None
        @llmdoc Pasta temporária apagada.
        """
        self.servidor.shutdown()
        self.servidor.server_close()
        self.registro.fechar()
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
            estados.append(self.pedir("GET", "/api/estado")[1])
            time.sleep(0.02)
        for fio in fios:
            fio.join(PRAZO_S)
        for i, (status, corpo) in sorted(respostas.items()):
            with self.subTest(cliente=i):
                self.assertEqual(status, 200)
                self.assertEqual(corpo["content"][0]["text"],
                                 texto_referencia(pedido_lote("cliente %d" % i, "x"), (200, 200)))
        self.assertEqual(sorted(respostas), [0, 1, 2])
        self.assertTrue(all(e["vagas"] == 2 for e in estados))
        self.assertTrue(all(len(e["sequencias"]) <= 2 for e in estados))
        self.assertEqual([linha["status"] for linha in self.registro.requisicoes(10)], [200, 200, 200])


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
        condutor = CondutorLote(motor.comando, 2, {EOS_SIMULADO})
        ids = TokenizadorSimuladoLote.ids_prompt("abc" * 10)
        errada = condutor.admitir("errada", ids, [10, 20], 100)
        certa = condutor.admitir("certa", ids[:20], [20], 100)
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
                raise AssertionError("as sequências não foram admitidas no prazo")
            linhas.append(linha)
            return motor.comando(linha)

        condutor = CondutorLote(canal, 3, {EOS_SIMULADO})
        sequencias = [condutor.admitir("curta", TokenizadorSimuladoLote.ids_prompt("c" * 30),
                                       plano_prefill(30, 2048, True, 8192), 200)]
        for letra in "ab":
            sequencias.append(condutor.admitir("longa_" + letra, TokenizadorSimuladoLote.ids_prompt(letra * 20000),
                                               plano_prefill(20000, 2048, True, 8192), 100))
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
        self.assertTrue(all(entradas[v][0] < primeira_longa for v in longas), "os dois prompts longos não leram juntos")
        ordem = [v for _, v in prompt]
        corridas = [v for j, v in enumerate(ordem) if j == 0 or ordem[j - 1] != v]
        self.assertEqual(len(corridas), len(set(corridas)), "linhas de prompt intercaladas: %r" % ordem)
        for vaga in longas:
            indices = [i for i, v in prompt if v == vaga]
            self.assertEqual(len(indices), 3)
            self.assertTrue(any(linhas[k].startswith("mtp_lote ") for k in range(indices[0], indices[-1])),
                            "sem decode entre as linhas do prompt da vaga %d" % vaga)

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
                return "recusado vaga 0 repetida no mtp_lote"
            return motor.comando(linha)

        condutor = CondutorLote(canal, 1, {EOS_SIMULADO})
        sequencia = condutor.admitir("x", TokenizadorSimuladoLote.ids_prompt("abc" * 10), [30], 100)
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

# Cópia do motor-real.json vigente (SERVIDOR-HTTP-1170-20261119, só leitura) e do argumentos_HOST do
# manifesto-producao-262k.json (texto JSON literal), usados para provar que vagas=1 monta a E17-R2.
MOTOR_REAL_PRODUCAO = {
    "compartilhado": "C:\\mk395\\campanha\\TRIAGEM-1131-RESIDENTE-r1\\compartilhado.json",
    "manifesto_referencia": "C:\\mk395\\campanha\\SERVIDOR-HTTP-1170-20261119\\manifesto-producao-262k.json",
    "opcoes_acrescentadas": ["prefill_sessao=aberta", "prefill_pedaco_M8B=8192", "prefill_prefixo_reaproveitado=sessao"],
    "motor_dll": "C:\\mk395\\build\\SESSAO-262K-dll\\mk395_motor.dll",
    "diretorio_trocas": "C:\\mk395\\campanha\\SERVIDOR-HTTP-1170-20261119\\trocas",
    "liberar_apos_ocioso_s": 900.0,
    "intervalo_cessao_s": 5.0,
}
ARGUMENTOS_HOST_PRODUCAO_JSON = r'''[
    "C:\\mk395\\build\\C1131-composicao-definitiva-r3-HOST-r1\\mk395_host.exe",
    "C:\\mk395\\build\\HSACO-CONTEXTO-262K-20261125\\persistente.hsaco",
    "pesos=C:\\mk395\\pesos",
    "modo=serve",
    "programa=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\decode-m1-conferencia.mkg1",
    "manifesto=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\decode-m1-conferencia.tsv",
    "programa_mtp=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\verify-m4.mkg1",
    "manifesto_mtp=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\verify-m4.tsv",
    "programa_draft=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\draft-passo-m1.mkg1",
    "manifesto_draft=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\draft-passo-m1.tsv",
    "programa_publicar=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\publicar-m4.mkg1",
    "manifesto_publicar=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\publicar-m4.tsv",
    "redraft_diretorio=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\redraft",
    "draft_cabeca=inteira",
    "contexto=262144",
    "quente_linhas=16000000",
    "prefill_grande=2048",
    "prefill_CPU=15",
    "prefill_CPU_modo=antecipado",
    "prefill_blocos=80",
    "perfil_395=desligado",
    "perfil_prefill=desligado",
    "diagnostico_prefill_MOE=desligado",
    "prefill_NPU=entrada",
    "prefill_NPU_camadas=0",
    "prefill_NPU_diretorio=C:\\mk395\\build\\DIMENSOES-MODELO-20261204-NPU\\flashnext",
    "prefill_NPU_fontes=c153123cdb85bab220b4cc125b73b50edbb72443c84b160c38df2349bd8569a0",
    "draft_prefill_formas=16,32,64",
    "programa_draft3=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\draft3\\draft-passo-m1x3-podada.mkg1",
    "manifesto_draft3=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\draft3\\draft-passo-m1x3-podada.tsv",
    "prefill_publicacao_engram=fluxo",
    "programa_draft3_redraft=C:\\mk395\\build\\PROGRAMAS-CONTEXTO-262K\\draft3",
    "draft_selecao=C:\\\\mk395\\\\build\\\\MED-CABECA-TAMANHO-20261124\\\\selecao-B3-65536\\\\ids.i32le",
    "draft_selecao_manifesto=C:\\\\mk395\\\\build\\\\MED-CABECA-TAMANHO-20261124\\\\selecao-B3-65536\\\\manifesto.json",
    "draft_selecao_texto=sim",
    "modo_serve=24604",
    "prefill_zeragem=apos_entrada_camada0",
    "prefill_tokens=fixados",
    "prefill_engram_inicio=antes_ligacao",
    "prefill_ligacao=reaproveitada",
    "prefill_preparo_B=antecipado_faixa_apos_X",
    "prefill_misturador_final=ultimo_ladrilho",
    "prefill_M8B=sim",
    "prefill_prompt_tokens=8000",
    "prefill_estacionamento_bancos=1"
]'''
HSACO_PRODUCAO = "C:\\mk395\\build\\HSACO-CONTEXTO-262K-20261125\\persistente.hsaco"
CHAVES_ESTADO_E17 = {"estado", "fila", "contexto_usado", "contexto_max", "modelo", "modelo_nome", "modelo_ativo",
                     "requisicao_atual", "motor_real", "cache_prefixo"}
CHAVES_MOTOR_REAL_E17 = {"modo", "sessao", "troca", "residente_pid", "contaminado", "ultimo_erro", "stderr",
                         "trava_gpu", "requisicoes_na_troca", "liberar_apos_ocioso_s", "intervalo_cessao_s", "cessao"}


def argv_lote_base(contexto: int) -> list[str]:
    """Argv base de um perfil de lote no formato do manifesto selado: rota 2048, MTP, M8B, sem NPU e sem pedaço.

    @param contexto T por vaga.
    @return list[str] argv com `contexto=<T>`.
    @llmdoc Mesmo hsaco e pesos do residente falso, para o argv dos perfis ficar igual ao de produção; nada compara
            esses valores com a carga.
    """
    return [a.replace("contexto=32768", "contexto=%d" % contexto) for a in tmr.ARGV_M8B
            if not a.startswith("prefill_NPU")]


def gravar_perfil(pasta: Path, vagas: int, contexto: int, argv: list[str] | None = None,
                  prefixo: str | None = None) -> dict:
    """Grava a DLL e o manifesto temporários de um perfil e devolve a entrada de `perfis_vagas`.

    @param pasta pasta temporária. @param vagas N do perfil. @param contexto T por vaga.
    @param argv argv base do manifesto (padrão: `argv_lote_base(contexto)`).
    @param prefixo valor da chave opcional `lote_prefixo_reaproveitado`, ou None para não pôr a chave.
    @return dict entrada do perfil, sem chave de SHA-256.
    @llmdoc O manifesto traz `prefill_prompt_tokens` como o manifesto real, que `argv_de_manifesto` retira.
    """
    dll = pasta / ("lote-%d.dll" % vagas)
    dll.write_bytes(b"DLL de lote de %d vagas" % vagas)
    manifesto = pasta / ("manifesto-lote-%d.json" % vagas)
    manifesto.write_text(json.dumps({"argumentos_HOST": (argv or argv_lote_base(contexto))
                                     + ["prefill_prompt_tokens=8000"]}), encoding="utf-8")
    perfil = {"motor_dll": str(dll), "manifesto_referencia": str(manifesto), "contexto": contexto,
              "lote_programas": "C:\\mk395\\build\\CABIMENTO-T%d-J%d" % (contexto, vagas),
              "lote_rota": "GPU_declarada", "lote_pedaco_M8B": 8192}
    if prefixo is not None:
        perfil["lote_prefixo_reaproveitado"] = prefixo
    return perfil


class ResidenteFalsoLote(tmr.ResidenteFalso):
    """Residente falso cujo motor fala LOTE-MUX v1, pelo cérebro do motor simulado em lote.

    @llmdoc A prontidão declara `lote=<N>` do argv (`serve_lote`), salvo com `sem_lote_na_prontidao`, e termina em
            ` prefixo=vaga` quando o argv traz `lote_prefixo_reaproveitado=vaga` (o motor simulado da troca liga então
            o prefixo por vaga). `prefixo_na_prontidao` força a declaração (True) ou a ausência (False) do sufixo,
            para os testes de prontidão divergente. O EOF da entrada com vaga aberta termina com código 1 (contamina),
            como no contrato. `respostas` (testes do tool use em lote) fixa a resposta de uma sequência por uma função
            do prompt, repassada ao motor simulado da troca.
    """

    def __init__(self, **opcoes):
        """Sobe o residente falso com as opções do motor em lote.

        @param opcoes `recusar_acima`, `tokens_resposta`, `sem_lote_na_prontidao`, `escala_tempo`,
               `prefixo_na_prontidao` (None segue o argv), `respostas` (função dos IDs do prompt que devolve os IDs
               fixos da resposta, ou None para a sorteada). A troca aceita linhas `imagem` quando o argv dela traz
               `imagem_linhas_max=<N>`, como o HOST da V3.
        @return None
        @llmdoc Guarda os motores simulados de cada troca em `motores_lote`.
        """
        self.recusar_acima = opcoes.pop("recusar_acima", None)
        self.tokens_resposta = opcoes.pop("tokens_resposta", (30, 60))
        self.sem_lote_na_prontidao = opcoes.pop("sem_lote_na_prontidao", False)
        self.escala_tempo = opcoes.pop("escala_tempo", 0.0)
        self.prefixo_na_prontidao = opcoes.pop("prefixo_na_prontidao", None)
        self.respostas = opcoes.pop("respostas", None)
        self.motores_lote = []
        super().__init__(**opcoes)

    @staticmethod
    def _prefixo_no_argv(argv: list[str]) -> bool:
        """Diz se o argv da troca liga o prefixo por vaga.

        @param argv argv da troca.
        @return bool True com `lote_prefixo_reaproveitado=vaga`.
        @llmdoc Mesmo critério do HOST: a opção literal no argv.
        """
        return "lote_prefixo_reaproveitado=vaga" in argv

    @staticmethod
    def _opcao(argv: list[str], chave: str) -> int:
        """Valor inteiro de uma opção do argv.

        @param argv argv da troca. @param chave nome da opção.
        @return int valor.
        @throws StopIteration argv sem a opção.
        @llmdoc Auxiliar.
        """
        return int(next(a.split("=", 1)[1] for a in argv if a.startswith(chave + "=")))

    def _linha_pronto(self, argv: list[str]) -> bytes:
        """Prontidão com `lote=<N>` e, no prefixo por vaga, ` prefixo=vaga` no fim.

        @param argv argv da troca.
        @return bytes linha.
        @llmdoc Com `sem_lote_na_prontidao`, a linha sai como a de uma vaga. O texto vem do `linha_prontidao` do
                motor simulado em lote, o mesmo dublê que atende o protocolo da troca.
        """
        if self.sem_lote_na_prontidao:
            return super()._linha_pronto(argv)
        prefixo = (self._prefixo_no_argv(argv) if self.prefixo_na_prontidao is None
                   else self.prefixo_na_prontidao)
        motor = ResidenteLoteSimulado(self._opcao(argv, "serve_lote"), prefixo_vaga=prefixo)
        return (motor.linha_prontidao() + "\n").encode("ascii")

    def _servir(self, troca: dict, leitor, escritor, stderr) -> int:
        """Protocolo multiplexado pelo motor simulado em lote.

        @param troca registro da troca. @param leitor entrada. @param escritor saída. @param stderr stderr da troca.
        @return int 0 no contrato; 1 fora dele ou com vaga aberta no EOF.
        @llmdoc Contexto, pedaço e prefixo por vaga saem do argv da troca, como no HOST.
        """
        argv = troca["argv"]
        motor = ResidenteLoteSimulado(self._opcao(argv, "serve_lote"), self.tokens_resposta, self.escala_tempo,
                                      recusar_acima=self.recusar_acima, contexto=self._opcao(argv, "contexto"),
                                      pedaco=self._opcao(argv, "prefill_pedaco_M8B"),
                                      stderr=lambda linha: stderr.write((linha + "\n").encode("utf-8")),
                                      prefixo_vaga=self._prefixo_no_argv(argv), respostas=self.respostas,
                                      imagem_linhas_max=linhas_imagem_max(argv))
        self.motores_lote.append(motor)
        for bruta in leitor:
            linha = bruta.decode("ascii").strip()
            troca["linhas"].append(linha)
            try:
                resposta = motor.comando(linha)
            except ErroProtocoloLote:
                return 1
            escritor.write((resposta + "\n").encode("ascii"))
        return 1 if any(v is not None for v in motor._vagas) else 0


class TestesPerfilUmaVaga(tmr.TestesMotorReal):
    """Perfil de uma vaga: a configuração e o manifesto de produção montam exatamente a E17-R2.

    @llmdoc Herda o preparo do motor real e troca o registro pelo contrato de carga de produção (hsaco do 262k).
    """

    def setUp(self):
        """Registro com o contrato de produção, manifesto de produção e configuração vigente em temporários.

        @return None
        @llmdoc Só o compartilhado, o manifesto e o diretório de trocas apontam para os temporários.
        """
        super().setUp()
        self.registro.write_text(json.dumps({
            "controle": self.residente.controle, "identidade_servidor_controle": self.residente.identidade,
            "motor_dll": "C:\\mk395\\build\\X\\mk395_motor.dll",
            "contrato_carga": {"pesos": "C:\\mk395\\pesos", "hsaco": HSACO_PRODUCAO, "contexto": "262144"}}),
            encoding="utf-8")
        self.argumentos = json.loads(ARGUMENTOS_HOST_PRODUCAO_JSON)
        manifesto = self.pasta / "manifesto-producao-262k.json"
        manifesto.write_text(json.dumps({"argumentos_HOST": self.argumentos}), encoding="utf-8")
        self.configuracao = dict(MOTOR_REAL_PRODUCAO, compartilhado=str(self.registro),
                                 manifesto_referencia=str(manifesto), diretorio_trocas=str(self.pasta / "trocas"))

    def criar_producao(self, **extra) -> MotorReal:
        """MotorReal pela configuração de produção.

        @param extra chaves a mais na configuração (`vagas`, `perfis_vagas`) ou parâmetros explícitos.
        @return MotorReal
        @llmdoc Sonda da fila falsa (nunca pede a bancada) para o vigia não ler o /tmp do host.
        """
        explicitos = {k: extra.pop(k) for k in list(extra) if k == "vagas_explicitas"}
        motor = MotorReal(dict(self.configuracao, **extra), vagas=explicitos.get("vagas_explicitas"),
                          transporte=tmr.TransporteTCP(self.residente), tokenizador=tmr.TokenizadorFalso(),
                          trava_gpu=TravaGPU(self.caminho_trava), sonda_fila=lambda: None)
        self.motores.append(motor)
        return motor

    def test_vagas_1_monta_o_argv_e_a_DLL_da_E17R2(self):
        """Sem a chave, com `vagas` 1 e com `perfis_vagas` presente: argv, DLL, modo e estado da E17-R2."""
        esperado = ([a for a in self.argumentos if not a.startswith("prefill_prompt_tokens=")]
                    + MOTOR_REAL_PRODUCAO["opcoes_acrescentadas"])
        self.assertEqual(len(esperado), 47)
        perfis = {"2": gravar_perfil(self.pasta, 2, 131072), "4": gravar_perfil(self.pasta, 4, 65536)}
        for extra in ({}, {"vagas": 1}, {"vagas": 1, "perfis_vagas": perfis}):
            with self.subTest(extra=sorted(extra)):
                motor = self.criar_producao(**extra)
                self.assertEqual(motor.argv, esperado)
                self.assertEqual(motor.argv[1], HSACO_PRODUCAO)
                self.assertEqual(motor.motor_dll, "C:\\mk395\\build\\SESSAO-262K-dll\\mk395_motor.dll")
                self.assertEqual((motor.modo, motor.contexto_max, motor.capacidade), ("sessao_aberta", 262144, 1))
                self.assertEqual((motor.pedaco, motor.reaproveitar_prefixo, motor.argv_lote), (8192, True, None))
                estado = motor.estado()
                self.assertEqual(set(estado), CHAVES_ESTADO_E17 | {"vagas"})
                self.assertEqual(set(estado["motor_real"]), CHAVES_MOTOR_REAL_E17)
                self.assertEqual((estado["vagas"], estado["cache_prefixo"]["disponivel"]), (1, True))
                motor.desligar()
        self.assertEqual(self.residente.pedidos, [])

    def test_vagas_explicito_sobrepoe_a_chave_da_configuracao(self):
        """`--vagas 1` (parâmetro explícito) vence `vagas: 2` da configuração e monta a E17-R2."""
        perfis = {"2": gravar_perfil(self.pasta, 2, 131072)}
        motor = self.criar_producao(vagas=2, perfis_vagas=perfis, vagas_explicitas=1)
        self.assertEqual((motor.capacidade, motor.modo), (1, "sessao_aberta"))


class TestesMotorRealLote(tmr.TestesMotorReal):
    """MotorReal com 2 e 4 vagas contra o residente falso em lote.

    @llmdoc Carga de 262144 no registro; topo da configuração é a sessão aberta do 262k; o lote vem do perfil.
    """

    def setUp(self):
        """Prepara como no motor real, com o residente em lote e a carga de 262144.

        @return None
        @llmdoc O residente de uma vaga criado pelo pai é fechado e substituído.
        """
        super().setUp()
        self.residente.fechar()
        self.residente = ResidenteFalsoLote()
        self.gravar_registro("262144")

    def trocar_residente(self, **opcoes) -> None:
        """Substitui o residente falso em lote por outro com opções.

        @param opcoes opções de ResidenteFalsoLote.
        @return None
        @llmdoc Mesmo controle e identidade (o registro continua valendo).
        """
        self.residente.fechar()
        self.residente = ResidenteFalsoLote(**opcoes)

    def criar_lote(self, vagas: int = 2, contexto: int = 131072, **extra) -> MotorReal:
        """MotorReal com o perfil de lote de `vagas` gravado em temporários.

        @param vagas N do perfil. @param contexto T por vaga. @param extra parâmetros do construtor.
        @return MotorReal
        @llmdoc Topo: argv da sessão aberta do 262k (perfil de uma vaga), que não entra no lote.
        """
        perfis = {str(vagas): gravar_perfil(self.pasta, vagas, contexto)}
        return self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=vagas, perfis_vagas=perfis, **extra)

    def test_argv_dos_perfis_2_e_4(self):
        """O argv da troca é `argv_troca_lote(manifesto do perfil, N, ...)`; DLL e contexto vêm do perfil."""
        for vagas, contexto in ((2, 131072), (4, 65536)):
            with self.subTest(vagas=vagas):
                motor = self.criar_lote(vagas, contexto)
                esperado = argv_lote_base(contexto) + [
                    "prefill_pedaco_M8B=8192", "serve_lote=%d" % vagas,
                    "lote_programas=C:\\mk395\\build\\CABIMENTO-T%d-J%d" % (contexto, vagas)]
                self.assertEqual(motor.argv_lote, esperado)
                self.assertEqual(motor.motor_dll_lote, str(self.pasta / ("lote-%d.dll" % vagas)))
                self.assertEqual((motor.modo, motor.capacidade, motor.contexto_max, motor.pedaco_lote),
                                 ("lote", vagas, contexto, 8192))
                self.assertEqual(motor.argv, tmr.ARGV_SESSAO_KV_262K)
                self.assertEqual(motor.motor_dll, "C:\\mk395\\build\\X\\mk395_motor.dll")
                motor.desligar()

    def test_perfil_de_uma_vaga_vai_pelo_lote(self):
        """`vagas` 1 com o perfil "1" (o `-fast` de uma vaga): argv com `serve_lote=1` e sem `lote_programas=`, DLL do
        perfil, modo lote e o pedido servido na vaga 0 de uma troca só, que fecha limpa."""
        perfil = {k: v for k, v in gravar_perfil(self.pasta, 1, 262144).items() if k != "lote_programas"}
        motor = self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=1, perfis_vagas={"1": perfil})
        self.assertEqual(motor.argv_lote, argv_lote_base(262144) + ["prefill_pedaco_M8B=8192", "serve_lote=1"])
        self.assertEqual((motor.modo, motor.capacidade, motor.contexto_max, motor.motor_dll_lote),
                         ("lote", 1, 262144, perfil["motor_dll"]))
        eventos = list(motor.gerar(tmr.pedido("Oi", id="a")))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        pedido_motor = next(p for p in self.residente.pedidos if p["comando"] == "motor")
        self.assertEqual((pedido_motor["dll"], pedido_motor["argv"]), (perfil["motor_dll"], motor.argv_lote))
        self.assertEqual((len(self.residente.trocas), motor.estado()["vagas"]), (1, 1))
        final = motor.desligar()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))

    def test_perfil_com_rota_NPU_mantem_as_opcoes_NPU(self):
        """`lote_rota=NPU_entrada`: o argv da troca mantém as opções NPU do manifesto; sem o diretório, erro no start;
        sem `prefill_NPU_fontes`, que é só registro, o perfil é aceito."""
        argv = [a.replace("contexto=32768", "contexto=65536") for a in tmr.ARGV_M8B]
        perfil = dict(gravar_perfil(self.pasta, 4, 65536, argv), lote_rota="NPU_entrada")
        motor = self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=4, perfis_vagas={"4": perfil})
        self.assertEqual(motor.argv_lote, argv + ["prefill_pedaco_M8B=8192", "serve_lote=4",
                                                  "lote_programas=C:\\mk395\\build\\CABIMENTO-T65536-J4"])
        self.assertEqual((motor.rota_lote, motor._opcoes_retiradas_lote), ("NPU_entrada", []))
        motor.desligar()
        sem_fontes = dict(gravar_perfil(self.pasta, 4, 65536, [a for a in argv if not a.startswith("prefill_NPU_fontes=")]),
                          lote_rota="NPU_entrada")
        self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=4, perfis_vagas={"4": sem_fontes}).desligar()
        sem_diretorio = dict(gravar_perfil(self.pasta, 4, 65536,
                                           [a for a in argv if not a.startswith("prefill_NPU_diretorio=")]),
                             lote_rota="NPU_entrada")
        with self.assertRaises(ValueError):
            self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=4, perfis_vagas={"4": sem_diretorio})

    def test_duas_requisicoes_numa_troca_em_lote_com_a_DLL_do_perfil(self):
        """Duas requisições simultâneas numa troca só, cada uma com o texto que teria sozinha."""
        motor = self.criar_lote()
        resultados = {}
        fios = [consumir_em_thread(motor.gerar(tmr.pedido("Primeira pergunta", id="a")), resultados, "a"),
                consumir_em_thread(motor.gerar(tmr.pedido("Segunda, mais longa", id="b")), resultados, "b")]
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual(len(self.residente.trocas), 1)
        pedido_motor = next(p for p in self.residente.pedidos if p["comando"] == "motor")
        self.assertEqual(pedido_motor["dll"], str(self.pasta / "lote-2.dll"))
        self.assertEqual(pedido_motor["argv"], motor.argv_lote)
        tokenizador = tmr.TokenizadorFalso()
        for chave, conteudo in (("a", "Primeira pergunta"), ("b", "Segunda, mais longa")):
            with self.subTest(chave=chave):
                self.assertEqual(resultados[chave][-1]["tipo"], "fim")
                ids = tokenizador.ids_prompt([{"role": "user", "content": conteudo}])
                resposta = resposta_da_sequencia(ids, (30, 60))
                self.assertEqual(tmr.texto_de(resultados[chave]),
                                 tokenizador.decodificar(resposta[:resposta.index(EOS_SIMULADO)]))
                self.assertEqual(resultados[chave][-1]["lote"]["fonte_mtp_aceitacao"], "stderr")
        final = motor.desligar()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))
        self.assertTrue(self.trava_livre())

    def test_estado_com_vagas_e_cache_indisponivel(self):
        """O estado publica vagas, contexto por vaga, as vagas ocupadas, modo lote e o cache indisponível."""
        self.trocar_residente(tokens_resposta=(400, 400), escala_tempo=0.02)
        motor = self.criar_lote()
        resultados = {}
        fio = consumir_em_thread(motor.gerar(tmr.pedido("estado", id="e")), resultados, "e")
        esperar(lambda: any(s["tokens_saida"] > 2 for s in motor.estado()["sequencias"]))
        estado = motor.estado()
        self.assertEqual((estado["estado"], estado["vagas"], estado["contexto_max"]), ("gerando", 2, 131072))
        self.assertEqual([s["vaga"] for s in estado["sequencias"]], [0])
        self.assertEqual(estado["motor_real"]["modo"], "lote")
        self.assertFalse(estado["cache_prefixo"]["disponivel"])
        self.assertIn("lote", estado["cache_prefixo"]["motivo"])
        fio.join(PRAZO_S)
        self.assertEqual(resultados["e"][-1]["tipo"], "fim")
        self.assertFalse(any(linha.startswith("requisicao") for linha in self.residente.trocas[0]["linhas"]))

    def test_prontidao_sem_lote_nao_recebe_nenhuma_linha(self):
        """DLL que não declara `lote=2`: nenhuma linha sai, a troca fecha limpa e o pedido vira erro."""
        self.trocar_residente(sem_lote_na_prontidao=True)
        motor = self.criar_lote()
        eventos = list(motor.gerar(tmr.pedido("Oi", id="a")))
        self.assertEqual(eventos[-1]["tipo"], "erro")
        self.assertIn("lote=2", eventos[-1]["mensagem"])
        esperar(lambda: self.residente.trocas and self.residente.trocas[0]["codigo"] is not None)
        self.assertEqual(self.residente.trocas[0]["linhas"], [])
        self.assertEqual((self.residente.trocas[0]["codigo"], self.residente.contaminado), (0, False))

    def test_tres_recusas_do_lote(self):
        """`saida_excedida`, `contexto_excedido` citando o contexto por vaga e `recusa_motor` só da vaga."""
        self.trocar_residente(recusar_acima=60)
        motor = self.criar_lote()
        saida = list(motor.gerar(tmr.pedido("Oi", id="s", max_tokens=32001)))[-1]
        self.assertEqual((saida.get("pedido_invalido"), saida.get("recusa")), (True, "saida_excedida"))
        contexto = list(motor.gerar(tmr.pedido("z" * 100000, id="c", max_tokens=32000)))[-1]
        self.assertEqual(contexto.get("recusa"), "contexto_excedido")
        self.assertIn("per-slot context of 131072 tokens with 2 slots", contexto["mensagem"])
        self.assertEqual(self.residente.trocas, [])
        recusada = list(motor.gerar(tmr.pedido("z" * 80, id="grande")))[-1]
        self.assertEqual((recusada.get("pedido_invalido"), recusada.get("recusa")), (True, "recusa_motor"))
        self.assertIn("batch slot 0 (the exchange continues)", recusada["mensagem"])
        seguinte = list(motor.gerar(tmr.pedido("ok", id="ok", max_tokens=20)))
        self.assertEqual((seguinte[-1]["tipo"], len(self.residente.trocas)), ("fim", 1))
        final = motor.desligar()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))

    def test_fila_cheia_espera_sem_400(self):
        """Três clientes com duas vagas: o terceiro espera na fila do núcleo e todos terminam com 200."""
        self.trocar_residente(tokens_resposta=(400, 400), escala_tempo=0.05)
        motor = self.criar_lote()
        registro = RegistroMemoria()
        fila = FilaMultiplexada(motor, registro)
        resultados = {}
        fios = [consumir_em_thread(fila.gerar(tmr.pedido("cliente %d" % i, id="c%d" % i)), resultados, "c%d" % i)
                for i in range(3)]
        esperar(lambda: fila.estado()["fila"] == 1)
        self.assertLessEqual(len(fila.estado()["sequencias"]), 2)
        for fio in fios:
            fio.join(PRAZO_S)
        self.assertEqual({k: v[-1]["tipo"] for k, v in resultados.items()}, {"c0": "fim", "c1": "fim", "c2": "fim"})
        self.assertEqual(sorted(linha["status"] for linha in registro.linhas), [200, 200, 200])
        self.assertLessEqual(max(self.residente.motores_lote[0].tamanhos_mtp), 2)
        self.assertEqual(len(self.residente.trocas), 1)

    def test_cessao_espera_a_vaga_ocupada(self):
        """Com a fila da GPU pedindo e uma vaga ocupada a cessão espera; com as vagas livres, ela fecha a troca."""
        self.trocar_residente(tokens_resposta=(400, 400), escala_tempo=0.02)
        sinais = [None]
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=lambda: sinais[-1])
        resultados = {}
        fio = consumir_em_thread(motor.gerar(tmr.pedido("longa", id="l")), resultados, "l")
        esperar(lambda: any(s["tokens_saida"] > 2 for s in motor.estado()["sequencias"]))
        sinais.append("pedido manual da bancada (teste)")
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "pronta")
        fio.join(PRAZO_S)
        self.assertEqual(resultados["l"][-1]["tipo"], "fim")
        esperar(lambda: motor._condutor.ocupadas() == 0)
        self.assertEqual(motor._ceder_se_preciso(), "pedido manual da bancada (teste)")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertIn("teste", motor.estado()["motor_real"]["cessao"]["motivo"])
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())

    def test_abertura_do_lote_com_falha_unica_da_sonda_abre_a_troca(self):
        """Abertura da troca em lote (`_abrir_lote`): falha uma vez e a releitura responde sem pedido, então a troca
        abre e o pedido sai; com a falha repetida, o pedido recebe BancadaOcupada e o motor não fica em erro."""
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired"), None])
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.gerar(tmr.pedido("Oi", id="a")))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 1))
        self.assertEqual(motor.desligar()["codigo"], 0)
        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired 1"), ErroSonda("TimeoutExpired 2")])
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.gerar(tmr.pedido("Oi", id="b")))
        self.assertEqual(eventos[-1]["tipo"], "erro", eventos[-1])
        self.assertTrue(eventos[-1]["mensagem"].startswith(
            "bancada cedida à fila da GPU: sonda da fila falhou duas vezes seguidas"), eventos[-1]["mensagem"])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 1))
        self.assertNotEqual(motor.estado()["estado"], "erro")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")

    def lote_ocioso_com_sonda(self, respostas: list) -> tuple:
        """Abre uma troca em lote, atende um pedido e espera as vagas livres, com a sonda roteirizada.

        @param respostas roteiro da sonda; a primeira resposta é a da abertura da troca (tem de deixar abrir).
        @return tuple (MotorReal com a troca em lote pronta e ociosa, lista das respostas usadas pela sonda).
        @llmdoc Vigia com intervalo de 60 s: só a chamada direta de `_ceder_lote_se_preciso` consulta a sonda depois
                da abertura durante o teste.
        """
        sonda, chamadas = self.sonda_roteirizada(respostas)
        motor = self.criar_lote(intervalo_cessao_s=60.0, sonda_fila=sonda)
        self.assertEqual(list(motor.gerar(tmr.pedido("Oi", id="a")))[-1]["tipo"], "fim")
        esperar(lambda: motor._condutor.ocupadas() == 0)
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "pronta")
        return motor, chamadas

    def test_vigia_do_lote_com_falha_unica_da_sonda_rele_e_nao_cede(self):
        """Lote ocioso, sonda falha uma vez e a releitura responde sem pedido: a troca em lote fica, sem cessão."""
        from napkin.server.motor.cessao import ErroSonda

        motor, chamadas = self.lote_ocioso_com_sonda([None, ErroSonda("TimeoutExpired"), None])
        self.assertIsNone(motor._ceder_lote_se_preciso())
        self.assertEqual(len(chamadas), 3)
        detalhe = motor.estado()["motor_real"]
        self.assertEqual((detalhe["sessao"], detalhe["trava_gpu"], detalhe["cessao"]), ("pronta", True, None))
        self.assertEqual(self.residente.trocas[0]["codigo"], None)

    def test_vigia_do_lote_com_falha_unica_e_releitura_com_pedido_cede_pelo_pedido(self):
        """Lote ocioso, sonda falha uma vez e a releitura vê a fila pedindo: cede com o motivo da releitura."""
        from napkin.server.motor.cessao import ErroSonda

        motor, chamadas = self.lote_ocioso_com_sonda([None, ErroSonda("TimeoutExpired"),
                                                      "pedido manual da bancada (t)"])
        self.assertEqual(motor._ceder_lote_se_preciso(), "pedido manual da bancada (t)")
        self.assertEqual(len(chamadas), 3)
        self.assertEqual(motor.estado()["motor_real"]["cessao"]["motivo"], "pedido manual da bancada (t)")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())

    def test_perfil_com_chaves_SHA256_antigas_sobe_sem_ler_o_SHA256(self):
        """Perfil com SHA256_motor_dll e SHA256_manifesto que não batem com os arquivos: o lote sobe igual."""
        perfil = dict(gravar_perfil(self.pasta, 2, 131072), SHA256_motor_dll="0" * 64, SHA256_manifesto="não é SHA")
        motor = self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=2, perfis_vagas={"2": perfil})
        self.assertEqual((motor.modo, motor.capacidade, motor.motor_dll_lote), ("lote", 2, perfil["motor_dll"]))

    def test_perfil_com_DLL_de_lote_ausente_recusado_no_start(self):
        """DLL do perfil apagada: OSError no start, sem nenhum pedido ao residente."""
        perfil = gravar_perfil(self.pasta, 2, 131072)
        Path(perfil["motor_dll"]).unlink()
        with self.assertRaises(OSError):
            self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=2, perfis_vagas={"2": perfil})
        self.assertEqual(self.residente.pedidos, [])

    def test_perfil_fora_do_contrato_recusado_no_start(self):
        """`vagas` fora de 1, 2 e 4, perfil ausente, chave desconhecida e manifesto fora da regra: erro no start.

        @return None
        @llmdoc O T por vaga sai só do `contexto=` do manifesto do perfil: manifesto sem ele ou com valor fora de
                CONTEXTOS_PERFIL_LOTE é recusado. Cada manifesto alterado vai numa subpasta própria, porque
                `gravar_perfil` grava o manifesto pelo N do perfil e sobrescreveria o dos outros casos.
        """
        perfil = gravar_perfil(self.pasta, 2, 131072)
        casos = [{"vagas": v, "perfis_vagas": {"2": perfil}} for v in (0, 3, 8, True, "2")]
        casos += [{"vagas": 4, "perfis_vagas": {"2": perfil}}, {"vagas": 2}]
        casos += [{"vagas": 2, "perfis_vagas": {"2": dict(perfil, SHA256_lote_programas="0" * 64)}}]
        casos += [{"vagas": 2, "perfis_vagas": {"2": dict(perfil, **mudanca)}}
                  for mudanca in ({"lote_rota": "NPU"}, {"lote_pedaco_M8B": 2048})]
        casos += [{"vagas": 1, "perfis_vagas": {"3": perfil}}]
        com_sessao = gravar_perfil(self.pasta, 4, 65536, argv_lote_base(65536) + ["prefill_sessao=aberta"])
        casos += [{"vagas": 4, "perfis_vagas": {"4": com_sessao}}]
        for nome, argv in (("contexto-fora", argv_lote_base(32768)),
                           ("sem-contexto", [a for a in argv_lote_base(131072) if not a.startswith("contexto=")])):
            subpasta = self.pasta / nome
            subpasta.mkdir()
            casos += [{"vagas": 2, "perfis_vagas": {"2": gravar_perfil(subpasta, 2, 131072, argv)}}]
        for extra in casos:
            with self.subTest(extra=extra.get("vagas")), self.assertRaises(ValueError):
                self.criar(tmr.ARGV_SESSAO_KV_262K, **extra)
        self.assertEqual(self.residente.pedidos, [])
        with self.assertRaises(ValueError):
            criar_motor("real", 3, configuracao={})

    def test_contexto_por_vaga_sai_do_manifesto(self):
        """O `contexto_max` do lote é o `contexto=` do manifesto do perfil; o `contexto` do perfil não é lido.

        @return None
        @llmdoc Fonte única: o motor da troca roda com o `contexto=` do argv, e é esse o limite anunciado e usado na
                admissão, mesmo com outro valor (ou nenhum) na chave `contexto` do perfil.
        """
        perfil = gravar_perfil(self.pasta, 2, 131072)
        for contexto_do_perfil in (65536, None):
            entrada = dict(perfil, contexto=contexto_do_perfil) if contexto_do_perfil else {
                k: v for k, v in perfil.items() if k != "contexto"}
            with self.subTest(contexto_do_perfil=contexto_do_perfil):
                motor = self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=2, perfis_vagas={"2": entrada})
                self.assertEqual(motor.contexto_max, 131072)
                self.assertEqual(motor.metadados_modelo()["contexto_max"], 131072)
                motor.desligar()


for _classe in (TestesPerfilUmaVaga, TestesMotorRealLote):
    for _nome in [n for n in dir(tmr.TestesMotorReal) if n.startswith("test_")]:
        setattr(_classe, _nome, None)


if __name__ == "__main__":
    unittest.main()
