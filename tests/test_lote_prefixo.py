"""Testes do prefixo reaproveitado por vaga no lote (frente VAGAS-ADAPTATIVO), sem GPU.

Responsabilidades:
- Conferir o texto do protocolo com a opção `lote_prefixo_reaproveitado=vaga`: argv da troca, prontidão com o sufixo
  ` prefixo=vaga` (exigido com a opção, recusado sem ela) e a linha `entrar ... reaproveitar=<G> fnv=<hex>`.
- Conferir o dublê do HOST (`ResidenteLoteSimulado` com `prefixo_vaga`): guarda depois da linha que termina em G,
  recusa limpa de G ou fnv divergentes sem tocar o prefixo e descarte na primeira linha aceita de base 0.
- Conferir o condutor com o prefixo por vaga: reaproveitamento na mesma vaga com o fnv certo e o plano a partir de G,
  requisição diferente em outra vaga livre sem destruir o prefixo da primeira, escolha da vaga de uso mais antigo,
  esquecimento do prefixo na recusa do `entrar` e na base 0, `prefill_tok_s` só dos tokens calculados e
  `tokens_reaproveitados` no detalhe; e o `entrar` pela árvore Radix recusado cuja readmissão falha no pré-aquecimento,
  que derruba só a requisição dona.
- Conferir o `MotorReal` em lote: perfil sem a chave com as linhas de antes, chave com valor inválido recusada no
  start, argv e prontidão com o sufixo, base prevista no `inicio`, base efetiva no `fim` e `cache_prefixo` disponível
  no estado (com `modo`, `origem` e `nos_radix` lidos pelo painel), com os contadores somados depois do fim da troca;
  pela fila do núcleo, a linha do registro com a base efetiva e a telemetria da vaga com `base`.

@package testes
@llmdoc Testes unittest (biblioteca padrão), rodados pelo pytest do servidor junto com `test_lote.py`, de onde vêm o
        residente falso em lote e os perfis temporários. Nada aqui abre GPU, residente real ou pipe nomeado.
"""

from __future__ import annotations

import unittest

import test_lote as tl
from napkin.server.motor.condutor_lote import CondutorLote, ErroSequenciaLote, conduzir_sequencia
from napkin.server.motor.lote_simulado import EOS_SIMULADO, ResidenteLoteSimulado, resposta_da_sequencia
from napkin.server.motor.prefixo_kv import fnv1a64_ids, plano_prefill_reaproveitado
from napkin.server.motor.protocolo_lote import (ErroProtocoloLote, argv_troca_lote, conferir_prontidao_lote,
                                                 linha_bloco, linha_entrar, linha_passo)
from napkin.server.motor.real import conferir_perfis_vagas, mensagens_chatml, plano_prefill

PRAZO_S = tl.PRAZO_S
PEDACO = 8192


def ids_de(semente: int, total: int) -> list[int]:
    """IDs de prompt determinísticos e distintos por semente.

    @param semente número que distingue os prompts. @param total tamanho.
    @return list[int] IDs.
    @llmdoc Valores grandes, fora do vocabulário da saída simulada (o motor falso não decodifica o prompt).
    """
    return [100_000 + (semente * 7919 + i * 31) % 50_000 for i in range(total)]


def ate_o_fim(sequencia) -> list:
    """Itens da caixa de uma sequência até `concluida`, `recusa` ou `erro`.

    @param sequencia sequência admitida.
    @return list itens na ordem.
    @llmdoc Prazo por item; sem consumidor, a sequência termina pelo EOS da resposta simulada.
    """
    itens = []
    while not itens or itens[-1][0] not in ("concluida", "recusa", "erro"):
        itens.append(sequencia.caixa.get(timeout=PRAZO_S))
    return itens


def tokens_de(itens: list) -> list[int]:
    """Tokens entregues numa caixa, na ordem.

    @param itens itens de `ate_o_fim`.
    @return list[int]
    @llmdoc Auxiliar.
    """
    return [t for item in itens if item[0] == "tokens" for t in item[1]]


def esperados(ids: list[int], faixa: tuple[int, int]) -> list[int]:
    """Tokens que o motor falso gera para um prompt inteiro (referência de recálculo desde 0).

    @param ids prompt. @param faixa faixa da resposta.
    @return list[int] resposta até o EOS, inclusive.
    @llmdoc A resposta depende só do prompt inteiro: com o prefixo reaproveitado ela tem de ser a mesma.
    """
    resposta = resposta_da_sequencia(ids, faixa)
    return resposta[:resposta.index(EOS_SIMULADO) + 1]


class TestesProtocoloPrefixo(unittest.TestCase):
    """Texto do protocolo com o prefixo por vaga.

    @llmdoc Funções puras de protocolo_lote.py.
    """

    def test_argv_com_e_sem_a_opcao(self):
        """Com a opção, o argv termina em `lote_prefixo_reaproveitado=vaga`; sem ela, fica igual ao de antes."""
        argv = ["h.exe", "modo=serve", "prefill_grande=2048"]
        sem = argv_troca_lote(argv, 2, "C:\\p")
        self.assertEqual(sem, argv + ["serve_lote=2", "lote_programas=C:\\p"])
        self.assertEqual(argv_troca_lote(argv, 2, "C:\\p", prefixo="vaga"), sem + ["lote_prefixo_reaproveitado=vaga"])
        for ruim in ("sessao", ""):
            with self.subTest(prefixo=ruim), self.assertRaises(ValueError):
                argv_troca_lote(argv, 2, prefixo=ruim)
        with self.assertRaises(ValueError):
            argv_troca_lote(argv + ["lote_prefixo_reaproveitado=vaga"], 2)

    def test_prontidao_exige_e_recusa_o_sufixo(self):
        """Com a opção, a prontidão tem de terminar em `lote=<N> prefixo=vaga`; sem ela, o campo é recusado."""
        boa = "serve MTP pronto k=3 prefill_formas=0 cap=16 lote=2 prefixo=vaga"
        conferir_prontidao_lote(boa, 2, True)
        conferir_prontidao_lote("serve MTP pronto k=3 prefill_formas=0 cap=16 lote=2", 2)
        for linha in ("serve MTP pronto k=3 cap=16 lote=2", "serve MTP pronto k=3 cap=16 prefixo=vaga lote=2",
                      "serve MTP pronto k=3 cap=16 lote=2 prefixo=sessao", boa + " prefixo=vaga"):
            with self.subTest(linha=linha), self.assertRaises(ErroProtocoloLote):
                conferir_prontidao_lote(linha, 2, True)
        with self.assertRaises(ErroProtocoloLote):
            conferir_prontidao_lote(boa, 2)

    def test_linha_entrar(self):
        """Base 0 é a linha de sempre; base positiva leva G e o fnv em 16 hexadecimais minúsculos."""
        self.assertEqual(linha_entrar(1, 5000, 10), "entrar 1 5000 10")
        self.assertEqual(linha_entrar(1, 5000, 10, 4096, 0xABC), "entrar 1 5000 10 reaproveitar=4096 fnv=0000000000000abc")
        for base, fnv in ((4096, None), (0, 5), (1000, 5), (6144, 5), (4096, 1 << 64)):
            with self.subTest(base=base, fnv=fnv), self.assertRaises(ValueError):
                linha_entrar(1, 5000, 10, base, fnv)


class TestesHOSTSimuladoPrefixo(unittest.TestCase):
    """Dublê do HOST com o prefixo por vaga, por linhas diretas.

    @llmdoc Uma vaga, pedaço 8192.
    """

    def test_guarda_recusas_e_descarte(self):
        """Guarda depois da linha que termina em G; G ou fnv errados recusam sem tocar; base 0 descarta na 1ª linha."""
        motor = ResidenteLoteSimulado(1, (5, 5), prefixo_vaga=True)
        self.assertTrue(motor.linha_prontidao().endswith(" lote=1 prefixo=vaga"))
        a = ids_de(1, 5000)
        self.assertEqual(motor.comando("entrar 0 5000 10"), "entrou 0")
        self.assertTrue(motor.comando(linha_bloco(0, 0, a[:4096])).startswith("argmax 0 "))
        self.assertEqual(motor.prefixos[0], a[:4096])
        self.assertTrue(motor.comando(linha_bloco(0, 4096, a[4096:])).startswith("argmax 0 "))
        self.assertEqual(motor.comando("fim 0"), "fim 0")
        b = a + ids_de(2, 1000)
        certo = fnv1a64_ids(a[:4096])
        for linha in (linha_entrar(0, 6000, 10, 2048, fnv1a64_ids(a[:2048])), linha_entrar(0, 6000, 10, 4096, certo ^ 1),
                      "entrar 0 6000 10 reaproveitar=4096 fnv=%016X" % certo):
            with self.subTest(linha=linha):
                self.assertTrue(motor.comando(linha).startswith("recusado_seq 0 "))
                self.assertEqual(motor.prefixos[0], a[:4096])
        self.assertEqual(motor.comando(linha_entrar(0, 6000, 10, 4096, certo)), "entrou 0")
        self.assertTrue(motor.comando(linha_bloco(0, 4096, b[4096:])).startswith("argmax 0 "))
        self.assertEqual(motor.prefixos[0], a[:4096])
        self.assertEqual(motor.comando("fim 0"), "fim 0")
        c = ids_de(3, 3000)
        self.assertEqual(motor.comando("entrar 0 3000 10"), "entrou 0")
        self.assertEqual(motor.prefixos[0], a[:4096], "the prefix holds up to the first accepted line")
        self.assertTrue(motor.comando(linha_bloco(0, 0, c[:2048])).startswith("argmax 0 "))
        self.assertEqual(motor.prefixos[0], c[:2048])
        self.assertIsNone(motor.morto)

    def test_sem_a_opcao_recusa_reaproveitar(self):
        """Sem o prefixo por vaga, `entrar` com `reaproveitar` é malformado e a prontidão não tem o sufixo."""
        motor = ResidenteLoteSimulado(1, (5, 5))
        self.assertTrue(motor.linha_prontidao().endswith(" lote=1"))
        self.assertTrue(motor.comando("entrar 0 5000 10 reaproveitar=4096 fnv=%016x" % 1).startswith(
            "recusado_seq 0 malformed entrar"))


class TestesCondutorPrefixo(unittest.TestCase):
    """Condutor com o prefixo por vaga sobre o dublê do HOST.

    @llmdoc Duas vagas, pedaço 8192, respostas de 5 tokens.
    """

    FAIXA = (5, 5)

    def setUp(self):
        """Dublê e condutor com o prefixo por vaga.

        @return None
        @llmdoc O canal passa por `canal`, que os testes podem interceptar.
        """
        self.motor = ResidenteLoteSimulado(2, self.FAIXA, prefixo_vaga=True)
        self.interceptar = None
        self.condutor = CondutorLote(self.canal, 2, {EOS_SIMULADO}, prefixo_por_vaga=True, capacidade_linha=PEDACO)

    def tearDown(self):
        """Para o condutor.

        @return None
        @llmdoc Sem vaga ocupada ao fim de cada teste.
        """
        self.condutor.parar(PRAZO_S)

    def canal(self, linha: str) -> str:
        """Canal do condutor: interceptação opcional e depois o dublê.

        @param linha linha do protocolo.
        @return str resposta.
        @llmdoc `interceptar(linha)` devolve uma resposta para não repassar a linha, ou None.
        """
        if self.interceptar is not None:
            resposta = self.interceptar(linha)
            if resposta is not None:
                return resposta
        return self.motor.comando(linha)

    def correr(self, nome: str, ids: list[int]) -> tuple:
        """Admite uma sequência e espera o fim.

        @param nome ID do pedido. @param ids prompt.
        @return tuple (sequência, itens da caixa).
        @llmdoc O plano passado é o da base 0 (só conferência, como o do motor real).
        """
        plano = [n for _p, n in plano_prefill_reaproveitado(len(ids), 0, PEDACO)]
        sequencia = self.condutor.admitir(nome, ids, plano, 50)
        return sequencia, ate_o_fim(sequencia)

    def linhas_desde(self, inicio: int) -> list[str]:
        """Linhas recebidas pelo dublê a partir de um índice.

        @param inicio índice inicial.
        @return list[str]
        @llmdoc Auxiliar.
        """
        return self.motor.linhas[inicio:]

    def test_extensao_reaproveita_na_mesma_vaga(self):
        """A segunda requisição estende a primeira: mesma vaga, `reaproveitar=4096` com o fnv certo, plano desde G."""
        a = ids_de(1, 5000)
        seq_a, itens_a = self.correr("a", a)
        self.assertEqual((seq_a.vaga, seq_a.base, itens_a[-1][0]), (0, 0, "concluida"))
        self.assertEqual(self.condutor.telemetria_prefixo()["posicoes_por_vaga"], [4096, 0])
        b = a + ids_de(2, 3000)
        inicio = len(self.motor.linhas)
        self.assertEqual(self.condutor.prever_base(b), 4096)
        seq_b, itens_b = self.correr("b", b)
        self.assertEqual((seq_b.vaga, seq_b.base, itens_b[-1][0]), (0, 4096, "concluida"))
        linhas = self.linhas_desde(inicio)
        self.assertEqual(linhas[0], "entrar 0 8000 50 reaproveitar=4096 fnv=%016x" % fnv1a64_ids(a[:4096]))
        self.assertEqual(linhas[1], linha_bloco(0, 4096, b[4096:6144]))
        self.assertEqual(linhas[2], linha_bloco(0, 6144, b[6144:]))
        self.assertEqual(seq_b.plano, [2048, 1856])
        self.assertEqual(tokens_de(itens_b), esperados(b, self.FAIXA))
        metricas, detalhe = itens_b[-1][1], itens_b[-1][2]
        self.assertEqual(detalhe["tokens_reaproveitados"], 4096)
        self.assertAlmostEqual(metricas["prefill_tok_s"] * metricas["ttft_ms"] / 1000, 8000 - 4096, delta=1e-6)
        prefixo = self.condutor.telemetria_prefixo()
        self.assertEqual((prefixo["posicoes_por_vaga"], prefixo["reaproveitamentos"], prefixo["tokens_reaproveitados"]),
                         ([6144, 0], 1, 4096))
        self.assertEqual(self.motor.prefixos[0], b[:6144])
        self.assertEqual(self.condutor.telemetria()["lote"]["prefixo"]["posicoes_por_vaga"], [6144, 0])

    def test_requisicao_diferente_vai_para_outra_vaga_livre(self):
        """Um prompt sem relação vai para a vaga livre sem prefixo e não destrói o prefixo da primeira."""
        a, c = ids_de(1, 5000), ids_de(3, 3000)
        self.correr("a", a)
        seq_c, _itens = self.correr("c", c)
        self.assertEqual((seq_c.vaga, seq_c.base), (1, 0))
        self.assertEqual(self.motor.prefixos, [a[:4096], c[:2048]])
        self.assertEqual(self.condutor.telemetria_prefixo()["invalidacoes"], 0)

    def test_todas_com_prefixo_escolhe_a_de_uso_mais_antigo_e_base_zero_esquece(self):
        """Com as duas vagas guardando prefixo, um prompt novo vai para a de uso mais antigo e esquece o prefixo dela."""
        a, c, d = ids_de(1, 5000), ids_de(3, 3000), ids_de(4, 2500)
        self.correr("a", a)
        self.correr("c", c)
        seq_b, _itens = self.correr("b", a + ids_de(2, 3000))
        self.assertEqual((seq_b.vaga, seq_b.base), (0, 4096))
        inicio = len(self.motor.linhas)
        seq_d, itens_d = self.correr("d", d)
        self.assertEqual((seq_d.vaga, seq_d.base), (1, 0), "slot 1 was used before slot 0 was reused")
        self.assertEqual(self.linhas_desde(inicio)[0], "entrar 1 2500 50")
        self.assertEqual(tokens_de(itens_d), esperados(d, self.FAIXA))
        prefixo = self.condutor.telemetria_prefixo()
        self.assertEqual((prefixo["invalidacoes"], prefixo["ultimo_motivo_invalidacao"]), (1, "base_zero"))
        self.assertEqual(prefixo["posicoes_por_vaga"], [6144, 2048])
        self.assertEqual(self.motor.prefixos[1], d[:2048])

    def test_recusa_do_entrar_esquece_o_prefixo(self):
        """`recusado_seq` ao `entrar` com reaproveitamento: a vaga esquece o prefixo e a próxima vai com base 0."""
        a = ids_de(1, 5000)
        b = a + ids_de(2, 3000)
        self.correr("a", a)
        injetadas = []

        def recusar(linha: str):
            """Recusa o primeiro `entrar` com reaproveitamento sem repassá-lo.

            @param linha linha do protocolo.
            @return str|None resposta forjada ou None.
            @llmdoc Simula a recusa limpa do HOST (nada muda no motor).
            """
            if linha.startswith("entrar ") and "reaproveitar=" in linha and not injetadas:
                injetadas.append(linha)
                return "recusado_seq 0 rejection test"
            return None

        self.interceptar = recusar
        seq_r, itens_r = self.correr("r", b)
        self.assertEqual((seq_r.base, itens_r[-1][0]), (4096, "recusa"))
        prefixo = self.condutor.telemetria_prefixo()
        self.assertEqual((prefixo["posicoes_por_vaga"], prefixo["invalidacoes"], prefixo["ultimo_motivo_invalidacao"],
                          prefixo["reaproveitamentos"]), ([0, 0], 1, "recusa", 0))
        self.assertEqual(self.motor.prefixos[0], a[:4096], "the refusal does not change the prefix on the HOST")
        inicio = len(self.motor.linhas)
        seq_n, itens_n = self.correr("n", b)
        self.assertEqual((seq_n.vaga, seq_n.base), (0, 0))
        self.assertEqual(self.linhas_desde(inicio)[0], "entrar 0 8000 50")
        self.assertEqual(tokens_de(itens_n), esperados(b, self.FAIXA))
        self.assertEqual(self.motor.prefixos[0], b[:6144])
        self.assertEqual(itens_n[-1][2]["tokens_reaproveitados"], 0)

    def test_falha_do_preaquecer_na_readmissao_derruba_so_a_requisicao(self):
        """`entrar` pela árvore Radix recusado e `preaquecer` da readmissão que levanta: só a requisição dona cai.

        @return None
        @llmdoc Cenário: `a` guarda o prefixo na vaga 0 e na árvore; `c` ocupa a vaga 1; `d` reusa a vaga 0 com base 0,
                que esquece o prefixo local dela, e o de `a` fica só na árvore. `b` estende `a` e entra pela árvore; o
                HOST recusa o `entrar` e a readmissão com base 0 chama o `preaquecer`, que levanta. A caixa de `b`
                recebe `falha_sequencia`, a vaga é liberada, o condutor não falha, o reaproveitamento cross-vaga é
                descontado e a requisição seguinte é servida normalmente.
        """
        a, c, d = ids_de(1, 5000), ids_de(3, 3000), ids_de(4, 2500)
        b = a + ids_de(2, 3000)
        for nome, ids in (("a", a), ("c", c), ("d", d)):
            self.correr(nome, ids)
        recusadas = []

        def recusar(linha: str):
            """Recusa o `entrar` com reaproveitamento, sem repassá-lo.

            @param linha linha do protocolo.
            @return str|None resposta forjada ou None.
            @llmdoc Simula a recusa limpa do HOST que despejou o nó anunciado pelo espelho.
            """
            if linha.startswith("entrar ") and "reaproveitar=" in linha:
                recusadas.append(linha)
                vaga = linha.split()[1]
                base = linha.split("reaproveitar=")[1].split()[0]
                return "recusado_seq %s reaproveitar=%s outside the saved prefix (%d)" % (
                    vaga, base, len(self.motor.prefixos[int(vaga)]))
            return None

        chamadas = []

        def preaquecer(base: int, plano: list[int]):
            """Pré-aquecimento falso: aceita a admissão e levanta na readmissão.

            @param base base efetiva. @param plano plano efetivo.
            @return None na admissão.
            @throws RuntimeError na segunda chamada (readmissão sem prefixo).
            @llmdoc Registra as bases recebidas.
            """
            chamadas.append(base)
            if len(chamadas) > 1:
                raise RuntimeError("prewarm refused")
            return None

        self.interceptar = recusar
        plano = [n for _p, n in plano_prefill_reaproveitado(len(b), 0, PEDACO)]
        seq_b = self.condutor.admitir("b", b, plano, 50, preaquecer)
        self.assertTrue(seq_b.via_radix)
        tokenizador = type("TokenizadorMinimo", (), {"eos": {EOS_SIMULADO}, "decodificar": lambda _s, ids: ""})()
        with self.assertRaises(ErroSequenciaLote) as caso:
            list(conduzir_sequencia(self.condutor, seq_b, tokenizador, []))
        self.assertIsInstance(caso.exception.__cause__, RuntimeError)
        self.assertEqual((chamadas, len(recusadas)), ([4096, 0], 1))
        self.assertTrue(seq_b.concluida)
        self.assertIsNone(self.condutor.falha)
        self.assertEqual(self.condutor.telemetria_prefixo()["reaproveitamentos_radix_cross_vaga"], 0)
        self.interceptar = None
        seq_n, itens_n = self.correr("n", c + ids_de(5, 100))
        self.assertEqual(itens_n[-1][0], "concluida")
        self.assertIsNone(self.condutor.falha)


class TestesMotorRealPrefixoLote(tl.TestesMotorRealLote):
    """MotorReal em lote com e sem a chave `lote_prefixo_reaproveitado` no perfil.

    @llmdoc Herda o preparo do `TestesMotorRealLote` (residente falso em lote, carga de 262144); os testes herdados
            dele são desligados no fim do módulo para não rodarem duas vezes.
    """

    def criar_prefixo(self, prefixo: str | None = "vaga", vagas: int = 2, contexto: int = 131072,
                      **extra) -> object:
        """MotorReal com o perfil de lote gravado com a chave de prefixo pedida.

        @param prefixo valor da chave (None = sem a chave). @param vagas N. @param contexto T por vaga.
        @param extra parâmetros do construtor.
        @return MotorReal
        @llmdoc Mesmo topo de configuração do `criar_lote`.
        """
        perfis = {str(vagas): tl.gravar_perfil(self.pasta, vagas, contexto, prefixo=prefixo)}
        return self.criar(tl.tmr.ARGV_SESSAO_KV_262K, vagas=vagas, perfis_vagas=perfis, **extra)

    @staticmethod
    def ids_do_pedido(pedido: dict) -> list[int]:
        """IDs do prompt de um pedido pelo tokenizador falso.

        @param pedido pedido do contrato.
        @return list[int]
        @llmdoc Mesmo caminho do `_preparar_prompt` (mensagens_chatml e ids_prompt).
        """
        return tl.tmr.TokenizadorFalso().ids_prompt(mensagens_chatml(pedido))

    def linhas_do_prompt(self) -> list[str]:
        """Linhas `entrar`, `bloco` e `passo` recebidas pela troca em lote.

        @return list[str]
        @llmdoc As linhas do decode e do fim ficam fora.
        """
        return [l for l in self.residente.trocas[0]["linhas"] if l.split()[0] in ("entrar", "bloco", "passo")]

    @staticmethod
    def linhas_esperadas(vaga: int, ids: list[int], maximo: int, plano: list[int], base: int = 0,
                         fnv: int | None = None) -> list[str]:
        """Linhas do prompt que o servidor tem de mandar para um plano.

        @param vaga vaga. @param ids prompt. @param maximo limite de saída. @param plano tamanhos desde a base.
        @param base base. @param fnv fnv da base.
        @return list[str]
        @llmdoc Montadas pelas funções do protocolo.
        """
        linhas, posicao = [linha_entrar(vaga, len(ids), maximo, base, fnv)], base
        for m in plano:
            linhas.append(linha_passo(vaga, ids[posicao], posicao) if m == 1
                          else linha_bloco(vaga, posicao, ids[posicao:posicao + m]))
            posicao += m
        return linhas

    def pedidos_encadeados(self) -> tuple[dict, dict]:
        """Dois pedidos em que o segundo continua a conversa do primeiro.

        @return tuple (primeiro, segundo).
        @llmdoc O primeiro tem 5000 tokens (guarda 4096); o segundo passa de 8000 (guarda 6144).
        """
        c1 = "a" * 4983
        primeiro = tl.tmr.pedido(c1, id="p1")
        segundo = tl.tmr.pedido(c1, id="p2")
        segundo["mensagens"] = [{"papel": "user", "conteudo": c1}, {"papel": "assistant", "conteudo": "r" * 10},
                                {"papel": "user", "conteudo": "b" * 3000}]
        return primeiro, segundo

    def test_perfil_sem_a_chave_manda_as_linhas_de_antes(self):
        """Sem a chave: argv sem a opção, `entrar` de 4 campos e o plano `plano_prefill`, mesmo na continuação."""
        motor = self.criar_prefixo(None)
        self.assertNotIn("lote_prefixo_reaproveitado=vaga", motor.argv_lote)
        self.assertFalse(motor.reaproveitar_prefixo)
        primeiro, segundo = self.pedidos_encadeados()
        for pedido in (primeiro, segundo):
            self.assertEqual(list(motor.gerar(pedido))[-1]["tipo"], "fim")
        esperado = []
        for pedido in (primeiro, segundo):
            ids = self.ids_do_pedido(pedido)
            esperado += self.linhas_esperadas(0, ids, 256, plano_prefill(len(ids), 2048, True, PEDACO))
        self.assertEqual(self.linhas_do_prompt(), esperado)
        estado = motor.estado()["cache_prefixo"]
        self.assertFalse(estado["disponivel"])
        self.assertNotIn("posicoes_por_vaga", estado)

    def test_chave_com_valor_invalido_recusada_no_start(self):
        """`lote_prefixo_reaproveitado` só aceita "vaga": outro valor é ValueError antes de qualquer pedido."""
        for valor in ("sessao", "VAGA", True, None):
            perfil = dict(tl.gravar_perfil(self.pasta, 2, 131072), lote_prefixo_reaproveitado=valor)
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                conferir_perfis_vagas({"2": perfil})
        with self.assertRaises(ValueError):
            self.criar_prefixo("sessao")
        self.assertEqual(self.residente.pedidos, [])

    def test_argv_e_prontidao_com_o_sufixo(self):
        """Com a chave: argv com a opção no fim e motor com `reaproveitar_prefixo`; prontidão sem sufixo é recusada."""
        motor = self.criar_prefixo("vaga")
        self.assertEqual(motor.argv_lote, tl.argv_lote_base(131072) + [
            "prefill_pedaco_M8B=8192", "serve_lote=2", "lote_programas=C:\\mk395\\build\\CABIMENTO-T131072-J2",
            "lote_prefixo_reaproveitado=vaga"])
        self.assertTrue(motor.reaproveitar_prefixo)
        estado = motor.estado()["cache_prefixo"]
        self.assertEqual((estado["disponivel"], estado["posicoes_por_vaga"], estado["posicao_guardada"]),
                         (True, [0, 0], 0))
        self.assertEqual((estado["modo"], estado["origem"], estado["nos_radix"],
                          estado["reaproveitamentos_radix_cross_vaga"]),
                         ("vaga", "perfis_vagas.2.lote_prefixo_reaproveitado=vaga", 0, 0))

    def conferir_prontidao_divergente(self, prontidao: bool, prefixo: str | None) -> None:
        """Abre uma troca com a prontidão divergente do perfil e confere que nenhuma linha sai.

        @param prontidao o residente declara (True) ou não (False) ` prefixo=vaga`.
        @param prefixo valor da chave no perfil (None = sem a chave).
        @return None
        @llmdoc Um teste por caso: cada troca nova numera a pasta de stderr a partir de 1 no mesmo diretório.
        """
        self.trocar_residente(prefixo_na_prontidao=prontidao)
        motor = self.criar_prefixo(prefixo)
        eventos = list(motor.gerar(tl.tmr.pedido("Oi", id="x")))
        self.assertEqual(eventos[-1]["tipo"], "erro")
        self.assertIn("prefixo", eventos[-1]["mensagem"])
        tl.esperar(lambda: self.residente.trocas and self.residente.trocas[0]["codigo"] is not None)
        self.assertEqual(self.residente.trocas[0]["linhas"], [])
        self.assertEqual((self.residente.trocas[0]["codigo"], self.residente.contaminado), (0, False))

    def test_prontidao_sem_sufixo_com_a_chave_nao_recebe_linha(self):
        """Perfil com a chave e DLL que não declara ` prefixo=vaga`: erro, nenhuma linha e troca limpa."""
        self.conferir_prontidao_divergente(False, "vaga")

    def test_prontidao_com_sufixo_sem_a_chave_nao_recebe_linha(self):
        """Perfil sem a chave e DLL que declara ` prefixo=vaga`: erro, nenhuma linha e troca limpa."""
        self.conferir_prontidao_divergente(True, None)

    def test_continuacao_reaproveita_e_publica_no_estado(self):
        """A continuação reaproveita 4096 na vaga 0: `inicio`, `fim`, linhas, texto, métricas e `cache_prefixo`."""
        motor = self.criar_prefixo("vaga")
        primeiro, segundo = self.pedidos_encadeados()
        ids1, ids2 = self.ids_do_pedido(primeiro), self.ids_do_pedido(segundo)
        self.assertEqual(len(ids1), 5000)
        eventos1 = list(motor.gerar(primeiro))
        self.assertEqual((eventos1[0]["tokens_reaproveitados"], eventos1[-1]["motor_real"]["tokens_reaproveitados"]),
                         (0, 0))
        eventos2 = list(motor.gerar(segundo))
        fim = eventos2[-1]
        self.assertEqual(fim["tipo"], "fim")
        self.assertEqual((eventos2[0]["tokens_reaproveitados"], fim["motor_real"]["tokens_reaproveitados"],
                          fim["lote"]["tokens_reaproveitados"], fim["lote"]["vaga"]), (4096, 4096, 4096, 0))
        guarda2 = len(ids2) // 2048 * 2048
        plano1 = [n for _p, n in plano_prefill_reaproveitado(len(ids1), 0, PEDACO)]
        plano2 = [n for _p, n in plano_prefill_reaproveitado(len(ids2), 4096, PEDACO)]
        self.assertEqual(self.linhas_do_prompt(),
                         self.linhas_esperadas(0, ids1, 256, plano1)
                         + self.linhas_esperadas(0, ids2, 256, plano2, 4096, fnv1a64_ids(ids1[:4096])))
        resposta = resposta_da_sequencia(ids2, (30, 60))
        self.assertEqual(tl.tmr.texto_de(eventos2),
                         tl.tmr.TokenizadorFalso().decodificar(resposta[:resposta.index(EOS_SIMULADO)]))
        metricas = fim["metricas"]
        self.assertAlmostEqual(metricas["prefill_tok_s"] * metricas["ttft_ms"] / 1000, len(ids2) - 4096, delta=1e-6)
        cache = motor.estado()["cache_prefixo"]
        self.assertEqual((cache["disponivel"], cache["motivo"], cache["posicao_guardada"], cache["posicoes_por_vaga"],
                          cache["reaproveitamentos"], cache["tokens_reaproveitados"], cache["invalidacoes"]),
                         (True, None, guarda2, [guarda2, 0], 1, 4096, 0))
        self.assertEqual(cache["nos_radix"], 2)
        final = motor.desligar()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))
        cache = motor.estado()["cache_prefixo"]
        self.assertEqual((cache["posicoes_por_vaga"], cache["reaproveitamentos"], cache["tokens_reaproveitados"],
                          cache["invalidacoes"], cache["ultimo_motivo_invalidacao"]),
                         ([0, 0], 1, 4096, 1, "fim_troca"))
        self.assertEqual(cache["nos_radix"], 0)

    def test_linha_do_registro_e_telemetria_levam_a_base_efetiva(self):
        """A continuação passa pela fila: a linha registra a base efetiva e a telemetria da vaga traz `base`.

        @return None
        @llmdoc A fila prefere `motor_real.tokens_reaproveitados` do `fim` à base prevista do `inicio`; a vazão ao
                vivo do painel lê `consumidos − base` da telemetria.
        """
        from llm_http_server.core.queue import FilaMultiplexada

        class RegistroLinhas:
            """Registro mínimo que guarda as linhas.

            @llmdoc Auxiliar deste teste.
            """

            def __init__(self) -> None:
                """Começa sem linhas.

                @return None
                @llmdoc Auxiliar.
                """
                self.linhas: list[dict] = []

            def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
                """Ignora as métricas publicadas.

                @param nome métrica. @param valor valor. @param instante instante.
                @return None
                @llmdoc Auxiliar.
                """

            def registrar_requisicao(self, linha: dict) -> None:
                """Guarda a linha.

                @param linha linha da requisição.
                @return None
                @llmdoc Auxiliar.
                """
                self.linhas.append(linha)

        motor = self.criar_prefixo("vaga")
        registro = RegistroLinhas()
        fila = FilaMultiplexada(motor, registro)
        primeiro, segundo = self.pedidos_encadeados()
        list(fila.gerar(primeiro))
        bases = []
        for evento in fila.gerar(segundo):
            if evento["tipo"] == "fase" and evento.get("fase") == "gerando":
                bases = [s["base"] for s in motor.estado()["sequencias"]]
        self.assertEqual([linha["reaproveitado"] for linha in registro.linhas], [0, 4096])
        self.assertEqual(bases, [4096])
        motor.desligar()


for _nome in [n for n in dir(tl.TestesMotorRealLote) if n.startswith("test_")]:
    if _nome not in vars(TestesMotorRealPrefixoLote):
        setattr(TestesMotorRealPrefixoLote, _nome, None)


if __name__ == "__main__":
    unittest.main()
