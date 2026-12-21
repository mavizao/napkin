"""Testes do motor simulado e da interface Motor.

Responsabilidades:
- Conferir a ordem e o formato dos eventos de `gerar` contra o contrato.
- Conferir determinismo, `max_tokens`, `parar`, `fim_turno`, cache de prefixo e coerência das métricas.
- Conferir o erro injetado, o estado durante e depois da geração, o cancelamento e a fábrica `criar_motor`.
- Conferir a resposta fixa com chamada de ferramenta, o prefixo forçado no prompt e as recusas de ferramentas e
  histórico inválidos.
- Conferir a recusa por contexto excedido (em `gerar` e na conferência prévia), o `max_tokens` padrão limitado ao
  contexto e o teto `SAIDA_MAXIMA`, o raciocínio separado sem ferramentas e a regra única de `</think>`
  (`motor/raciocinio.py`).

@package testes
@llmdoc Testes unitários (unittest, biblioteca padrão) de napkin/server/motor; rodam sem GPU e quase
        instantâneos com `escala_tempo=0`, exceto um teste curto de tempo de parede.
"""

from __future__ import annotations

import threading
import time
import unittest

from napkin.server.motor import CHAVES_METRICAS, Motor, criar_motor
from napkin.server.motor.base import MAX_TOKENS_PADRAO, SAIDA_MAXIMA, PedidoInvalido, orcamento_saida
from napkin.server.motor.raciocinio import SeparadorRaciocinio, separar_raciocinio, sufixo_parcial
from napkin.server.motor.simulado import MotorSimulado


def pedido(conteudo: str = "Explique como organizar uma lista de tarefas.", **extra) -> dict:
    """Monta um pedido mínimo do contrato.

    @param conteudo texto da mensagem do usuário.
    @param extra campos extras ou substitutos do pedido.
    @return dict pedido do contrato.
    @llmdoc Auxiliar dos testes.
    """
    base = {
        "id": "req_01",
        "sistema": "Você é um assistente prestativo.",
        "mensagens": [{"papel": "user", "conteudo": conteudo}],
        "max_tokens": 1024,
        "temperatura": 0.0,
        "modelo": "mk395",
    }
    base.update(extra)
    return base


def texto_de(eventos: list[dict]) -> str:
    """Concatena os deltas de texto.

    @param eventos eventos de `gerar`.
    @return str resposta completa.
    @llmdoc Auxiliar dos testes.
    """
    return "".join(e["delta"] for e in eventos if e["tipo"] == "texto")


class TesteMotorSimulado(unittest.TestCase):
    """Casos do motor simulado.

    @llmdoc Cada teste cria o próprio motor com `escala_tempo=0`.
    """

    def setUp(self) -> None:
        """Cria um motor instantâneo.

        @return None
        @llmdoc Fixture.
        """
        self.motor = MotorSimulado(escala_tempo=0.0, semente=7)

    def test_e_motor(self) -> None:
        """O simulado implementa a interface.

        @return None
        @llmdoc Contrato.
        """
        self.assertIsInstance(self.motor, Motor)

    def test_ordem_e_formato(self) -> None:
        """Eventos na ordem do contrato e métricas completas.

        @return None
        @llmdoc Contrato de eventos.
        """
        eventos = list(self.motor.gerar(pedido()))
        tipos = [e["tipo"] for e in eventos]
        self.assertEqual(tipos[0], "inicio")
        self.assertEqual(eventos[0]["id"], "req_01")
        self.assertEqual(eventos[0]["tokens_reaproveitados"], 0)
        self.assertEqual(eventos[0]["tokens_prompt"], self.motor.contar_tokens(
            pedido()["mensagens"], pedido()["sistema"]))
        indice_gerando = eventos.index({"tipo": "fase", "fase": "gerando"})
        lendo = [e for e in eventos[1:indice_gerando]]
        self.assertTrue(lendo and all(e["fase"] == "lendo" for e in lendo))
        progressos = [e["progresso"] for e in lendo]
        self.assertEqual(progressos, sorted(progressos))
        self.assertEqual(progressos[-1], 1.0)
        self.assertEqual(tipos[-1], "fim")
        self.assertTrue(all(t == "texto" for t in tipos[indice_gerando + 1:-1]))
        self.assertEqual(set(eventos[-1]["metricas"]), set(CHAVES_METRICAS))
        self.assertEqual(eventos[-1]["motivo"], "fim_turno")

    def test_determinismo(self) -> None:
        """Mesma semente e mesmo prompt dão o mesmo texto; outra semente muda.

        @return None
        @llmdoc Determinismo.
        """
        a = texto_de(list(MotorSimulado(escala_tempo=0, semente=1).gerar(pedido())))
        b = texto_de(list(MotorSimulado(escala_tempo=0, semente=1).gerar(pedido())))
        c = texto_de(list(MotorSimulado(escala_tempo=0, semente=2).gerar(pedido())))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_max_tokens(self) -> None:
        """`max_tokens` corta a geração com o motivo certo.

        @return None
        @llmdoc Limite de saída.
        """
        eventos = list(self.motor.gerar(pedido(max_tokens=5)))
        self.assertEqual(eventos[-1]["motivo"], "max_tokens")
        self.assertEqual(eventos[-1]["tokens_saida"], 5)
        self.assertEqual(len(texto_de(eventos).split(" ")), 5)

    def test_parada(self) -> None:
        """A sequência de parada encerra e não aparece no texto.

        @return None
        @llmdoc Paradas.
        """
        completo = texto_de(list(MotorSimulado(escala_tempo=0, semente=3).gerar(pedido())))
        palavras = completo.split(" ")
        alvo = " ".join(palavras[6:8])
        posicao = completo.find(alvo)
        eventos = list(MotorSimulado(escala_tempo=0, semente=3).gerar(pedido(parar=["zzz", alvo])))
        self.assertEqual(eventos[-1]["motivo"], "parada")
        self.assertEqual(texto_de(eventos), completo[:posicao])
        self.assertNotIn(alvo, texto_de(eventos))

    def test_cache_de_prefixo(self) -> None:
        """A continuação da conversa reaproveita o prompt anterior e a resposta.

        @return None
        @llmdoc Cache de prefixo simulado.
        """
        primeiro = pedido()
        eventos = list(self.motor.gerar(primeiro))
        resposta = texto_de(eventos)
        segundo = pedido()
        segundo["mensagens"] = primeiro["mensagens"] + [
            {"papel": "assistant", "conteudo": resposta},
            {"papel": "user", "conteudo": "E depois?"},
        ]
        inicio = next(self.motor.gerar(segundo))
        anterior = eventos[0]["tokens_prompt"] + eventos[-1]["tokens_saida"]
        self.assertGreater(inicio["tokens_reaproveitados"], eventos[0]["tokens_prompt"])
        self.assertLess(inicio["tokens_reaproveitados"], inicio["tokens_prompt"])
        self.assertGreater(anterior, 0)
        self.motor.limpar_cache()
        self.assertEqual(next(self.motor.gerar(segundo))["tokens_reaproveitados"], 0)

    def test_metricas_coerentes(self) -> None:
        """Taxas, TTFT e duração batem entre si e com a configuração.

        @return None
        @llmdoc Métricas do evento fim.
        """
        motor = MotorSimulado(escala_tempo=0, taxa_prefill=1000.0, taxa_decode=50.0)
        eventos = list(motor.gerar(pedido("x" * 8000)))
        inicio, fim = eventos[0], eventos[-1]
        m = fim["metricas"]
        novos = inicio["tokens_prompt"] - inicio["tokens_reaproveitados"]
        self.assertAlmostEqual(m["prefill_tok_s"], 1000.0, places=2)
        self.assertAlmostEqual(m["decode_tok_s"], 50.0, delta=50.0 * 0.15)
        prefill_ms = novos / 1000.0 * 1000.0
        decode_ms = m["tempo_por_token_ms"] * fim["tokens_saida"]
        self.assertAlmostEqual(m["duracao_ms"], prefill_ms + decode_ms, delta=1.0)
        self.assertGreater(m["ttft_ms"], prefill_ms)
        self.assertLess(m["ttft_ms"], prefill_ms + 2 * 1000.0 / 50.0)
        self.assertAlmostEqual(m["decode_tok_s"] * m["tempo_por_token_ms"], 1000.0, delta=1.0)
        lendo = [e for e in eventos if e["tipo"] == "fase" and e["fase"] == "lendo"]
        self.assertGreater(len(lendo), 3)

    def test_erros_injetados(self) -> None:
        """O erro injetado é o último evento em cada fase e o estado vira erro.

        @return None
        @llmdoc Modo de erro.
        """
        for fase, tipo_anterior in (("inicio", None), ("lendo", "fase"), ("gerando", "texto")):
            motor = MotorSimulado(escala_tempo=0, erro_fase=fase, erro_mensagem="failed")
            eventos = list(motor.gerar(pedido("y" * 4000)))
            self.assertEqual(eventos[-1], {"tipo": "erro", "mensagem": "failed"}, fase)
            self.assertNotIn("fim", [e["tipo"] for e in eventos])
            if tipo_anterior:
                self.assertEqual(eventos[-2]["tipo"], tipo_anterior, fase)
            self.assertEqual(motor.estado()["estado"], "erro")
        self.motor.falhar_proxima("gerando", "once")
        self.assertEqual(list(self.motor.gerar(pedido()))[-1]["tipo"], "erro")
        self.assertEqual(list(self.motor.gerar(pedido()))[-1]["tipo"], "fim")
        self.assertEqual(self.motor.estado()["estado"], "ocioso")

    def test_pedido_invalido(self) -> None:
        """Pedido fora do contrato vira evento de erro.

        @return None
        @llmdoc Validação.
        """
        for ruim in ({"id": "a", "mensagens": []},
                     pedido(max_tokens=0),
                     {"id": "a", "mensagens": [{"papel": "robô", "conteudo": "oi"}]}):
            eventos = list(self.motor.gerar(ruim))
            self.assertEqual([e["tipo"] for e in eventos], ["erro"])

    def test_contexto_excedido_recusado(self) -> None:
        """Prompt mais max_tokens acima do contexto vira recusa de pedido inválido e o motor fica ocioso.

        @return None
        @llmdoc Mesma conferência do motor real (`orcamento_saida`): o caso exato passa, um token acima não.
        """
        motor = MotorSimulado(escala_tempo=0.0, semente=7, contexto_max=600)
        tokens_prompt = motor.contar_tokens(pedido()["mensagens"], pedido()["sistema"])
        exato = list(motor.gerar(pedido(max_tokens=600 - tokens_prompt)))
        self.assertEqual(exato[-1]["tipo"], "fim")
        eventos = list(motor.gerar(pedido(max_tokens=600 - tokens_prompt + 1)))
        self.assertEqual([e["tipo"] for e in eventos], ["erro"])
        self.assertIs(eventos[0]["pedido_invalido"], True)
        self.assertEqual(eventos[0]["recusa"], "contexto_excedido")
        self.assertIn("= 601 tokens, above the context of 600 tokens", eventos[0]["mensagem"])
        self.assertEqual(motor.estado()["estado"], "ocioso")

    def test_conferir_pedido(self) -> None:
        """A conferência prévia aceita o que cabe, recusa contexto excedido e pedido malformado, sem gerar.

        @return None
        @llmdoc Mesma regra de `gerar`: `PedidoInvalido` para contexto excedido, ValueError para fora do contrato.
                Com ferramentas, o prompt conta as ferramentas, então o `max_tokens` exato sem elas passa a exceder.
        """
        motor = MotorSimulado(escala_tempo=0.0, semente=7, contexto_max=600)
        tokens_prompt = motor.contar_tokens(pedido()["mensagens"], pedido()["sistema"])
        self.assertIsNone(motor.conferir_pedido(pedido(max_tokens=600 - tokens_prompt)))
        with self.assertRaises(PedidoInvalido) as contexto:
            motor.conferir_pedido(pedido(max_tokens=600 - tokens_prompt + 1))
        self.assertEqual(contexto.exception.recusa, "contexto_excedido")
        ferramentas = [{"type": "function", "function": {"name": "ler", "description": "Lê um arquivo do disco"}}]
        with self.assertRaises(PedidoInvalido):
            motor.conferir_pedido(pedido(max_tokens=600 - tokens_prompt, ferramentas=ferramentas))
        with self.assertRaises(ValueError):
            motor.conferir_pedido(pedido(max_tokens=0))
        self.assertEqual(motor.estado()["estado"], "ocioso")

    def test_max_tokens_padrao_limitado_ao_contexto(self) -> None:
        """Sem `max_tokens`, a saída vai até `MAX_TOKENS_PADRAO` (16384) ou até o fim do contexto, o que vier antes.

        @return None
        @llmdoc `orcamento_saida` devolve o padrão quando cabe e o espaço livre quando não cabe; `max_tokens` acima de
                `SAIDA_MAXIMA` (32000, teto do 262k) é recusado com `saida_excedida` mesmo com contexto livre.
        """
        self.assertEqual(MAX_TOKENS_PADRAO, 16384)
        self.assertEqual(orcamento_saida(768, None, 262144), 16384)
        self.assertEqual(orcamento_saida(768, None, 32768), 16384)
        self.assertEqual(orcamento_saida(20000, None, 32768), 12768)
        self.assertEqual(orcamento_saida(768, 32000, 32768), 32000)
        self.assertEqual(orcamento_saida(1000, SAIDA_MAXIMA, 262144), SAIDA_MAXIMA)
        self.assertEqual(orcamento_saida(1000, SAIDA_MAXIMA + 1, 262144), SAIDA_MAXIMA)
        self.assertEqual(orcamento_saida(1000, 100000, 65536), SAIDA_MAXIMA)
        for m in (32000, 32001):
            with self.assertRaises(PedidoInvalido) as excedida:
                orcamento_saida(769, m, 32768)
            self.assertEqual(excedida.exception.recusa, "contexto_excedido")
        sem_limite = pedido()
        del sem_limite["max_tokens"]
        motor = MotorSimulado(escala_tempo=0.0, resposta_fixa="abcdef", contexto_max=600)
        tokens_prompt = motor.contar_tokens(sem_limite["mensagens"], sem_limite["sistema"])
        eventos = list(motor.gerar(sem_limite))
        self.assertEqual((eventos[-1]["motivo"], eventos[-1]["tokens_saida"]), ("fim_turno", 2))
        curto = MotorSimulado(escala_tempo=0.0, resposta_fixa="abcdef", contexto_max=tokens_prompt + 1)
        eventos = list(curto.gerar(sem_limite))
        self.assertEqual((eventos[-1]["motivo"], eventos[-1]["tokens_saida"]), ("max_tokens", 1))

    def test_raciocinio_separado(self) -> None:
        """Com raciocínio aberto, o texto antes de `</think>` sai como `raciocinio`; desligado, tudo é `texto`.

        @return None
        @llmdoc `enable_thinking` do pedido vence `raciocinio_padrao`; `reasoning_effort` liga o raciocínio. Vale sem
                ferramentas, como com elas.
        """
        resposta = "Vou pensar.\n</think>\n\nPronto."
        motor = MotorSimulado(escala_tempo=0.0, resposta_fixa=resposta, raciocinio_padrao=True)
        eventos = list(motor.gerar(pedido()))
        self.assertEqual("".join(e["delta"] for e in eventos if e["tipo"] == "raciocinio"), "Vou pensar.")
        self.assertEqual(texto_de(eventos), "Pronto.")
        self.assertEqual(eventos[-1]["tipo"], "fim")
        desligado = list(motor.gerar(pedido(variaveis_template={"enable_thinking": False})))
        self.assertNotIn("raciocinio", [e["tipo"] for e in desligado])
        self.assertEqual(texto_de(desligado), resposta)
        sem_padrao = MotorSimulado(escala_tempo=0.0, resposta_fixa=resposta)
        self.assertEqual(texto_de(list(sem_padrao.gerar(pedido()))), resposta)
        esforco = list(sem_padrao.gerar(pedido(variaveis_template={"reasoning_effort": "low"})))
        self.assertEqual(texto_de(esforco), "Pronto.")

    def test_estado_durante_e_cancelamento(self) -> None:
        """O estado acompanha a fase e o cancelamento volta a ocioso.

        @return None
        @llmdoc estado() e fechamento do gerador.
        """
        self.assertEqual(self.motor.estado()["estado"], "ocioso")
        self.assertIsNone(self.motor.estado()["requisicao_atual"])
        gerador = self.motor.gerar(pedido())
        next(gerador)
        next(gerador)
        estado = self.motor.estado()
        self.assertEqual(estado["estado"], "lendo")
        self.assertEqual(estado["requisicao_atual"]["id"], "req_01")
        for evento in gerador:
            if evento["tipo"] == "texto":
                break
        self.assertEqual(self.motor.estado()["estado"], "gerando")
        ocupado = list(self.motor.gerar(pedido()))
        self.assertEqual(ocupado[0]["tipo"], "erro")
        gerador.close()
        estado = self.motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertIsNone(estado["requisicao_atual"])
        self.assertEqual(estado["fila"], 0)
        self.assertEqual(estado["contexto_max"], 131072)

    def test_tempo_de_parede(self) -> None:
        """Com escala 1 o prefill dorme o tempo da taxa configurada.

        @return None
        @llmdoc Tempo real curto (cerca de 0,2 s).
        """
        motor = MotorSimulado(taxa_prefill=10000.0, taxa_decode=1000.0, tokens_resposta=(10, 10))
        inicio = time.monotonic()
        eventos = list(motor.gerar(pedido("z" * 8000)))
        decorrido_ms = (time.monotonic() - inicio) * 1000.0
        self.assertGreaterEqual(decorrido_ms, eventos[-1]["metricas"]["duracao_ms"] * 0.9)
        self.assertLess(decorrido_ms, eventos[-1]["metricas"]["duracao_ms"] + 500.0)

    def test_estado_de_outra_thread(self) -> None:
        """`estado()` pode ser lido de outra thread durante a geração.

        @return None
        @llmdoc Concorrência leve.
        """
        motor = MotorSimulado(taxa_prefill=20000.0, taxa_decode=2000.0, tokens_resposta=(50, 50))
        vistos = set()
        fim = threading.Event()

        def observar() -> None:
            """Coleta os estados vistos até o fim da geração.

            @return None
            @llmdoc Thread auxiliar.
            """
            while not fim.is_set():
                vistos.add(motor.estado()["estado"])
                time.sleep(0.001)

        thread = threading.Thread(target=observar)
        thread.start()
        list(motor.gerar(pedido("w" * 20000)))
        fim.set()
        thread.join()
        self.assertTrue({"lendo", "gerando"} <= vistos)

    def test_fabrica(self) -> None:
        """`criar_motor` cria o simulado e recusa nome desconhecido.

        @return None
        @llmdoc Fábrica do pacote.
        """
        self.assertIsInstance(criar_motor("simulado", escala_tempo=0), MotorSimulado)
        with self.assertRaises(ValueError):
            criar_motor("outro")

    def test_resposta_fixa_com_chamada(self) -> None:
        """Com ferramentas, a resposta fixa emite texto, um evento `chamada` e o `fim` com motivo `chamada`.

        @return None
        @llmdoc Sem ferramentas, a mesma resposta sai inteira como texto e termina em `fim_turno`.
        """
        chamada = "<tool_call>\n<function=ler>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
        motor = MotorSimulado(escala_tempo=0, resposta_fixa="Lendo.\n" + chamada)
        ferramentas = [{"type": "function", "function": {"name": "ler", "parameters": {
            "type": "object", "properties": {"n": {"type": "integer"}}}}}]
        eventos = list(motor.gerar(pedido(ferramentas=ferramentas)))
        self.assertEqual([e["tipo"] for e in eventos if e["tipo"] in ("texto", "chamada")][-1], "chamada")
        self.assertEqual(texto_de(eventos), "Lendo.")
        self.assertEqual([(e["nome"], e["argumentos"]) for e in eventos if e["tipo"] == "chamada"], [("ler", {"n": 2})])
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        self.assertEqual(eventos[-1]["tokens_saida"], -(-len("Lendo.\n" + chamada) // 3))
        sem = list(motor.gerar(pedido()))
        self.assertEqual(texto_de(sem), "Lendo.\n" + chamada)
        self.assertEqual(sem[-1]["motivo"], "fim_turno")
        forcado = list(motor.gerar(pedido(ferramentas=ferramentas, escolha_ferramenta={"tipo": "obrigatoria"})))
        self.assertGreater(forcado[0]["tokens_prompt"],
                           motor.contar_tokens(pedido()["mensagens"], pedido()["sistema"], ferramentas))
        with self.assertRaises(ValueError):
            MotorSimulado(resposta_fixa="")

    def test_ferramentas_e_historico_invalidos_viram_erro(self) -> None:
        """Ferramentas malformadas e resultado sem chamada pendente viram evento `erro`.

        @return None
        @llmdoc A contagem com ferramentas cresce e recusa as mesmas entradas inválidas.
        """
        orfao = [{"papel": "user", "conteudo": "oi"}, {"papel": "tool", "conteudo": "r", "id_chamada": "x"}]
        for ruim in (pedido(ferramentas=[{"type": "web"}]), pedido(mensagens=orfao),
                     pedido(escolha_ferramenta={"tipo": "obrigatoria"})):
            with self.subTest(pedido=ruim):
                self.assertEqual([e["tipo"] for e in self.motor.gerar(ruim)], ["erro"])
        ferramentas = [{"type": "function", "function": {"name": "ler", "description": "Lê um arquivo do disco"}}]
        mensagens = pedido()["mensagens"]
        self.assertGreater(self.motor.contar_tokens(mensagens, "", ferramentas), self.motor.contar_tokens(mensagens))
        with self.assertRaises(ValueError):
            self.motor.contar_tokens(orfao)


class TesteSeparadorRaciocinio(unittest.TestCase):
    """Casos da regra única de `</think>` (`motor/raciocinio.py`).

    @llmdoc A marca pode chegar partida entre deltas; nada do raciocínio vaza para o texto nem o contrário.
    """

    @staticmethod
    def separar(deltas: list[str], aberto: bool = True) -> list[dict]:
        """Passa deltas de texto e um `fim` pelo separador.

        @param deltas pedaços de texto na ordem do decode.
        @param aberto se o prompt terminou com `<think>` aberto.
        @return list[dict] eventos de saída, sem os deltas vazios.
        @llmdoc Auxiliar dos testes.
        """
        eventos = [{"tipo": "texto", "delta": d} for d in deltas] + [{"tipo": "fim", "motivo": "fim_turno"}]
        return [e for e in separar_raciocinio((e for e in eventos), aberto) if e.get("delta", "x")]

    @staticmethod
    def juntar(eventos: list[dict], tipo: str) -> str:
        """Concatena os deltas de um tipo.

        @param eventos eventos do separador.
        @param tipo `raciocinio` ou `texto`.
        @return str texto concatenado.
        @llmdoc Auxiliar dos testes.
        """
        return "".join(e["delta"] for e in eventos if e["tipo"] == tipo)

    def test_marca_partida_entre_deltas(self) -> None:
        """`</think>` dividida em pedaços é reconhecida, e as quebras de linha em volta somem.

        @return None
        @llmdoc Cobre também a ordem: todo raciocínio antes de todo texto, `fim` por último.
        """
        eventos = self.separar(["Pens", "ando.\n</th", "ink", ">\n\n", "Resp", "osta."])
        self.assertEqual(self.juntar(eventos, "raciocinio"), "Pensando.")
        self.assertEqual(self.juntar(eventos, "texto"), "Resposta.")
        tipos = [e["tipo"] for e in eventos]
        self.assertEqual(tipos[-1], "fim")
        self.assertLess(max(i for i, t in enumerate(tipos) if t == "raciocinio"), tipos.index("texto"))

    def test_sem_marca_e_desligado(self) -> None:
        """Sem `</think>`, tudo é raciocínio (corte por `max_tokens`); com o raciocínio fechado, tudo é texto.

        @return None
        @llmdoc Um prefixo parcial da marca no fim também é entregue como raciocínio no `fim`.
        """
        eventos = self.separar(["ainda pensando </thi"])
        self.assertEqual(self.juntar(eventos, "raciocinio"), "ainda pensando </thi")
        self.assertEqual(self.juntar(eventos, "texto"), "")
        eventos = self.separar(["a</think>b"], aberto=False)
        self.assertEqual(self.juntar(eventos, "texto"), "a</think>b")
        self.assertNotIn("raciocinio", [e["tipo"] for e in eventos])

    def test_separador_direto(self) -> None:
        """`SeparadorRaciocinio` segura só o sufixo que pode ser início da marca.

        @return None
        @llmdoc `sufixo_parcial` decide quanto reter.
        """
        separador = SeparadorRaciocinio()
        self.assertEqual(separador.alimentar("abc </"), [{"tipo": "raciocinio", "delta": "abc"}])
        self.assertEqual(sufixo_parcial("abc </", "</think>"), 2)
        self.assertEqual(sufixo_parcial("abc", "</think>"), 0)
        saida = separador.alimentar("think>fim")
        self.assertEqual(saida, [{"tipo": "texto", "delta": "fim"}])
        self.assertEqual(separador.concluir(), [])

    def test_motor_real_raciocinio_padrao_desligado_e_reativacao_efetiva(self) -> None:
        """`MotorReal` desliga raciocínio por padrão (ausente, `None` ou `{}`) e `_variaveis_efetivas` reativa sob pedido.

        @return None
        @llmdoc Confere `A3`/`A4`/`A12` sem depender de checkpoint em disco: `variaveis_template` omitido, `None` ou `{}`
                produz `{"enable_thinking": False}` no `MotorReal`, chaves desconhecidas continuam preservadas para a
                validação fail-loud do tokenizador, e `enable_thinking=True` ou `reasoning_effort` no pedido reabilita
                o raciocínio em `TokenizadorCheckpoint`.
        """
        import json
        import tempfile
        from pathlib import Path
        from napkin.server import serve_395
        from napkin.server.motor.real import MotorReal, TokenizadorCheckpoint, TravaGPU

        argv_min = [
            "C:\\host\\mk395_host.exe",
            "pesos=C:\\mk395\\pesos",
            "modo=serve",
            "programa=m1.mkg1",
            "manifesto=m1.tsv",
            "contexto=32768",
        ]
        with tempfile.TemporaryDirectory() as pasta:
            comp_path = Path(pasta) / "compartilhado.json"
            comp_path.write_text(
                json.dumps(
                    {
                        "controle": "ctrl_teste",
                        "identidade_servidor_controle": {"PID": 1234, "criacao_FILETIME": 5678},
                        "motor_dll": "C:\\mk395\\build\\X\\mk395_motor.dll",
                        "contrato_carga": {
                            "pesos": "C:\\mk395\\pesos",
                            "contexto": "32768",
                        },
                    }
                ),
                encoding="utf-8",
            )
            base_cfg = {
                "compartilhado": str(comp_path),
                "argv": argv_min,
                "diretorio_trocas": str(Path(pasta) / "trocas"),
            }
            for idx, extra in enumerate(({}, {"variaveis_template": None}, {"variaveis_template": {}})):
                cfg_p = Path(pasta) / f"cfg_{idx}.json"
                cfg_p.write_text(json.dumps({**base_cfg, **extra}), encoding="utf-8")
                m_nt = MotorReal(
                    configuracao=str(cfg_p),
                    liberar_apos_ocioso_s=None,
                    transporte=object(),
                    trava_gpu=TravaGPU(str(Path(pasta) / f"gpu_{idx}.lock")),
                )
                try:
                    self.assertEqual(m_nt.variaveis_template, {"enable_thinking": False})
                finally:
                    m_nt.desligar()

            m_kw_vazio = MotorReal(
                configuracao=dict(base_cfg),
                variaveis_template={},
                liberar_apos_ocioso_s=None,
                transporte=object(),
                trava_gpu=TravaGPU(str(Path(pasta) / "gpu_kw.lock")),
            )
            try:
                self.assertEqual(m_kw_vazio.variaveis_template, {"enable_thinking": False})
            finally:
                m_kw_vazio.desligar()

            m_typo = MotorReal(
                configuracao={**base_cfg, "variaveis_template": {"enable_thinkng": True}},
                liberar_apos_ocioso_s=None,
                transporte=object(),
                trava_gpu=TravaGPU(str(Path(pasta) / "gpu_typo.lock")),
            )
            try:
                self.assertEqual(m_typo.variaveis_template, {"enable_thinking": False, "enable_thinkng": True})
                with self.assertRaisesRegex(ValueError, "enable_thinkng"):
                    TokenizadorCheckpoint("C:\\mk395\\pesos", m_typo.variaveis_template)
            finally:
                m_typo.desligar()

            cfg_on = Path(pasta) / "cfg_on.json"
            cfg_on.write_text(
                json.dumps({**base_cfg, "variaveis_template": {"enable_thinking": True}}),
                encoding="utf-8",
            )
            m_on = MotorReal(
                configuracao=str(cfg_on),
                liberar_apos_ocioso_s=None,
                transporte=object(),
                trava_gpu=TravaGPU(str(Path(pasta) / "gpu_on.lock")),
            )
            try:
                self.assertEqual(m_on.variaveis_template, {"enable_thinking": True})
            finally:
                m_on.desligar()

            cfg_eff = Path(pasta) / "cfg_eff.json"
            cfg_eff.write_text(
                json.dumps({**base_cfg, "variaveis_template": {"reasoning_effort": "low"}}),
                encoding="utf-8",
            )
            m_eff = MotorReal(
                configuracao=str(cfg_eff),
                liberar_apos_ocioso_s=None,
                transporte=object(),
                trava_gpu=TravaGPU(str(Path(pasta) / "gpu_eff.lock")),
            )
            try:
                self.assertEqual(m_eff.variaveis_template, {"reasoning_effort": "low"})
            finally:
                m_eff.desligar()

        tok = TokenizadorCheckpoint.__new__(TokenizadorCheckpoint)
        tok.variaveis = serve_395.variaveis_template(False, None)
        self.assertEqual(tok._variaveis_efetivas(None), {"enable_thinking": False})
        self.assertFalse(tok.raciocinio_ligado(None))
        self.assertEqual(tok._variaveis_efetivas({"enable_thinking": True}), {"enable_thinking": True})
        self.assertTrue(tok.raciocinio_ligado({"enable_thinking": True}))
        self.assertEqual(
            tok._variaveis_efetivas({"reasoning_effort": "low"}),
            {"enable_thinking": True, "reasoning_effort": "low"},
        )
        self.assertTrue(tok.raciocinio_ligado({"reasoning_effort": "low"}))


if __name__ == "__main__":
    unittest.main()
