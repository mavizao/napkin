"""Testes do tool use (E21) nas vagas do lote adaptativo (B4), sem GPU (residente falso e motor simulado em lote).

Responsabilidades:
- Conferir que cada vaga do `MotorReal` em lote interpreta as chamadas com as ferramentas da própria requisição:
  quatro pedidos simultâneos numa troca só (perfil de produção: 4 vagas, contexto de 65536 por vaga e prefixo por
  vaga), cada um com ferramentas e respostas diferentes, sem que o schema, o diagnóstico ou a chamada de uma vaga
  apareça em outra.
- Conferir na vaga a chamada forçada (prefixo no fim dos IDs que vão ao HOST, raciocínio desligado e contagem igual à
  geração) e a queda para texto com diagnóstico.
- Conferir o caminho inteiro sem HTTP (tradutores Anthropic e OpenAI, `FilaMultiplexada` e `MotorReal` em lote) com
  dois clientes simultâneos, em fluxo e fora de fluxo, e o `diagnostico_ferramentas` na linha do Registro de cada vaga.
- Conferir o reaproveitamento do prefixo por vaga no segundo turno de uma conversa com ferramentas (histórico com
  `chamadas` e mensagem `tool`).
- Conferir o `MotorLoteSimulado` (`--motor simulado --vagas N`) com o contrato de ferramentas: validação, histórico,
  contagem e geração sem chamada.

@package testes
@llmdoc Testes unittest rodados pelo pytest do servidor. O residente falso em lote (`test_lote.ResidenteFalsoLote`)
        recebe `respostas`, que fixa a resposta de cada sequência por um marcador no texto do prompt; a resposta segue
        função só do prompt, como no HOST. Nada aqui abre GPU, residente real ou pipe nomeado.
"""

from __future__ import annotations

import json
import threading
import unittest

import test_lote as tl
from napkin.server.motor.base import PedidoInvalido
from napkin.server.motor.lote_simulado import MotorLoteSimulado
from napkin.server.nucleo.fila import FilaMultiplexada

tmr = tl.tmr

FERRAMENTA_BUSCAR = [{"type": "function", "function": {"name": "buscar", "parameters": {
    "type": "object", "properties": {"termo": {"type": "string"}}, "required": ["termo"]}}}]
CHAMADA_BUSCAR = ("<tool_call>\n<function=buscar>\n<parameter=termo>\nvagas\n</parameter>\n</function>\n"
                  "</tool_call>")
PREENCHIMENTO = "Vou conferir antes de responder. " * 6
ROTEIRO = {
    "[[A]]": PREENCHIMENTO + "\n" + tmr.CHAMADA_LER,
    "[[B]]": PREENCHIMENTO + "\n" + tmr.CHAMADA_LER,
    "[[C]]": PREENCHIMENTO + "\n" + CHAMADA_BUSCAR + "\n" + CHAMADA_BUSCAR.replace("vagas", "lote"),
    "[[D]]": PREENCHIMENTO + "\n" + tmr.CHAMADA_LER,
    "[[F]]": "<parameter=caminho>\n/c\n</parameter>\n</function>\n</tool_call>",
}


def responder_por_marcador(prompts: list[str]):
    """Função de respostas do residente falso: escolhe o roteiro pelo marcador presente no texto do prompt.

    @param prompts lista onde cada prompt recebido (texto do tokenizador falso) é guardado, na ordem.
    @return Callable[[list[int]], list[int] | None] função dos IDs do prompt para os IDs da resposta.
    @llmdoc O tokenizador falso usa um ID por ponto de código, então o texto do prompt é `chr` de cada ID e a resposta
            é `ord` de cada caractere do roteiro. Sem marcador, a resposta é a sorteada do motor simulado.
    """
    trava = threading.Lock()

    def responder(ids: list[int]) -> list[int] | None:
        """Resposta fixa do prompt.

        @param ids IDs do prompt inteiro da sequência.
        @return list[int] | None IDs da resposta, ou None sem marcador.
        @llmdoc Corpo da função devolvida.
        """
        texto = "".join(chr(i) for i in ids)
        with trava:
            prompts.append(texto)
        for marcador, resposta in ROTEIRO.items():
            if marcador in texto:
                return [ord(c) for c in resposta]
        return None

    return responder


def chamadas_de(eventos: list[dict]) -> list[tuple[str, dict]]:
    """Chamadas (nome, argumentos) dos eventos de uma geração.

    @param eventos eventos de `gerar`.
    @return list[tuple[str, dict]]
    @llmdoc Auxiliar das asserções.
    """
    return [(e["nome"], e["argumentos"]) for e in eventos if e["tipo"] == "chamada"]


class TestesFerramentasLoteReal(tl.TestesMotorRealLote):
    """`MotorReal` em lote com ferramentas, no perfil da produção B4 (4 vagas, 65536, prefixo por vaga).

    @llmdoc Herda o preparo do `TestesMotorRealLote` (residente falso em lote, carga de 262144); os testes herdados
            são desligados no fim do módulo para não rodarem duas vezes.
    """

    def setUp(self):
        """Residente falso em lote com respostas por marcador e tempo simulado para as vagas se sobreporem.

        @return None
        @llmdoc `prompts` guarda o texto de cada prompt que chegou ao motor da troca.
        """
        super().setUp()
        self.prompts: list[str] = []
        self.trocar_residente(respostas=responder_por_marcador(self.prompts), escala_tempo=0.05)

    def criar_producao_B4(self, **extra):
        """MotorReal com o perfil "4" da produção adaptativa: 65536 por vaga e `lote_prefixo_reaproveitado: vaga`.

        @param extra parâmetros do construtor (por exemplo `tokenizador`).
        @return MotorReal
        @llmdoc Mesmo topo de configuração do `criar_lote`.
        """
        perfis = {"4": tl.gravar_perfil(self.pasta, 4, 65536, prefixo="vaga")}
        return self.criar(tmr.ARGV_SESSAO_KV_262K, vagas=4, perfis_vagas=perfis, **extra)

    def test_quatro_vagas_simultaneas_cada_uma_com_suas_ferramentas(self):
        """Quatro pedidos numa troca: cada vaga usa só as ferramentas e o `chamada_unica` do próprio pedido."""
        motor = self.criar_producao_B4()
        self.assertEqual((motor.capacidade, motor.contexto_max, motor.reaproveitar_prefixo), (4, 65536, True))
        pedidos = {
            "a": tmr.pedido("[[A]] leia", id="a", max_tokens=2000, ferramentas=tmr.FERRAMENTAS_REAL),
            "b": tmr.pedido("[[B]] procure", id="b", max_tokens=2000, ferramentas=FERRAMENTA_BUSCAR),
            "c": tmr.pedido("[[C]] procure duas vezes", id="c", max_tokens=2000, ferramentas=FERRAMENTA_BUSCAR,
                            chamada_unica=True),
            "d": tmr.pedido("[[D]] sem ferramentas", id="d", max_tokens=2000),
        }
        resultados = {}
        fios = [tl.consumir_em_thread(motor.gerar(p), resultados, chave) for chave, p in pedidos.items()]
        tl.esperar(lambda: len(motor.estado().get("sequencias") or []) == 4,
                   mensagem="as quatro vagas não ficaram ocupadas ao mesmo tempo")
        for fio in fios:
            fio.join(tl.PRAZO_S)
        self.assertEqual({k: v[-1]["tipo"] for k, v in resultados.items()},
                         {"a": "fim", "b": "fim", "c": "fim", "d": "fim"}, resultados)
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertEqual(sorted(v[-1]["lote"]["vaga"] for v in resultados.values()), [0, 1, 2, 3])

        fim_a = resultados["a"][-1]
        self.assertEqual(chamadas_de(resultados["a"]), [("ler", {"caminho": "/b", "linhas": 3})])
        self.assertEqual((fim_a["motivo"], tmr.texto_de(resultados["a"])), ("chamada", PREENCHIMENTO.rstrip()))
        self.assertNotIn("diagnostico_ferramentas", fim_a)

        fim_b = resultados["b"][-1]
        self.assertEqual(chamadas_de(resultados["b"]), [])
        self.assertEqual(fim_b["motivo"], "fim_turno")
        self.assertEqual(tmr.texto_de(resultados["b"]), ROTEIRO["[[B]]"])
        self.assertEqual(len(fim_b["diagnostico_ferramentas"]), 1)
        self.assertIn("'ler'", fim_b["diagnostico_ferramentas"][0])

        fim_c = resultados["c"][-1]
        self.assertEqual(chamadas_de(resultados["c"]), [("buscar", {"termo": "vagas"})])
        self.assertEqual(fim_c["motivo"], "chamada")
        self.assertEqual(fim_c["diagnostico_ferramentas"],
                         ["chamada da função 'buscar' descartada: o pedido aceita no máximo uma chamada"])

        fim_d = resultados["d"][-1]
        self.assertEqual(chamadas_de(resultados["d"]), [])
        self.assertEqual((fim_d["motivo"], tmr.texto_de(resultados["d"])), ("fim_turno", ROTEIRO["[[D]]"]))
        self.assertNotIn("diagnostico_ferramentas", fim_d)

        for chave, eventos in resultados.items():
            with self.subTest(vaga_do_pedido=chave):
                fim = eventos[-1]
                self.assertEqual(fim["motor_real"]["modo"], "lote")
                self.assertIn("mtp_aceitacao", fim["metricas"])
                self.assertEqual(fim["lote"]["fonte_mtp_aceitacao"], "stderr")
        final = motor.desligar()
        self.assertEqual((final["codigo"], final["contaminado"]), (0, False))
        self.assertTrue(self.trava_livre())

    def test_chamada_forcada_na_vaga(self):
        """Escolha específica: o prefixo vai no fim dos IDs da vaga, sem raciocínio, e a contagem é a da geração."""
        tokenizador = tmr.TokenizadorFalso(raciocinio=True)
        motor = self.criar_producao_B4(tokenizador=tokenizador)
        escolha = {"tipo": "especifica", "nome": "ler"}
        pedido = tmr.pedido("[[F]] leia", id="f", ferramentas=tmr.FERRAMENTAS_REAL, escolha_ferramenta=escolha)
        contado = motor.contar_tokens(pedido["mensagens"], "", tmr.FERRAMENTAS_REAL, escolha)
        eventos = list(motor.gerar(pedido))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[0]["tokens_prompt"], contado)
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        self.assertEqual(chamadas_de(eventos), [("ler", {"caminho": "/c"})])
        self.assertFalse(any(e["tipo"] == "raciocinio" for e in eventos))
        self.assertEqual(len(self.prompts), 1)
        self.assertTrue(self.prompts[0].endswith("<assistant><tool_call>\n<function=ler>\n"), self.prompts[0][-60:])
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], {"enable_thinking": False})
        entrar, = [l for l in self.residente.trocas[0]["linhas"] if l.startswith("entrar ")]
        self.assertEqual(int(entrar.split()[2]), contado)

    def test_recusas_antes_da_vaga(self):
        """Ferramenta inválida, escolha fora da lista e mensagem `tool` órfã: erro antes do `inicio`, sem troca."""
        motor = self.criar_producao_B4()
        casos = (
            tmr.pedido("x", id="r1", ferramentas=[{"type": "web"}]),
            tmr.pedido("x", id="r2", ferramentas=tmr.FERRAMENTAS_REAL,
                       escolha_ferramenta={"tipo": "especifica", "nome": "outra"}),
            tmr.pedido("x", id="r3", mensagens=[{"papel": "user", "conteudo": "x"},
                                               {"papel": "tool", "conteudo": "r", "id_chamada": "c9"}]),
        )
        for pedido in casos:
            with self.subTest(id=pedido["id"]):
                with self.assertRaises(ValueError):
                    motor.conferir_pedido(pedido)
                eventos = list(motor.gerar(pedido))
                self.assertEqual([e["tipo"] for e in eventos], ["erro"], eventos)
        self.assertEqual(self.residente.trocas, [])

    def test_segundo_turno_com_resultado_reaproveita_o_prefixo_da_vaga(self):
        """Turno com chamada e turno seguinte com o resultado (`tool`): o segundo reaproveita o prefixo guardado."""
        motor = self.criar_producao_B4()
        primeiro_texto = "[[A]] " + "contexto longo " * 400
        primeiro = tmr.pedido(primeiro_texto, id="t1", max_tokens=2000, ferramentas=tmr.FERRAMENTAS_REAL)
        eventos1 = list(motor.gerar(primeiro))
        self.assertEqual(eventos1[-1]["motivo"], "chamada", eventos1[-1])
        chamada, = [e for e in eventos1 if e["tipo"] == "chamada"]
        guarda = (eventos1[0]["tokens_prompt"] // 2048) * 2048
        self.assertGreaterEqual(guarda, 4096)
        historico = [{"papel": "user", "conteudo": primeiro_texto},
                     {"papel": "assistant", "conteudo": PREENCHIMENTO.rstrip(), "chamadas": [
                         {"id": chamada["id"], "nome": chamada["nome"], "argumentos": chamada["argumentos"]}]},
                     {"papel": "tool", "conteudo": "linha 1\nlinha 2\nlinha 3", "id_chamada": chamada["id"]}]
        segundo = tmr.pedido("", id="t2", max_tokens=200, mensagens=historico, ferramentas=tmr.FERRAMENTAS_REAL)
        eventos2 = list(motor.gerar(segundo))
        self.assertEqual(eventos2[-1]["tipo"], "fim", eventos2[-1])
        self.assertEqual(eventos2[0]["tokens_reaproveitados"], guarda)
        self.assertEqual(eventos2[-1]["motor_real"]["tokens_reaproveitados"], guarda)
        self.assertEqual(eventos2[-1]["lote"]["vaga"], eventos1[-1]["lote"]["vaga"])
        self.assertEqual(len(self.residente.trocas), 1)

    def test_tradutores_e_fila_com_duas_vagas_e_ferramentas(self):
        """Anthropic fora de fluxo e OpenAI em fluxo ao mesmo tempo, cada um com as próprias ferramentas e linhas."""
        from napkin.server.tradutores import anthropic, openai

        motor = self.criar_producao_B4()
        registro = tl.RegistroMemoria()
        fila = FilaMultiplexada(motor, registro)

        def contexto(corpo: dict) -> dict:
            """Contexto mínimo do núcleo para chamar a rota direto.

            @param corpo corpo JSON decodificado.
            @return dict contexto com a fila no lugar do motor.
            @llmdoc Registro None porque os tradutores não o usam.
            """
            return {"corpo": corpo, "cabecalhos": {}, "consulta": {}, "motor": fila, "registro": None}

        ferramenta_anthropic = {"name": "ler", "input_schema": tmr.FERRAMENTAS_REAL[0]["function"]["parameters"]}
        corpo_anthropic = {"model": "Qwen3.8-Flash-Next", "max_tokens": 2000, "tools": [ferramenta_anthropic],
                           "messages": [{"role": "user", "content": "[[A]] leia"}]}
        corpo_openai = {"model": "Qwen3.8-Flash-Next", "max_tokens": 2000, "stream": True, "tools": FERRAMENTA_BUSCAR,
                        "parallel_tool_calls": False,
                        "messages": [{"role": "user", "content": "[[C]] procure duas vezes"}]}
        saidas = {}
        erros = {}
        maximo_simultaneas = [0]

        def chamar_anthropic():
            """Resposta Anthropic fora de fluxo.

            @return None
            @llmdoc Corpo da thread; a exceção fica em `erros` para aparecer no teste com a causa original.
            """
            try:
                saidas["anthropic"] = anthropic.tratar_mensagens(contexto(corpo_anthropic))
            except BaseException as erro:
                erros["anthropic"] = erro

        def chamar_openai():
            """Resposta OpenAI em fluxo, consumida até o fim.

            @return None
            @llmdoc Corpo da thread; a exceção fica em `erros` para aparecer no teste com a causa original.
            """
            try:
                resposta = openai.chat_completions(contexto(corpo_openai))
                saidas["openai"] = dict(resposta, sse=list(resposta["sse"]))
            except BaseException as erro:
                erros["openai"] = erro

        def duas_vagas_ocupadas() -> bool:
            """Registra o máximo de sequências ocupadas ao mesmo tempo e diz se chegou a duas.

            @return bool
            @llmdoc Prova que as duas requisições ocuparam vagas ao mesmo tempo, não uma depois da outra.
            """
            ocupadas = len(motor.estado().get("sequencias") or [])
            maximo_simultaneas[0] = max(maximo_simultaneas[0], ocupadas)
            return ocupadas >= 2

        fios = [threading.Thread(target=chamar_anthropic, daemon=True),
                threading.Thread(target=chamar_openai, daemon=True)]
        for fio in fios:
            fio.start()
        tl.esperar(duas_vagas_ocupadas, mensagem="as duas requisições não ocuparam vagas ao mesmo tempo")
        for fio in fios:
            fio.join(tl.PRAZO_S)
            self.assertFalse(fio.is_alive(), "requisição não terminou no prazo")
        self.assertEqual(erros, {}, erros)
        self.assertEqual(maximo_simultaneas[0], 2)

        resposta = saidas["anthropic"]
        self.assertEqual(resposta["status"], 200, resposta)
        self.assertEqual(resposta["json"]["stop_reason"], "tool_use")
        uso, = [b for b in resposta["json"]["content"] if b["type"] == "tool_use"]
        self.assertEqual((uso["name"], uso["input"]), ("ler", {"caminho": "/b", "linhas": 3}))
        self.assertTrue(uso["id"].startswith("toolu_"))

        blocos = [b[len("data: "):-2] for b in saidas["openai"]["sse"]]
        self.assertEqual(blocos[-1], "[DONE]")
        dados = [json.loads(b) for b in blocos[:-1]]
        chamadas = [d["choices"][0]["delta"]["tool_calls"][0] for d in dados
                    if d.get("choices") and "tool_calls" in d["choices"][0].get("delta", {})]
        self.assertEqual({c["index"] for c in chamadas}, {0})
        argumentos = "".join(c["function"].get("arguments", "") for c in chamadas)
        self.assertEqual(json.loads(argumentos), {"termo": "vagas"})
        self.assertEqual([d["choices"][0]["finish_reason"] for d in dados if d.get("choices")
                          and d["choices"][0].get("finish_reason")], ["tool_calls"])

        self.assertEqual([(linha["status"], linha["motivo"]) for linha in registro.linhas],
                         [(200, "chamada"), (200, "chamada")])
        diagnosticos = [linha.get("diagnostico_ferramentas") for linha in registro.linhas]
        self.assertEqual(sorted(diagnosticos, key=lambda d: d is None),
                         [["chamada da função 'buscar' descartada: o pedido aceita no máximo uma chamada"], None])
        self.assertTrue(all(linha["vaga"] in range(4) for linha in registro.linhas), registro.linhas)
        self.assertEqual(len(self.residente.trocas), 1)


class TestesFerramentasLoteSimulado(unittest.TestCase):
    """`MotorLoteSimulado` (`--motor simulado --vagas N`) com o contrato de ferramentas.

    @llmdoc O vocabulário da saída simulada não tem `<tool_call>`; a emissão de chamadas em lote é conferida no
            `MotorReal` acima. Aqui ficam validação, histórico, contagem e a geração sem chamada.
    """

    def setUp(self):
        """Motor simulado em lote de 4 vagas.

        @return None
        @llmdoc O condutor sobe no construtor e é parado no tearDown.
        """
        self.motor = MotorLoteSimulado(capacidade=4, tokens_resposta=(20, 40))

    def tearDown(self):
        """Para o condutor do motor simulado.

        @return None
        @llmdoc Mesmo encerramento dos testes do lote simulado.
        """
        self.motor.condutor.parar(tl.PRAZO_S)

    def test_contagem_e_geracao_com_ferramentas(self):
        """Ferramentas e prefixo forçado entram no prompt; a contagem é igual ao `tokens_prompt` da geração."""
        mensagens = [{"papel": "user", "conteudo": "leia"}]
        escolha = {"tipo": "especifica", "nome": "ler"}
        sem = self.motor.contar_tokens(mensagens)
        com = self.motor.contar_tokens(mensagens, "", tmr.FERRAMENTAS_REAL)
        forcada = self.motor.contar_tokens(mensagens, "", tmr.FERRAMENTAS_REAL, escolha)
        self.assertLess(sem, com)
        self.assertLess(com, forcada)
        for extra, esperado in (({"ferramentas": tmr.FERRAMENTAS_REAL}, com),
                                ({"ferramentas": tmr.FERRAMENTAS_REAL, "escolha_ferramenta": escolha}, forcada)):
            with self.subTest(escolha="escolha_ferramenta" in extra):
                eventos = list(self.motor.gerar(tl.pedido_lote("leia", "s", **extra)))
                self.assertEqual(eventos[0]["tokens_prompt"], esperado)
                self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
                self.assertEqual(eventos[-1]["motivo"], "fim_turno")
                self.assertEqual(chamadas_de(eventos), [])

    def test_historico_e_recusas(self):
        """Histórico com `chamadas` e `tool` é aceito; ferramenta inválida e `tool` órfã são recusadas antes da vaga."""
        historico = [{"papel": "user", "conteudo": "leia"},
                     {"papel": "assistant", "conteudo": "", "chamadas": [
                         {"id": "c1", "nome": "ler", "argumentos": {"caminho": "/a"}}]},
                     {"papel": "tool", "conteudo": "ok", "id_chamada": "c1"}]
        valido = tl.pedido_lote("", "h", mensagens=historico, ferramentas=tmr.FERRAMENTAS_REAL)
        self.motor.conferir_pedido(valido)
        self.assertEqual(list(self.motor.gerar(valido))[-1]["tipo"], "fim")
        orfa = tl.pedido_lote("", "o", mensagens=[{"papel": "tool", "conteudo": "r", "id_chamada": "x"}])
        invalida = tl.pedido_lote("x", "i", ferramentas=[{"type": "web"}])
        for pedido in (orfa, invalida):
            with self.subTest(id=pedido["id"]):
                with self.assertRaises(ValueError):
                    self.motor.conferir_pedido(pedido)
                with self.assertRaises(ValueError):
                    self.motor.contar_tokens(pedido["mensagens"], "", pedido.get("ferramentas"))
                self.assertEqual([e["tipo"] for e in self.motor.gerar(pedido)], ["erro"])
        with self.assertRaises(PedidoInvalido):
            self.motor.conferir_pedido(tl.pedido_lote("x" * 40000, "grande", ferramentas=tmr.FERRAMENTAS_REAL))


for _nome in [n for n in dir(tl.TestesMotorRealLote) if n.startswith("test_")]:
    if _nome not in vars(TestesFerramentasLoteReal):
        setattr(TestesFerramentasLoteReal, _nome, None)


if __name__ == "__main__":
    unittest.main()
