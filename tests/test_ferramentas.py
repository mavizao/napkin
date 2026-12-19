"""Testes do módulo de chamada de ferramentas (`napkin/server/motor/ferramentas.py`).

Responsabilidades:
- Conferir a conversão de valores pelo schema (inclusive `enum`/`const` e a recusa de números não finitos), a
  interpretação de uma chamada completa, as quedas para texto e diagnósticos sem o valor gerado.
- Conferir o interpretador incremental com o texto partido em pedaços de 1 caractere (tags cortadas no meio),
  texto antes da chamada, duas chamadas, separação do texto depois da chamada, chamada única e prefixo forçado; o
  raciocínio aberto passa pelo envoltório `interpretar_eventos` (separação seguida do interpretador).
- Conferir as validações de ferramentas, escolha e histórico, e o envoltório de eventos (motivo e diagnóstico).
- Com `jinja2` neste Python e o checkpoint em `/mnt/c/mk395/pesos`, renderizar o chat template real com ferramentas,
  histórico estruturado e prefixo forçado e conferir o trecho gerado (senão o teste é pulado com aviso).

@package testes
@llmdoc Testes unittest do tool use compartilhado pelos motores; nada aqui usa GPU, residente ou rede.
"""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

from napkin.server.motor.ferramentas import (
    TAMANHO_MAX_NOME,
    ErroInterpretacao,
    InterpretadorChamadas,
    converter_valor,
    interpretar_chamada,
    interpretar_eventos,
    preparar_ferramentas,
    serializar_argumentos,
    validar_historico,
)
from napkin.server.motor.real import mensagens_chatml

PASTA_PESOS = Path("/mnt/c/mk395/pesos")
ESQUEMA = {"type": "object", "properties": {
    "caminho": {"type": "string"}, "linhas": {"type": "integer"}, "opcional": {"type": ["integer", "null"]},
    "misto": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}}
FERRAMENTAS = [{"type": "function", "function": {"name": "ler", "description": "Lê", "parameters": ESQUEMA}}]
ESQUEMAS = {"ler": ESQUEMA}
CHAMADA = "<tool_call>\n<function=ler>\n<parameter=caminho>\n/a b\n</parameter>\n<parameter=linhas>\n3\n</parameter>\n</function>\n</tool_call>"


def alimentar_aos_pedacos(interpretador: InterpretadorChamadas, texto: str) -> list[dict]:
    """Alimenta o interpretador um caractere por vez e conclui.

    @param interpretador interpretador novo.
    @param texto texto gerado.
    @return list[dict] todos os eventos, com deltas seguidos do mesmo tipo (`texto` ou `raciocinio`) já unidos.
    @llmdoc Um caractere por vez exercita toda tag partida entre pedaços.
    """
    eventos = []
    for caractere in texto:
        eventos.extend(interpretador.alimentar(caractere))
    eventos.extend(interpretador.concluir())
    unidos = []
    for evento in eventos:
        tipo = evento["tipo"]
        if tipo in ("texto", "raciocinio") and unidos and unidos[-1]["tipo"] == tipo:
            unidos[-1] = {"tipo": tipo, "delta": unidos[-1]["delta"] + evento["delta"]}
        else:
            unidos.append(evento)
    return unidos


def pelo_envoltorio(texto: str, raciocinio_aberto: bool, forcada: bool = False) -> list[dict]:
    """Passa o texto, um caractere por evento, por `interpretar_eventos` com as ferramentas de teste.

    @param texto texto gerado.
    @param raciocinio_aberto verdadeiro quando o prompt termina com `<think>` aberto.
    @param forcada verdadeiro para escolha específica de `ler` (o prefixo forçado vem de `preparar_ferramentas`).
    @return list[dict] eventos antes do `fim`, com deltas seguidos do mesmo tipo (`texto` ou `raciocinio`) unidos.
    @throws ValueError repassado de `interpretar_eventos` (prefixo forçado com raciocínio aberto).
    @llmdoc Exercita a separação do raciocínio (`separar_raciocinio`) seguida do interpretador, como nos motores.
    """
    def motor():
        """Emite um evento `texto` por caractere e o `fim`.

        @return Iterator[dict] eventos do contrato.
        @llmdoc Gerador, porque o envoltório fecha o motor.
        """
        for caractere in texto:
            yield {"tipo": "texto", "delta": caractere}
        yield {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": len(texto)}

    pedido = {"ferramentas": FERRAMENTAS}
    if forcada:
        pedido["escolha_ferramenta"] = {"tipo": "especifica", "nome": "ler"}
    preparo = preparar_ferramentas(pedido)
    unidos = []
    for evento in interpretar_eventos(motor(), preparo, raciocinio_aberto):
        tipo = evento["tipo"]
        if tipo == "fim":
            break
        if tipo in ("texto", "raciocinio") and unidos and unidos[-1]["tipo"] == tipo:
            unidos[-1] = {"tipo": tipo, "delta": unidos[-1]["delta"] + evento["delta"]}
        else:
            unidos.append(evento)
    return unidos


class TesteConversaoEInterpretacao(unittest.TestCase):
    """Conversão de valores e interpretação de um trecho completo.

    @llmdoc Funções puras.
    """

    def test_converter_valor(self):
        """string fica texto; tipos JSON são lidos e conferidos; união cai para texto quando aceita.

        @return None
        @llmdoc Booleano não passa por inteiro.
        """
        self.assertEqual(converter_valor("042", {"type": "string"}), "042")
        self.assertEqual(converter_valor("texto livre", None), "texto livre")
        self.assertEqual(converter_valor("42", {"type": "integer"}), 42)
        self.assertEqual(converter_valor("4.5", {"type": "number"}), 4.5)
        self.assertEqual(converter_valor("false", {"type": "boolean"}), False)
        self.assertEqual(converter_valor('{"a": 1}', {"type": "object"}), {"a": 1})
        self.assertEqual(converter_valor("[1, 2]", {"type": "array"}), [1, 2])
        self.assertIsNone(converter_valor("null", {"type": ["integer", "null"]}))
        self.assertEqual(converter_valor("abc", {"anyOf": [{"type": "integer"}, {"type": "string"}]}), "abc")
        self.assertEqual(converter_valor("7", {"anyOf": [{"type": "integer"}, {"type": "string"}]}), 7)
        for texto, esquema in (("true", {"type": "integer"}), ("4.5", {"type": "integer"}), ("x", {"type": "object"}),
                               ("1", {"type": "inteiro"})):
            with self.subTest(texto=texto, esquema=esquema), self.assertRaises(ErroInterpretacao):
                converter_valor(texto, esquema)

    def test_interpretar_chamada(self):
        """Nome, parâmetros convertidos e valor com várias linhas.

        @return None
        @llmdoc Só a quebra de linha de cada lado do valor é retirada.
        """
        self.assertEqual(interpretar_chamada(CHAMADA, ESQUEMAS), ("ler", {"caminho": "/a b", "linhas": 3}))
        multilinha = CHAMADA.replace("/a b", "linha 1\n\nlinha 3\n")
        self.assertEqual(interpretar_chamada(multilinha, ESQUEMAS)[1]["caminho"], "linha 1\n\nlinha 3\n")
        sem_parametros = "<tool_call>\n<function=ler>\n</function>\n</tool_call>"
        self.assertEqual(interpretar_chamada(sem_parametros, ESQUEMAS), ("ler", {}))
        livre = {"ler": {"type": "object"}}
        self.assertEqual(interpretar_chamada(CHAMADA, livre)[1], {"caminho": "/a b", "linhas": "3"})

    def test_chamadas_malformadas(self):
        """Cada forma de chamada quebrada é ErroInterpretacao.

        @return None
        @llmdoc Função desconhecida, parâmetro fora do schema ou repetido, XML quebrado e valor inválido.
        """
        casos = (
            CHAMADA.replace("=ler", "=apagar"),
            CHAMADA.replace("=linhas", "=paginas"),
            CHAMADA.replace("\n3\n", "\ntrês\n"),
            CHAMADA.replace("</parameter>\n</function>", "</function>"),
            CHAMADA.replace("<function=ler>\n", "<function=ler>\nlixo\n"),
            "<tool_call>\nsó texto\n</tool_call>",
            CHAMADA.replace("<parameter=linhas>\n3\n</parameter>", "<parameter=caminho>\n/b\n</parameter>"),
        )
        for trecho in casos:
            with self.subTest(trecho=trecho), self.assertRaises(ErroInterpretacao):
                interpretar_chamada(trecho, ESQUEMAS)

    def test_valores_nao_finitos_recusados(self):
        """`NaN`, `Infinity`, `-Infinity` e `1e999` não contam como número, nem dentro de objeto ou lista (A5).

        @return None
        @llmdoc Com `string` na união, o texto fica como texto; sem ela, é ErroInterpretacao. A serialização das APIs
                também recusa um não finito que chegue por fora da conversão.
        """
        for texto, esquema in (("NaN", {"type": "number"}), ("Infinity", {"type": "number"}),
                               ("-Infinity", {"type": ["number", "null"]}), ("1e999", {"type": "number"}),
                               ('{"a": {"b": NaN}}', {"type": "object"}), ("[1, Infinity]", {"type": "array"})):
            with self.subTest(texto=texto), self.assertRaises(ErroInterpretacao) as contexto:
                converter_valor(texto, esquema)
            self.assertIn("não finito", str(contexto.exception))
        self.assertEqual(converter_valor("NaN", {"type": ["number", "string"]}), "NaN")
        chamada = CHAMADA.replace("<parameter=linhas>\n3\n", "<parameter=opcional>\nInfinity\n")
        interpretador = InterpretadorChamadas(ESQUEMAS)
        self.assertEqual(alimentar_aos_pedacos(interpretador, chamada), [{"tipo": "texto", "delta": chamada}])
        self.assertEqual(len(interpretador.diagnosticos), 1)
        with self.assertRaises(ValueError):
            serializar_argumentos({"x": [float("nan")]})
        self.assertEqual(serializar_argumentos({"x": "ç", "n": 1.5}), '{"x": "ç", "n": 1.5}')

    def test_schema_malformado_e_inteiro_gigante_viram_erro_de_interpretacao(self):
        """`anyOf`/`oneOf` que não é lista e inteiro acima do limite de dígitos do CPython viram ErroInterpretacao.

        @return None
        @llmdoc Review E21-B4 (02/12/2026) A1 e A2: antes, `TypeError` e `ValueError` escapavam do gerador do lote sem
                evento `erro`. No interpretador incremental, a chamada cai para texto com diagnóstico.
        """
        for esquema in ({"anyOf": 1}, {"oneOf": True}, {"anyOf": "integer"}):
            with self.subTest(esquema=esquema), self.assertRaises(ErroInterpretacao):
                converter_valor("5", esquema)
        gigante = "1" * 5000
        with self.assertRaises(ErroInterpretacao):
            converter_valor(gigante, {"type": "integer"})
        self.assertEqual(converter_valor(gigante, {"type": ["integer", "string"]}), gigante)
        chamada = CHAMADA.replace("<parameter=linhas>\n3\n", f"<parameter=linhas>\n{gigante}\n")
        interpretador = InterpretadorChamadas(ESQUEMAS)
        self.assertEqual(alimentar_aos_pedacos(interpretador, chamada), [{"tipo": "texto", "delta": chamada}])
        self.assertEqual(len(interpretador.diagnosticos), 1)

    def test_enum_e_const(self):
        """Sem `type`, o tipo vem de `enum`/`const`; o valor convertido tem de pertencer a eles (A6).

        @return None
        @llmdoc Com união de tipos no enum, vale o primeiro candidato que pertence (JSON, depois texto). Booleano não
                casa com número.
        """
        self.assertEqual(converter_valor("2", {"enum": [1, 2, 3]}), 2)
        self.assertEqual(converter_valor("true", {"const": True}), True)
        self.assertEqual(converter_valor("a", {"enum": [1, "a"]}), "a")
        self.assertEqual(converter_valor("1", {"enum": [1, "a"]}), 1)
        self.assertEqual(converter_valor("1", {"enum": ["1", "2"]}), "1")
        self.assertIsNone(converter_valor("null", {"enum": ["x", None]}))
        self.assertEqual(converter_valor("b", {"type": "string", "enum": ["a", "b"]}), "b")
        for texto, esquema in (("4", {"enum": [1, 2, 3]}), ("true", {"enum": [1]}), ("c", {"type": "string",
                               "enum": ["a", "b"]}), ("x", {"const": "y"}), ("2", {"type": ["integer", "string"],
                                                                                   "enum": [1, "a"]})):
            with self.subTest(texto=texto, esquema=esquema), self.assertRaises(ErroInterpretacao):
                converter_valor(texto, esquema)
        esquemas = {"ler": {"type": "object", "properties": {"modo": {"enum": [1, 2, 3]}}}}
        chamada = "<tool_call>\n<function=ler>\n<parameter=modo>\n2\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(interpretar_chamada(chamada, esquemas), ("ler", {"modo": 2}))
        with self.assertRaises(ErroInterpretacao):
            interpretar_chamada(chamada.replace("\n2\n", "\n7\n"), esquemas)

    def test_diagnostico_sem_valor_gerado(self):
        """A mensagem de erro (que vai ao Registro) cita motivo, função e parâmetro, nunca o valor (A7).

        @return None
        @llmdoc Nome de função inventado e longo é encurtado em `TAMANHO_MAX_NOME`.
        """
        segredo = "SEGREDO-do-usuario 123"
        casos = (CHAMADA.replace("\n3\n", f"\n{segredo}\n"),
                 CHAMADA.replace("/a b", segredo).replace("\n3\n", "\nx\n"),
                 CHAMADA.replace("<parameter=linhas>\n3\n", f"<parameter=opcional>\n{segredo}\n"))
        for trecho in casos:
            with self.subTest(trecho=trecho), self.assertRaises(ErroInterpretacao) as contexto:
                interpretar_chamada(trecho, ESQUEMAS)
            mensagem = str(contexto.exception)
            self.assertNotIn("SEGREDO", mensagem)
            self.assertNotIn("'x'", mensagem)
            self.assertIn("da função 'ler'", mensagem)
        with self.assertRaises(ErroInterpretacao) as contexto:
            interpretar_chamada(CHAMADA.replace("\n3\n", f"\n{segredo}\n"), ESQUEMAS)
        self.assertEqual(str(contexto.exception), "parâmetro 'linhas' da função 'ler': valor não é integer")
        longo = "f" * 500
        with self.assertRaises(ErroInterpretacao) as contexto:
            interpretar_chamada(CHAMADA.replace("=ler", "=" + longo), ESQUEMAS)
        self.assertIn("f" * TAMANHO_MAX_NOME + "…", str(contexto.exception))
        self.assertNotIn("f" * (TAMANHO_MAX_NOME + 1), str(contexto.exception))


class TesteInterpretadorIncremental(unittest.TestCase):
    """Interpretador alimentado aos pedaços.

    @llmdoc Os IDs são aleatórios; as asserções olham tipo, nome e argumentos.
    """

    def test_texto_antes_e_duas_chamadas(self):
        """Texto sai antes; as duas chamadas viram eventos; espaços entre elas somem.

        @return None
        @llmdoc Texto depois da última chamada também é entregue, com os espaços gerados logo antes dele, porque já
                saiu texto antes das chamadas.
        """
        texto = "Vou ler <dois> arquivos.\n\n" + CHAMADA + "\n" + CHAMADA.replace("/a b", "/c") + "\n\nPronto."
        eventos = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS), texto)
        self.assertEqual([e["tipo"] for e in eventos], ["texto", "chamada", "chamada", "texto"])
        self.assertEqual(eventos[0]["delta"], "Vou ler <dois> arquivos.")
        self.assertEqual([e["argumentos"]["caminho"] for e in eventos[1:3]], ["/a b", "/c"])
        self.assertEqual(eventos[3]["delta"], "\n\nPronto.")

    def test_sem_chamada_texto_inalterado(self):
        """Sem chamada, o texto sai idêntico, inclusive espaços finais e começo parcial de tag.

        @return None
        @llmdoc O fim `<tool_c` fica retido até o fim e então sai como texto.
        """
        texto = "Resposta comum com espaço final \n e um <tool_c"
        interpretador = InterpretadorChamadas(ESQUEMAS)
        self.assertEqual(alimentar_aos_pedacos(interpretador, texto), [{"tipo": "texto", "delta": texto}])
        self.assertEqual(interpretador.diagnosticos, [])

    def test_queda_para_texto_registra_motivo(self):
        """Chamada inválida e chamada sem fechar voltam como texto, com o motivo em `diagnosticos`.

        @return None
        @llmdoc Uma chamada válida depois de uma inválida continua sendo interpretada. A chamada sem fechar volta com
                o espaço que a precedia, porque já saiu texto antes.
        """
        invalida = CHAMADA.replace("=ler", "=apagar")
        interpretador = InterpretadorChamadas(ESQUEMAS)
        eventos = alimentar_aos_pedacos(interpretador, "A " + invalida + CHAMADA + " " + CHAMADA[:30])
        self.assertEqual([e["tipo"] for e in eventos], ["texto", "chamada", "texto"])
        self.assertEqual(eventos[0]["delta"], "A " + invalida)
        self.assertEqual(eventos[2]["delta"], " " + CHAMADA[:30])
        self.assertEqual(len(interpretador.diagnosticos), 2)
        self.assertIn("função desconhecida", interpretador.diagnosticos[0])
        self.assertIn("sem </tool_call>", interpretador.diagnosticos[1])

    def test_raciocinio_aberto(self):
        """Dentro do raciocínio a tag não vira chamada e sai como `raciocinio`; depois de `</think>` vira chamada.

        @return None
        @llmdoc Passa por `interpretar_eventos`: `</think>` partido entre eventos também é reconhecido; a tag e os
                espaços em volta dela não saem.
        """
        texto = "penso em <tool_call> aqui\n</think>\n\n" + CHAMADA
        eventos = pelo_envoltorio(texto, True)
        self.assertEqual([e["tipo"] for e in eventos], ["raciocinio", "chamada"])
        self.assertEqual(eventos[0]["delta"], "penso em <tool_call> aqui")

    def test_raciocinio_separado_do_texto(self):
        """Raciocínio sem chamada, raciocínio com texto e chamada, e raciocínio cortado sem `</think>`.

        @return None
        @llmdoc Caso medido no teste real (resp-5): "...final in Portuguese.\\n</think>\\n\\nO clima..." tem de dar
                o raciocínio sem a tag e o texto sem as linhas novas iniciais. Sem `</think>` (geração cortada no
                meio do raciocínio), tudo é raciocínio e não há texto. Os espaços do meio do raciocínio ficam. Com o
                raciocínio fechado no prompt, `</think>` na resposta é texto comum.
        """
        eventos = pelo_envoltorio("Need final  in Portuguese.\n</think>\n\nO clima é bom.", True)
        self.assertEqual(eventos, [{"tipo": "raciocinio", "delta": "Need final  in Portuguese."},
                                   {"tipo": "texto", "delta": "O clima é bom."}])
        eventos = pelo_envoltorio("Vou ler.</think>Lendo agora.\n\n" + CHAMADA + "\n\nFeito.", True)
        self.assertEqual([e["tipo"] for e in eventos], ["raciocinio", "texto", "chamada", "texto"])
        self.assertEqual([e.get("delta") for e in eventos if e["tipo"] != "chamada"],
                         ["Vou ler.", "Lendo agora.", "\n\nFeito."])
        eventos = pelo_envoltorio("ainda penso </thi", True)
        self.assertEqual(eventos, [{"tipo": "raciocinio", "delta": "ainda penso </thi"}])
        eventos = pelo_envoltorio("sem raciocínio </think> aqui", False)
        self.assertEqual(eventos, [{"tipo": "texto", "delta": "sem raciocínio </think> aqui"}])

    def test_prefixo_forcado(self):
        """O prefixo já no prompt abre a chamada sem ser entregue; sem fechamento, volta junto como texto.

        @return None
        @llmdoc Prefixo com raciocínio aberto é recusado por `interpretar_eventos` no primeiro `next()`.
        """
        prefixo = "<tool_call>\n<function=ler>\n"
        eventos = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS, prefixo), CHAMADA[len(prefixo):])
        self.assertEqual([(e["tipo"], e["nome"]) for e in eventos], [("chamada", "ler")])
        eventos = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS, prefixo), "não sei")
        self.assertEqual(eventos, [{"tipo": "texto", "delta": prefixo + "não sei"}])
        self.assertEqual([(e["tipo"], e["nome"]) for e in pelo_envoltorio(CHAMADA[len(prefixo):], False, True)],
                         [("chamada", "ler")])
        with self.assertRaises(ValueError):
            pelo_envoltorio(CHAMADA[len(prefixo):], True, True)

    def test_separacao_do_texto_depois_da_chamada(self):
        """Texto depois de chamada mantém os espaços gerados antes dele só quando já saiu texto antes (A8).

        @return None
        @llmdoc Juntar os deltas dá "Vou ler.\\n\\nDepois resumo.", não "Vou ler.Depois resumo."; com a chamada
                abrindo a resposta não há o que separar e os espaços iniciais somem; espaços finais depois da
                chamada também somem.
        """
        eventos = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS), "Vou ler.\n" + CHAMADA + "\n\nDepois resumo.")
        textos = [e["delta"] for e in eventos if e["tipo"] == "texto"]
        self.assertEqual("".join(textos), "Vou ler.\n\nDepois resumo.")
        eventos = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS), CHAMADA + "\n\nDepois resumo.  \n")
        self.assertEqual([e["delta"] for e in eventos if e["tipo"] == "texto"], ["Depois resumo."])
        eventos = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS), "A " + CHAMADA + " \n")
        self.assertEqual([e["delta"] for e in eventos if e["tipo"] == "texto"], ["A"])

    def test_chamada_unica_descarta_as_demais(self):
        """Com `chamada_unica`, só a primeira chamada válida sai; as demais viram diagnóstico sem valor (A4).

        @return None
        @llmdoc Uma chamada malformada antes da primeira válida continua caindo para texto, sem gastar a vez.
        """
        segunda = CHAMADA.replace("/a b", "/SEGREDO")
        interpretador = InterpretadorChamadas(ESQUEMAS, chamada_unica=True)
        invalida = CHAMADA.replace("=ler", "=apagar")
        eventos = alimentar_aos_pedacos(interpretador, invalida + "\n" + CHAMADA + "\n" + segunda + "\n" + CHAMADA)
        self.assertEqual([e["tipo"] for e in eventos], ["texto", "chamada"])
        self.assertEqual(eventos[1]["argumentos"]["caminho"], "/a b")
        self.assertEqual(interpretador.chamadas, 1)
        self.assertEqual(len(interpretador.diagnosticos), 3)
        self.assertIn("função desconhecida", interpretador.diagnosticos[0])
        self.assertEqual(interpretador.diagnosticos[1:], ["chamada da função 'ler' descartada: o pedido aceita no "
                                                          "máximo uma chamada"] * 2)
        sem_limite = alimentar_aos_pedacos(InterpretadorChamadas(ESQUEMAS), CHAMADA + segunda)
        self.assertEqual([e["tipo"] for e in sem_limite], ["chamada", "chamada"])


class TesteValidacoesEEnvoltorio(unittest.TestCase):
    """Validações do pedido e o envoltório de eventos.

    @llmdoc O envoltório recebe um gerador falso de eventos do motor.
    """

    def test_preparar_ferramentas(self):
        """Escolha automática, obrigatória e específica; erros de forma e de nome.

        @return None
        @llmdoc O prefixo é o mesmo começo que o template escreve ao re-renderizar uma chamada.
        """
        self.assertEqual(preparar_ferramentas({}).esquemas, {})
        self.assertEqual(preparar_ferramentas({"ferramentas": FERRAMENTAS}).prefixo, "")
        self.assertEqual(preparar_ferramentas({"ferramentas": FERRAMENTAS, "escolha_ferramenta": {"tipo": "obrigatoria"}})
                         .prefixo, "<tool_call>\n")
        self.assertEqual(preparar_ferramentas({"ferramentas": FERRAMENTAS, "escolha_ferramenta": {
            "tipo": "especifica", "nome": "ler"}}).prefixo, "<tool_call>\n<function=ler>\n")
        invalidos = (
            {"escolha_ferramenta": {"tipo": "obrigatoria"}},
            {"ferramentas": FERRAMENTAS, "escolha_ferramenta": {"tipo": "especifica", "nome": "outra"}},
            {"ferramentas": FERRAMENTAS, "escolha_ferramenta": "auto"},
            {"ferramentas": []},
            {"ferramentas": [{"type": "function", "function": {"name": "a<b"}}]},
            {"ferramentas": FERRAMENTAS * 2},
            {"ferramentas": [{"type": "function", "function": {"name": "a", "parameters": "x"}}]},
        )
        for pedido in invalidos:
            with self.subTest(pedido=pedido), self.assertRaises(ValueError):
                preparar_ferramentas(pedido)

    def test_validar_historico(self):
        """Resultados associados por ID à última mensagem do assistente com chamadas.

        @return None
        @llmdoc Resultado repetido, órfão ou depois de outro turno do assistente é recusado.
        """
        chamadas = [{"id": "a", "nome": "ler", "argumentos": {}}, {"id": "b", "nome": "ler", "argumentos": {}}]
        valido = [{"papel": "user", "conteudo": "x"}, {"papel": "assistant", "conteudo": "", "chamadas": chamadas},
                  {"papel": "tool", "conteudo": "1", "id_chamada": "b"}, {"papel": "tool", "conteudo": "2", "id_chamada": "a"}]
        validar_historico(valido)
        invalidos = (
            valido + [{"papel": "tool", "conteudo": "3", "id_chamada": "a"}],
            valido[:2] + [{"papel": "assistant", "conteudo": "ok"}, {"papel": "tool", "conteudo": "1", "id_chamada": "a"}],
            [{"papel": "user", "conteudo": "x", "chamadas": chamadas}],
            [{"papel": "assistant", "conteudo": "", "chamadas": [{"id": "a", "nome": "ler", "argumentos": "{}"}]}],
            [{"papel": "assistant", "conteudo": "", "chamadas": chamadas + chamadas[:1]}],
        )
        for mensagens in invalidos:
            with self.subTest(mensagens=mensagens), self.assertRaises(ValueError):
                validar_historico(mensagens)

    def test_envoltorio_motivo_e_diagnostico(self):
        """O `fim` vira `chamada` quando houve chamada; `max_tokens` prevalece; queda deixa diagnóstico.

        @return None
        @llmdoc Sem ferramentas, os eventos passam intactos.
        """
        def motor(texto, motivo="fim_turno"):
            """Gerador falso de eventos do motor.

            @param texto texto emitido em pedaços de 5 caracteres.
            @param motivo motivo do `fim`.
            @return Iterator[dict] eventos do contrato.
            @llmdoc Auxiliar.
            """
            yield {"tipo": "inicio", "id": "r", "tokens_prompt": 1, "tokens_reaproveitados": 0}
            for i in range(0, len(texto), 5):
                yield {"tipo": "texto", "delta": texto[i:i + 5]}
            yield {"tipo": "fim", "motivo": motivo, "tokens_saida": 1, "metricas": {}}

        preparo = preparar_ferramentas({"ferramentas": FERRAMENTAS})
        eventos = list(interpretar_eventos(motor(CHAMADA), preparo, False))
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        self.assertNotIn("diagnostico_ferramentas", eventos[-1])
        eventos = list(interpretar_eventos(motor(CHAMADA + CHAMADA[:20], "max_tokens"), preparo, False))
        self.assertEqual(eventos[-1]["motivo"], "max_tokens")
        self.assertEqual(len(eventos[-1]["diagnostico_ferramentas"]), 1)
        sem = list(interpretar_eventos(motor(CHAMADA), preparar_ferramentas({}), False))
        self.assertEqual("".join(e["delta"] for e in sem if e["tipo"] == "texto"), CHAMADA)
        self.assertEqual(sem[-1]["motivo"], "fim_turno")
        unica = preparar_ferramentas({"ferramentas": FERRAMENTAS, "chamada_unica": True})
        eventos = list(interpretar_eventos(motor(CHAMADA + "\n" + CHAMADA), unica, False))
        self.assertEqual([e["tipo"] for e in eventos], ["inicio", "chamada", "fim"])
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        self.assertEqual(len(eventos[-1]["diagnostico_ferramentas"]), 1)
        self.assertFalse(preparar_ferramentas({"ferramentas": FERRAMENTAS}).chamada_unica)
        with self.assertRaises(ValueError):
            preparar_ferramentas({"ferramentas": FERRAMENTAS, "chamada_unica": "sim"})

    def test_envoltorio_fecha_o_motor(self):
        """Fechar o envoltório fecha o gerador do motor.

        @return None
        @llmdoc O motor real depende disso para concluir o protocolo com o residente.
        """
        fechado = []

        def motor():
            """Gerador falso que registra o fechamento.

            @return Iterator[dict] eventos sem fim.
            @llmdoc Auxiliar.
            """
            try:
                while True:
                    yield {"tipo": "texto", "delta": "a"}
            finally:
                fechado.append(True)

        envoltorio = interpretar_eventos(motor(), preparar_ferramentas({"ferramentas": FERRAMENTAS}), False)
        next(envoltorio)
        envoltorio.close()
        self.assertEqual(fechado, [True])


class TesteTemplateReal(unittest.TestCase):
    """Renderização do chat template real do checkpoint com ferramentas e histórico.

    @llmdoc Pulado sem `jinja2` ou sem o `tokenizer_config.json` do checkpoint.
    """

    def setUp(self):
        """Pula quando faltar jinja2 ou o checkpoint.

        @return None
        @llmdoc O `tokenizers` não é necessário: só o texto do template é conferido.
        """
        if importlib.util.find_spec("jinja2") is None:
            self.skipTest("jinja2 ausente neste Python; renderização do template real pulada")
        if not (PASTA_PESOS / "tokenizer_config.json").is_file():
            self.skipTest(f"{PASTA_PESOS}/tokenizer_config.json ausente; renderização do template real pulada")
        from napkin.server import serve_395

        self.serve = serve_395

    def test_ferramentas_historico_e_ida_e_volta(self):
        """`<tools>` no sistema, `tool_calls` re-renderizadas, `<tool_response>` e a volta pelo interpretador.

        @return None
        @llmdoc O trecho da chamada re-renderizada pelo template é interpretado de volta nos mesmos argumentos.
        """
        argumentos = {"caminho": "/a b", "linhas": 3, "opcional": None}
        pedido = {"sistema": "Seja breve.", "mensagens": [
            {"papel": "user", "conteudo": "leia"},
            {"papel": "assistant", "conteudo": "Vou ler.", "chamadas": [{"id": "c1", "nome": "ler", "argumentos": argumentos}]},
            {"papel": "tool", "conteudo": "conteúdo", "id_chamada": "c1"},
        ]}
        texto = self.serve.montar_prompt(str(PASTA_PESOS), mensagens_chatml(pedido), tools=FERRAMENTAS,
                                         enable_thinking=False)
        self.assertIn("<tools>\n" + json.dumps(FERRAMENTAS[0], ensure_ascii=False) + "\n</tools>", texto)
        self.assertIn("</IMPORTANT>\n\nSeja breve.<|im_end|>", texto)
        chamada = ("<tool_call>\n<function=ler>\n<parameter=caminho>\n/a b\n</parameter>\n<parameter=linhas>\n3\n"
                   "</parameter>\n<parameter=opcional>\nnull\n</parameter>\n</function>\n</tool_call>")
        self.assertIn("Vou ler.\n\n" + chamada + "<|im_end|>\n", texto)
        self.assertIn("<|im_start|>user\n<tool_response>\nconteúdo\n</tool_response><|im_end|>\n", texto)
        self.assertTrue(texto.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(interpretar_chamada(chamada, ESQUEMAS), ("ler", argumentos))

    def test_sem_ferramentas_e_prefixo_forcado(self):
        """Sem `tools` o sistema não lista funções; o prefixo forçado repete o começo de uma chamada re-renderizada.

        @return None
        @llmdoc O prompt forçado é o template com raciocínio desligado seguido do prefixo.
        """
        pedido = {"mensagens": [{"papel": "user", "conteudo": "oi"}]}
        sem = self.serve.montar_prompt(str(PASTA_PESOS), mensagens_chatml(pedido), enable_thinking=False)
        self.assertNotIn("<tools>", sem)
        prefixo = preparar_ferramentas({"ferramentas": FERRAMENTAS, "escolha_ferramenta": {
            "tipo": "especifica", "nome": "ler"}}).prefixo
        com_chamada = {"mensagens": pedido["mensagens"] + [
            {"papel": "assistant", "conteudo": "", "chamadas": [{"id": "c", "nome": "ler", "argumentos": {}}]},
            {"papel": "tool", "conteudo": "r", "id_chamada": "c"}]}
        renderizado = self.serve.montar_prompt(str(PASTA_PESOS), mensagens_chatml(com_chamada), tools=FERRAMENTAS,
                                               enable_thinking=False)
        self.assertIn("<|im_start|>assistant\n<think>\n\n</think>\n\n" + prefixo, renderizado)


if __name__ == "__main__":
    unittest.main()
