"""Teste do chat template real com ferramentas.

Responsabilidades:
- Com `jinja2` neste Python e o checkpoint em `/mnt/c/mk395/pesos`, renderizar o chat template real com ferramentas,
  histórico estruturado e prefixo forçado e conferir o trecho gerado (senão o teste é pulado com aviso).

@package testes
@llmdoc O interpretador de chamadas e as validações são do pacote `llm_http_server`, que tem os próprios testes. Nada
        aqui usa GPU, residente ou rede.
"""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

from llm_http_server.tools import interpretar_chamada, preparar_ferramentas
from napkin.server.motor.real import mensagens_chatml

PASTA_PESOS = Path("/mnt/c/mk395/pesos")
ESQUEMA = {"type": "object", "properties": {
    "caminho": {"type": "string"}, "linhas": {"type": "integer"}, "opcional": {"type": ["integer", "null"]},
    "misto": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}}
FERRAMENTAS = [{"type": "function", "function": {"name": "ler", "description": "Lê", "parameters": ESQUEMA}}]
ESQUEMAS = {"ler": ESQUEMA}
CHAMADA = "<tool_call>\n<function=ler>\n<parameter=caminho>\n/a b\n</parameter>\n<parameter=linhas>\n3\n</parameter>\n</function>\n</tool_call>"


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
            self.skipTest("jinja2 missing in this Python; real template rendering skipped")
        if not (PASTA_PESOS / "tokenizer_config.json").is_file():
            self.skipTest(f"{PASTA_PESOS}/tokenizer_config.json missing; real template rendering skipped")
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
