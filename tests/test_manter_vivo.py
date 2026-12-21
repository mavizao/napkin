"""Testes em CPU do comentário SSE que mantém viva a conexão durante o silêncio antes do primeiro token.

Responsabilidades:
- Conferir `intercalar_manter_vivo` isolado: comentário só nos silêncios, blocos na ordem, fechamento do fluxo da rota
  na thread que o itera (também quando o consumidor fecha no meio), exceção do fluxo relançada, exceção do fechamento
  depois da desconexão no stderr com o traceback e nenhuma thread quando o fluxo é fechado antes de começar.
- Conferir pelo servidor real, com um motor que demora antes do primeiro texto, que `/v1/chat/completions`,
  `/v1/completions` e `/v1/messages` em fluxo mandam o comentário `: keep-alive` e terminam normalmente.

@package testes.test_manter_vivo
@llmdoc Intervalo reduzido para centésimos de segundo (INTERVALO_MANTER_VIVO_S trocado no módulo durante o teste);
        nada de GPU, residente nem HTTP de produção.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from napkin.server.metricas.registro import Registro
from napkin.server.motor.simulado import MotorSimulado
from napkin.server.nucleo import manter_vivo
from napkin.server.nucleo.manter_vivo import COMENTARIO_MANTER_VIVO, intercalar_manter_vivo
from napkin.server.nucleo.rotas import Rotas
from napkin.server.nucleo.servidor import criar_servidor
from napkin.server.tradutores import anthropic as tradutor_anthropic
from napkin.server.tradutores import openai as tradutor_openai

INTERVALO_TESTE_S = 0.05
"""Intervalo do comentário nos testes."""

ESPERA_PRIMEIRO_TEXTO_S = 0.4
"""Silêncio do motor lento entre o `inicio` e o resto da geração: oito intervalos de teste."""


class MotorLento(MotorSimulado):
    """Motor simulado que fica calado depois do `inicio`, como o prefill longo do perfil de 1M.

    @llmdoc Só acrescenta a espera; o resto é o motor simulado sem escala de tempo.
    """

    def __init__(self) -> None:
        """Cria o simulado sem atrasos próprios.

        @return None
        @llmdoc A única espera é a de `gerar`.
        """
        super().__init__(escala_tempo=0.0)

    def gerar(self, pedido: dict):
        """Emite o `inicio`, espera ESPERA_PRIMEIRO_TEXTO_S e segue a geração simulada.

        @param pedido pedido do contrato.
        @return Iterator[dict] eventos do simulado.
        @llmdoc A espera fica entre o `inicio` e a primeira fase, o trecho que o tradutor OpenAI não traduz em bloco.
        """
        eventos = super().gerar(pedido)
        yield next(eventos)
        time.sleep(ESPERA_PRIMEIRO_TEXTO_S)
        yield from eventos


class TestesIntercalar(unittest.TestCase):
    """`intercalar_manter_vivo` sem servidor."""

    def test_comentario_so_no_silencio_e_blocos_na_ordem(self) -> None:
        """Blocos imediatos passam sem comentário; um silêncio longo ganha comentários entre eles.

        @return None
        @llmdoc O número de comentários depende do relógio; o teste só exige pelo menos um e a ordem dos blocos.
        """
        def fluxo():
            """Um bloco, um silêncio longo e os dois últimos blocos.

            @return Iterator[str] blocos SSE.
            @llmdoc Auxiliar do teste.
            """
            yield "data: 1\n\n"
            time.sleep(ESPERA_PRIMEIRO_TEXTO_S)
            yield "data: 2\n\n"
            yield "data: [DONE]\n\n"

        saida = list(intercalar_manter_vivo(fluxo(), INTERVALO_TESTE_S))
        self.assertEqual([b for b in saida if b != COMENTARIO_MANTER_VIVO],
                         ["data: 1\n\n", "data: 2\n\n", "data: [DONE]\n\n"])
        self.assertGreaterEqual(saida.count(COMENTARIO_MANTER_VIVO), 1)
        self.assertEqual(saida[0], "data: 1\n\n")
        self.assertEqual(saida[-2:], ["data: 2\n\n", "data: [DONE]\n\n"])

    def test_fechamento_no_meio_fecha_o_fluxo_na_thread_que_o_itera(self) -> None:
        """Fechar no meio (cliente desconectado) fecha o fluxo da rota na thread dele, antes de o fechamento voltar.

        @return None
        @llmdoc Sem isso, o gerador do motor seria fechado por outra thread enquanto executa (ValueError do Python).
        """
        fechado_em: list[str] = []

        def fluxo():
            """Fluxo que anota em qual thread foi fechado.

            @return Iterator[str] blocos SSE.
            @llmdoc Auxiliar do teste.
            """
            try:
                yield "data: 1\n\n"
                time.sleep(ESPERA_PRIMEIRO_TEXTO_S)
                yield "data: 2\n\n"
                yield "data: 3\n\n"
            finally:
                fechado_em.append(threading.current_thread().name)

        gerador = intercalar_manter_vivo(fluxo(), INTERVALO_TESTE_S)
        self.assertEqual(next(gerador), "data: 1\n\n")
        self.assertEqual(next(gerador), COMENTARIO_MANTER_VIVO)
        gerador.close()
        self.assertEqual(fechado_em, ["manter-vivo-sse"])

    def test_excecao_ao_fechar_depois_da_desconexao_vai_ao_stderr(self) -> None:
        """A exceção do fechamento do fluxo depois de o núcleo fechar o gerador sai no stderr com o traceback.

        @return None
        @llmdoc É o caminho da desconexão: ninguém mais lê a fila, e sem o registro a falha (por exemplo do Registro ou
                da fila do núcleo, no `GeneratorExit` da geração) sumiria.
        """
        def fluxo():
            """Fluxo cujo fechamento levanta uma exceção.

            @return Iterator[str] blocos SSE.
            @throws RuntimeError no fechamento.
            @llmdoc Auxiliar do teste.
            """
            try:
                yield "data: 1\n\n"
                time.sleep(ESPERA_PRIMEIRO_TEXTO_S)
                yield "data: 2\n\n"
            finally:
                raise RuntimeError("failure while closing")

        saida = io.StringIO()
        gerador = intercalar_manter_vivo(fluxo(), INTERVALO_TESTE_S)
        self.assertEqual(next(gerador), "data: 1\n\n")
        self.assertEqual(next(gerador), COMENTARIO_MANTER_VIVO)
        with contextlib.redirect_stderr(saida):
            gerador.close()
        texto = saida.getvalue()
        self.assertIn("manter_vivo: exception while stopping the route stream after the client disconnected", texto)
        self.assertIn("Traceback", texto)
        self.assertIn("RuntimeError: failure while closing", texto)

    def test_excecao_do_fluxo_e_relancada(self) -> None:
        """A exceção do fluxo da rota chega ao núcleo como saiu, depois dos blocos anteriores.

        @return None
        @llmdoc O núcleo a transforma no bloco de erro do fluxo, como sem esta camada.
        """
        def fluxo():
            """Um bloco e uma exceção.

            @return Iterator[str] blocos SSE.
            @throws RuntimeError sempre, depois do primeiro bloco.
            @llmdoc Auxiliar do teste.
            """
            yield "data: 1\n\n"
            raise RuntimeError("broke")

        gerador = intercalar_manter_vivo(fluxo(), INTERVALO_TESTE_S)
        self.assertEqual(next(gerador), "data: 1\n\n")
        with self.assertRaisesRegex(RuntimeError, "broke"):
            next(gerador)

    def test_fechado_antes_de_comecar_nao_cria_thread(self) -> None:
        """O fluxo fechado antes do primeiro `next()` não sobe thread nem itera a rota.

        @return None
        @llmdoc É o caso do núcleo que falha ao escrever os cabeçalhos e fecha o fluxo no `finally`.
        """
        iterado: list[bool] = []

        def fluxo():
            """Fluxo que anota se chegou a ser iterado.

            @return Iterator[str] blocos SSE.
            @llmdoc Auxiliar do teste.
            """
            iterado.append(True)
            yield "data: 1\n\n"

        antes = threading.active_count()
        intercalar_manter_vivo(fluxo(), INTERVALO_TESTE_S).close()
        self.assertEqual((iterado, threading.active_count()), ([], antes))

    def test_intervalo_nao_positivo_recusado(self) -> None:
        """Intervalo zero ou negativo é recusado, sem laço sem espera.

        @return None
        @llmdoc Erro explícito no primeiro `next()`.
        """
        with self.assertRaises(ValueError):
            next(intercalar_manter_vivo(iter(["data: 1\n\n"]), 0))


class TestesPeloServidor(unittest.TestCase):
    """Os tradutores em fluxo mandam o comentário durante o silêncio do motor."""

    def setUp(self) -> None:
        """Sobe o núcleo com o motor lento e os dois tradutores, com o intervalo de teste.

        @return None
        @llmdoc O intervalo é trocado no módulo `manter_vivo`, lido a cada chamada pelos tradutores.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.addCleanup(self._pasta.cleanup)
        registro = Registro(os.path.join(self._pasta.name, "m.sqlite"), gravacao_automatica=False)
        self.addCleanup(registro.fechar)
        rotas = Rotas()
        tradutor_openai.registrar_rotas(rotas)
        tradutor_anthropic.registrar_rotas(rotas)
        self.servidor = criar_servidor("127.0.0.1", 0, MotorLento(), registro, rotas, silencioso=True)
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()
        self.addCleanup(self.servidor.server_close)
        self.addCleanup(self.servidor.shutdown)
        troca = mock.patch.object(manter_vivo, "INTERVALO_MANTER_VIVO_S", INTERVALO_TESTE_S)
        troca.start()
        self.addCleanup(troca.stop)

    def postar_fluxo(self, caminho: str, corpo: dict) -> str:
        """POST em fluxo e devolve o corpo SSE inteiro.

        @param caminho rota. @param corpo JSON do pedido.
        @return str corpo SSE até o servidor fechar a conexão.
        @llmdoc Confere status 200 e o tipo `text/event-stream`.
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.servidor.server_address[1], timeout=10)
        conexao.request("POST", caminho, body=json.dumps(corpo), headers={"Content-Type": "application/json"})
        resposta = conexao.getresponse()
        dados = resposta.read().decode("utf-8")
        conexao.close()
        self.assertEqual(resposta.status, 200, dados)
        self.assertTrue(resposta.getheader("Content-Type").startswith("text/event-stream"))
        return dados

    def test_chat_completions_em_fluxo(self) -> None:
        """Chat Completions: comentário antes do primeiro texto e fluxo terminado em `[DONE]`.

        @return None
        @llmdoc O comentário vem depois do chunk do papel (enviado na hora) e antes do conteúdo.
        """
        corpo = self.postar_fluxo("/v1/chat/completions", {"model": "x", "stream": True, "max_tokens": 8,
                                                             "messages": [{"role": "user", "content": "Oi"}]})
        self.assertIn(COMENTARIO_MANTER_VIVO, corpo)
        self.assertTrue(corpo.endswith("data: [DONE]\n\n"))
        self.assertLess(corpo.index("\"role\": \"assistant\""), corpo.index(COMENTARIO_MANTER_VIVO))

    def test_completions_legado_em_fluxo(self) -> None:
        """Completions legado: o mesmo comentário e o mesmo fim.

        @return None
        @llmdoc Mesma camada do chat.
        """
        corpo = self.postar_fluxo("/v1/completions", {"model": "x", "stream": True, "max_tokens": 8, "prompt": "Oi"})
        self.assertIn(COMENTARIO_MANTER_VIVO, corpo)
        self.assertTrue(corpo.endswith("data: [DONE]\n\n"))

    def test_messages_em_fluxo(self) -> None:
        """Anthropic: comentário no silêncio e fluxo terminado em `message_stop`.

        @return None
        @llmdoc O `ping` do protocolo continua; o comentário cobre o silêncio entre eventos do motor.
        """
        corpo = self.postar_fluxo("/v1/messages", {"model": "x", "stream": True, "max_tokens": 8,
                                                   "messages": [{"role": "user", "content": "Oi"}]})
        self.assertIn(COMENTARIO_MANTER_VIVO, corpo)
        self.assertIn("event: message_stop", corpo)


if __name__ == "__main__":
    unittest.main()
