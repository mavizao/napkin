"""Testes da admissão e do fechamento cooperativo do servidor mk395 com SSE de acompanhamento aberto.

Responsabilidades:
- Subir o núcleo real numa porta livre, com o motor simulado, o Registro real num SQLite temporário, o tradutor
  OpenAI (o caminho do `/chat`) e a admissão instalada como na composição de produção (`instalar_admissao`).
- Conferir que o SSE de `/api/metricas` aberto não impede o fechamento, que ele recebe o `fim` e termina logo (sem
  esperar o intervalo entre eventos), que a entrada fecha com 503 e que o servidor para em seguida.
- Conferir que uma geração em curso continua recusando o fechamento, sem chamar as conferências da composição, e
  que a geração termina inteira; e que a recusa das conferências não fecha a entrada.
- Conferir a janela antes da inscrição (`/api/metricas` admitido e ainda não inscrito recusa), a igualdade estrita
  das contagens, as conferências sob a trava que barra `entrar`, a exceção das conferências com a entrada aberta e,
  no registro sozinho, o fluxo que não termina no prazo.
- Conferir, na admissão sozinha, que `encerrar_e_parar` só para o servidor depois de os fluxos saírem (ou do prazo),
  e que não para sem fechamento aprovado nem com prazo inválido.

Rodar: `python3 -m pytest -q -p no:cacheprovider testes/test_admissao.py` na raiz da worktree.

@package testes.test_admissao
@llmdoc As conferências da composição (motor ocioso e saída do residente, em `aplicacao_HTTP.py`) entram aqui como
        uma função falsa que registra a chamada; o resto é o código de produção do núcleo.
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

from napkin.server.metricas.registro import Registro
from napkin.server.motor.simulado import MotorSimulado
from napkin.server.nucleo.admissao import (BLOCO_FIM_ACOMPANHAMENTO, Admissao, FluxosAcompanhamento,
                                            instalar_admissao)
from napkin.server.nucleo.rotas import Rotas
from napkin.server.nucleo.servidor import criar_servidor
from napkin.server.tradutores import openai

INTERVALO_METRICAS_S = 5.0
"""Intervalo longo de propósito: o `fim` tem de chegar muito antes dele, pela espera no sinal do fechamento."""


class TesteFechamentoComAcompanhamento(unittest.TestCase):
    """Fechamento cooperativo pela admissão do núcleo, com SSE de acompanhamento e geração.

    @llmdoc Um servidor por teste; `tearDown` derruba o que o teste não derrubou.
    """

    def setUp(self) -> None:
        """Sobe o núcleo com admissão ativa, motor simulado de geração lenta e o tradutor OpenAI.

        @return None
        @llmdoc A geração tem resposta fixa de 60 tokens a 40 tok/s (cerca de 1,5 s), tempo para pedir o fechamento
                no meio dela.
        """
        self.pasta = tempfile.TemporaryDirectory()
        self.registro = Registro(os.path.join(self.pasta.name, "metricas.sqlite"), gravacao_automatica=False)
        rotas = Rotas()
        openai.registrar_rotas(rotas)
        motor = MotorSimulado(taxa_decode=40.0, variacao_decode=0.0, resposta_fixa="abc" * 60)
        self.servidor = criar_servidor("127.0.0.1", 0, motor, self.registro, rotas,
                                       intervalo_metricas_s=INTERVALO_METRICAS_S, silencioso=True)
        self.admissao = instalar_admissao(self.servidor)
        self.admissao.ativar()
        self.porta = self.servidor.server_address[1]
        self.servindo = threading.Thread(target=self.servidor.serve_forever, daemon=True)
        self.servindo.start()
        self.conferencias: list[float] = []

    def tearDown(self) -> None:
        """Termina os acompanhamentos, derruba o servidor, fecha o Registro e apaga a pasta, e só então confere.

        @return None
        @throws AssertionError Se algum acompanhamento não terminou no prazo (depois de toda a limpeza).
        @llmdoc Os acompanhamentos saem antes do Registro fechar, para nenhum fluxo ler o Registro já fechado;
                `encerrar` e `shutdown` valem também depois de o teste já tê-los chamado. A asserção fica no fim
                para uma falha não deixar servidor, socket e SQLite abertos para os testes seguintes.
        """
        try:
            resultado = self.servidor.acompanhamentos.encerrar(5.0)
        finally:
            self.servidor.shutdown()
            self.servidor.server_close()
            self.registro.fechar()
            self.pasta.cleanup()
        self.assertEqual(resultado["sem_fim_no_prazo"], 0)

    def conferir_composicao(self) -> tuple:
        """Faz o papel das conferências de `aplicacao_HTTP.py` e aprova.

        @return `(None, "prova")`.
        @llmdoc Guarda o instante de cada chamada, para o teste saber se a admissão chegou a conferir.
        """
        self.conferencias.append(time.monotonic())
        return None, "prova"

    def abrir_metricas(self) -> tuple:
        """Abre o SSE de `/api/metricas` e lê o primeiro evento.

        @return Tupla (conexão, resposta, primeiro evento decodificado).
        @llmdoc Depois do primeiro evento o gerador está inscrito como acompanhamento.
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        conexao.request("GET", "/api/metricas")
        resposta = conexao.getresponse()
        return conexao, resposta, self.ler_primeiro_evento(resposta)

    def ler_primeiro_evento(self, resposta) -> dict:
        """Lê o SSE até a primeira linha `data:` e a decodifica.

        @param resposta Resposta HTTP já com os cabeçalhos lidos.
        @return Primeiro evento decodificado.
        @throws AssertionError Com status diferente de 200 ou fluxo terminado antes do primeiro evento.
        @llmdoc O EOF (`readline` vazio) reprova na hora, em vez de deixar o laço girando.
        """
        self.assertEqual(resposta.status, 200)
        while True:
            linha = resposta.readline()
            if not linha:
                self.fail("the SSE ended before the first event")
            texto = linha.decode()
            if texto.startswith("data: "):
                return json.loads(texto[6:])

    def esperar_acompanhamentos(self, quantos: int) -> None:
        """Espera a contagem de acompanhamentos inscritos chegar ao valor pedido.

        @param quantos Contagem esperada.
        @return None
        @throws AssertionError Se não chegar em 5 s.
        @llmdoc A inscrição acontece no gerador, um instante depois de o primeiro bloco sair.
        """
        limite = time.monotonic() + 5.0
        while self.servidor.acompanhamentos.abertos() != quantos:
            self.assertLess(time.monotonic(), limite, f"subscribers did not reach {quantos}")
            time.sleep(0.01)

    def test_sse_aberto_nao_impede_fechamento(self) -> None:
        """Com o painel aberto, o fechamento é admitido, o SSE termina e o servidor para.

        @return None
        @llmdoc Confere as contagens antes, a aprovação com a conferência chamada, o 503 de uma entrada nova, a espera
                curta pelo fim do acompanhamento e a saída do `serve_forever`.
        """
        conexao, resposta, _ = self.abrir_metricas()
        self.esperar_acompanhamentos(1)
        self.assertEqual(self.admissao.estado(),
                         {"ativas": 1, "acompanhamentos": 1, "aberta": True, "fechando": False})
        motivo, prova = self.admissao.fechar(self.conferir_composicao)
        self.assertEqual((motivo, prova), (None, "prova"))
        self.assertEqual(len(self.conferencias), 1)
        nova = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        nova.request("GET", "/api/estado")
        recusa = nova.getresponse()
        self.assertEqual((recusa.status, json.loads(recusa.read())), (503, {"error": "admission closed"}))
        nova.close()
        abertos_na_parada: list[int] = []

        def parar() -> None:
            """Anota os acompanhamentos ainda inscritos no instante da parada e para o servidor.

            @return None
            @llmdoc Zero prova que a parada veio depois de o fluxo ter recebido o `fim` e saído.
            """
            abertos_na_parada.append(self.servidor.acompanhamentos.abertos())
            self.servidor.shutdown()

        inicio = time.monotonic()
        resultado = self.admissao.encerrar_e_parar(parar)
        self.assertEqual((resultado["sinalizados"], resultado["sem_fim_no_prazo"]), (1, 0))
        self.assertLess(resultado["espera_ms"], 1000.0)
        self.assertEqual(abertos_na_parada, [0])
        self.servindo.join(5)
        self.assertFalse(self.servindo.is_alive())
        self.assertLess(time.monotonic() - inicio, 2.0)
        self.assertEqual(self.admissao.estado()["ativas"], 0)
        resposta.read()
        conexao.close()

    def test_sse_recebe_fim(self) -> None:
        """O fluxo de acompanhamento recebe o bloco `fim` como último bloco e a conexão termina.

        @return None
        @llmdoc A leitura até o EOF prova que o servidor fechou o fluxo, sem o cliente desconectar.
        """
        conexao, resposta, primeiro = self.abrir_metricas()
        self.assertIn("state", primeiro)
        self.esperar_acompanhamentos(1)
        self.assertEqual(self.admissao.fechar(self.conferir_composicao), (None, "prova"))
        self.admissao.encerrar_e_parar(self.servidor.shutdown)
        resto = resposta.read().decode()
        conexao.close()
        self.assertTrue(resto.endswith(BLOCO_FIM_ACOMPANHAMENTO), resto)
        self.assertEqual(json.loads(BLOCO_FIM_ACOMPANHAMENTO.split("data: ", 1)[1]), {"reason": "server shutting down"})
        self.assertEqual(self.servidor.acompanhamentos.abertos(), 0)

    def test_geracao_em_curso_continua_recusando(self) -> None:
        """Geração do chat em curso recusa o fechamento, mesmo com o painel aberto, e termina inteira.

        @return None
        @llmdoc A conferência da composição não é chamada na recusa; depois da geração, o mesmo fechamento é admitido.
        """
        conexao_painel, resposta_painel, _ = self.abrir_metricas()
        self.esperar_acompanhamentos(1)
        geracao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=30)
        pedido = {"model": "Qwen3.8-Flash-Next", "stream": True, "max_tokens": 200,
                  "messages": [{"role": "user", "content": "Olá"}]}
        geracao.request("POST", "/v1/chat/completions", body=json.dumps(pedido),
                        headers={"Content-Type": "application/json"})
        resposta_geracao = geracao.getresponse()
        self.assertEqual(resposta_geracao.status, 200)
        self.assertTrue(resposta_geracao.readline().decode().startswith("data: "))
        motivo, prova = self.admissao.fechar(self.conferir_composicao)
        self.assertIsNone(prova)
        self.assertEqual(motivo, "there is an active request besides the SSE follow stream (admitted 2, follow streams 1)")
        self.assertEqual(self.conferencias, [])
        self.assertFalse(self.admissao.estado()["fechando"])
        resto = resposta_geracao.read().decode()
        geracao.close()
        self.assertTrue(resto.rstrip().endswith("data: [DONE]"), resto[-200:])
        limite = time.monotonic() + 5.0
        while self.admissao.estado()["ativas"] != 1:
            self.assertLess(time.monotonic(), limite, "the generation did not leave admission")
            time.sleep(0.01)
        self.assertEqual(self.admissao.fechar(self.conferir_composicao), (None, "prova"))
        self.admissao.encerrar_e_parar(self.servidor.shutdown)
        resposta_painel.read()
        conexao_painel.close()

    def test_recusa_da_composicao_nao_fecha_a_entrada(self) -> None:
        """Quando a conferência da composição recusa, a entrada continua aberta e o SSE continua inscrito.

        @return None
        @llmdoc Caso do motor ainda não ocioso ou do residente ainda vivo: nada muda na barreira.
        """
        conexao, resposta, _ = self.abrir_metricas()
        self.esperar_acompanhamentos(1)
        motivo, prova = self.admissao.fechar(lambda: ("engine is not idle under the strict contract", None))
        self.assertEqual((motivo, prova), ("engine is not idle under the strict contract", None))
        self.assertEqual(self.admissao.estado(),
                         {"ativas": 1, "acompanhamentos": 1, "aberta": True, "fechando": False})
        self.assertFalse(self.servidor.acompanhamentos.sinal_fim.is_set())
        conexao.close()

    def test_metricas_admitida_antes_da_inscricao_recusa(self) -> None:
        """Um `/api/metricas` admitido que ainda não deu o primeiro `next()` conta como trabalho e recusa.

        @return None
        @llmdoc Uma subclasse do manipulador admitido segura `_escrever_sse` antes de iterar o gerador: a requisição
                já entrou na admissão e o gerador ainda não se inscreveu (admitidas 1, acompanhamento 0). Solto o
                fluxo e inscrito o gerador, o mesmo fechamento é aprovado.
        """
        chegou = threading.Event()
        liberar = threading.Event()
        self.addCleanup(liberar.set)
        admitido = self.servidor.RequestHandlerClass

        class ManipuladorRetido(admitido):
            """Segura a escrita do SSE até o teste liberar.

            @llmdoc Só para este teste; a admissão continua sendo a do `_despachar` herdado.
            """

            def _escrever_sse(self, *argumentos) -> None:
                """Avisa a chegada, espera a liberação e escreve o SSE como o núcleo.

                @param argumentos Argumentos do `_escrever_sse` do núcleo.
                @return None
                @llmdoc A espera acontece antes do primeiro `next()` do gerador da rota.
                """
                chegou.set()
                liberar.wait(10)
                super()._escrever_sse(*argumentos)

        self.servidor.RequestHandlerClass = ManipuladorRetido
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        self.addCleanup(conexao.close)
        conexao.request("GET", "/api/metricas")
        self.assertTrue(chegou.wait(5), "/api/metricas did not reach the SSE write")
        self.assertEqual(self.admissao.estado(),
                         {"ativas": 1, "acompanhamentos": 0, "aberta": True, "fechando": False})
        motivo, prova = self.admissao.fechar(self.conferir_composicao)
        self.assertEqual((motivo, prova),
                         ("there is an active request besides the SSE follow stream (admitted 1, follow streams 0)", None))
        self.assertEqual(self.conferencias, [])
        liberar.set()
        self.ler_primeiro_evento(conexao.getresponse())
        self.esperar_acompanhamentos(1)
        self.assertEqual(self.admissao.fechar(self.conferir_composicao), (None, "prova"))

    def test_inscrito_sem_requisicao_nao_mascara_trabalho(self) -> None:
        """Contagem deslocada (um inscrito sem requisição e uma requisição sem inscrição) recusa o fechamento.

        @return None
        @llmdoc A inscrição avulsa, feita na thread do teste, imita uma regressão que tire a inscrição da janela
                admitida. Como admissão e inscrição são casadas pela thread, ela não compensa a geração admitida e
                a mensagem mostra zero acompanhamento entre as admitidas.
        """
        geracao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=30)
        self.addCleanup(geracao.close)
        pedido = {"model": "Qwen3.8-Flash-Next", "stream": True, "max_tokens": 200,
                  "messages": [{"role": "user", "content": "Olá"}]}
        geracao.request("POST", "/v1/chat/completions", body=json.dumps(pedido),
                        headers={"Content-Type": "application/json"})
        resposta = geracao.getresponse()
        self.assertEqual(resposta.status, 200)
        self.assertTrue(resposta.readline().decode().startswith("data: "))
        with self.servidor.acompanhamentos.inscrever():
            self.assertEqual(self.admissao.estado()["acompanhamentos"], 1)
            motivo, prova = self.admissao.fechar(self.conferir_composicao)
        self.assertEqual((motivo, prova),
                         ("there is an active request besides the SSE follow stream (admitted 1, follow streams 0)", None))
        self.assertEqual(self.conferencias, [])
        resposta.read()

    def test_conferencias_rodam_sob_a_trava_que_barra_a_entrada(self) -> None:
        """As conferências da composição rodam com a trava da admissão presa, e uma entrada nova espera por ela.

        @return None
        @llmdoc A conferência falsa confere `trava.locked()` e dispara um GET numa thread; o GET não pode ser
                respondido durante a conferência (sem a trava ele responderia 200 em milissegundos) e, quando
                responde, é o 503 da entrada já fechada, depois de o `fechar` voltar.
        """
        observado: dict = {}

        def pedir_estado() -> None:
            """Faz um GET de `/api/estado` e guarda status, corpo e instante da resposta.

            @return None
            @llmdoc Roda numa thread própria, disparada de dentro da conferência.
            """
            conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
            conexao.request("GET", "/api/estado")
            resposta = conexao.getresponse()
            observado["status"] = resposta.status
            observado["corpo"] = json.loads(resposta.read())
            observado["respondido_em"] = time.monotonic()
            conexao.close()

        tentativa = threading.Thread(target=pedir_estado, daemon=True)

        def conferir() -> tuple:
            """Confere a trava presa, dispara a entrada concorrente e espera meio segundo.

            @return `(None, "prova")`.
            @llmdoc O meio segundo é folga para o GET chegar ao `entrar` e ficar preso na trava.
            """
            observado["trava_presa"] = self.admissao.trava.locked()
            tentativa.start()
            time.sleep(0.5)
            observado["respondido_na_conferencia"] = "status" in observado
            return None, "prova"

        self.assertEqual(self.admissao.fechar(conferir), (None, "prova"))
        devolvido_em = time.monotonic()
        tentativa.join(10)
        self.assertFalse(tentativa.is_alive())
        self.assertTrue(observado["trava_presa"])
        self.assertFalse(observado["respondido_na_conferencia"])
        self.assertEqual((observado["status"], observado["corpo"]), (503, {"error": "admission closed"}))
        self.assertGreaterEqual(observado["respondido_em"], devolvido_em)

    def test_excecao_na_conferencia_nao_fecha_a_entrada(self) -> None:
        """Exceção das conferências sobe ao chamador e deixa a entrada aberta e o sinal de fim desligado.

        @return None
        @llmdoc Caso do `conferir_fechamento` com estado fora do contrato (KeyError ou ValueError): o controle do
                pipe engole a exceção, então a admissão tem de continuar servindo.
        """
        def conferir() -> tuple:
            """Levanta como uma conferência com estado fora do contrato.

            @return Nunca retorna.
            @throws KeyError Sempre.
            @llmdoc Imita `estado['motor_real']` ausente.
            """
            raise KeyError("motor_real")

        with self.assertRaises(KeyError):
            self.admissao.fechar(conferir)
        self.assertEqual(self.admissao.estado(),
                         {"ativas": 0, "acompanhamentos": 0, "aberta": True, "fechando": False})
        self.assertFalse(self.servidor.acompanhamentos.sinal_fim.is_set())
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        self.addCleanup(conexao.close)
        conexao.request("GET", "/api/estado")
        self.assertEqual(conexao.getresponse().status, 200)


class TesteFluxosAcompanhamento(unittest.TestCase):
    """O registro dos fluxos de acompanhamento sozinho, sem servidor.

    @llmdoc Cobre o caminho do fluxo que não termina no prazo, que no servidor exige um cliente que não lê.
    """

    def test_fluxo_sem_fim_no_prazo_e_contado_e_avisado(self) -> None:
        """Um inscrito que não sai é contado em `sem_fim_no_prazo` e avisado no stderr, depois do prazo.

        @return None
        @llmdoc O inscrito preso imita o fluxo travado na escrita; o sinal de fim fica disparado.
        """
        fluxos = FluxosAcompanhamento()
        erros = io.StringIO()
        with fluxos.inscrever() as sinal_fim, contextlib.redirect_stderr(erros):
            resultado = fluxos.encerrar(0.2)
            self.assertTrue(sinal_fim.is_set())
        self.assertEqual((resultado["sinalizados"], resultado["sem_fim_no_prazo"]), (1, 1))
        self.assertGreaterEqual(resultado["espera_ms"], 200.0)
        self.assertIn("1 SSE follow stream(s) did not end within 0.2 s", erros.getvalue())
        self.assertEqual(fluxos.abertos(), 0)

    def test_prazo_invalido_falha(self) -> None:
        """Prazo zero ou negativo levanta ValueError sem disparar o sinal.

        @return None
        @llmdoc Falha explícita em vez de espera nula silenciosa.
        """
        fluxos = FluxosAcompanhamento()
        for prazo in (0, -1.0):
            with self.assertRaises(ValueError):
                fluxos.encerrar(prazo)
        self.assertFalse(fluxos.sinal_fim.is_set())


class TesteEncerrarEParar(unittest.TestCase):
    """A ordem do fim dos acompanhamentos e da parada do servidor, na admissão sozinha.

    @llmdoc A parada é uma função falsa que anota quantos fluxos ainda estavam inscritos quando foi chamada.
    """

    def setUp(self) -> None:
        """Cria a admissão aberta sobre um registro de fluxos sem servidor.

        @return None
        @llmdoc `paradas` guarda, por chamada da parada, os inscritos naquele instante.
        """
        self.fluxos = FluxosAcompanhamento()
        self.admissao = Admissao(self.fluxos)
        self.admissao.ativar()
        self.paradas: list[int] = []

    def parar(self) -> None:
        """Faz o papel do `shutdown` do servidor e anota os inscritos no instante da chamada.

        @return None
        @llmdoc Sem efeito além da anotação.
        """
        self.paradas.append(self.fluxos.abertos())

    def test_sem_fechamento_aprovado_falha_sem_parar(self) -> None:
        """Sem `fechar` aprovado, levanta RuntimeError antes de sinalizar e de parar.

        @return None
        @llmdoc Impede parar o servidor com a entrada ainda aberta.
        """
        with self.assertRaises(RuntimeError):
            self.admissao.encerrar_e_parar(self.parar)
        self.assertEqual(self.paradas, [])
        self.assertFalse(self.fluxos.sinal_fim.is_set())

    def test_prazo_invalido_falha_sem_parar(self) -> None:
        """Prazo não positivo levanta ValueError antes de sinalizar e de parar.

        @return None
        @llmdoc O servidor não para com os fluxos sem o `fim`.
        """
        self.assertEqual(self.admissao.fechar(lambda: (None, "prova")), (None, "prova"))
        with self.assertRaises(ValueError):
            self.admissao.encerrar_e_parar(self.parar, 0)
        self.assertEqual(self.paradas, [])
        self.assertFalse(self.fluxos.sinal_fim.is_set())

    def test_fluxo_que_sai_antes_da_parada(self) -> None:
        """O fluxo que obedece ao sinal sai antes de a parada ser chamada, uma vez só.

        @return None
        @llmdoc Uma thread inscrita espera o sinal e sai; a parada vê zero inscritos. Parar antes de encerrar veria 1.
        """
        inscrito = threading.Event()

        def fluxo() -> None:
            """Inscreve-se e sai quando o sinal de fim dispara.

            @return None
            @llmdoc Imita o gerador SSE de `/api/metricas`.
            """
            with self.fluxos.inscrever() as sinal_fim:
                inscrito.set()
                sinal_fim.wait(5.0)

        linha = threading.Thread(target=fluxo, daemon=True)
        linha.start()
        self.assertTrue(inscrito.wait(5.0))
        self.assertEqual(self.admissao.fechar(lambda: (None, "prova")), (None, "prova"))
        resultado = self.admissao.encerrar_e_parar(self.parar, 5.0)
        linha.join(5.0)
        self.assertEqual((resultado["sinalizados"], resultado["sem_fim_no_prazo"]), (1, 0))
        self.assertEqual(self.paradas, [0])

    def test_fluxo_preso_nao_impede_a_parada(self) -> None:
        """Um fluxo que não sai no prazo é contado e a parada acontece mesmo assim, depois do prazo.

        @return None
        @llmdoc O caminho `sem_fim_no_prazo > 0` de quem fecha: a parada vê o inscrito que sobrou.
        """
        self.assertEqual(self.admissao.fechar(lambda: (None, "prova")), (None, "prova"))
        erros = io.StringIO()
        with self.fluxos.inscrever(), contextlib.redirect_stderr(erros):
            resultado = self.admissao.encerrar_e_parar(self.parar, 0.2)
        self.assertEqual((resultado["sinalizados"], resultado["sem_fim_no_prazo"]), (1, 1))
        self.assertGreaterEqual(resultado["espera_ms"], 200.0)
        self.assertEqual(self.paradas, [1])
        self.assertIn("1 SSE follow stream(s) did not end within 0.2 s", erros.getvalue())


if __name__ == "__main__":
    unittest.main()
