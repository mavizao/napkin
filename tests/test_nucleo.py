"""Testes do núcleo HTTP do servidor mk395.

Responsabilidades:
- Subir o servidor real numa porta livre, com motor e registro falsos definidos aqui (sem depender dos outros módulos).
- Conferir JSON, 404, 405, 400, 500 no formato da API, CORS, arquivos estáticos com MIME e bloqueio de `..`.
- Conferir SSE com envio por evento, o SSE de `/api/metricas`, a fila FIFO com duas requisições concorrentes
  e o cancelamento da geração quando o cliente desconecta no meio do fluxo.
- Conferir, com o motor simulado e o tradutor Anthropic, a chamada de ferramentas pelo núcleo: motivo `chamada` e
  `diagnostico_ferramentas` na linha do Registro (sem o valor gerado, e com o descarte da chamada única) e
  `count_tokens` com ferramentas.
- Conferir o status gravado pela fila para o `erro` do motor: 400 com `pedido_invalido`, 500 nos demais; e a
  conferência prévia (`conferir_pedido`), que não espera a vez e grava 400 na recusa.

Rodar: `python3 -m unittest testes.test_nucleo -v` na raiz da worktree.

@package testes.test_nucleo
@llmdoc Só biblioteca padrão; o motor falso registra concorrência, ordem e fechamento do gerador.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import tempfile
import threading
import time
import unittest

from napkin.server.nucleo.rotas import Rotas
from napkin.server.nucleo.servidor import criar_servidor


class MotorFalso:
    """Motor falso com atraso por evento e controle de concorrência.

    @llmdoc Conta gerações simultâneas, guarda a ordem de início e marca quando o gerador foi fechado.
    """

    def __init__(self, eventos_texto: int = 3, atraso_s: float = 0.05) -> None:
        """Configura o motor falso.

        @param eventos_texto Quantos eventos `texto` cada geração emite.
        @param atraso_s Espera antes de cada evento `texto`.
        @return None
        @llmdoc Os contadores são protegidos por uma trava porque cada conexão roda numa thread.
        """
        self.eventos_texto = eventos_texto
        self.atraso_s = atraso_s
        self.trava = threading.Lock()
        self.ativos = 0
        self.max_ativos = 0
        self.ordem: list[str] = []
        self.fechados: list[str] = []
        self.recusa_previa = None

    def conferir_pedido(self, pedido: dict) -> None:
        """Aceita o pedido ou levanta a recusa configurada em `recusa_previa`.

        @param pedido Pedido com `id`.
        @return None
        @throws PedidoInvalido `recusa_previa`, quando configurada.
        @llmdoc Imita a conferência prévia do motor; não ocupa a geração.
        """
        if self.recusa_previa is not None:
            raise self.recusa_previa

    def gerar(self, pedido: dict):
        """Gera os eventos do contrato com atraso.

        @param pedido Pedido com `id` e `max_tokens`.
        @return Iterador de eventos.
        @llmdoc No fechamento antecipado, registra o id em `fechados`.
        """
        with self.trava:
            self.ativos += 1
            self.max_ativos = max(self.max_ativos, self.ativos)
            self.ordem.append(pedido["id"])
        concluiu = False
        try:
            yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 10, "tokens_reaproveitados": 2}
            yield {"tipo": "fase", "fase": "gerando"}
            for indice in range(self.eventos_texto):
                time.sleep(self.atraso_s)
                yield {"tipo": "texto", "delta": f"t{indice} "}
            concluiu = True
            yield {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": self.eventos_texto,
                   "metricas": {"decode_tok_s": 45.0, "prefill_tok_s": 1500.0, "ttft_ms": 12.0,
                                "mtp_aceitacao": 0.7, "duracao_ms": 99.0}}
        finally:
            with self.trava:
                self.ativos -= 1
                if not concluiu:
                    self.fechados.append(pedido["id"])

    def estado(self) -> dict:
        """Devolve um estado fixo do contrato.

        @return Estado ocioso com fila 0.
        @llmdoc O núcleo sobrescreve `fila`.
        """
        return {"estado": "ocioso", "fila": 0, "contexto_usado": 0, "contexto_max": 131072,
                "modelo": "mk395", "requisicao_atual": None}

    def contar_tokens(self, mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      escolha_ferramenta: dict | None = None, variaveis_template: dict | None = None) -> int:
        """Conta palavras como tokens, mais uma por ferramenta.

        @param mensagens Mensagens do pedido.
        @param sistema Texto de sistema.
        @param ferramentas Lista `ferramentas` do contrato do motor, ou None.
        @param escolha_ferramenta `escolha_ferramenta` do contrato do motor, ou None (não muda a contagem falsa).
        @param variaveis_template `variaveis_template` do contrato do motor, ou None (não muda a contagem falsa).
        @return Número de palavras mais o número de ferramentas.
        @llmdoc Suficiente para os testes do núcleo; mesma assinatura do contrato `Motor.contar_tokens`.
        """
        return sum(len(m["conteudo"].split()) for m in mensagens) + len(sistema.split()) + len(ferramentas or [])


class RegistroFalso:
    """Registro falso que guarda tudo o que recebe.

    @llmdoc Implementa a interface do Registro do contrato com listas em memória.
    """

    def __init__(self) -> None:
        """Cria as listas vazias.

        @return None
        @llmdoc `publicados` guarda (nome, valor); `linhas` guarda as requisições.
        """
        self.trava = threading.Lock()
        self.publicados: list[tuple[str, float]] = []
        self.linhas: list[dict] = []

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Guarda uma métrica.

        @param nome Nome da métrica.
        @param valor Valor.
        @param instante Instante opcional.
        @return None
        @llmdoc Ignora o instante.
        """
        with self.trava:
            self.publicados.append((nome, valor))

    def registrar_requisicao(self, linha: dict) -> None:
        """Guarda a linha da requisição.

        @param linha Linha do contrato.
        @return None
        @llmdoc Usada para conferir status e campos.
        """
        with self.trava:
            self.linhas.append(linha)

    def instantaneo(self) -> dict:
        """Devolve o último valor de cada métrica.

        @return Dicionário nome -> último valor.
        @llmdoc Forma simplificada; o núcleo só repassa.
        """
        with self.trava:
            return {nome: valor for nome, valor in self.publicados}

    def historico(self, janela: str) -> dict:
        """Ecoa a janela pedida.

        @param janela Janela do histórico.
        @return Dicionário com a janela.
        @llmdoc Permite conferir o repasse da consulta.
        """
        return {"janela": janela, "baldes": []}

    def requisicoes(self, limite: int = 50) -> list[dict]:
        """Devolve as últimas linhas.

        @param limite Quantidade máxima.
        @return Lista das linhas.
        @llmdoc Mais recente por último, como gravado.
        """
        with self.trava:
            return self.linhas[-limite:]

    def razao_tokens(self) -> dict:
        """Devolve uma razão fixa.

        @return Dicionário da razão de tokens.
        @llmdoc Valor fixo; o núcleo só repassa.
        """
        return {"desde_carga": {"gerados": 1, "prefill_novo": 2, "em_cache": 3}}


def rota_geracao_sse(contexto: dict) -> dict:
    """Rota de teste que transmite a geração do motor como SSE.

    @param contexto Contexto do núcleo.
    @return Resposta SSE com um bloco por evento do motor.
    @llmdoc Imita um tradutor: consome `motor.gerar` dentro do gerador SSE.
    """
    corpo = contexto["corpo"] or {}
    motor = contexto["motor"]

    def blocos():
        """Converte eventos em blocos SSE.

        @return Iterador de blocos.
        @llmdoc Fechar este gerador fecha o gerador do motor serializado.
        """
        geracao = motor.gerar({"id": corpo.get("id", "x"), "mensagens": [], "max_tokens": 8})
        try:
            for evento in geracao:
                yield f"event: {evento['tipo']}\ndata: {json.dumps(evento)}\n\n"
        finally:
            geracao.close()

    return {"status": 200, "cabecalhos": {}, "sse": blocos()}


def rota_geracao_json(contexto: dict) -> dict:
    """Rota de teste que consome toda a geração e devolve JSON.

    @param contexto Contexto do núcleo.
    @return Resposta JSON com o texto concatenado.
    @llmdoc Usada no teste da fila com requisições concorrentes.
    """
    corpo = contexto["corpo"]
    texto = "".join(e.get("delta", "") for e in contexto["motor"].gerar({"id": corpo["id"], "mensagens": []}))
    return {"status": 200, "cabecalhos": {}, "json": {"id": corpo["id"], "texto": texto}}


def rota_quebrada(contexto: dict) -> dict:
    """Rota de teste que lança exceção.

    @param contexto Contexto do núcleo.
    @return Nunca retorna.
    @throws RuntimeError Sempre.
    @llmdoc Confere o 500 no formato da API.
    """
    raise RuntimeError("quebrou")


class TesteNucleo(unittest.TestCase):
    """Testes de ponta a ponta do núcleo HTTP.

    @llmdoc Um servidor por teste, numa porta livre escolhida pelo sistema operacional.
    """

    def setUp(self) -> None:
        """Sobe o servidor com pasta `front/` temporária.

        @return None
        @llmdoc Registra as rotas de teste em `/v1/messages` e `/v1/chat/completions` para conferir o formato dos erros.
        """
        self.pasta = tempfile.TemporaryDirectory()
        front = os.path.join(self.pasta.name, "front")
        os.makedirs(os.path.join(front, "painel"))
        os.makedirs(os.path.join(front, "chat"))
        with open(os.path.join(front, "painel", "index.html"), "w", encoding="utf-8") as arquivo:
            arquivo.write("<h1>painel</h1>")
        with open(os.path.join(front, "chat", "index.html"), "w", encoding="utf-8") as arquivo:
            arquivo.write("<h1>chat</h1>")
        with open(os.path.join(front, "painel", "app.js"), "w", encoding="utf-8") as arquivo:
            arquivo.write("console.log(1)")
        with open(os.path.join(self.pasta.name, "segredo.txt"), "w", encoding="utf-8") as arquivo:
            arquivo.write("fora")
        self.motor = MotorFalso()
        self.registro = RegistroFalso()
        rotas = Rotas()
        rotas.registrar("POST", "/v1/messages", rota_geracao_sse)
        rotas.registrar("POST", "/v1/chat/completions", rota_geracao_json)
        rotas.registrar("POST", "/v1/quebrada", rota_quebrada)
        self.servidor = criar_servidor("127.0.0.1", 0, self.motor, self.registro, rotas,
                                       pasta_front=front, intervalo_metricas_s=0.05, silencioso=True)
        self.porta = self.servidor.server_address[1]
        self.thread = threading.Thread(target=self.servidor.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        """Derruba o servidor e apaga a pasta temporária.

        @return None
        @llmdoc `shutdown` espera o laço do `serve_forever` terminar.
        """
        self.servidor.shutdown()
        self.servidor.server_close()
        self.pasta.cleanup()

    def requisitar(self, metodo: str, caminho: str, corpo=None, cabecalhos=None, cru: bytes | None = None):
        """Faz uma requisição e devolve status, cabeçalhos e corpo.

        @param metodo Método HTTP.
        @param caminho Caminho com consulta.
        @param corpo Objeto JSON opcional.
        @param cabecalhos Cabeçalhos extras.
        @param cru Corpo cru opcional (vence `corpo`).
        @return Tupla (status, cabeçalhos em minúsculas, bytes).
        @llmdoc Uma conexão por chamada.
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        dados = cru if cru is not None else (json.dumps(corpo).encode() if corpo is not None else None)
        conexao.request(metodo, caminho, body=dados, headers=cabecalhos or {})
        resposta = conexao.getresponse()
        conteudo = resposta.read()
        conexao.close()
        return resposta.status, {k.lower(): v for k, v in resposta.getheaders()}, conteudo

    def test_estado_historico_requisicoes(self) -> None:
        """Confere as rotas JSON do painel.

        @return None
        @llmdoc Também confere 400 para janela e limite inválidos.
        """
        status, cab, corpo = self.requisitar("GET", "/api/estado")
        self.assertEqual(status, 200)
        self.assertTrue(cab["content-type"].startswith("application/json"))
        self.assertEqual(json.loads(corpo)["fila"], 0)
        status, _, corpo = self.requisitar("GET", "/api/historico?janela=6h")
        self.assertEqual((status, json.loads(corpo)["janela"]), (200, "6h"))
        self.assertEqual(self.requisitar("GET", "/api/historico?janela=2h")[0], 400)
        status, _, corpo = self.requisitar("GET", "/api/requisicoes?limite=5")
        self.assertEqual((status, json.loads(corpo)), (200, []))
        self.assertEqual(self.requisitar("GET", "/api/requisicoes?limite=abc")[0], 400)

    def test_erros_no_formato_da_api(self) -> None:
        """Confere 404, 405, 400 e 500 no formato Anthropic, OpenAI e do painel.

        @return None
        @llmdoc O núcleo escolhe o formato pelo prefixo do caminho.
        """
        status, _, corpo = self.requisitar("POST", "/v1/messages", cru=b"{nao json")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(corpo)["error"]["type"], "invalid_request_error")
        self.assertEqual(json.loads(corpo)["type"], "error")
        status, cab, corpo = self.requisitar("GET", "/v1/chat/completions")
        self.assertEqual(status, 405)
        self.assertEqual(cab["allow"], "POST")
        self.assertIn("message", json.loads(corpo)["error"])
        status, _, corpo = self.requisitar("POST", "/v1/quebrada", corpo={})
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(corpo)["error"]["type"], "server_error")
        status, _, corpo = self.requisitar("GET", "/api/nada")
        self.assertEqual((status, list(json.loads(corpo))), (404, ["erro"]))

    def test_cors_localhost(self) -> None:
        """Confere CORS só para origem local e o preflight.

        @return None
        @llmdoc Origem externa não recebe `Access-Control-Allow-Origin`.
        """
        _, cab, _ = self.requisitar("GET", "/api/estado", cabecalhos={"Origin": "http://localhost:5173"})
        self.assertEqual(cab["access-control-allow-origin"], "http://localhost:5173")
        _, cab, _ = self.requisitar("GET", "/api/estado", cabecalhos={"Origin": "http://exemplo.com"})
        self.assertNotIn("access-control-allow-origin", cab)
        status, cab, _ = self.requisitar("OPTIONS", "/v1/messages", cabecalhos={
            "Origin": "http://127.0.0.1:3000", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key"})
        self.assertEqual(status, 204)
        self.assertEqual(cab["access-control-allow-headers"], "content-type,x-api-key")
        self.assertIn("POST", cab["access-control-allow-methods"])

    def test_estaticos(self) -> None:
        """Confere painel, chat, MIME e bloqueio de saída da pasta.

        @return None
        @llmdoc Tenta `..` cru, codificado e com barra invertida.
        """
        status, cab, corpo = self.requisitar("GET", "/")
        self.assertEqual((status, corpo), (200, b"<h1>painel</h1>"))
        self.assertEqual(cab["content-type"], "text/html; charset=utf-8")
        self.assertEqual(self.requisitar("GET", "/chat")[2], b"<h1>chat</h1>")
        status, cab, _ = self.requisitar("GET", "/static/painel/app.js")
        self.assertEqual((status, cab["content-type"]), (200, "text/javascript; charset=utf-8"))
        for ataque in ("/static/../segredo.txt", "/static/%2e%2e/segredo.txt", "/static/..%5csegredo.txt",
                       "/static/%2e%2e%2fsegredo.txt", "/static/painel", "/static/nao.js"):
            self.assertEqual(self.requisitar("GET", ataque)[0], 404, ataque)

    def test_sse_envia_por_evento(self) -> None:
        """Confere que cada evento chega antes do próximo ser produzido.

        @return None
        @llmdoc Com atraso de 0,3 s por texto, o primeiro bloco precisa chegar bem antes do fim do fluxo.
        """
        self.motor.atraso_s = 0.3
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        inicio = time.monotonic()
        conexao.request("POST", "/v1/messages", body=json.dumps({"id": "sse1"}),
                        headers={"Content-Type": "application/json"})
        resposta = conexao.getresponse()
        self.assertEqual(resposta.getheader("Content-Type"), "text/event-stream; charset=utf-8")
        primeira = resposta.readline()
        tempo_primeira = time.monotonic() - inicio
        self.assertEqual(primeira, b"event: inicio\n")
        self.assertLess(tempo_primeira, 0.25)
        resto = resposta.read().decode()
        conexao.close()
        self.assertEqual(resto.count("event: texto"), 3)
        self.assertIn("event: fim", resto)
        self.assertEqual((self.registro.linhas[-1]["status"], self.registro.linhas[-1]["id"]), (200, "sse1"))
        self.assertEqual(self.registro.linhas[-1]["tok_s"], 45.0)
        self.assertIn(("decode_tok_s", 45.0), self.registro.publicados)

    def test_metricas_sse(self) -> None:
        """Confere dois eventos do SSE de métricas e o encerramento ao desconectar.

        @return None
        @llmdoc O evento traz `instantaneo`, `estado`, `razao_tokens` e `vazao_ao_vivo` (sem pedido, listas vazias).
        """
        conexao = http.client.HTTPConnection("127.0.0.1", self.porta, timeout=10)
        conexao.request("GET", "/api/metricas")
        resposta = conexao.getresponse()
        eventos = []
        while len(eventos) < 2:
            linha = resposta.readline().decode()
            if linha.startswith("data: "):
                eventos.append(json.loads(linha[6:]))
        conexao.close()
        self.assertEqual(set(eventos[0]), {"instantaneo", "estado", "razao_tokens", "tempo_no_ar_s", "vazao_ao_vivo"})
        self.assertEqual((eventos[0]["vazao_ao_vivo"]["total"], eventos[0]["vazao_ao_vivo"]["pedidos"]), ([], []))
        self.assertGreaterEqual(eventos[0]["tempo_no_ar_s"], 0)
        self.assertGreater(eventos[1]["tempo_no_ar_s"], eventos[0]["tempo_no_ar_s"])
        self.assertEqual(eventos[1]["estado"]["fila"], 0)

    def test_fila_duas_requisicoes_concorrentes(self) -> None:
        """Confere que duas requisições simultâneas passam uma por vez, em ordem de chegada.

        @return None
        @llmdoc A segunda chega enquanto a primeira gera; a métrica `fila` sobe para 1 e volta a 0.
        """
        self.motor.atraso_s = 0.15
        resultados = {}

        def enviar(identificador: str) -> None:
            """Envia uma requisição JSON e guarda o resultado.

            @param identificador Id do pedido.
            @return None
            @llmdoc Roda numa thread própria.
            """
            resultados[identificador] = self.requisitar("POST", "/v1/chat/completions", corpo={"id": identificador})

        primeira = threading.Thread(target=enviar, args=("a",))
        segunda = threading.Thread(target=enviar, args=("b",))
        primeira.start()
        time.sleep(0.1)
        segunda.start()
        time.sleep(0.1)
        _, _, corpo = self.requisitar("GET", "/api/estado")
        self.assertEqual(json.loads(corpo)["fila"], 1)
        primeira.join(10)
        segunda.join(10)
        self.assertEqual(self.motor.max_ativos, 1)
        self.assertEqual(self.motor.ordem, ["a", "b"])
        self.assertEqual(json.loads(resultados["b"][2])["texto"], "t0 t1 t2 ")
        valores_fila = [valor for nome, valor in self.registro.publicados if nome == "fila"]
        self.assertEqual(valores_fila, [0.0, 1.0, 0.0])
        self.assertEqual([linha["status"] for linha in self.registro.linhas], [200, 200])

    def test_desconexao_cancela_geracao(self) -> None:
        """Confere que fechar a conexão no meio do SSE fecha a geração e libera a fila.

        @return None
        @llmdoc Depois do cancelamento, uma nova requisição precisa ser atendida normalmente.
        """
        self.motor.eventos_texto = 200
        self.motor.atraso_s = 0.02
        cliente = socket.create_connection(("127.0.0.1", self.porta), timeout=10)
        corpo = json.dumps({"id": "cancelar"}).encode()
        cliente.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                        b"Content-Length: " + str(len(corpo)).encode() + b"\r\n\r\n" + corpo)
        recebido = b""
        while b"event: texto" not in recebido:
            recebido += cliente.recv(4096)
        linger = struct.pack("HH", 1, 0) if os.name == "nt" else struct.pack("ii", 1, 0)
        cliente.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
        cliente.close()
        limite = time.monotonic() + 5
        while "cancelar" not in self.motor.fechados and time.monotonic() < limite:
            time.sleep(0.02)
        self.assertIn("cancelar", self.motor.fechados)
        self.assertEqual((self.registro.linhas[-1]["status"], self.registro.linhas[-1]["motivo"]), (499, "cancelada"))
        self.motor.eventos_texto = 1
        status, _, corpo = self.requisitar("POST", "/v1/chat/completions", corpo={"id": "depois"})
        self.assertEqual((status, json.loads(corpo)["texto"]), (200, "t0 "))
        self.assertEqual(self.motor.ordem, ["cancelar", "depois"])


class TesteIntegracaoModulos(unittest.TestCase):
    """Teste do núcleo com o motor simulado e os tradutores reais, quando já existem.

    @llmdoc Pulado se algum dos módulos dos outros donos ainda não puder ser importado; usa o Registro real
            num SQLite temporário, com gravação manual.
    """

    def test_tradutores_pelo_nucleo(self) -> None:
        """Passa uma requisição Anthropic em fluxo e uma OpenAI fechada pelo núcleo.

        @return None
        @llmdoc Motor simulado com `escala_tempo=0` para não dormir; confere as duas linhas no Registro real.
        """
        try:
            from napkin.server.metricas.registro import Registro
            from napkin.server.motor.simulado import MotorSimulado
            from napkin.server.tradutores import anthropic, openai
        except ImportError as erro:
            self.skipTest(f"módulo ainda ausente: {erro}")
        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        registro = Registro(os.path.join(pasta.name, "metricas.sqlite"), gravacao_automatica=False)
        self.addCleanup(registro.fechar)
        rotas = Rotas()
        anthropic.registrar_rotas(rotas)
        openai.registrar_rotas(rotas)
        servidor = criar_servidor("127.0.0.1", 0, MotorSimulado(escala_tempo=0.0), registro, rotas, silencioso=True)
        threading.Thread(target=servidor.serve_forever, daemon=True).start()
        try:
            conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=10)
            pedido = {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "stream": True,
                      "messages": [{"role": "user", "content": "Olá"}]}
            conexao.request("POST", "/v1/messages", body=json.dumps(pedido),
                            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            resposta = conexao.getresponse()
            texto = resposta.read().decode()
            conexao.close()
            self.assertEqual(resposta.status, 200)
            self.assertIn("event: message_start", texto)
            self.assertIn("event: message_stop", texto)
            conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=10)
            pedido = {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": [{"role": "user", "content": "Olá"}]}
            conexao.request("POST", "/v1/chat/completions", body=json.dumps(pedido),
                            headers={"Content-Type": "application/json"})
            resposta = conexao.getresponse()
            corpo = json.loads(resposta.read())
            conexao.close()
            self.assertEqual(resposta.status, 200)
            self.assertEqual(corpo["object"], "chat.completion")
            self.assertEqual([linha["status"] for linha in registro.requisicoes(10)], [200, 200])
        finally:
            servidor.shutdown()
            servidor.server_close()

    FERRAMENTA_LER = {"name": "ler", "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}}
    CHAMADA_LER = "<tool_call>\n<function=ler>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"

    def _subir_com_anthropic(self):
        """Sobe o núcleo com o motor simulado, o tradutor Anthropic e o Registro real num SQLite temporário.

        @return tuple (motor simulado, registro, função `postar(caminho, corpo) -> dict`).
        @llmdoc Auxiliar dos testes de ferramentas; o servidor é derrubado no `addCleanup`. `postar` confere status 200.
        """
        from napkin.server.metricas.registro import Registro
        from napkin.server.motor.simulado import MotorSimulado
        from napkin.server.tradutores import anthropic

        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        registro = Registro(os.path.join(pasta.name, "metricas.sqlite"), gravacao_automatica=False)
        self.addCleanup(registro.fechar)
        rotas = Rotas()
        anthropic.registrar_rotas(rotas)
        motor = MotorSimulado(escala_tempo=0.0)
        servidor = criar_servidor("127.0.0.1", 0, motor, registro, rotas, silencioso=True)
        threading.Thread(target=servidor.serve_forever, daemon=True).start()
        self.addCleanup(servidor.server_close)
        self.addCleanup(servidor.shutdown)

        def postar(caminho: str, corpo: dict) -> dict:
            """Faz um POST JSON ao núcleo e devolve o corpo decodificado.

            @param caminho Caminho da rota.
            @param corpo Corpo da requisição.
            @return dict Corpo JSON da resposta.
            @llmdoc Auxiliar; confere status 200.
            """
            conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=10)
            conexao.request("POST", caminho, body=json.dumps(corpo), headers={"Content-Type": "application/json"})
            resposta = conexao.getresponse()
            dados = json.loads(resposta.read())
            conexao.close()
            self.assertEqual(resposta.status, 200, dados)
            return dados

        return motor, registro, postar

    def test_ferramentas_pelo_nucleo(self) -> None:
        """Chamada válida, chamada malformada e count_tokens com ferramentas passam pelo núcleo e pelo Registro.

        @return None
        @llmdoc A linha da requisição guarda o motivo `chamada` e, na queda para texto, `diagnostico_ferramentas`.
        """
        motor, registro, postar = self._subir_com_anthropic()
        corpo = {"model": "Qwen3.8-Flash-Next", "max_tokens": 512, "tools": [self.FERRAMENTA_LER],
                 "messages": [{"role": "user", "content": "Olá"}]}
        motor.resposta_fixa = self.CHAMADA_LER
        self.assertEqual(postar("/v1/messages", corpo)["stop_reason"], "tool_use")
        motor.resposta_fixa = self.CHAMADA_LER.replace("=ler", "=outra")
        self.assertEqual(postar("/v1/messages", corpo)["stop_reason"], "end_turn")
        com = postar("/v1/messages/count_tokens", corpo)["input_tokens"]
        sem = postar("/v1/messages/count_tokens", {k: v for k, v in corpo.items() if k != "tools"})["input_tokens"]
        self.assertGreater(com, sem)
        linhas = registro.requisicoes(10)
        self.assertEqual([linha["motivo"] for linha in linhas], ["fim_turno", "chamada"])
        self.assertIn("função desconhecida", linhas[0]["diagnostico_ferramentas"][0])
        self.assertNotIn("diagnostico_ferramentas", linhas[1])

    def test_registro_sem_valor_gerado(self) -> None:
        """O `diagnostico_ferramentas` gravado leva motivo e nomes, nunca o valor gerado (A7), e registra o descarte
        da segunda chamada com `disable_parallel_tool_use` (A4).

        @return None
        @llmdoc Nenhum campo da linha do Registro contém o texto gerado pelo modelo.
        """
        motor, registro, postar = self._subir_com_anthropic()
        corpo = {"model": "Qwen3.8-Flash-Next", "max_tokens": 512, "tools": [self.FERRAMENTA_LER],
                 "messages": [{"role": "user", "content": "Olá"}]}
        motor.resposta_fixa = self.CHAMADA_LER.replace("\n1\n", "\nSEGREDO-do-usuario\n")
        self.assertEqual(postar("/v1/messages", corpo)["stop_reason"], "end_turn")
        motor.resposta_fixa = self.CHAMADA_LER + "\n" + self.CHAMADA_LER.replace("\n1\n", "\n2\n")
        resposta = postar("/v1/messages", dict(corpo, tool_choice={"type": "auto", "disable_parallel_tool_use": True}))
        self.assertEqual([b["type"] for b in resposta["content"]], ["tool_use"])
        linhas = registro.requisicoes(10)
        self.assertEqual(linhas[1]["diagnostico_ferramentas"],
                         ["parâmetro 'n' da função 'ler': valor não é integer"])
        self.assertNotIn("SEGREDO", json.dumps(linhas, ensure_ascii=False))
        self.assertEqual(linhas[0]["motivo"], "chamada")
        self.assertEqual(linhas[0]["diagnostico_ferramentas"],
                         ["chamada da função 'ler' descartada: o pedido aceita no máximo uma chamada"])


class TesteFilaStatus(unittest.TestCase):
    """Status gravado pela fila no Registro para os eventos de erro do motor.

    @llmdoc Usa `FilaMultiplexada` direto, sem servidor HTTP.
    """

    def test_erro_com_pedido_invalido_grava_400(self) -> None:
        """`erro` com `pedido_invalido` grava 400; `erro` comum grava 500.

        @return None
        @llmdoc É o caso da recusa do prefixo acima do limite da linha única do M8B, antes de abrir a troca.
        """
        from napkin.server.nucleo.fila import FilaMultiplexada

        class MotorErro(MotorFalso):
            def __init__(self, evento: dict) -> None:
                """Guarda o evento de erro devolvido em toda geração.

                @param evento Evento `erro` do contrato.
                @return None
                @llmdoc Auxiliar do teste.
                """
                super().__init__()
                self.evento = evento

            def gerar(self, pedido: dict):
                """Devolve só o evento de erro.

                @param pedido Pedido do contrato.
                @return Iterador com um evento.
                @llmdoc Auxiliar do teste.
                """
                yield self.evento

        for evento, status in (({"tipo": "erro", "mensagem": "limite", "pedido_invalido": True}, 400),
                               ({"tipo": "erro", "mensagem": "pane"}, 500)):
            with self.subTest(status=status):
                registro = RegistroFalso()
                fila = FilaMultiplexada(MotorErro(evento), registro)
                self.assertEqual(list(fila.gerar({"id": "r1"})), [evento])
                self.assertEqual([(linha["status"], linha["motivo"]) for linha in registro.linhas], [(status, "erro")])

    def test_conferir_pedido_grava_400_sem_esperar_a_vez(self) -> None:
        """A conferência prévia corre com o motor ocupado; a recusa grava 400 e é repassada.

        @return None
        @llmdoc Uma geração segura a vez durante as duas conferências; a aceita não grava linha, a recusada grava 400
                com prompt zerado, e a geração fechada no fim grava 499.
        """
        from napkin.server.motor.base import PedidoInvalido
        from napkin.server.nucleo.fila import FilaMultiplexada

        motor = MotorFalso()
        registro = RegistroFalso()
        fila = FilaMultiplexada(motor, registro)
        ocupada = fila.gerar({"id": "r0"})
        next(ocupada)
        fila.conferir_pedido({"id": "r1"})
        motor.recusa_previa = PedidoInvalido("contexto_excedido", "não cabe")
        with self.assertRaises(PedidoInvalido):
            fila.conferir_pedido({"id": "r2"})
        ocupada.close()
        self.assertEqual([(linha["id"], linha["status"], linha["prompt"]) for linha in registro.linhas],
                         [("r2", 400, 0), ("r0", 499, 10)])


if __name__ == "__main__":
    unittest.main()
