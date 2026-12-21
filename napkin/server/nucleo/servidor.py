"""Servidor HTTP, despacho de rotas, SSE e rotas próprias do núcleo.

Responsabilidades:
- Subir um `ThreadingHTTPServer` (uma thread por conexão) com o motor atrás da fila FIFO (`FilaMultiplexada`, com
  tantas vagas quanto a capacidade do motor).
- Ler o corpo JSON, montar o `contexto` do contrato, chamar a função da rota e escrever a resposta JSON,
  binária (arquivos estáticos) ou SSE, esta com envio imediato de cada evento.
- Cancelar o fluxo SSE quando o cliente desconecta: o iterador da rota é fechado, o que fecha a geração no motor.
- Responder erros do próprio núcleo (404, 405, 400 de JSON inválido, 413, 500 de exceção) no formato da API do caminho:
  Anthropic em `/v1/messages...`, OpenAI no resto de `/v1/...` e `{"error": ...}` nas rotas do painel.
- Aplicar CORS só para origens `localhost`, `127.0.0.1` e `[::1]`.
- Registrar `/api/estado`, `/api/metricas` (SSE), `/api/historico` e `/api/requisicoes`.
- Escrever em inglês as mensagens devolvidas ao cliente (superfície pública NAPKIN), as chaves do JSON das rotas do
  painel e os valores enumerados delas: cada corpo de `/api/*` e cada evento do SSE passa por
  `chaves_api.valores_em_ingles` e `chaves_api.chaves_em_ingles` na saída, e o código interno segue com as chaves e
  os valores em português.
- Manter, por servidor, o amostrador da vazão ao vivo (`AmostradorVazao`), cujo retrato vai no SSE de
  `/api/metricas` como `vazao_ao_vivo`.
- Expor a partida do motor (`POST /api/motor/iniciar`, `FilaMultiplexada.iniciar_motor`), para o primeiro pedido
  já encontrar a troca do modelo e do perfil carregados aberta.
- Publicar em `/api/estado` e no SSE o perfil de vagas ativo e a troca de modelo ou de perfil em andamento, e ligar a
  explicação da recusa por contexto ao catálogo de perfis.
- Inscrever o SSE de `/api/metricas` nos fluxos de acompanhamento do servidor (`FluxosAcompanhamento`), para ele não
  impedir o fechamento cooperativo e terminar com o evento `fim` quando o fechamento é admitido.

@package napkin.server.nucleo.servidor
@llmdoc Ponto central do núcleo; o `__main__` chama `criar_servidor` e os tradutores só registram rotas.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

from ..metricas.vazao_ao_vivo import AmostradorVazao
from . import anexos, estaticos
from .admissao import BLOCO_FIM_ACOMPANHAMENTO, FluxosAcompanhamento
from .catalogo_modelos import ControladorTrocaModelo, ErroTrocaModelo
from .chaves_api import (CAMINHOS_ANEXO, CAMINHOS_CATALOGO, CAMINHOS_ESTADO, CAMINHOS_REQUISICOES, CAMINHOS_SSE,
                         CAMINHOS_TROCA, chaves_em_ingles, valores_em_ingles)
from .fila import FilaMultiplexada

LIMITE_CORPO_BYTES = 64 * 1024 * 1024
FASES_PARTIDA_ACEITAS = ("ready", "not_applicable", "deferred")
"""Fases de `FilaMultiplexada.iniciar_motor` que `POST /api/motor/iniciar` responde com 200: troca pronta, motor sem
troca a abrir e partida adiada porque a fila da GPU pediu a bancada (a precedência dela é a regra da cessão). `failed`
responde 500 e `switch_in_progress` responde 503."""
JANELAS_HISTORICO = ("15m", "1h", "6h", "24h", "7d", "30d")
HOSTS_CORS = {"localhost", "127.0.0.1", "::1"}
CABECALHOS_CORS_PERMITIDOS = (
    "Content-Type, Authorization, X-API-Key, Anthropic-Version, Anthropic-Beta, "
    "OpenAI-Organization, OpenAI-Project, X-Stainless-Lang, X-Stainless-Package-Version"
)
ERROS_DESCONEXAO = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
MENSAGEM_CORPO_GRANDE = "request body too large"
"""Texto do `ValueError` de corpo acima de `LIMITE_CORPO_BYTES`; o despacho o reconhece para responder 413."""


def corpo_erro(caminho: str, status: int, mensagem: str) -> dict:
    """Monta o corpo JSON de um erro do núcleo no formato da API do caminho.

    @param caminho Caminho da requisição.
    @param status Código HTTP do erro.
    @param mensagem Mensagem legível.
    @return Corpo de erro Anthropic, OpenAI ou do painel.
    @llmdoc Erros de negócio de cada API são dos tradutores; aqui só os que o núcleo produz antes ou fora da rota.
    """
    if caminho.startswith("/v1/messages"):
        tipos = {400: "invalid_request_error", 404: "not_found_error", 405: "invalid_request_error",
                 413: "request_too_large", 500: "api_error"}
        return {"type": "error", "error": {"type": tipos.get(status, "api_error"), "message": mensagem}}
    if caminho.startswith("/v1/"):
        tipo = "server_error" if status >= 500 else "invalid_request_error"
        return {"error": {"message": mensagem, "type": tipo, "param": None, "code": None}}
    return {"error": mensagem}


def bloco_sse_erro(caminho: str, mensagem: str) -> str:
    """Monta o bloco SSE de erro emitido quando a rota falha no meio do fluxo.

    @param caminho Caminho da requisição.
    @param mensagem Mensagem legível.
    @return Bloco SSE completo, terminado em linha vazia.
    @llmdoc Anthropic usa `event: error`; OpenAI e o painel recebem só `data:` com o corpo de erro.
    """
    corpo = json.dumps(corpo_erro(caminho, 500, mensagem), ensure_ascii=False)
    if caminho.startswith("/v1/messages"):
        return f"event: error\ndata: {corpo}\n\n"
    return f"data: {corpo}\n\n"


def origem_permitida(origem: str | None) -> bool:
    """Diz se a origem do navegador pode receber cabeçalhos CORS.

    @param origem Valor do cabeçalho `Origin`, ou None.
    @return Verdadeiro só para http(s) em localhost, 127.0.0.1 ou [::1], em qualquer porta.
    @llmdoc O servidor é local; origens de outras máquinas ou sites públicos ficam sem CORS.
    """
    if not origem:
        return False
    try:
        partes = urlsplit(origem)
        return partes.scheme in ("http", "https") and partes.hostname in HOSTS_CORS
    except ValueError:
        return False


def recusa_solicitacao_local(contexto: dict, acao: str) -> dict | None:
    """Guardas anti-CSRF das rotas que mudam o motor (troca de modelo ou de perfil e partida do motor).

    @param contexto Contexto da requisição (cabeçalhos em minúsculas).
    @param acao Ação em inglês para a mensagem (ex.: `switch models`).
    @return Resposta 403 ou 415 com `{"erro": ...}` quando uma guarda recusa; None quando o pedido pode seguir.
    @llmdoc Origem local quando houver `Origin`, nada `cross-site`, `Content-Type: application/json` e o cabeçalho
            `X-Solicitacao-Local: 1`, que um formulário ou um `no-cors` de outro site não consegue mandar.
    """
    cab = contexto.get("cabecalhos") or {}
    origem = cab.get("origin")
    if origem is not None and not origem_permitida(origem):
        return {"status": 403, "cabecalhos": {}, "json": {"erro": f"origin not allowed to {acao}"}}
    if (cab.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        return {"status": 403, "cabecalhos": {}, "json": {"erro": "cross-site request refused"}}
    tipo_conteudo = (cab.get("content-type") or "").split(";")[0].strip().lower()
    if tipo_conteudo != "application/json":
        return {"status": 415, "cabecalhos": {}, "json": {"erro": "Content-Type must be application/json"}}
    if (cab.get("x-solicitacao-local") or "").strip() != "1":
        return {"status": 403, "cabecalhos": {},
                "json": {"erro": f"the X-Solicitacao-Local: 1 header is required to {acao}"}}
    return None


class ManipuladorMK395(BaseHTTPRequestHandler):
    """Manipulador de cada requisição HTTP.

    @llmdoc HTTP/1.1 com `Content-Length` nas respostas fechadas; SSE fecha a conexão ao terminar.
    """

    protocol_version = "HTTP/1.1"
    server_version = "NAPKIN"
    disable_nagle_algorithm = True

    def log_message(self, formato: str, *argumentos) -> None:
        """Escreve o log de acesso, a menos que o servidor esteja silencioso.

        @param formato Formato do `BaseHTTPRequestHandler`.
        @param argumentos Argumentos do formato.
        @return None
        @llmdoc Os testes ligam `silencioso` para não poluir a saída.
        """
        if not self.server.silencioso:
            super().log_message(formato, *argumentos)

    def do_GET(self) -> None:
        """Atende GET.

        @return None
        @llmdoc Delegado ao despacho comum.
        """
        self._despachar()

    def do_POST(self) -> None:
        """Atende POST.

        @return None
        @llmdoc Delegado ao despacho comum.
        """
        self._despachar()

    def do_PUT(self) -> None:
        """Atende PUT.

        @return None
        @llmdoc Delegado ao despacho comum (sem rota hoje, devolve 404 ou 405).
        """
        self._despachar()

    def do_DELETE(self) -> None:
        """Atende DELETE.

        @return None
        @llmdoc Delegado ao despacho comum (sem rota hoje, devolve 404 ou 405).
        """
        self._despachar()

    def do_OPTIONS(self) -> None:
        """Responde o preflight CORS.

        @return None
        @llmdoc 204 com os métodos e cabeçalhos aceitos; a origem só é ecoada se for local.
        """
        self.send_response(204)
        self._enviar_cors()
        if origem_permitida(self.headers.get("Origin")):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            pedidos = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers", pedidos or CABECALHOS_CORS_PERMITIDOS)
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _enviar_cors(self) -> None:
        """Acrescenta os cabeçalhos CORS da resposta corrente.

        @return None
        @llmdoc Ecoa a origem local permitida e manda `Vary: Origin` para não envenenar caches.
        """
        origem = self.headers.get("Origin")
        if origem_permitida(origem):
            self.send_header("Access-Control-Allow-Origin", origem)
            self.send_header("Vary", "Origin")

    def _ler_corpo(self) -> bytes:
        """Lê o corpo cru da requisição.

        @return Bytes do corpo (vazio se não houver).
        @throws ValueError Se o corpo passar do limite ou o `Content-Length` for inválido.
        @llmdoc Aceita `Content-Length` e `Transfer-Encoding: chunked`.
        """
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            partes = []
            total = 0
            while True:
                linha = self.rfile.readline(1024).strip()
                tamanho = int(linha.split(b";")[0], 16)
                if tamanho < 0:
                    raise ValueError("invalid chunk size")
                if tamanho == 0:
                    while self.rfile.readline(1024).strip():
                        pass
                    break
                total += tamanho
                if total > LIMITE_CORPO_BYTES:
                    raise ValueError(MENSAGEM_CORPO_GRANDE)
                partes.append(self.rfile.read(tamanho))
                self.rfile.readline(1024)
            return b"".join(partes)
        tamanho = int(self.headers.get("Content-Length") or 0)
        if tamanho < 0 or tamanho > LIMITE_CORPO_BYTES:
            raise ValueError(MENSAGEM_CORPO_GRANDE)
        return self.rfile.read(tamanho) if tamanho else b""

    def _despachar(self) -> None:
        """Resolve a rota, chama a função e escreve a resposta.

        @return None
        @llmdoc Exceção da rota vira 500 no formato da API; o traceback vai para o stderr.
        """
        partes = urlsplit(self.path)
        caminho = partes.path or "/"
        funcao, existe = self.server.rotas.resolver(self.command, caminho)
        try:
            corpo_cru = self._ler_corpo()
        except ValueError as erro:
            self.close_connection = True
            status = 413 if str(erro) == MENSAGEM_CORPO_GRANDE else 400
            self._escrever_json(status, {}, corpo_erro(caminho, status, f"unreadable request body: {erro}"))
            return
        if funcao is None:
            if existe:
                permitidos = ", ".join(self.server.rotas.metodos(caminho))
                self._escrever_json(405, {"Allow": permitidos},
                                    corpo_erro(caminho, 405, f"method {self.command} not allowed on {caminho}"))
            else:
                self._escrever_json(404, {}, corpo_erro(caminho, 404, f"no such route: {self.command} {caminho}"))
            return
        corpo = None
        if corpo_cru.strip():
            try:
                corpo = json.loads(corpo_cru.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as erro:
                self._escrever_json(400, {}, corpo_erro(caminho, 400, f"invalid JSON body: {erro}"))
                return
        consulta = {chave: valores[-1] for chave, valores in parse_qs(partes.query, keep_blank_values=True).items()}
        contexto = {
            "corpo": corpo,
            "cabecalhos": {chave.lower(): valor for chave, valor in self.headers.items()},
            "consulta": consulta,
            "motor": self.server.motor,
            "registro": self.server.registro,
            "controlador_modelos": self.server.controlador_modelos,
            "amostrador_vazao": self.server.amostrador_vazao,
            "acompanhamentos": self.server.acompanhamentos,
            "metodo": self.command,
            "caminho": caminho,
        }
        try:
            resposta = funcao(contexto)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._escrever_json(500, {}, corpo_erro(caminho, 500, "internal server error"))
            return
        if not isinstance(resposta, dict) or "status" not in resposta:
            self._escrever_json(500, {}, corpo_erro(caminho, 500, "route returned a response outside the contract"))
            return
        cabecalhos = resposta.get("cabecalhos") or {}
        if "sse" in resposta:
            self._escrever_sse(resposta["status"], cabecalhos, resposta["sse"], caminho)
        elif "bytes" in resposta:
            self._escrever_bytes(resposta["status"], cabecalhos, resposta["bytes"])
        else:
            self._escrever_json(resposta["status"], cabecalhos, resposta.get("json"))

    def _escrever_bytes(self, status: int, cabecalhos: dict, conteudo: bytes) -> None:
        """Escreve uma resposta fechada com `Content-Length`.

        @param status Código HTTP.
        @param cabecalhos Cabeçalhos da rota.
        @param conteudo Corpo pronto.
        @return None
        @llmdoc Desconexão do cliente durante a escrita é ignorada (não há mais a quem responder).
        """
        try:
            self.send_response(status)
            for chave, valor in cabecalhos.items():
                self.send_header(chave, str(valor))
            self._enviar_cors()
            self.send_header("Content-Length", str(len(conteudo)))
            self.end_headers()
            self.wfile.write(conteudo)
        except ERROS_DESCONEXAO:
            self.close_connection = True

    def _escrever_json(self, status: int, cabecalhos: dict, objeto) -> None:
        """Serializa e escreve uma resposta JSON.

        @param status Código HTTP.
        @param cabecalhos Cabeçalhos da rota.
        @param objeto Objeto serializável em JSON.
        @return None
        @llmdoc UTF-8 sem escapar acentos; `Content-Type` padrão `application/json` se a rota não mandar outro.
        """
        cabecalhos = dict(cabecalhos)
        if not any(chave.lower() == "content-type" for chave in cabecalhos):
            cabecalhos["Content-Type"] = "application/json; charset=utf-8"
        conteudo = json.dumps(objeto, ensure_ascii=False).encode("utf-8")
        self._escrever_bytes(status, cabecalhos, conteudo)

    def _escrever_sse(self, status: int, cabecalhos: dict, blocos: Iterator, caminho: str) -> None:
        """Escreve um fluxo SSE, enviando cada bloco assim que a rota o produz.

        @param status Código HTTP.
        @param cabecalhos Cabeçalhos da rota.
        @param blocos Iterador de blocos SSE completos (str ou bytes).
        @param caminho Caminho da requisição, para o formato do erro no meio do fluxo.
        @return None
        @llmdoc Ao detectar desconexão, para de iterar; o `finally` fecha o iterador da rota, que fecha
                a geração no motor e libera a fila. A conexão termina no fim do fluxo.
        """
        self.close_connection = True
        try:
            self.send_response(status)
            for chave, valor in cabecalhos.items():
                if chave.lower() not in ("content-length", "content-type"):
                    self.send_header(chave, str(valor))
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self._enviar_cors()
            self.end_headers()
            self.wfile.flush()
            try:
                for bloco in blocos:
                    dados = bloco.encode("utf-8") if isinstance(bloco, str) else bloco
                    self.wfile.write(dados)
                    self.wfile.flush()
            except ERROS_DESCONEXAO:
                raise
            except Exception as erro:
                traceback.print_exc(file=sys.stderr)
                self.wfile.write(bloco_sse_erro(caminho, f"internal error in the stream: {erro}").encode("utf-8"))
                self.wfile.flush()
        except ERROS_DESCONEXAO:
            pass
        finally:
            fechar = getattr(blocos, "close", None)
            if fechar is not None:
                fechar()


class ServidorMK395(ThreadingHTTPServer):
    """Servidor HTTP multithread com motor, registro e rotas.

    @llmdoc No Windows desliga `SO_REUSEADDR`, que lá permitiria dois servidores na mesma porta.
    """

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(self, endereco: str, porta: int, motor, registro, rotas, silencioso: bool = False,
                 controlador_modelos: ControladorTrocaModelo | None = None,
                 amostrador_vazao: AmostradorVazao | None = None) -> None:
        """Abre o socket e guarda as dependências compartilhadas.

        @param endereco Endereço IP de escuta (IPv4 ou IPv6).
        @param porta Porta TCP; 0 escolhe uma porta livre.
        @param motor Motor atrás da fila (`FilaMultiplexada`).
        @param registro Registro de métricas.
        @param rotas Tabela de rotas.
        @param silencioso Desliga o log de acesso.
        @param controlador_modelos Controlador do catálogo real e da troca de modelo (opcional).
        @param amostrador_vazao Amostrador da vazão ao vivo já iniciado, ou None (o SSE sai sem `vazao_ao_vivo`).
        @return None
        @throws OSError Se a porta estiver ocupada.
        @llmdoc A família do socket segue o endereço (IPv6 se houver `:`). O amostrador é parado no `server_close`.
                `acompanhamentos` é o registro dos SSE de acompanhamento que a admissão (`nucleo.admissao`) consulta
                no fechamento cooperativo.
        """
        if ":" in endereco:
            self.address_family = socket.AF_INET6
        self.motor = motor
        self.registro = registro
        self.rotas = rotas
        self.silencioso = silencioso
        self.controlador_modelos = controlador_modelos or ControladorTrocaModelo()
        self.amostrador_vazao = amostrador_vazao
        self.acompanhamentos = FluxosAcompanhamento()
        if hasattr(motor, "definir_dica_contexto"):
            motor.definir_dica_contexto(self.controlador_modelos.dica_contexto)
        super().__init__((endereco, porta), ManipuladorMK395)

    def server_close(self) -> None:
        """Fecha o socket e para o amostrador da vazão ao vivo.

        @return None
        @llmdoc Contrato do `socketserver`; a thread do amostrador não sobrevive ao servidor.
        """
        try:
            super().server_close()
        finally:
            if self.amostrador_vazao is not None:
                self.amostrador_vazao.parar()


def registrar_rotas_api(rotas, intervalo_metricas_s: float = 1.0, fontes_sistema=None) -> None:
    """Registra as rotas JSON e SSE do painel.

    @param rotas Tabela de rotas.
    @param intervalo_metricas_s Intervalo entre eventos do SSE `/api/metricas`.
    @param fontes_sistema Função opcional que descreve as fontes de telemetria disponíveis.
    @return None
    @llmdoc O SSE mantém os campos existentes e acrescenta tempo no ar, fontes do coletor, se disponível, e a vazão
            ao vivo do amostrador do servidor (lido do contexto, para valer o do servidor que atende). As docstrings
            das rotas abaixo citam as chaves internas; o corpo que sai tem as públicas de `chaves_api.CHAVES_API`
            (por exemplo `estado` → `state`, `troca_modelo` → `model_switch`).
    """
    iniciado = time.monotonic()

    def estado(contexto: dict) -> dict:
        """Devolve o estado do motor com a fila do núcleo e snapshot de vazão/totais.

        @param contexto Contexto da requisição.
        @return Resposta JSON com `estado()` mais `perfil_ativo`, `troca_modelo`, `vazao_ao_vivo` (quando o
                amostrador está ativo) e `razao_tokens`/`instantaneo` (quando o registro está presente).
        @llmdoc `GET /api/estado`. O perfil de vagas vivo e a troca de modelo ou de perfil em andamento saem sempre
                aqui (`ControladorTrocaModelo.estado_publico`), assim como a fase da partida do motor
                (`partida_motor`, da fila) e o retrato instantâneo de vazão e totais sem exigir abrir o SSE.
        """
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        corpo = controlador.estado_publico(contexto["motor"].estado())
        amostrador = contexto.get("amostrador_vazao")
        if amostrador is not None:
            corpo["vazao_ao_vivo"] = amostrador.retrato()
        registro = contexto.get("registro")
        if registro is not None:
            corpo["razao_tokens"] = registro.razao_tokens()
            corpo["instantaneo"] = registro.instantaneo()
        return {"status": 200, "cabecalhos": {}, "json": corpo}

    def metricas(contexto: dict) -> dict:
        """Abre o fluxo SSE de métricas, um evento por intervalo.

        @param contexto Contexto da requisição.
        @return Resposta SSE que dura até o cliente desconectar ou o fechamento cooperativo ser admitido.
        @llmdoc `GET /api/metricas`; o primeiro evento sai imediatamente. Com o amostrador do servidor, cada evento
                leva `vazao_ao_vivo` (`AmostradorVazao.retrato`). O `estado` é o mesmo do `GET /api/estado`, com o
                perfil ativo e a troca em andamento. É fluxo de acompanhamento: só lê estado publicado, não passa
                pela fila e o painel o reabre sozinho, então se inscreve em `contexto["acompanhamentos"]`.
        """
        motor = contexto["motor"]
        registro = contexto["registro"]
        amostrador = contexto.get("amostrador_vazao")
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        acompanhamentos = contexto["acompanhamentos"]

        def blocos() -> Iterator[str]:
            """Produz um bloco SSE `metricas` por intervalo e o `fim` quando o servidor fecha.

            @return Iterador de blocos SSE, infinito até o fechamento.
            @llmdoc Encerrado pelo núcleo ao fechar o gerador depois da desconexão. A inscrição dura o corpo do
                    gerador; o intervalo é a espera no sinal do fechamento, que acorda na hora e manda o
                    `BLOCO_FIM_ACOMPANHAMENTO` como último bloco.
            """
            with acompanhamentos.inscrever() as sinal_fim:
                while True:
                    dados = {
                        "instantaneo": registro.instantaneo(),
                        "estado": controlador.estado_publico(motor.estado()),
                        "razao_tokens": registro.razao_tokens(),
                        "tempo_no_ar_s": time.monotonic() - iniciado,
                    }
                    if fontes_sistema is not None:
                        dados["fontes_sistema"] = fontes_sistema()
                    if amostrador is not None:
                        dados["vazao_ao_vivo"] = amostrador.retrato()
                    publico = chaves_em_ingles(valores_em_ingles(dados, CAMINHOS_SSE))
                    yield f"event: metricas\ndata: {json.dumps(publico, ensure_ascii=False)}\n\n"
                    if sinal_fim.wait(intervalo_metricas_s):
                        yield BLOCO_FIM_ACOMPANHAMENTO
                        return

        return {"status": 200, "cabecalhos": {}, "sse": blocos()}

    def historico(contexto: dict) -> dict:
        """Devolve o histórico agregado de uma janela.

        @param contexto Contexto da requisição, com `janela` opcional na consulta (padrão `1h`).
        @return Resposta JSON com `historico(janela)`, ou 400 com janela inválida.
        @llmdoc `GET /api/historico?janela=1h`.
        """
        janela = contexto["consulta"].get("janela", "1h")
        if janela not in JANELAS_HISTORICO:
            return {"status": 400, "cabecalhos": {},
                    "json": {"erro": f"invalid window: {janela}; use {', '.join(JANELAS_HISTORICO)}"}}
        return {"status": 200, "cabecalhos": {}, "json": contexto["registro"].historico(janela)}

    def requisicoes(contexto: dict) -> dict:
        """Devolve as últimas requisições registradas.

        @param contexto Contexto da requisição, com `limite` opcional na consulta (padrão 50, máximo 1000).
        @return Resposta JSON com a lista de `requisicoes(limite)`, ou 400 com limite inválido.
        @llmdoc `GET /api/requisicoes?limite=50`; o corpo é a lista crua, como o Registro devolve.
        """
        texto = contexto["consulta"].get("limite", "50")
        try:
            limite = int(texto)
        except ValueError:
            limite = -1
        if not 1 <= limite <= 1000:
            return {"status": 400, "cabecalhos": {}, "json": {"erro": f"invalid limit: {texto}; use 1 to 1000"}}
        return {"status": 200, "cabecalhos": {}, "json": contexto["registro"].requisicoes(limite)}

    def extrair_anexo_rota(contexto: dict) -> dict:
        """Extrai texto de um arquivo de texto, código ou PDF enviado pelo chat.

        @param contexto Contexto da requisição com JSON `{nome, conteudo_base64, tipo_mime?}`.
        @return Resposta 200 com texto e metadados, ou 400/413/415/422 com `{"erro": ...}`.
        @llmdoc `POST /api/anexos/extrair`; executa apenas em CPU, sem tocar a fila do motor nem a GPU.
        """
        try:
            resultado = anexos.extrair_anexo(contexto.get("corpo"))
        except anexos.ErroAnexo as erro:
            return {"status": erro.status, "cabecalhos": {}, "json": {"erro": erro.mensagem}}
        return {"status": 200, "cabecalhos": {}, "json": resultado}

    def listar_modelos_rota(contexto: dict) -> dict:
        """Devolve o catálogo multi-modelo real e o estado atual da troca de modelo.

        @param contexto Contexto da requisição com `motor` e `controlador_modelos`.
        @return Resposta 200 JSON com `modelo_ativo`, `modelos`, `troca` e `troca_habilitada`.
        @llmdoc `GET /api/modelos`; somente leitura em CPU, sem tocar GPU.
        """
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        return {"status": 200, "cabecalhos": {}, "json": controlador.catalogo_api(contexto["motor"].estado())}

    def estado_troca_rota(contexto: dict) -> dict:
        """Devolve o estado persistente da troca de modelo em andamento ou mais recente.

        @param contexto Contexto da requisição com `motor` e `controlador_modelos`.
        @return Resposta 200 JSON com `{em_andamento, fase, modelo, producao, rotulo, erro, atualizado_em}`.
        @llmdoc `GET /api/modelo/troca`; reconcilia pelo `estado_troca_vivo`, o mesmo do `/api/estado` e do
                `/api/modelos`: conclui quando o modelo, o perfil e a DLL do destino estão no ar e o motor está
                saudável; com o motor em erro, a fase é `aguardando_saude`.
        """
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        estado_motor = contexto["motor"].estado()
        return {"status": 200, "cabecalhos": {},
                "json": controlador.estado_troca_vivo(estado_motor, controlador.perfil_ativo(estado_motor)["id"])}

    def trocar_modelo_rota(contexto: dict) -> dict:
        """Aciona a troca do modelo ativo ou do perfil de vagas dele, com proteção anti-CSRF.

        @param contexto Contexto da requisição com JSON `{modelo, perfil?}` (ou `vagas`/`contexto` no lugar de
               `perfil`, ou `{producao}`) e cabeçalhos locais.
        @return Resposta 202 (troca iniciada), 200 (modelo e perfil já ativos), ou 400/403/409/415/501/500 com
                `{"erro": ...}`.
        @llmdoc `POST /api/modelo/trocar`; exige `Content-Type: application/json`, cabeçalho `X-Solicitacao-Local: 1`
                e origem local (bloqueia CSRF `no-cors`), consultando o estado da fila sob trava dentro do controlador.
                A troca de perfil é a mesma troca de produção (`ControladorTrocaModelo.solicitar_troca`).
        """
        recusa = recusa_solicitacao_local(contexto, "switch models")
        if recusa is not None:
            return recusa
        controlador = contexto.get("controlador_modelos") or ControladorTrocaModelo()
        motor = contexto["motor"]
        try:
            status, resposta = controlador.solicitar_troca(contexto.get("corpo"), motor)
        except ErroTrocaModelo as erro:
            return {"status": erro.status, "cabecalhos": {}, "json": {"erro": erro.mensagem}}
        return {"status": status, "cabecalhos": {}, "json": resposta}

    def iniciar_motor_rota(contexto: dict) -> dict:
        """Abre a troca do modelo e do perfil carregados, para o primeiro pedido não pagar o preparo.

        @param contexto Contexto da requisição com cabeçalhos locais (JSON, `X-Solicitacao-Local: 1`).
        @return Resposta 200 com `{"partida_motor": {...}}` nas fases de FASES_PARTIDA_ACEITAS; 503 com a fila reservada
                para troca de modelo ou de perfil; 500 com a abertura que falhou; 403/415 pelas guardas locais.
        @llmdoc `POST /api/motor/iniciar`; síncrona (responde quando a troca está pronta, até a prontidão nativa do
                motor). É o gatilho determinístico de "o motor sobe com o servidor". Idempotente: com a troca já
                aberta, responde `ready` sem abrir outra.
        """
        recusa = recusa_solicitacao_local(contexto, "start the engine")
        if recusa is not None:
            return recusa
        resultado = contexto["motor"].iniciar_motor()
        fase = resultado.get("fase")
        status = 200 if fase in FASES_PARTIDA_ACEITAS else (503 if fase == "switch_in_progress" else 500)
        corpo = {"partida_motor": resultado}
        if status != 200:
            corpo["erro"] = resultado.get("erro") or resultado.get("motivo") or f"engine start ended in phase {fase}"
        return {"status": status, "cabecalhos": {}, "json": corpo}

    def publica(funcao, caminhos=()):
        """Envolve uma rota do painel para o corpo JSON sair com os valores enumerados e as chaves públicas em inglês.

        @param funcao Função da rota, que monta o corpo com as chaves e os valores internos.
        @param caminhos Caminhos dos valores enumerados do corpo (`chaves_api.CAMINHOS_*`); vazio sem valores a traduzir.
        @return Função de rota com o mesmo contrato, com o `json` convertido por `valores_em_ingles` e depois por
                `chaves_em_ingles`.
        @llmdoc Ponto único da conversão das rotas JSON do painel, inclusive das respostas de erro (`erro` vira
                `error`). O SSE de `/api/metricas` converte cada evento dentro do próprio gerador. A fase da partida
                do motor (`partida_motor.fase`: `ready`, `starting`...) já nasce em inglês e não tem caminho.
        """
        def rota(contexto: dict) -> dict:
            """Chama a rota original e converte o corpo JSON dela.

            @param contexto Contexto da requisição, repassado sem mudança.
            @return Resposta da rota, com o `json` em valores e chaves públicos quando houver.
            @llmdoc Resposta sem `json` (SSE ou bytes) passa como veio.
            """
            resposta = funcao(contexto)
            if isinstance(resposta, dict) and "json" in resposta:
                resposta = dict(resposta, json=chaves_em_ingles(valores_em_ingles(resposta["json"], caminhos)))
            return resposta
        return rota

    rotas.registrar("GET", "/api/estado", publica(estado, CAMINHOS_ESTADO))
    rotas.registrar("POST", "/api/motor/iniciar", publica(iniciar_motor_rota))
    rotas.registrar("GET", "/api/modelos", publica(listar_modelos_rota, CAMINHOS_CATALOGO))
    rotas.registrar("GET", "/api/modelo/troca", publica(estado_troca_rota, CAMINHOS_TROCA))
    rotas.registrar("POST", "/api/modelo/trocar", publica(trocar_modelo_rota))
    rotas.registrar("GET", "/api/metricas", metricas)
    rotas.registrar("GET", "/api/historico", publica(historico))
    rotas.registrar("GET", "/api/requisicoes", publica(requisicoes, CAMINHOS_REQUISICOES))
    rotas.registrar("POST", "/api/anexos/extrair", publica(extrair_anexo_rota, CAMINHOS_ANEXO))


def criar_servidor(endereco: str, porta: int, motor, registro, rotas,
                   pasta_front: str = estaticos.PASTA_FRONT_PADRAO,
                   intervalo_metricas_s: float = 1.0, silencioso: bool = False,
                   fontes_sistema=None,
                   controlador_modelos: ControladorTrocaModelo | None = None) -> ServidorMK395:
    """Monta o servidor com o motor atrás da fila e as rotas do núcleo.

    @param endereco Endereço de escuta.
    @param porta Porta TCP (0 escolhe uma livre).
    @param motor Motor do contrato, ainda sem a fila (a capacidade dele define as vagas).
    @param registro Registro de métricas.
    @param rotas Tabela onde as rotas do núcleo são registradas (os tradutores registram na mesma).
    @param pasta_front Pasta dos arquivos estáticos.
    @param intervalo_metricas_s Intervalo do SSE `/api/metricas`.
    @param silencioso Desliga o log de acesso.
    @param fontes_sistema Leitura opcional dos diagnósticos de fonte do coletor, publicada no SSE.
    @param controlador_modelos Controlador opcional do catálogo multi-modelo e troca de produção.
    @return Servidor pronto para `serve_forever()`.
    @throws OSError Se a porta estiver ocupada.
    @llmdoc Publica `fila = 0` ao subir, para o painel ter o valor desde o primeiro segundo. O amostrador da vazão
            ao vivo lê o estado da fila uma vez por segundo desde a criação e para no `server_close`.
    """
    fila = FilaMultiplexada(motor, registro)
    registrar_rotas_api(rotas, intervalo_metricas_s, fontes_sistema)
    estaticos.registrar_rotas(rotas, pasta_front)
    registro.publicar("fila", 0.0)
    amostrador = AmostradorVazao(fila.estado)
    servidor = ServidorMK395(endereco, porta, fila, registro, rotas, silencioso,
                             controlador_modelos=controlador_modelos, amostrador_vazao=amostrador)
    amostrador.iniciar()
    return servidor
