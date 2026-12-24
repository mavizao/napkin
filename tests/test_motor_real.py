"""Testes do adaptador do motor real contra um residente falso, sem GPU e sem o residente de verdade.

Responsabilidades:
- Oferecer um residente falso que fala o mesmo protocolo do residente: canal de controle com uma linha JSON por pedido
  (`estado`, `motor`, `encerrar`), resposta `conectar` com os dois canais da troca, protocolo LOTE-MUX v1 pelo motor
  simulado em lote, stderr da troca com a linha de prontidão e as linhas de métrica, e resposta `fim` quando a entrada
  fecha. O transporte é TCP local no lugar dos pipes nomeados do Windows.
- Conferir, com uma vaga, eventos, texto em fluxo, motivos de fim, estado, cancelamento sem quebrar o protocolo,
  liberação por ociosidade, cessão à fila da GPU e as guardas de cooperação (residente contaminado, trava da GPU
  ocupada, campo `pasta_pesos` da configuração recusado).
- Conferir o fim da troca (`SessaoTroca.encerrar`) e a saída do motor fora do protocolo.
- Conferir a chamada de ferramentas no motor real: ferramentas, histórico e prefixo forçado entregues ao tokenizador,
  evento `tool_call`, raciocínio aberto, queda para texto por `max_tokens` e `count_tokens` com o mesmo prefixo
  forçado e raciocínio desligado da geração.
- Conferir as recusas de pedido inválido antes da troca (contexto excedido), inclusive pelo caminho inteiro de tradutor
  e fila até o 400, com e sem ferramentas.
- Conferir a regra do contexto acima de 262144 no start: uma vaga com 1048576 sobe com os pesos que o permitem, e os
  pesos com limite menor ou sem `config.json` legível são recusados antes do residente e da trava.

@package testes
@llmdoc Testes unittest (biblioteca padrão) de napkin/server/motor/real.py. O tokenizador falso usa um ID por
        caractere (ponto de código) e o EOS 0. Nada aqui abre pipe nomeado, residente ou GPU. O residente falso, o
        transporte e os perfis são reaproveitados pelos outros testes do motor.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import select
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from apoio_servidor import contexto_da_rota
from llm_http_server.contract import METRICS_KEYS, MAX_OUTPUT
from napkin.server.motor.bancada_windows import ErroSonda
from napkin.server.motor.lote_simulado import EOS_SIMULADO, ResidenteLoteSimulado
from napkin.server.motor.protocolo_lote import ErroProtocoloLote, linhas_imagem_max
from napkin.server.motor.real import (
    ContextoForaDaRegra,
    ErroResidente,
    LimiteDosPesosIlegivel,
    MotorReal,
    RecusaMotor,
    SessaoTroca,
    TravaGPU,
    extrair_metricas_stderr,
)

EOS = EOS_SIMULADO
RESPOSTA = "Olá, mundo! Tudo certo por aqui."
FERRAMENTAS_REAL = [{"type": "function", "function": {"name": "ler", "parameters": {
    "type": "object", "properties": {"caminho": {"type": "string"}, "linhas": {"type": "integer"}}}}}]
CHAMADA_LER = ("<tool_call>\n<function=ler>\n<parameter=caminho>\n/b\n</parameter>\n<parameter=linhas>\n3\n"
               "</parameter>\n</function>\n</tool_call>")
PESOS = "C:\\mk395\\pesos"
ARGV_NPU = ["C:\\napkin\\napkin-engine.dll", "pesos=" + PESOS, "modo=serve", "draft_cabeca=inteira",
            "contexto=65536", "quente_linhas=100000000", "prefill_grande=2048", "prefill_NPU=entrada",
            "prefill_NPU_camadas=0", "prefill_NPU_diretorio=C:\\npu", "prefill_M8B=sim", "gdn_mxfp4=0"]
CONTEXTO = 65536


def argv_lote_base(contexto: int) -> list[str]:
    """Argv base de um perfil de vagas, como o do manifesto: rota 2048 com M8B, sem NPU e sem pedaço.

    @param contexto T por vaga.
    @return list[str] argv com `contexto=<T>`.
    """
    return [a.replace("contexto=65536", "contexto=%d" % contexto) for a in ARGV_NPU if not a.startswith("prefill_NPU")]


def gravar_perfil(pasta: Path, vagas: int, contexto: int, argv: list[str] | None = None) -> dict:
    """Grava a biblioteca e o manifesto temporários de um perfil e devolve a entrada de `perfis_vagas`.

    @param pasta pasta temporária. @param vagas N do perfil. @param contexto T por vaga.
    @param argv argv base do manifesto (padrão: `argv_lote_base(contexto)`).
    @return dict entrada do perfil, com as chaves que `pacote.montar_configuracao` grava.
    """
    dll = pasta / ("lote-%d.dll" % vagas)
    dll.write_bytes(b"DLL de lote de %d vagas" % vagas)
    manifesto = pasta / ("manifesto-lote-%d.json" % vagas)
    manifesto.write_text(json.dumps({"argumentos_HOST": argv or argv_lote_base(contexto)}), encoding="utf-8")
    return {"motor_dll": str(dll), "manifesto_referencia": str(manifesto), "lote_rota": "GPU_declarada",
            "lote_pedaco_M8B": 8192, "lote_prefixo_reaproveitado": "vaga"}


# Linhas reais do stderr de uma captura, cortadas, com o sufixo da vaga; a última é de outra vaga.
LINHAS_REAIS = """\
serve MTP pronto k=3 prefill_formas=0 prefill_grande=2048 redraft_formas=11 cabeca_draft=inteira cap=16
engram_leitura_linhas requisicao=0 posicao=0 faltas=24303 fatias=16 escopo=thread_auxiliar_preparar_com_plano_e_linhas seq=1
engram_leitura_linhas requisicao=0 posicao=2048 faltas=16831 fatias=16 escopo=thread_auxiliar_preparar_com_plano_e_linhas seq=1
mtp verificado posicao=8000 drafts_aceitos=1 comprometidos=2 limite=4 seq=1
mtp verificado posicao=8002 drafts_aceitos=3 comprometidos=4 limite=4 seq=1
mtp verificado posicao=9000 drafts_aceitos=2 comprometidos=3 limite=4 seq=0
"""


class TokenizadorFalso:
    """Tokenizador de teste: um ID por caractere e marcadores de papel simples.

    @llmdoc Substitui o TokenizadorCheckpoint (que precisa de tokenizers e jinja2 e do checkpoint). `raciocinio`
            simula o `<think>` aberto do template; `ultima_chamada` guarda os argumentos de `ids_prompt`.
    """

    eos = frozenset({EOS})

    def __init__(self, raciocinio: bool = False):
        """Configura o padrão do raciocínio.

        @param raciocinio se True, o prompt abre raciocínio quando o pedido não diz `enable_thinking`.
        @return None
        @llmdoc Espelha o `enable_thinking` padrão do template do checkpoint.
        """
        self.raciocinio = raciocinio
        self.ultima_chamada = None

    def ids_prompt(self, mensagens: list[dict], *, variaveis_template: dict | None = None,
                   ferramentas: list | None = None, prefixo_resposta: str = "") -> list[int]:
        """IDs do prompt.

        @param mensagens lista do template ({"role", "content"}, `tool_calls`, `tool_call_id`).
        @param variaveis_template variáveis do template do pedido (ignoradas na montagem).
        @param ferramentas lista `tools`, ou None.
        @param prefixo_resposta começo forçado da resposta.
        @return list[int] pontos de código do texto montado.
        @llmdoc Termina com o marcador do assistente, como add_generation_prompt, seguido do prefixo.
        """
        self.ultima_chamada = {"mensagens": mensagens, "variaveis_template": variaveis_template,
                               "ferramentas": ferramentas, "prefixo_resposta": prefixo_resposta}
        texto = "".join("<%s>%s" % (m["role"], m["content"]) for m in mensagens) + "<assistant>" + prefixo_resposta
        return [ord(c) for c in texto]

    def ids_texto(self, texto: str) -> list[int]:
        """IDs do prompt cru.

        @param texto prompt como veio no pedido.
        @return list[int] pontos de código do texto.
        @llmdoc Mesmo contrato do TokenizadorCheckpoint: sem template nem marcador de papel.
        """
        return [ord(c) for c in texto]

    def raciocinio_ligado(self, variaveis_template: dict | None) -> bool:
        """Diz se o prompt abre raciocínio.

        @param variaveis_template variáveis do template do pedido, ou None.
        @return bool `enable_thinking` do pedido quando presente; senão o padrão do construtor.
        @llmdoc Mesmo contrato do TokenizadorCheckpoint.
        """
        valor = (variaveis_template or {}).get("enable_thinking")
        return self.raciocinio if valor is None else valor is not False

    def decodificar(self, ids: list[int]) -> str:
        """Texto dos IDs.

        @param ids IDs gerados.
        @return str texto.
        @llmdoc Inverso de ids_prompt.
        """
        return "".join(chr(i) for i in ids)


class TransporteTCP:
    """Transporte de teste: canal de controle e canais da troca por TCP local, com o mesmo conteúdo dos pipes.

    @llmdoc Os nomes `entrada` e `saida` da resposta `conectar` do residente falso são `tcp:<host>:<porta>`.
    """

    def __init__(self, residente: "ResidenteFalso"):
        """Liga o transporte ao residente falso.

        @param residente residente falso já escutando.
        @return None
        @llmdoc Guarda o endereço do canal de controle.
        """
        self.residente = residente

    @staticmethod
    def _conectar(host: str, porta: int, modo: str, com_buffer: bool = False):
        """Conecta e devolve um arquivo binário, sem buffer ou com o buffer padrão.

        @param host endereço.
        @param porta porta.
        @param modo modo do makefile.
        @param com_buffer True dá o leitor com buffer padrão, como a leitura da saída da troca no TransporteWin32.
        @return arquivo sem buffer ou com buffer.
        @llmdoc Fecha o socket original: o arquivo segura a conexão até ser fechado.
        """
        conexao = socket.create_connection((host, porta), timeout=30)
        arquivo = conexao.makefile(modo, buffering=None if com_buffer else 0)
        conexao.close()
        return arquivo

    def abrir_controle(self, nome: str, identidade: dict, prazo: float):
        """Abre o canal de controle do residente falso.

        @param nome nome do controle (conferido contra o do residente falso).
        @param identidade PID e criação do registro (conferidos).
        @param prazo prazo (ignorado no TCP local).
        @return arquivo duplex sem buffer.
        @throws RuntimeError nome ou identidade divergentes.
        @llmdoc Espelha a autenticação do TransporteWin32.
        """
        if nome != self.residente.controle or identidade != self.residente.identidade:
            raise RuntimeError("control or identity differs from the fake resident")
        return self._conectar("127.0.0.1", self.residente.porta, "rwb")

    def abrir_pipes_troca(self, entrada: str, saida: str):
        """Conecta os dois canais da troca, entrada primeiro.

        @param entrada `tcp:host:porta` da entrada do protocolo.
        @param saida `tcp:host:porta` da saída do protocolo.
        @return tuple (escrita, leitura).
        @llmdoc Mesma ordem do residente real.
        """
        _, host, porta = entrada.split(":")
        escrita = self._conectar(host, int(porta), "wb")
        _, host, porta = saida.split(":")
        return escrita, self._conectar(host, int(porta), "rb", com_buffer=True)

    @staticmethod
    def saida_disponivel(leitura) -> int | None:
        """Bytes esperando no canal de saída, sem ler nem bloquear (o PeekNamedPipe do TransporteWin32).

        @param leitura arquivo de leitura do canal (socket).
        @return int | None bytes prontos (0 = nada ainda, canal aberto); None = o outro lado fechou sem sobrar nada.
        @llmdoc `select` com prazo zero e espiada com MSG_PEEK numa cópia do descritor (fechar a cópia não fecha a
                conexão).
        """
        prontos, _, _ = select.select([leitura], [], [], 0)
        if not prontos:
            return 0
        with socket.socket(fileno=os.dup(leitura.fileno())) as copia:
            espiado = copia.recv(65536, socket.MSG_PEEK)
        return len(espiado) or None


class ResidenteFalso:
    """Residente falso sobre TCP local, cujo motor fala LOTE-MUX v1 pelo cérebro do motor simulado em lote.

    @llmdoc Registra cada pedido de controle e cada linha de protocolo recebida. Saída do contrato e EOF com vaga
            aberta terminam a troca com código 1 e contaminam, como o residente real. Com `falha_carga` (texto), imita a
            falha da carga antes do `separar_protocolo` do HOST: escreve `RESULTADO host failed with exception: <texto>`
            no canal de saída, nada no stderr, e a troca termina com código 2. `saida_antes` são linhas escritas no
            canal de saída antes do protocolo, com a troca seguindo normal. Os motores simulados de cada troca ficam em
            `motores_lote`.
    """

    def __init__(self, *, contaminado: bool = False, recusar: bool = False, atraso_pronto_s: float = 0.2,
                 resposta: str | None = None, respostas=None, recusar_acima: int | None = None,
                 tokens_resposta: tuple[int, int] = (30, 60), escala_tempo: float = 0.0,
                 prontidao: str | None = None):
        """Começa a escutar o canal de controle.

        @param contaminado responde `estado` com contaminado=true.
        @param recusar responde `recusa` ao pedido `motor`.
        @param atraso_pronto_s atraso da linha de prontidão no stderr.
        @param resposta texto que toda sequência gera, um ID por caractere, ou None para a resposta sorteada.
        @param respostas função dos IDs do prompt que devolve os IDs fixos da resposta, ou None.
        @param recusar_acima recusa o `entrar` com total acima deste valor.
        @param tokens_resposta faixa do tamanho das respostas sorteadas.
        @param escala_tempo multiplicador do sono simulado.
        @param prontidao linha de prontidão divergente, ou None para a do contrato.
        @return None
        @llmdoc Uma thread aceita uma sessão de controle por vez, como o residente com manter_vivo=1.
        """
        self.resposta, self.respostas, self.recusar_acima = resposta, respostas, recusar_acima
        self.tokens_resposta, self.escala_tempo, self.prontidao = tokens_resposta, escala_tempo, prontidao
        self.motores_lote: list[ResidenteLoteSimulado] = []
        self.controle = "mk395-teste-0123"
        self.identidade = {"PID": 4242, "criacao_FILETIME": 134395545236703463}
        self.contaminado, self.recusar, self.atraso_pronto_s = contaminado, recusar, atraso_pronto_s
        self.falha_carga: str | None = None
        self.saida_antes: list[str] = []
        self.pedidos, self.trocas, self.sessoes_controle = [], [], 0
        self.motivo = ""
        self._servidor = socket.create_server(("127.0.0.1", 0))
        self.porta = self._servidor.getsockname()[1]
        self._fio = threading.Thread(target=self._aceitar, daemon=True)
        self._fio.start()

    def fechar(self):
        """Para de aceitar sessões.

        @return None
        @llmdoc Usado no tearDown.
        """
        self._servidor.close()

    def _aceitar(self):
        """Laço de sessões de controle.

        @return None
        @llmdoc Termina quando o socket de escuta fecha.
        """
        while True:
            try:
                conexao, _ = self._servidor.accept()
            except OSError:
                return
            self.sessoes_controle += 1
            with conexao, conexao.makefile("rwb", buffering=0) as canal:
                for linha in iter(canal.readline, b""):
                    pedido = json.loads(linha)
                    self.pedidos.append(pedido)
                    if pedido["comando"] == "estado":
                        self._responder(canal, {"etapa": "estado", "trocas": len(self.trocas), "manter_vivo": True,
                                                "contaminado": self.contaminado, "motivo": self.motivo})
                    elif pedido["comando"] == "motor":
                        self._troca(canal, pedido)
                    elif pedido["comando"] == "encerrar":
                        self._responder(canal, {"etapa": "encerrado"})

    @staticmethod
    def _responder(canal, resposta: dict):
        """Escreve uma resposta JSON.

        @param canal arquivo do canal.
        @param resposta dict.
        @return None
        @llmdoc Uma linha por resposta.
        """
        canal.write((json.dumps(resposta) + "\n").encode("ascii"))

    def _troca(self, canal, pedido: dict):
        """Atende uma troca: conectar, canais, prontidão, protocolo e `fim` no controle.

        @param canal canal de controle.
        @param pedido pedido `motor`.
        @return None
        @llmdoc Recusa se já estiver contaminado ou com `recusar`; contamina se o stderr não existir vazio.
                `saida_antes` e `falha_carga` escrevem no canal de saída antes do protocolo (ver a classe).
        """
        if self.contaminado or self.recusar:
            self._responder(canal, {"etapa": "recusa", "motivo": "refused by the fake resident"})
            return
        erros = Path(pedido["erros"])
        if not erros.is_file() or erros.stat().st_size:
            self.contaminado = True
            self._responder(canal, {"etapa": "erro", "motivo": "stderr missing or not empty"})
            return
        troca = {"argv": pedido["argv"], "linhas": [], "codigo": None, "numero": len(self.trocas) + 1}
        self.trocas.append(troca)
        escuta_entrada = socket.create_server(("127.0.0.1", 0))
        escuta_saida = socket.create_server(("127.0.0.1", 0))
        conectar = {"etapa": "conectar", "troca": troca["numero"],
                    "entrada": "tcp:127.0.0.1:%d" % escuta_entrada.getsockname()[1],
                    "saida": "tcp:127.0.0.1:%d" % escuta_saida.getsockname()[1]}
        self._responder(canal, conectar)
        entrada, _ = escuta_entrada.accept()
        saida, _ = escuta_saida.accept()
        escuta_entrada.close()
        escuta_saida.close()
        with entrada, saida, entrada.makefile("rb") as leitor, saida.makefile("wb", buffering=0) as escritor, \
                erros.open("ab", buffering=0) as stderr:
            for linha in self.saida_antes:
                escritor.write((linha + "\n").encode("ascii"))
            if self.falha_carga is not None:
                escritor.write(("RESULTADO host failed with exception: %s\n" % self.falha_carga).encode("utf-8"))
                codigo = 2
            else:
                stderr.write(b"serve carga ok\n")
                time.sleep(self.atraso_pronto_s)
                motor = self._motor_da_troca(troca["argv"], stderr)
                stderr.write(((self.prontidao or motor.linha_prontidao()) + "\n").encode("ascii"))
                codigo = self._servir(motor, troca, leitor, escritor)
        troca["codigo"] = codigo
        if codigo:
            self.contaminado, self.motivo = True, "engine exited with code %d" % codigo
        fim = {"etapa": "fim", "troca": troca["numero"], "codigo": codigo, "executou": True, "descarregado": True,
               "contaminado": self.contaminado, "motivo": self.motivo}
        self._responder(canal, fim)

    def _motor_da_troca(self, argv: list[str], stderr) -> ResidenteLoteSimulado:
        """Motor simulado de uma troca, com vagas, contexto, pedaço e limite de imagem do argv dela, como no HOST.

        @param argv argv da troca. @param stderr stderr da troca, onde o motor publica as linhas de métrica.
        @return ResidenteLoteSimulado também guardado em `motores_lote`.
        """
        opcoes = dict(a.split("=", 1) for a in argv[1:])
        respostas = self.respostas or (lambda _ids: None if self.resposta is None else [ord(c) for c in self.resposta])
        motor = ResidenteLoteSimulado(int(opcoes["serve_lote"]), self.tokens_resposta, self.escala_tempo,
                                      recusar_acima=self.recusar_acima, contexto=int(opcoes["contexto"]),
                                      pedaco=int(opcoes["prefill_pedaco_M8B"]),
                                      stderr=lambda linha: stderr.write((linha + "\n").encode("utf-8")),
                                      respostas=respostas, imagem_linhas_max=linhas_imagem_max(argv))
        self.motores_lote.append(motor)
        return motor

    @staticmethod
    def _servir(motor: ResidenteLoteSimulado, troca: dict, leitor, escritor) -> int:
        """Protocolo multiplexado pelo motor simulado em lote.

        @param motor motor da troca. @param troca registro da troca. @param leitor entrada. @param escritor saída.
        @return int 0 no contrato; 1 fora dele ou com vaga aberta no EOF.
        """
        for bruta in leitor:
            linha = bruta.decode("ascii").strip()
            troca["linhas"].append(linha)
            try:
                resposta = motor.comando(linha)
            except ErroProtocoloLote:
                return 1
            escritor.write((resposta + "\n").encode("ascii"))
        return 1 if any(vaga is not None for vaga in motor._vagas) else 0


def pedido(conteudo: str = "Oi", **extra) -> dict:
    """Pedido mínimo do contrato.

    @param conteudo texto do usuário.
    @param extra campos substitutos.
    @return dict pedido.
    @llmdoc Auxiliar.
    """
    base = {"id": "req_01", "system": "", "messages": [{"role": "user", "content": conteudo}],
            "max_tokens": 256, "temperature": 0.0, "model": "mk395"}
    base.update(extra)
    return base


def texto_de(eventos: list[dict]) -> str:
    """Concatena os deltas.

    @param eventos eventos de gerar.
    @return str resposta.
    @llmdoc Auxiliar.
    """
    return "".join(e["delta"] for e in eventos if e["type"] == "text")


class TestesMotorReal(unittest.TestCase):
    """Adaptador real contra o residente falso.

    @llmdoc Cada teste cria residente, registro, trava e diretório próprios.
    """

    def setUp(self):
        """Prepara residente falso, registro compartilhado e trava em pasta temporária.

        @return None
        @llmdoc A trava da GPU é um arquivo da pasta temporária, nunca a da bancada.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.pasta = Path(self._pasta.name)
        self.residente = ResidenteFalso(resposta=RESPOSTA)
        self.registro = self.pasta / "compartilhado.json"
        self.gravar_registro()
        self.caminho_trava = str(self.pasta / "gpu.lock")
        self.motores = []

    def gravar_registro(self) -> None:
        """Grava o registro compartilhado do residente falso.

        @return None
        """
        self.registro.write_text(json.dumps({
            "controle": self.residente.controle, "identidade_servidor_controle": self.residente.identidade,
            "motor_dll": "C:\\mk395\\build\\X\\mk395_motor.dll",
            "contrato_carga": {"pesos": PESOS, "contexto": str(CONTEXTO)}}), encoding="utf-8")

    def tearDown(self):
        """Desliga os motores e fecha o residente falso.

        @return None
        @llmdoc desligar() devolve a troca e a trava.
        """
        for motor in self.motores:
            try:
                motor.shut_down()
            except ErroResidente:
                pass
        self.residente.fechar()
        self._pasta.cleanup()

    def criar(self, perfis: dict | None = None, **extra) -> MotorReal:
        """Cria um MotorReal ligado ao residente falso.

        @param perfis `perfis_vagas` (padrão: o perfil de uma vaga a 65536).
        @param extra parâmetros extras do construtor (inclusive `tokenizador`, que substitui o falso padrão).
        @return MotorReal
        @llmdoc Transporte TCP, tokenizador falso e trava temporária.
        """
        opcoes = {"liberar_apos_ocioso_s": None, "tokenizador": TokenizadorFalso()}
        opcoes.update(extra)
        motor = MotorReal(compartilhado=str(self.registro),
                          perfis_vagas=perfis or {"1": gravar_perfil(self.pasta, 1, CONTEXTO)},
                          diretorio_trocas=str(self.pasta / "trocas"), transporte=TransporteTCP(self.residente),
                          trava_gpu=TravaGPU(self.caminho_trava), **opcoes)
        self.motores.append(motor)
        return motor

    def trava_livre(self) -> bool:
        """Diz se a trava temporária da GPU está livre.

        @return bool
        @llmdoc Tenta tomar e solta em seguida.
        """
        with open(self.caminho_trava, "a") as arquivo:
            try:
                fcntl.flock(arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(arquivo.fileno(), fcntl.LOCK_UN)
            return True

    def test_duas_requisicoes_numa_troca(self):
        """Duas requisições na mesma troca, eventos na ordem do contrato e texto completo."""
        motor = self.criar()
        for numero in range(2):
            eventos = list(motor.generate(pedido("Conte algo %d" % numero)))
            tipos = [e["type"] for e in eventos]
            self.assertEqual(tipos[0], "start")
            self.assertEqual(tipos[-1], "end", eventos[-1])
            self.assertIn("phase", tipos)
            self.assertLess(tipos.index("phase"), tipos.index("text"))
            fases = [e for e in eventos if e["type"] == "phase"]
            self.assertEqual(fases[-1], {"type": "phase", "phase": "generating"})
            self.assertEqual(fases[-2]["progress"], 1.0)
            self.assertEqual(texto_de(eventos), RESPOSTA)
            fim = eventos[-1]
            self.assertEqual(fim["reason"], "end_turn")
            self.assertEqual(fim["output_tokens"], len(RESPOSTA))
            self.assertEqual(set(fim["metrics"]), set(METRICS_KEYS))
            self.assertIsNotNone(fim["metrics"]["mtp_acceptance"])
            self.assertGreater(fim["metrics"]["engram_misses"], 0)
            inicio = eventos[0]
            self.assertEqual(inicio["prompt_tokens"], motor.count_tokens(pedido("Conte algo %d" % numero)))
        self.assertEqual(len(self.residente.trocas), 1)
        linhas = self.residente.trocas[0]["linhas"]
        self.assertEqual(linhas.count("fim 0"), 2)
        self.assertEqual(motor.state()["state"], "idle")
        self.assertEqual(motor.state()["real_engine"]["session"], "ready")
        motor.shut_down()
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertFalse(self.residente.contaminado)
        self.assertNotIn("encerrar", [p["comando"] for p in self.residente.pedidos])
        self.assertTrue(self.trava_livre())

    def test_campo_pasta_pesos_recusado(self):
        """`pasta_pesos` na configuração é campo desconhecido: ValueError antes do residente e da trava.

        @return None
        @llmdoc A pasta lida pelo servidor é o `pesos=` do argv da troca; as configurações das produções 10.1 saem
                sem o campo, que só repetia esse `pesos=`.
        """
        with self.assertRaisesRegex(ValueError, "pasta_pesos"):
            MotorReal({"compartilhado": str(self.registro), "pasta_pesos": PESOS,
                       "perfis_vagas": {"1": gravar_perfil(self.pasta, 1, CONTEXTO)}},
                      transporte=TransporteTCP(self.residente), trava_gpu=TravaGPU(self.caminho_trava),
                      tokenizador=TokenizadorFalso())
        self.assertEqual(self.residente.pedidos, [])
        self.assertTrue(self.trava_livre())

    def test_contexto_acima_de_262144_ate_o_limite_dos_pesos(self):
        """Uma vaga com 1.048.576 sobe; acima do `max_position_embeddings` ou sem `config.json`, recusa no start.

        @return None
        @llmdoc A ordem "antes da trava" é provada por um dublê de `_garantir_trava` que guarda cada motor que chegou a
                tomar a trava (a lista mantém a referência, então um motor recusado depois da trava não seria coletado
                e a trava ficaria presa): só o motor aceito aparece nela. O limite vem do `pesos=` do argv da troca, a
                mesma pasta que o catálogo lê, e não da carga do registro (o caso sem `config.json` no argv recusa
                mesmo com a carga apontando outra pasta).
        """
        pesos, pesos_menores = self.pasta / "pesos-1m", self.pasta / "pesos-512k"
        for pasta, limite in ((pesos, 1048576), (pesos_menores, 524288)):
            pasta.mkdir()
            (pasta / "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": limite}}),
                                               encoding="utf-8")

        def perfis_com(pasta: Path) -> dict:
            """Perfil de uma vaga a 1.048.576 com outra pasta no `pesos=`.

            @param pasta pasta dos pesos.
            @return dict `perfis_vagas`.
            @llmdoc Auxiliar do teste.
            """
            argv = [("pesos=%s" % pasta) if a.startswith("pesos=") else a for a in argv_lote_base(1048576)]
            return {"1": gravar_perfil(self.pasta, 1, 1048576, argv)}

        original = MotorReal._garantir_trava
        com_trava: list[MotorReal] = []

        def garantir_registrando(motor: MotorReal) -> None:
            """Guarda o motor que chegou à trava e toma a trava de verdade.

            @param motor o MotorReal em construção.
            @return None
            @llmdoc Dublê do teste; a lista segura a referência ao motor.
            """
            com_trava.append(motor)
            original(motor)

        with mock.patch.object(MotorReal, "_garantir_trava", garantir_registrando):
            motor = self.criar(perfis_com(pesos))
            self.assertEqual((motor.contexto_max, motor.state()["slots"]), (1048576, 1))
            self.assertEqual(com_trava, [motor])
            motor.shut_down()
            self.motores.remove(motor)
            with self.assertRaises(ContextoForaDaRegra) as recusa:
                self.criar(perfis_com(pesos_menores))
            self.assertEqual(recusa.exception.limite_pesos, 524288)
            registro = json.loads(self.registro.read_text(encoding="utf-8"))
            registro["contrato_carga"]["pesos"] = str(pesos)
            self.registro.write_text(json.dumps(registro), encoding="utf-8")
            with self.assertRaises(LimiteDosPesosIlegivel):
                self.criar(perfis_com(self.pasta / "sem-pesos"))
        self.assertEqual(com_trava, [motor])
        self.assertEqual(self.residente.pedidos, [])
        self.assertTrue(self.trava_livre())

    def test_parada_corta_o_texto(self):
        """Sequência de parada encerra com motivo parada e sem o texto da parada."""
        motor = self.criar()
        eventos = list(motor.generate(pedido(stop=["Tudo"])))
        self.assertEqual(eventos[-1]["reason"], "stop_sequence")
        self.assertEqual(texto_de(eventos), RESPOSTA[:RESPOSTA.index("Tudo")])

    def test_cancelamento_no_prefill_conclui_o_protocolo(self):
        """Fechar o gerador no meio do prefill ainda manda o prompt inteiro e o fim."""
        motor = self.criar()
        conteudo = "y" * 1000
        geracao = motor.generate(pedido(conteudo))
        total = None
        for evento in geracao:
            if evento["type"] == "start":
                total = evento["prompt_tokens"]
            if evento["type"] == "phase" and evento.get("progress", 0) > 0:
                break
        geracao.close()
        linhas = self.residente.trocas[0]["linhas"]
        limite = time.monotonic() + 5
        while motor._condutor.ocupadas() and time.monotonic() < limite:
            time.sleep(0.02)
        consumidos = sum(len(l.split()) - 3 for l in linhas if l.startswith("bloco ")) + \
            sum(1 for l in linhas if l.startswith("passo "))
        self.assertEqual(consumidos, total)
        self.assertEqual(linhas[-1], "fim 0")
        self.assertEqual(motor.state()["state"], "idle")
        seguinte = list(motor.generate(pedido("depois")))
        self.assertEqual(texto_de(seguinte), RESPOSTA)
        self.assertEqual(len(self.residente.trocas), 1)

    def test_estado_durante_a_geracao(self):
        """estado() acompanha lendo, gerando e ocioso."""
        self.residente.escala_tempo = 0.05
        motor = self.criar()
        vistos = []
        for evento in motor.generate(pedido()):
            if evento["type"] in ("start", "text"):
                vistos.append(motor.state()["state"])
        self.assertEqual(vistos[0], "idle")
        self.assertIn("generating", vistos)
        estado = motor.state()
        self.assertEqual(estado["state"], "idle")
        self.assertEqual(estado["max_context"], CONTEXTO)
        self.assertIsNone(estado["current_request"])

    def test_liberacao_por_ociosidade_devolve_troca_canal_e_trava(self):
        """Ocioso, o motor encerra a troca com EOF, fecha o canal e solta a trava; a próxima requisição retoma."""
        motor = self.criar(liberar_apos_ocioso_s=0.3)
        list(motor.generate(pedido()))
        limite = time.monotonic() + 5
        while self.residente.trocas[0]["codigo"] is None and time.monotonic() < limite:
            time.sleep(0.05)
        time.sleep(0.2)
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")
        eventos = list(motor.generate(pedido("de novo")))
        self.assertEqual(texto_de(eventos), RESPOSTA)
        self.assertEqual(len(self.residente.trocas), 2)
        self.assertNotIn("encerrar", [p["comando"] for p in self.residente.pedidos])

    def test_residente_contaminado_nao_recebe_troca(self):
        """Residente contaminado: erro explícito e nenhum pedido motor."""
        self.residente.contaminado = True
        motor = self.criar()
        eventos = list(motor.generate(pedido()))
        self.assertEqual(eventos[-1]["type"], "error")
        self.assertIn("resident contaminated; no exchange requested", eventos[-1]["message"])
        self.assertNotIn("motor", [p["comando"] for p in self.residente.pedidos])
        self.assertEqual(motor.state()["state"], "error")

    def test_recusa_da_troca_vira_erro(self):
        """Recusa do residente vira evento erro, último da sequência."""
        self.residente.recusar = True
        motor = self.criar()
        eventos = list(motor.generate(pedido()))
        self.assertEqual([e["type"] for e in eventos][-1], "error")
        self.assertNotIn("end", [e["type"] for e in eventos])

    def test_argv_nao_e_comparado_com_a_carga(self):
        """pesos diferentes do registro sobem igual; argumento posicional sem `=` é recusado.

        @return None
        @llmdoc O argv não é comparado com o `contrato_carga` do registro.
        """
        argv = argv_lote_base(CONTEXTO)
        with self.assertRaises(ValueError):
            self.criar({"1": gravar_perfil(self.pasta, 1, CONTEXTO, [argv[0], "C:\\outro\\persistente.hsaco", *argv[1:]])})
        argv = [a if not a.startswith("pesos=") else "pesos=C:/mk395/pesos" for a in argv]
        self.criar({"1": gravar_perfil(self.pasta, 1, CONTEXTO, argv)}).shut_down()
        self.assertEqual(self.residente.pedidos, [])
        self.assertTrue(self.trava_livre())

    def test_trava_da_gpu_ocupada_recusa_ao_ligar(self):
        """Trava da GPU com outro dono (triagem): ligar falha na hora, sem esperar e sem falar com o residente."""
        with open(self.caminho_trava, "a") as dono:
            fcntl.flock(dono.fileno(), fcntl.LOCK_EX)
            inicio = time.monotonic()
            with self.assertRaises(ErroResidente):
                self.criar()
            self.assertLess(time.monotonic() - inicio, 1.0)
        self.assertEqual(self.residente.pedidos, [])

    def test_falha_da_carga_aparece_no_erro_e_no_log_da_troca(self):
        """Motor que sai antes da prontidão: a exceção escrita no pipe de saída vai ao erro e ao log da troca."""
        self.residente.falha_carga = "manifesto_mtp without the header line"
        eventos = list(self.criar().generate(pedido()))
        self.assertEqual(eventos[-1]["type"], "error")
        mensagem = eventos[-1]["message"]
        self.assertIn("engine exited before it was ready", mensagem)
        self.assertIn("RESULTADO host failed with exception: manifesto_mtp without the header line", mensagem)
        logs = list((self.pasta / "trocas").glob("*/saida-fora-protocolo.txt"))
        self.assertEqual(len(logs), 1)
        self.assertIn(str(logs[0].resolve()), mensagem)
        self.assertEqual(logs[0].read_text(encoding="utf-8"),
                         "RESULTADO host failed with exception: manifesto_mtp without the header line\n")
        self.assertEqual((logs[0].parent / "stderr-HOST.bin").read_bytes(), b"")

    def test_linha_fora_do_protocolo_antes_da_resposta_e_pulada(self):
        """`RESULTADO ...` antes da primeira resposta não é resposta: vai ao log e a geração segue igual."""
        self.residente.saida_antes = ["RESULTADO resident load ok bancos_peso=3"]
        motor = self.criar()
        self.assertEqual(texto_de(list(motor.generate(pedido()))), RESPOSTA)
        logs = list((self.pasta / "trocas").glob("*/saida-fora-protocolo.txt"))
        self.assertEqual([log.read_text(encoding="utf-8") for log in logs],
                         ["RESULTADO resident load ok bancos_peso=3\n"])

    def test_trava_ocupada_depois_da_ociosidade_recusa_a_requisicao(self):
        """Recusa o pedido ocupado sem abrir troca ou substituir o estado saudável por erro persistente."""
        motor = self.criar(liberar_apos_ocioso_s=0.2)
        limite = time.monotonic() + 5
        while motor.state()["real_engine"]["gpu_lock"] and time.monotonic() < limite:
            time.sleep(0.05)
        with open(self.caminho_trava, "a") as dono:
            fcntl.flock(dono.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            eventos = list(motor.generate(pedido()))
        self.assertEqual(eventos[-1]["type"], "error")
        self.assertIn("bench busy", eventos[-1]["message"])
        self.assertEqual(motor.state()["state"], "idle")
        self.assertIsNone(motor.state()["real_engine"]["last_error"])
        self.assertFalse(motor.state()["real_engine"]["gpu_lock"])
        self.assertEqual(self.residente.pedidos, [])

    def conferir_recusa_de_contexto(self, motor: MotorReal, eventos: list[dict],
                                    recusa: str = "context_exceeded") -> None:
        """Confere a recusa antes da troca: só o evento `error` de pedido inválido e o motor ocioso e limpo.

        @param motor motor que recusou.
        @param eventos eventos devolvidos por `generate`.
        @param recusa motivo esperado (`context_exceeded` ou `saida_excedida`).
        @return None
        @llmdoc Nenhum pedido ao residente, sessão ausente e sem `last_error`. A mensagem começa pelo texto em inglês
                da recusa, sem o nome da classe Python.
        """
        self.assertEqual([e["type"] for e in eventos], ["error"])
        self.assertIs(eventos[0]["invalid_request"], True)
        self.assertEqual(eventos[0]["refusal"], recusa)
        self.assertRegex(eventos[0]["message"], r"^(prompt of|max_tokens) \d+ ")
        estado = motor.state()
        self.assertEqual(estado["state"], "idle")
        self.assertIsNone(estado["current_request"])
        self.assertIsNone(estado["real_engine"]["last_error"])
        self.assertEqual(estado["real_engine"]["session"], "absent")
        self.assertEqual(self.residente.pedidos, [])

    def test_contexto_excedido_recusado_sem_troca(self):
        """Prompt mais max_tokens além do contexto: InvalidRequest com os números, motor ocioso, sem troca."""
        motor = self.criar()
        eventos = list(motor.generate(self.pedido_com_total(motor, 40000, max_tokens=MAX_OUTPUT)))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 40000 tokens + max_tokens 32000 = 72000 tokens, above the context of 65536 tokens",
                      eventos[0]["message"])
        seguinte = list(motor.generate(pedido()))
        self.assertEqual(seguinte[-1]["type"], "end", seguinte[-1])

    def test_contexto_no_limite_aceito_e_um_acima_recusado(self):
        """Prompt mais max_tokens igual a 65536 é atendido; 65537 é recusado antes da troca."""
        motor = self.criar()
        exato = self.pedido_com_total(motor, 40000, max_tokens=CONTEXTO - 40000)
        eventos = list(motor.generate(exato))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertEqual(eventos[0]["prompt_tokens"], 40000)
        motor.shut_down()
        self.residente.pedidos.clear()
        acima = self.pedido_com_total(motor, 40000, max_tokens=CONTEXTO - 40000 + 1)
        eventos = list(motor.generate(acima))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 40000 tokens + max_tokens 25537 = 65537 tokens", eventos[0]["message"])

    def test_max_tokens_ausente_limitado_ao_contexto_livre(self):
        """Sem max_tokens, o prompt que deixa espaço é atendido; o que ocupa o contexto inteiro é recusado."""
        motor = self.criar()
        livre = self.pedido_com_total(motor, CONTEXTO - 5, max_tokens=None)
        eventos = list(motor.generate(livre))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertLessEqual(eventos[-1]["output_tokens"], 5)
        motor.shut_down()
        self.residente.pedidos.clear()
        cheio = self.pedido_com_total(motor, CONTEXTO, max_tokens=None)
        eventos = list(motor.generate(cheio))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 65536 tokens leaves no room for output in the context of 65536 tokens", eventos[0]["message"])

    def test_contexto_excedido_vira_400_pelos_tradutores_e_fila(self):
        """Anthropic e OpenAI, com e sem fluxo e com e sem ferramentas: 400 invalid_request_error, fila com 400.

        @return None
        @llmdoc Caminho inteiro sem HTTP: tradutor, FilaMultiplexada (fila) com Registro real e MotorReal contra o
                residente falso. A conferência prévia recusa antes de abrir a resposta, então em fluxo também sai
                400 JSON, sem SSE; a fila registra 400 em todos os casos e o residente não recebe nenhum pedido.
        """
        from llm_http_server.metrics.registry import Registry
        from llm_http_server.core.queue import MultiplexedQueue
        from llm_http_server.translators import anthropic, openai

        registro = Registry(str(self.pasta / "metricas.sqlite"), automatic_writes=False)
        self.addCleanup(registro.close)
        motor = self.criar()
        fila = MultiplexedQueue(motor, registro)
        mensagens = [{"role": "user", "content": "z" * 40000}]
        corpo_anthropic = {"model": "Qwen3.8-Flash-Next", "max_tokens": MAX_OUTPUT, "messages": mensagens}
        corpo_openai = {"model": "Qwen3.8-Flash-Next", "max_tokens": MAX_OUTPUT, "messages": mensagens}
        ferramenta_anthropic = {"name": "ler", "input_schema": FERRAMENTAS_REAL[0]["function"]["parameters"]}

        for fluxo in (False, True):
            for extra in ({}, {"tools": [ferramenta_anthropic]}):
                resposta = anthropic.handle_messages(contexto_da_rota(dict(corpo_anthropic, stream=fluxo, **extra), fila))
                self.assertEqual(resposta["status"], 400, (fluxo, extra))
                self.assertNotIn("sse", resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertIn("+ max_tokens 32000 =", resposta["json"]["error"]["message"])
                self.assertIn("above the context of 65536 tokens", resposta["json"]["error"]["message"])

            for caminho, funcao, corpo in (("chat", openai.chat_completions, corpo_openai),
                                           ("chat with tools", openai.chat_completions,
                                            dict(corpo_openai, tools=FERRAMENTAS_REAL)),
                                           ("completions", openai.completions,
                                            {"model": "Qwen3.8-Flash-Next", "max_tokens": MAX_OUTPUT, "prompt": "z" * 40000})):
                resposta = funcao(contexto_da_rota(dict(corpo, stream=fluxo), fila))
                self.assertEqual(resposta["status"], 400, (caminho, fluxo))
                self.assertNotIn("sse", resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertEqual(resposta["json"]["error"]["code"], "context_length_exceeded")
                self.assertIn("above the context of 65536 tokens", resposta["json"]["error"]["message"])

        self.assertEqual([linha["status"] for linha in registro.requests(20)], [400] * 10)
        estado = motor.state()
        self.assertEqual(estado["state"], "idle")
        self.assertIsNone(estado["real_engine"]["last_error"])
        self.assertEqual(estado["real_engine"]["session"], "absent")
        self.assertEqual(self.residente.pedidos, [])
        valida = anthropic.handle_messages(contexto_da_rota(dict(corpo_anthropic, max_tokens=64), fila))
        self.assertEqual(valida["status"], 200, valida)
        self.assertEqual(registro.requests(1)[0]["status"], 200)

    def test_chamada_de_ferramenta_com_historico(self):
        """Ferramentas e histórico chegam ao template; a chamada gerada vira evento `chamada` e motivo `chamada`.

        @return None
        @llmdoc O residente falso gera texto e chamada um caractere por token; o protocolo termina com `fim`.
        """
        self.residente.resposta = "Vou ver.\n" + CHAMADA_LER
        tokenizador = TokenizadorFalso()
        motor = self.criar(tokenizador=tokenizador)
        historico = [{"role": "user", "content": "leia"},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "c1", "name": "ler", "arguments": {"caminho": "/a"}}]},
                     {"role": "tool", "content": "conteúdo", "tool_call_id": "c1"},
                     {"role": "user", "content": "e o outro?"}]
        eventos = list(motor.generate(pedido(messages=historico, tools=FERRAMENTAS_REAL)))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertEqual(eventos[-1]["reason"], "tool_call")
        self.assertEqual(texto_de(eventos), "Vou ver.")
        chamada, = [e for e in eventos if e["type"] == "tool_call"]
        self.assertEqual((chamada["name"], chamada["arguments"]), ("ler", {"caminho": "/b", "linhas": 3}))
        enviado = tokenizador.ultima_chamada
        self.assertEqual(enviado["ferramentas"], FERRAMENTAS_REAL)
        self.assertEqual(enviado["prefixo_resposta"], "")
        self.assertEqual(enviado["mensagens"][1]["tool_calls"], [
            {"id": "c1", "type": "function", "function": {"name": "ler", "arguments": {"caminho": "/a"}}}])
        self.assertEqual(enviado["mensagens"][2], {"role": "tool", "content": "conteúdo", "tool_call_id": "c1"})
        self.assertEqual(self.residente.trocas[0]["linhas"].count("fim 0"), 1)

    def test_chamada_forcada_e_raciocinio(self):
        """Escolha específica põe o prefixo no prompt e desliga o raciocínio; `<tool_call>` no raciocínio não é chamada.

        @return None
        @llmdoc Com `<think>` aberto, a tag antes de `</think>` sai dentro do evento `raciocinio` (sem a tag de
                fechamento e fora do texto); a de depois vira chamada. O residente falso fixa a resposta por troca, por
                isso o motor é desligado entre as requisições. Com `enable_thinking` falso, o mesmo texto é resposta.
        """
        self.residente.resposta = "<parameter=caminho>\n/c\n</parameter>\n</function>\n</tool_call>"
        tokenizador = TokenizadorFalso(raciocinio=True)
        motor = self.criar(tokenizador=tokenizador)
        eventos = list(motor.generate(pedido(tools=FERRAMENTAS_REAL,
                                          tool_choice={"type": "specific", "name": "ler"})))
        self.assertEqual(eventos[-1]["reason"], "tool_call", eventos[-1])
        self.assertEqual([e["arguments"] for e in eventos if e["type"] == "tool_call"], [{"caminho": "/c"}])
        self.assertEqual(tokenizador.ultima_chamada["prefixo_resposta"], "<tool_call>\n<function=ler>\n")
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], {"enable_thinking": False})
        self.assertTrue(eventos[0]["prompt_tokens"] > len("<user>Oi<assistant>"))
        motor.shut_down()
        self.residente.resposta = "Talvez <tool_call> ajude.\n</think>\n\n" + CHAMADA_LER
        eventos = list(motor.generate(pedido(tools=FERRAMENTAS_REAL)))
        self.assertEqual(texto_de(eventos), "")
        self.assertEqual("".join(e["delta"] for e in eventos if e["type"] == "thinking"), "Talvez <tool_call> ajude.")
        self.assertEqual([e["type"] for e in eventos if e["type"] in ("thinking", "tool_call")][-1], "tool_call")
        self.assertEqual(eventos[-1]["reason"], "tool_call")
        motor.shut_down()
        self.residente.resposta = "Vou ver.\n</think>\n\nPronto."
        eventos = list(motor.generate(pedido(tools=FERRAMENTAS_REAL)))
        self.assertEqual("".join(e["delta"] for e in eventos if e["type"] == "thinking"), "Vou ver.")
        self.assertEqual(texto_de(eventos), "Pronto.")
        self.assertEqual(eventos[-1]["reason"], "end_turn")
        motor.shut_down()
        self.residente.resposta = "Vou ler.\n" + CHAMADA_LER
        eventos = list(motor.generate(pedido(tools=FERRAMENTAS_REAL,
                                          template_variables={"enable_thinking": False})))
        self.assertFalse(any(e["type"] == "thinking" for e in eventos))
        self.assertEqual(texto_de(eventos), "Vou ler.")
        self.assertEqual(eventos[-1]["reason"], "tool_call")

    def test_chamada_cortada_por_max_tokens_cai_para_texto(self):
        """Chamada sem fechar no fim volta como texto, com motivo max_tokens e diagnóstico no `fim`.

        @return None
        @llmdoc O texto devolvido é exatamente o que o motor gerou.
        """
        self.residente.resposta = CHAMADA_LER
        motor = self.criar()
        eventos = list(motor.generate(pedido(tools=FERRAMENTAS_REAL, max_tokens=20)))
        self.assertEqual(eventos[-1]["reason"], "max_tokens", eventos[-1])
        self.assertEqual(texto_de(eventos), CHAMADA_LER[:20])
        self.assertEqual(eventos[-1]["tool_diagnostics"], ["call without </tool_call> at the end of generation"])
        self.assertFalse(any(e["type"] == "tool_call" for e in eventos))

    def test_contar_tokens_com_ferramentas(self):
        """contar_tokens repassa as ferramentas ao template.

        @return None
        @llmdoc Ferramentas inválidas são ValueError.
        """
        tokenizador = TokenizadorFalso()
        motor = self.criar(tokenizador=tokenizador)
        motor.count_tokens(pedido("oi", tools=FERRAMENTAS_REAL))
        self.assertEqual(tokenizador.ultima_chamada["ferramentas"], FERRAMENTAS_REAL)
        with self.assertRaises(ValueError):
            motor.count_tokens(pedido("oi", tools=[{"type": "web"}]))

    def test_contar_tokens_com_escolha_forcada(self):
        """contar_tokens com escolha específica monta o mesmo prompt da geração: prefixo e raciocínio desligado (A2).

        @return None
        @llmdoc A contagem é igual ao `tokens_prompt` do `inicio` da geração com a mesma escolha; escolha fora da
                lista é ValueError.
        """
        self.residente.resposta = "<parameter=caminho>\n/c\n</parameter>\n</function>\n</tool_call>"
        tokenizador = TokenizadorFalso(raciocinio=True)
        motor = self.criar(tokenizador=tokenizador)
        escolha = {"type": "specific", "name": "ler"}
        contado = motor.count_tokens(pedido(tools=FERRAMENTAS_REAL, tool_choice=escolha))
        self.assertEqual(tokenizador.ultima_chamada["prefixo_resposta"], "<tool_call>\n<function=ler>\n")
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], {"enable_thinking": False})
        self.assertGreater(contado, motor.count_tokens(pedido(tools=FERRAMENTAS_REAL)))
        self.assertIsNone(tokenizador.ultima_chamada["variaveis_template"])
        eventos = list(motor.generate(pedido(tools=FERRAMENTAS_REAL, tool_choice=escolha)))
        self.assertEqual(eventos[0]["prompt_tokens"], contado)
        with self.assertRaises(ValueError):
            motor.count_tokens(pedido(tools=FERRAMENTAS_REAL,
                                       tool_choice={"type": "specific", "name": "outra"}))

    def test_contar_tokens_com_variaveis_do_pedido(self):
        """contar_tokens leva ao template as mesmas variáveis do pedido que a geração leva (raciocínio desligado).

        @return None
        @llmdoc Com `enable_thinking` falso no pedido, a contagem e a geração montam o prompt com as mesmas variáveis;
                sem variáveis, a contagem segue o padrão do servidor (None ao template).
        """
        tokenizador = TokenizadorFalso(raciocinio=True)
        motor = self.criar(tokenizador=tokenizador)
        desligado = {"enable_thinking": False}
        contado = motor.count_tokens(dict(pedido(), template_variables=desligado))
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], desligado)
        eventos = list(motor.generate(dict(pedido(), template_variables=desligado)))
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], desligado)
        self.assertEqual(eventos[0]["prompt_tokens"], contado)
        motor.count_tokens(pedido())
        self.assertIsNone(tokenizador.ultima_chamada["variaveis_template"])

    def pedido_com_total(self, motor: MotorReal, total: int, max_tokens: int | None = 10) -> dict:
        """Pedido cujo prompt tem exatamente `total` tokens no tokenizador falso.

        @param motor motor que conta os tokens.
        @param total tokens desejados.
        @param max_tokens limite de saída do pedido; None tira o campo do pedido.
        @return dict pedido.
        @llmdoc Um caractere por token: desconta o que o template acrescenta em volta do conteúdo.
        """
        moldura = motor.count_tokens(pedido(""))
        resultado = pedido("z" * (total - moldura), max_tokens=max_tokens)
        if max_tokens is None:
            del resultado["max_tokens"]
        self.assertEqual(motor.count_tokens(resultado), total)
        return resultado

    def test_saida_excedida_vira_400_em_fluxo_pelos_tradutores(self):
        """`max_tokens` acima de 32000 sofre clamp seguro (200 SSE); prompt >= contexto continua 400 JSON sem troca.

        @return None
        @llmdoc A conferência prévia (`check_request`) roda antes de o tradutor abrir o SSE: pedidos com
                `max_tokens: 32001` em prompt curto passam com clamp seguro ao contexto, enquanto prompts que ocupam
                o contexto inteiro continuam saindo como 400 `context_length_exceeded` sem abrir troca.
        """
        from llm_http_server.metrics.registry import Registry
        from llm_http_server.core.queue import MultiplexedQueue
        from llm_http_server.translators import anthropic, openai

        registro = Registry(str(self.pasta / "metricas.sqlite"), automatic_writes=False)
        self.addCleanup(registro.close)
        motor = self.criar()
        fila = MultiplexedQueue(motor, registro)
        mensagens_curtas = [{"role": "user", "content": "Oi"}]
        # 1. max_tokens > 32000 sofre clamp seguro (não dá 400!)
        resp_ok = openai.chat_completions(contexto_da_rota({"model": "Qwen3.8-Flash-Next", "max_tokens": 64000,
                                                          "messages": mensagens_curtas, "stream": False}, fila))
        self.assertEqual(resp_ok["status"], 200, resp_ok)
        self.assertIn("timings", resp_ok["json"])
        motor.shut_down()
        self.residente.pedidos.clear()
        # 2. Prompt ocupando o contexto inteiro continua 400 JSON em todas as rotas
        mensagens_cheias = [{"role": "user", "content": "z" * CONTEXTO}]
        ferramenta_anthropic = {"name": "ler", "input_schema": FERRAMENTAS_REAL[0]["function"]["parameters"]}
        chamadas = ((anthropic.handle_messages, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias}),
                    (anthropic.handle_messages, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias,
                                                  "tools": [ferramenta_anthropic]}),
                    (openai.chat_completions, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias}),
                    (openai.chat_completions, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias,
                                               "tools": FERRAMENTAS_REAL}),
                    (openai.completions, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "prompt": "z" * CONTEXTO}))
        for funcao, corpo in chamadas:
            resposta = funcao(contexto_da_rota(dict(corpo, stream=True), fila))
            self.assertEqual(resposta["status"], 400, (funcao.__name__, "tools" in corpo))
            self.assertNotIn("sse", resposta)
            self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
            if funcao is not anthropic.handle_messages:
                self.assertEqual(resposta["json"]["error"]["code"], "context_length_exceeded")
        self.assertEqual(self.residente.pedidos, [])
        self.assertEqual(motor.state()["state"], "idle")

    def test_max_tokens_32000_cabe_no_contexto(self):
        """`max_tokens` 32000 com prompt de 33536 tokens (soma 65536) é atendido; com 33537 é recusado pelo contexto.

        @return None
        @llmdoc `max_tokens` igual à saída máxima (32000) é aceito; o limite seguinte é o contexto do residente. O
                fim chega pelo EOS da resposta do falso.
        """
        motor = self.criar()
        eventos = list(motor.generate(self.pedido_com_total(motor, 33536, max_tokens=32000)))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertEqual(eventos[-1]["reason"], "end_turn")
        motor.shut_down()
        self.residente.pedidos.clear()
        eventos = list(motor.generate(self.pedido_com_total(motor, 33537, max_tokens=32000)))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 33537 tokens + max_tokens 32000 = 65537 tokens", eventos[0]["message"])

    def test_raciocinio_separado_sem_ferramentas(self):
        """Com raciocínio aberto no prompt, o texto antes de `</think>` vira `raciocinio` e o resto vira `texto`.

        @return None
        @llmdoc `enable_thinking=false` no pedido desliga a separação: a resposta inteira é texto, mesmo com a marca.
        """
        self.residente.resposta = "Pensei bem.\n</think>\n\nResposta final."
        motor = self.criar(tokenizador=TokenizadorFalso(raciocinio=True))
        eventos = list(motor.generate(pedido()))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertEqual("".join(e["delta"] for e in eventos if e["type"] == "thinking"), "Pensei bem.")
        self.assertEqual(texto_de(eventos), "Resposta final.")
        self.assertEqual(eventos[-1]["output_tokens"], len(self.residente.resposta))
        eventos = list(motor.generate(pedido(template_variables={"enable_thinking": False})))
        self.assertNotIn("thinking", [e["type"] for e in eventos])
        self.assertEqual(texto_de(eventos), self.residente.resposta)

    # ------------------------------------------------------------------ sessão aberta (FRENTE-SESSAO)

    # ------------------------------------------------------------------ junção KV + sessão (JUNCAO-KV-SESSAO)

    # ------------------------------------------------------------------ cessão à fila da GPU (E17)

    def esperar(self, condicao, prazo_s: float = 5.0) -> bool:
        """Espera uma condição ficar verdadeira.

        @param condicao chamável sem argumentos.
        @param prazo_s prazo em segundos.
        @return bool valor final da condição.
        @llmdoc Sondagem de 20 ms; o vigia dos testes roda de 50 em 50 ms.
        """
        limite = time.monotonic() + prazo_s
        while not condicao() and time.monotonic() < limite:
            time.sleep(0.02)
        return condicao()

    def motor_com_vigia(self, sinais: list, **extra) -> MotorReal:
        """MotorReal de uma vaga com ociosidade longa e vigia rápido sobre uma sonda falsa.

        @param sinais lista mutável: a sonda devolve o último item (texto = motivo, None = nada, exceção = falha).
        @param extra parâmetros extras de `criar`.
        @return MotorReal
        @llmdoc A ociosidade de 600 s garante que só o vigia pode fechar a sessão durante o teste.
        """
        def sonda():
            """Sonda falsa da fila.

            @return str|None último sinal da lista.
            @throws ErroSonda quando o último sinal é uma exceção.
            @llmdoc Lê a lista a cada chamada.
            """
            sinal = sinais[-1]
            if isinstance(sinal, Exception):
                raise sinal
            return sinal

        opcoes = {"liberar_apos_ocioso_s": 600.0, "intervalo_cessao_s": 0.05, "sonda_fila": sonda}
        opcoes.update(extra)
        return self.criar(**opcoes)

    def test_sessao_sem_sinal_fica_viva_entre_turnos_e_reaproveita(self):
        """Sem rodada da GPU pedindo, a sessão sobrevive à pausa entre turnos: uma troca, base 8192 no segundo."""
        motor = self.motor_com_vigia([None])
        primeiro = list(motor.generate(self.pedido_com_total(motor, 8232)))
        time.sleep(0.4)
        segundo = list(motor.generate(self.pedido_com_total(motor, 16684)))
        self.assertEqual([primeiro[-1]["type"], segundo[-1]["type"]], ["end", "end"], segundo[-1])
        self.assertEqual(segundo[-1]["real_engine"]["reused_tokens"], 8192)
        self.assertEqual(len(self.residente.trocas), 1)
        detalhe = motor.state()["real_engine"]
        self.assertEqual((detalhe["session"], detalhe["gpu_lock"], detalhe["yield"]), ("ready", True, None))
        self.assertEqual((detalhe["release_after_idle_s"], detalhe["yield_interval_s"]), (600.0, 0.05))

    def test_cessao_fecha_a_sessao_ociosa_e_recusa_troca_nova_enquanto_a_fila_pede(self):
        """Com a fila pedindo: EOF limpo, trava solta, estado do jeito que o http_ocioso das filas exige e 503 lógico."""
        sinais = [None]
        motor = self.motor_com_vigia(sinais)
        list(motor.generate(self.pedido_com_total(motor, 8232)))
        sinais.append("GPU queue run ahead (TESTE, PID 1)")
        self.assertTrue(self.esperar(lambda: self.residente.trocas[0]["codigo"] == 0 and self.trava_livre()))
        estado = motor.state()
        self.assertEqual((estado["state"], estado["queue"], estado["current_request"]), ("idle", 0, None))
        self.assertEqual((estado["real_engine"]["session"], estado["real_engine"]["gpu_lock"]), ("absent", False))
        self.assertNotEqual(estado["real_engine"]["contaminated"], True)
        self.assertIn("TESTE", estado["real_engine"]["yield"]["reason"])
        self.assertEqual(estado["prefix_cache"]["saved_position"], 0)
        recusado = list(motor.generate(self.pedido_com_total(motor, 16684)))
        self.assertEqual(recusado[-1]["type"], "error", recusado[-1])
        self.assertIn("bench yielded to the GPU queue", recusado[-1]["message"])
        self.assertEqual(motor.state()["state"], "idle")
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertTrue(self.trava_livre())
        sinais.append(None)
        seguinte = list(motor.generate(self.pedido_com_total(motor, 16684)))
        self.assertEqual(seguinte[-1]["type"], "end", seguinte[-1])
        self.assertEqual(seguinte[-1]["real_engine"]["reused_tokens"], 0)
        self.assertEqual(len(self.residente.trocas), 2)
        self.assertIsNone(motor.state()["real_engine"]["yield"])

    def test_cessao_com_sonda_em_falha_cede_com_motivo_explicito(self):
        """Sonda que falha sempre (também na releitura) conta como pedido da fila: a sessão cede e o motivo diz a falha."""
        sinais = [None]
        motor = self.motor_com_vigia(sinais)
        list(motor.generate(self.pedido_com_total(motor, 3000)))
        sinais.append(ErroSonda("wsl.exe missing"))
        self.assertTrue(self.esperar(lambda: self.trava_livre() and motor.state()["real_engine"]["yield"]))
        self.assertIn("queue probe failed twice in a row (wsl.exe missing; reread: wsl.exe missing)",
                      motor.state()["real_engine"]["yield"]["reason"])
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)

    @staticmethod
    def sonda_roteirizada(respostas: list) -> tuple:
        """Sonda falsa que devolve as respostas na ordem, uma por chamada, e conta as chamadas.

        @param respostas lista consumida do início: texto = motivo, None = nada, exceção = falha.
        @return tuple (sonda chamável, lista em que cada chamada acrescenta a resposta usada).
        @llmdoc Chamada além do roteiro levanta AssertionError (não é ErroSonda, então não vira cessão): o teste
                vê que a sonda foi consultada mais vezes do que o previsto.
        """
        chamadas = []

        def sonda():
            """Próxima resposta do roteiro.

            @return str|None resposta da vez.
            @throws ErroSonda quando a resposta da vez é uma falha; AssertionError com o roteiro esgotado.
            @llmdoc Registra a resposta em `chamadas` antes de devolvê-la ou levantá-la.
            """
            if not respostas:
                raise AssertionError("probe queried beyond the script")
            resposta = respostas.pop(0)
            chamadas.append(resposta)
            if isinstance(resposta, Exception):
                raise resposta
            return resposta

        return sonda, chamadas

    def test_vigia_com_falha_unica_da_sonda_rele_e_nao_cede(self):
        """Falha uma vez e a releitura imediata responde sem pedido: a sessão fica, sem cessão."""
        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("TimeoutExpired"), None])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        self.assertEqual(list(motor.generate(self.pedido_com_total(motor, 3000)))[-1]["type"], "end")
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(len(chamadas), 3)
        detalhe = motor.state()["real_engine"]
        self.assertEqual((detalhe["session"], detalhe["gpu_lock"], detalhe["yield"]), ("ready", True, None))

    def test_vigia_com_falha_unica_e_releitura_com_pedido_cede_pelo_pedido(self):
        """Falha uma vez e a releitura vê a fila pedindo: cede com o motivo da releitura, não com o da falha."""
        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("TimeoutExpired"), "manual bench request (t)"])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.generate(self.pedido_com_total(motor, 3000)))
        self.assertEqual(motor._ceder_se_preciso(), "manual bench request (t)")
        self.assertEqual(len(chamadas), 3)
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")
        self.assertTrue(self.trava_livre())

    def test_vigia_com_falha_dupla_da_sonda_cede(self):
        """Falha e a releitura falha de novo: a sessão cede, com os dois erros no motivo."""
        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("TimeoutExpired 1"), ErroSonda("TimeoutExpired 2")])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.generate(self.pedido_com_total(motor, 3000)))
        motivo = motor._ceder_se_preciso()
        self.assertEqual(motivo, "queue probe failed twice in a row (TimeoutExpired 1; reread: "
                                 "TimeoutExpired 2)")
        self.assertEqual(len(chamadas), 3)
        self.assertEqual(motor.state()["real_engine"]["yield"]["reason"], motivo)
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())

    def test_tique_do_vigia_com_excecao_inesperada_cede_e_registra(self):
        """Exceção que não é ErroSonda na sonda: o tique cede pela falha, sem reler, e a descrição vai ao estado."""
        erro = UnicodeDecodeError("ascii", b"\xff", 0, 1, "ordinal not in range(128)")
        sonda, chamadas = self.sonda_roteirizada([None, erro])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.generate(self.pedido_com_total(motor, 3000)))
        motivo = motor._tique_vigia()
        self.assertTrue(motivo.startswith("yield watcher failed (UnicodeDecodeError: "), motivo)
        self.assertEqual(len(chamadas), 2)
        detalhe = motor.state()["real_engine"]
        self.assertEqual((detalhe["session"], detalhe["yield"]["reason"], detalhe["last_error"]),
                         ("absent", motivo, motivo))
        self.assertTrue(self.trava_livre())

    def test_vigia_sobrevive_a_excecao_em_todo_tique(self):
        """Com a cessão levantando sempre, a thread do vigia segue viva tique após tique e registra as duas falhas."""
        motor = self.motor_com_vigia([None])
        tiques = []

        def ceder(motivo_imposto=None):
            """Cessão que sempre levanta.

            @param motivo_imposto motivo da cessão forçada pelo tique.
            @return None
            @throws RuntimeError sempre.
            @llmdoc Conta só as chamadas normais, uma por tique.
            """
            if motivo_imposto is None:
                tiques.append(1)
            raise RuntimeError("broken yield %d" % len(tiques))

        motor._ceder_se_preciso = ceder
        motor.intervalo_cessao_s = 0.01
        motor._iniciar_vigia()
        self.assertTrue(self.esperar(lambda: len(tiques) >= 3))
        self.assertTrue(motor._vigia.is_alive())
        self.assertIn("forced yield failed (RuntimeError: broken yield", motor.state()["real_engine"]["last_error"])
        motor._parar_vigia.set()
        motor._vigia.join(timeout=5.0)
        self.assertFalse(motor._vigia.is_alive())

    def test_vigia_com_sonda_que_responde_nao_cede_nem_rele(self):
        """Sonda que responde sem pedido: nada muda e não há releitura (uma chamada por consulta)."""
        sonda, chamadas = self.sonda_roteirizada([None, None])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.generate(self.pedido_com_total(motor, 3000)))
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(chamadas, [None, None])
        self.assertEqual(motor.state()["real_engine"]["session"], "ready")

    def test_admissao_com_falha_unica_da_sonda_abre_a_troca(self):
        """Na abertura de troca nova, falha uma vez e a releitura responde sem pedido: a troca abre e o pedido sai."""
        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired"), None])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.generate(self.pedido_com_total(motor, 3000)))
        self.assertEqual(eventos[-1]["type"], "end", eventos[-1])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 1))
        self.assertIsNone(motor.state()["real_engine"]["yield"])

    def test_admissao_com_falha_dupla_da_sonda_recusa_a_troca(self):
        """Na abertura de troca nova, falha e a releitura falha: BancadaOcupada, motor ocioso, sem troca."""
        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired 1"), ErroSonda("TimeoutExpired 2")])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.generate(self.pedido_com_total(motor, 3000)))
        self.assertEqual(eventos[-1]["type"], "error", eventos[-1])
        self.assertIn("bench yielded to the GPU queue: queue probe failed twice in a row",
                      eventos[-1]["message"])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 0))
        self.assertEqual(motor.state()["state"], "idle")
        self.assertEqual(motor.state()["real_engine"]["session"], "absent")

    def test_vigia_so_liga_com_a_politica_de_ociosidade(self):
        """Construído sem política (partida autenticada do HTTP), o vigia não nasce; com ela nasce e para no desligar."""
        motor = self.motor_com_vigia([None], liberar_apos_ocioso_s=None)
        self.assertIsNone(motor._vigia)
        self.assertTrue(motor.state()["real_engine"]["gpu_lock"])
        motor.liberar_apos_ocioso_s = 600.0
        motor._agendar_liberacao()
        self.assertTrue(motor._vigia.is_alive())
        self.assertEqual(motor.state()["real_engine"]["release_after_idle_s"], 600.0)
        motor.shut_down()
        motor._vigia.join(2)
        self.assertFalse(motor._vigia.is_alive())
        with self.assertRaises(ValueError):
            self.criar(intervalo_cessao_s=0)


class TestesEncerrarTroca(unittest.TestCase):
    """`SessaoTroca.encerrar` com a resposta final do residente.

    @llmdoc Sem residente nem transporte: a sessão nasce sem canal, pipes e thread, e o teste põe a resposta final
            direto em `final`, como `_esperar_final` faria. Só `etapa`, `codigo` e `contaminado` decidem.
    """

    def setUp(self):
        """Pasta temporária para o caminho do stderr (não é criado).

        @return None
        @llmdoc `encerrar` sem pipes nem thread não toca no stderr.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.addCleanup(self._pasta.cleanup)

    def encerrar_com(self, final: dict | None) -> dict:
        """Encerra uma sessão cuja resposta final é `final`.

        @param final resposta final do residente, ou None (nenhuma resposta).
        @return dict a resposta devolvida por `encerrar`.
        @throws ErroResidente resposta final fora do contrato.
        @llmdoc A sessão não foi aberta: `escrita`, `_fio` e `canal` ficam None.
        """
        sessao = SessaoTroca(None, {}, "C:\\mk395\\build\\X\\mk395_motor.dll", argv_lote_base(CONTEXTO),
                             Path(self._pasta.name) / "stderr.txt", "teste", 1.0)
        sessao.final = final
        return sessao.encerrar(prazo=1.0)

    def test_fim_do_contrato_encerra(self):
        """`fim` com código 0 e sem contaminação encerra sem erro."""
        final = {"etapa": "fim", "troca": 1, "codigo": 0, "executou": True, "descarregado": True,
                 "contaminado": False, "motivo": ""}
        self.assertEqual(self.encerrar_com(final), final)

    def test_fim_fora_do_contrato_continua_recusado(self):
        """Código diferente de 0, contaminação, etapa errada ou nenhuma resposta: ErroResidente."""
        for final in ({"etapa": "fim", "codigo": 1, "contaminado": False},
                      {"etapa": "fim", "codigo": 0, "contaminado": True},
                      {"etapa": "fim", "codigo": 0},
                      {"etapa": "canal", "erro": "EOF"},
                      None):
            with self.assertRaises(ErroResidente, msg=repr(final)):
                self.encerrar_com(final)


class TestesSaidaForaProtocolo(unittest.TestCase):
    """`SessaoTroca`: drenagem do pipe de saída sem bloquear e linhas citadas só do intervalo da falha.

    @llmdoc A sessão nasce sem residente: o teste põe direto o leitor (par de sockets ou BytesIO) e o transporte
            TCP de teste, que espia o canal como o PeekNamedPipe do TransporteWin32.
    """

    def setUp(self):
        """Pasta temporária da troca.

        @return None
        @llmdoc O arquivo de saída fora do protocolo nasce nela.
        """
        self._pasta = tempfile.TemporaryDirectory()
        self.addCleanup(self._pasta.cleanup)
        self.pasta = Path(self._pasta.name)

    def sessao(self) -> SessaoTroca:
        """Sessão sem canal nem pipes, com o transporte TCP de teste.

        @return SessaoTroca
        @llmdoc `leitura` e `escrita` são postas pelo teste; a pasta da troca é criada aqui, como faz o `abrir`.
        """
        (self.pasta / "switch").mkdir(exist_ok=True)
        return SessaoTroca(TransporteTCP(None), {}, "C:\\mk395\\build\\X\\mk395_motor.dll", argv_lote_base(CONTEXTO),
                           self.pasta / "switch" / "stderr-HOST.bin", "teste", 1.0)

    def par_aberto(self, sessao: SessaoTroca, dados: bytes) -> socket.socket:
        """Liga a leitura da sessão a um socket cujo outro lado escreve `dados` e continua aberto.

        @param sessao sessão do teste.
        @param dados bytes já escritos pelo "motor".
        @return socket o lado do motor, aberto (o teste fecha).
        @llmdoc Imita o residente que não fecha o pipe depois do `fim`.
        """
        nosso, motor = socket.socketpair()
        self.addCleanup(motor.close)
        motor.sendall(dados)
        sessao.leitura = nosso.makefile("rb")
        nosso.close()
        return motor

    def test_pipe_aberto_sem_dados_nao_prende_a_drenagem_nem_o_fechar(self):
        """Leitor que bloquearia: a drenagem volta no prazo, anota o pipe aberto e o `fechar` volta na hora."""
        sessao = self.sessao()
        self.par_aberto(sessao, b"RESULTADO host failed with exception: load\npartial without newline")
        inicio = time.monotonic()
        linhas = sessao.drenar_saida(prazo=0.3)
        self.assertLess(time.monotonic() - inicio, 2.0)
        self.assertEqual(linhas, ["RESULTADO host failed with exception: load", "partial without newline",
                                  "(protocol output still open after 0.3 s; stopped reading)"])
        inicio = time.monotonic()
        sessao.fechar()
        self.assertLess(time.monotonic() - inicio, 1.0)
        self.assertEqual(sessao.caminho_fora_protocolo.read_text(encoding="utf-8"),
                         "RESULTADO host failed with exception: load\npartial without newline\n")

    def test_pipe_fechado_drena_ate_o_eof(self):
        """Residente que fecha o pipe: a drenagem lê tudo e para no EOF, sem nota de prazo."""
        sessao = self.sessao()
        motor = self.par_aberto(sessao, b"RESULTADO host failed with exception: x\n")
        motor.close()
        self.assertEqual(sessao.drenar_saida(prazo=5.0), ["RESULTADO host failed with exception: x"])
        sessao.fechar()

    def test_erro_cita_so_as_linhas_da_chamada(self):
        """A linha de sucesso lida por um comando anterior fica no arquivo, mas não no erro de um comando seguinte."""
        sessao = self.sessao()
        sessao.escrita = io.BytesIO()
        sessao.leitura = io.BufferedReader(io.BytesIO(
            b"RESULTADO resident load ok bancos_peso=3\nargmax 7\nRESULTADO host failed with exception: late\n"))
        self.assertEqual(sessao.comando_bruto("passo 0 0"), "argmax 7")
        with self.assertRaises(ErroResidente) as caso:
            sessao.comando_bruto("passo 0 1")
        mensagem = str(caso.exception)
        self.assertIn("RESULTADO host failed with exception: late", mensagem)
        self.assertNotIn("resident load ok", mensagem)
        self.assertEqual(sessao.caminho_fora_protocolo.read_text(encoding="utf-8"),
                         "RESULTADO resident load ok bancos_peso=3\nRESULTADO host failed with exception: late\n")
        # Erro seguinte sem linhas novas (o `encerrar` depois deste EOF): aponta o arquivo, sem negar a saída.
        seguinte = sessao.com_saida_fora_protocolo("exchange ended outside the contract", [])
        self.assertIn("earlier lines of this exchange in %s" % sessao.caminho_fora_protocolo, seguinte)
        self.assertNotIn("resident load ok", seguinte)

    def test_troca_sem_saida_fora_do_protocolo_diz_que_nao_houve(self):
        """Sem nenhuma linha na troca, o erro diz que o motor não escreveu nada fora do protocolo."""
        self.assertEqual(self.sessao().com_saida_fora_protocolo("x", []), "x; no engine output outside the protocol")


class TestesFuncoesPuras(unittest.TestCase):
    """Funções sem residente: métricas do stderr, variáveis do template e texto da recusa.

    @llmdoc As linhas de métrica são reais, copiadas de uma captura da triagem.
    """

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
                "perfis_vagas": {"1": gravar_perfil(Path(pasta), 1, CONTEXTO)},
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
                    m_nt.shut_down()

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
                m_kw_vazio.shut_down()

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
                m_typo.shut_down()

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
                m_on.shut_down()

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
                m_eff.shut_down()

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

    def test_metricas_de_linhas_reais(self):
        """Faltas do Engram e drafts aceitos do MTP, só das linhas da vaga pedida."""
        metricas = extrair_metricas_stderr(LINHAS_REAIS, 1)
        self.assertEqual(metricas["engram_faltas"], 24303 + 16831)
        self.assertEqual(metricas["mtp_drafts_aceitos"], 4)
        self.assertEqual(metricas["mtp_verificacoes"], 2)

    def test_metricas_ausentes_ficam_none(self):
        """Sem linhas, nada é inventado."""
        metricas = extrair_metricas_stderr("serve carga ok\n", 0)
        self.assertIsNone(metricas["engram_faltas"])
        self.assertIsNone(metricas["mtp_drafts_aceitos"])

    def test_recusa_diz_o_escopo(self):
        """A mensagem da recusa diz a vaga e que a troca continua."""
        self.assertEqual(RecusaMotor("x", vaga=1).event()["message"],
                         "engine refused the request in batch slot 1 (the exchange continues) without changing state: x")


if __name__ == "__main__":
    unittest.main()
