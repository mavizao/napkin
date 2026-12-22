"""Testes do adaptador do motor real contra um residente falso, sem GPU e sem o residente de verdade.

Responsabilidades:
- Oferecer um residente falso que fala o mesmo protocolo do `residente_pesos.exe`: canal de controle com uma linha
  JSON por pedido (`estado`, `motor`, `encerrar`), resposta `conectar` com os dois canais da troca, protocolo de linha
  do serve (`bloco`, `passo`, `mtp`, `fim`), stderr da troca com a linha de prontidão e as linhas de métrica, e
  resposta `fim` quando a entrada fecha. O transporte é TCP local no lugar dos pipes nomeados do Windows.
- Conferir eventos, texto em fluxo, motivos de fim, métricas do stderr, estado, cancelamento sem quebrar o
  protocolo, liberação por ociosidade, os três modos (sessão contínua, troca por requisição e sessão aberta, com a
  recusa por requisição e os pedaços do M8B), o reaproveitamento do KV do prefixo na sessão aberta (JUNCAO-KV-SESSAO:
  cabeçalho com base e fnv, plano cortado na guarda, turno curto, prompt divergente, recusas) e as guardas de
  cooperação (residente contaminado, trava da GPU ocupada); o argv com hsaco e pesos diferentes do registro sobe,
  porque nada o compara com a carga, e o campo `pasta_pesos` da configuração é recusado.
- Conferir o fim da troca nas duas gerações do residente: o da base B (ROCm 10.2) sem `hash_depois` e o das produções
  10.1 com `hash_antes` e `hash_depois`, que não são lidos (`SessaoTroca.encerrar`).
- Conferir a chamada de ferramentas no motor real: ferramentas, histórico e prefixo forçado entregues ao tokenizador,
  evento `chamada`, raciocínio aberto, queda para texto por `max_tokens`, `contar_tokens` com o mesmo prefixo
  forçado e raciocínio desligado da geração, e o prompt longo com ferramentas pela rota em pedaços do 262k.
- Conferir as recusas de pedido inválido antes da troca (contexto excedido e saída acima de 32000), inclusive pelo
  caminho inteiro de tradutor e fila até o 400, com e sem ferramentas, o limite pelo contexto carregado (32768 e 262144) e as duas rotas do
  executor M8B na troca por requisição: linha única até 19600 tokens de prefixo e pedaços de 8192 acima disso.
- Conferir a regra do contexto acima de 262144 no start: uma vaga com 1048576 sobe com os pesos que o permitem, e o
  contexto acima do `max_position_embeddings` ou sem `config.json` legível é recusado antes do residente e da trava.
- Conferir a sessão aberta com reaproveitamento do KV no contexto de 262144 (E17-262K-SESSAO): turno acima de 19600
  tokens em pedaços de 8192 a partir da base e cabeçalho acima de 32767 aceito.

@package testes
@llmdoc Testes unittest (biblioteca padrão) de napkin/server/motor/real.py. O tokenizador falso usa um ID por
        caractere (ponto de código) e o EOS 0. Nada aqui abre pipe nomeado, residente ou GPU.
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
from llm_http_server.contract import CHAVES_METRICAS, SAIDA_MAXIMA
from napkin.server.motor.cessao import SondaFilaGPU
from napkin.server.motor.real import (
    PEDACO_M8B,
    PREFIXO_MAXIMO_BLOCO_UNICO,
    ContextoForaDaRegra,
    ErroResidente,
    LimiteDosPesosIlegivel,
    MotorReal,
    RecusaMotor,
    SessaoTroca,
    TravaGPU,
    extrair_metricas_stderr,
    plano_prefill,
    prefixo_grande_texto,
    usa_pedacos_M8B,
)
from napkin.server.motor.prefixo_kv import fnv1a64_ids, plano_prefill_reaproveitado

EOS = 0
RESPOSTA = "Olá, mundo! Tudo certo por aqui."
FERRAMENTAS_REAL = [{"type": "function", "function": {"name": "ler", "parameters": {
    "type": "object", "properties": {"caminho": {"type": "string"}, "linhas": {"type": "integer"}}}}}]
CHAMADA_LER = ("<tool_call>\n<function=ler>\n<parameter=caminho>\n/b\n</parameter>\n<parameter=linhas>\n3\n"
               "</parameter>\n</function>\n</tool_call>")
PESOS = "C:\\mk395\\pesos"
MTP = ["programa_mtp=v.mkg1", "manifesto_mtp=v.tsv", "programa_draft=d.mkg1", "manifesto_draft=d.tsv",
       "programa_publicar=p.mkg1", "manifesto_publicar=p.tsv"]
ARGV_CONTINUO = ["C:\\host\\mk395_host.exe", "pesos=" + PESOS, "modo=serve", "programa=m1.mkg1",
                 "manifesto=m1.tsv", *MTP, "contexto=32768", "prefill64=b64.mkg1", "manifesto64=b64.tsv"]
ARGV_POR_REQUISICAO = ["C:\\host\\mk395_host.exe", "pesos=" + PESOS, "modo=serve", "programa=m1.mkg1",
                       "manifesto=m1.tsv", *MTP, "redraft_diretorio=C:\\redraft", "draft_cabeca=inteira",
                       "contexto=32768", "quente_linhas=100000000", "prefill_grande=2048", "prefill_NPU=entrada",
                       "prefill_NPU_camadas=0", "prefill_NPU_diretorio=C:\\npu", "prefill_NPU_fontes=abc"]
ARGV_M8B = ARGV_POR_REQUISICAO + ["prefill_M8B=sim"]
ARGV_SESSAO = ARGV_POR_REQUISICAO + ["prefill_sessao=aberta"]
ARGV_SESSAO_M8B = ARGV_SESSAO + ["prefill_M8B=sim", "prefill_pedaco_M8B=8192"]
ARGV_SESSAO_KV = ARGV_SESSAO_M8B + ["prefill_prefixo_reaproveitado=sessao"]
CONTEXTO_262K = 262144


def para_262k(argv: list[str]) -> list[str]:
    """Troca no argv o par contexto/S de 32768 pelo do 262144 e acrescenta o teto de bancos do 262k.

    @param argv argv de serve com `contexto=32768` e `quente_linhas=100000000`.
    @return list[str] argv com `contexto=262144`, `quente_linhas=16000000` e `prefill_estacionamento_bancos=1`.
    @llmdoc Mesmo argv do manifesto candidato do 262k (CONTEXTO-262K-20261125/producao-262k).
    """
    return [a.replace("contexto=32768", "contexto=262144").replace("quente_linhas=100000000",
                                                                   "quente_linhas=16000000")
            for a in argv] + ["prefill_estacionamento_bancos=1"]


ARGV_M8B_262K = para_262k(ARGV_M8B)
ARGV_SESSAO_KV_262K = para_262k(ARGV_SESSAO_KV)

# Linhas reais do stderr de uma captura da triagem 1131 (TRIAGEM-1131-abertura-bloco1-v1-PROSA-r1-A1), cortadas.
LINHAS_REAIS = """\
serve MTP pronto k=3 prefill_formas=0 prefill_grande=2048 redraft_formas=11 cabeca_draft=inteira cap=16
engram_leitura_linhas requisicao=0 posicao=0 inicio_preparar_HOST_ns=412668254435300 fim_preparar_HOST_ns=412668288645800 faltas=24303 fatias=16 escopo=thread_auxiliar_preparar_com_plano_e_linhas
perfil_HOST_E3 fase=Engram_espera_linhas_auxiliar requisicao=0 bloco=1 p=0 M=2048 indice=27 commandID=0 inicio_HOST_ns=412668325306300 fim_HOST_ns=412668325311000 parede_HOST_ns=4700 bytes_logicos=0
engram_leitura_linhas requisicao=0 posicao=2048 inicio_preparar_HOST_ns=412669730324300 fim_preparar_HOST_ns=412669749417600 faltas=16831 fatias=16 escopo=thread_auxiliar_preparar_com_plano_e_linhas
mtp verificado posicao=8000 drafts_aceitos=1 comprometidos=2 limite=4
mtp tempos posicao=8000 aceitos=1 comprometidos=2 drafts_ms=7.165 verify_ms=459.700 passo_ms=467.518
mtp verificado posicao=8002 drafts_aceitos=3 comprometidos=4 limite=4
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
    """Residente falso com o protocolo do `residente_pesos.exe` sobre TCP local.

    @llmdoc Registra cada pedido de controle e cada linha de protocolo recebida. Saída do contrato (posição errada,
            `fim` antes do prompt no modo texto, EOF sem o último `fim`) termina a troca com código 1 e contamina,
            como o residente real. Com `recusar_linha`, imita a DLL com a recusa limpa: responde `recusado <motivo>`
            à primeira linha da troca e a toda linha seguinte, e o EOF sem nenhum `fim` termina com código 0. Com
            `prefill_sessao=aberta` no argv fala o protocolo da sessão aberta (`_servir_sessao`), em que
            `recusar_cabecalho` e `recusar_linha` recusam só a requisição. Por padrão fala como o residente da base B
            (ROCm 10.2), sem hash dos bancos; com `hash_bancos_101` manda ainda `hash_antes` no `conectar` e
            `hash_depois` no `fim`, como o residente das produções 10.1. Com `falha_carga` (texto), imita a falha da
            carga antes do `separar_protocolo` do HOST: escreve `RESULTADO host failed with exception: <texto>` no canal de
            saída, nada no stderr, e a troca termina com código 2. `saida_antes` são linhas escritas no canal de
            saída antes do protocolo, com a troca seguindo normal.
    """

    def __init__(self, contaminado: bool = False, recusar: bool = False, atraso_pronto_s: float = 0.2):
        """Começa a escutar o canal de controle.

        @param contaminado responde `estado` com contaminado=true.
        @param recusar responde `recusa` ao pedido `motor`.
        @param atraso_pronto_s atraso da linha de prontidão no stderr.
        @return None
        @llmdoc Uma thread aceita uma sessão de controle por vez, como o residente com manter_vivo=1.
        """
        self.controle = "mk395-teste-0123"
        self.identidade = {"PID": 4242, "criacao_FILETIME": 134395545236703463}
        self.contaminado, self.recusar, self.atraso_pronto_s = contaminado, recusar, atraso_pronto_s
        self.recusar_linha = False
        self.recusar_cabecalho = False
        self.hash_bancos_101 = False
        self.falha_carga: str | None = None
        self.saida_antes: list[str] = []
        self.resposta = RESPOSTA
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
        @llmdoc Recusa se já estiver contaminado ou com `recusar`; contamina se o stderr não existir vazio. Com
                `hash_bancos_101`, `conectar` e `fim` levam os campos de hash do residente 10.1. `saida_antes` e
                `falha_carga` escrevem no canal de saída antes do protocolo (ver a classe).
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
        if self.hash_bancos_101:
            conectar.update(hash_antes="ok", hash_antes_ms=1.0)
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
                stderr.write(self._linha_pronto(troca["argv"]))
                codigo = self._servir(troca, leitor, escritor, stderr)
        troca["codigo"] = codigo
        if codigo:
            self.contaminado, self.motivo = True, "engine exited with code %d" % codigo
        fim = {"etapa": "fim", "troca": troca["numero"], "codigo": codigo, "executou": True, "descarregado": True,
               "contaminado": self.contaminado, "motivo": self.motivo}
        if self.hash_bancos_101:
            fim["hash_depois"] = "ok"
        self._responder(canal, fim)

    def _linha_pronto(self, argv: list[str]) -> bytes:
        """Linha de prontidão do serve MTP escrita no stderr da troca.

        @param argv argv da troca (o residente falso de lote o usa para declarar `lote=<N>`).
        @return bytes linha com a quebra.
        @llmdoc Ponto de extensão do residente falso de lote (`test_lote.ResidenteFalsoLote`); aqui é a linha de uma
                vaga, a mesma de sempre.
        """
        return b"serve MTP pronto k=3 prefill_formas=1 cap=16\n"

    def _servir(self, troca: dict, leitor, escritor, stderr) -> int:
        """Protocolo de linha do serve com respostas determinísticas.

        @param troca registro da troca.
        @param leitor entrada do protocolo.
        @param escritor saída do protocolo.
        @param stderr arquivo de stderr da troca.
        @return int código do motor (0 no contrato, 1 fora dele).
        @llmdoc A resposta é `self.resposta` (RESPOSTA por padrão) seguida do EOS; o MTP aceita 4, 2, 3, 1 tokens em
                rodízio (até o limite).
        """
        if "prefill_sessao=aberta" in troca["argv"]:
            return self._servir_sessao(troca, leitor, escritor, stderr)
        planos = [int(v) for a in troca["argv"] if a.startswith("prefill_prompt_tokens=")
                  for v in a.split("=", 1)[1].split(",")]
        resposta = [ord(c) for c in self.resposta] + [EOS] * 8
        requisicao, consumidos, tamanho_prompt, rodizio = 0, 0, None, 0
        recusada = False
        for bruta in leitor:
            linha = bruta.decode("ascii").strip()
            troca["linhas"].append(linha)
            partes = linha.split()
            if self.recusar_linha and (recusada or (requisicao == 0 and consumidos == 0)):
                motivo = ("exchange closed by the rejection of the first line; close the input" if recusada else
                          "text bloco does not contain the tokens of the plan")
                recusada = True
                escritor.write(("recusado %s\n" % motivo).encode("ascii"))
            elif partes[0] == "bloco":
                posicao, tokens = int(partes[1]), partes[2:]
                if posicao != consumidos or tamanho_prompt is not None:
                    return 1
                if len(tokens) == 2048:
                    stderr.write(("engram_leitura_linhas requisicao=%d posicao=%d faltas=100 fatias=16\n"
                                  "perfil_HOST_E3 fase=Engram_espera_linhas_auxiliar requisicao=%d p=%d "
                                  "parede_HOST_ns=2000000\n" % (requisicao, posicao, requisicao, posicao)).encode())
                consumidos += len(tokens)
                escritor.write(b"argmax %d\n" % resposta[0])
            elif partes[0] == "passo":
                posicao = int(partes[2])
                if tamanho_prompt is None:
                    if posicao != consumidos:
                        return 1
                    consumidos += 1
                    escritor.write(b"argmax %d\n" % resposta[0])
                else:
                    escritor.write(b"argmax %d\n" % resposta[posicao - tamanho_prompt + 1])
            elif partes[0] == "mtp":
                ancora, posicao, limite = map(int, partes[1:])
                if tamanho_prompt is None:
                    tamanho_prompt = consumidos
                    if planos and consumidos != planos[requisicao]:
                        return 1
                indice = posicao - tamanho_prompt
                if resposta[indice] != ancora:
                    return 1
                n = min(limite, (4, 2, 3, 1)[rodizio % 4])
                rodizio += 1
                tokens = resposta[indice + 1:indice + 1 + n]
                stderr.write(b"mtp verificado posicao=%d drafts_aceitos=%d comprometidos=%d limite=%d\n"
                             % (posicao, n - 1, n, limite))
                escritor.write(("aceitos %d %s\n" % (n, " ".join(map(str, tokens)))).encode())
            elif partes[0] == "fim":
                if planos and consumidos != planos[requisicao]:
                    return 1
                escritor.write(b"fim\n")
                requisicao, consumidos, tamanho_prompt, rodizio = requisicao + 1, 0, None, 0
            else:
                return 1
        if recusada:
            return 0
        if planos and requisicao != len(planos):
            return 1
        return 0

    def _servir_sessao(self, troca: dict, leitor, escritor, stderr) -> int:
        """Protocolo da sessão aberta (`prefill_sessao=aberta`), como o rodar_serve_texto da FRENTE-SESSAO.

        @param troca registro da troca (ganha `requisicoes`, a lista dos totais concluídos).
        @param leitor entrada do protocolo.
        @param escritor saída do protocolo.
        @param stderr arquivo de stderr da troca.
        @return int 0 com EOF entre requisições; 1 fora do contrato (EOF com requisição aberta, `fim` antes do
                prompt, posição errada ou linha recusável depois da primeira linha da requisição).
        @llmdoc Entre requisições só o cabeçalho `requisicao <total>` é aceito (resposta `requisicao <ordinal>`);
                outra linha, total fora de 1 a contexto − 1 (o `contexto=` do argv, como o HOST) ou `recusar_cabecalho` ligado respondem `recusado <motivo>` e a
                sessão continua. `reaproveitar=<B> fnv=<hex>` maior que zero (JUNCAO-KV-SESSAO) só é aceito com
                `prefill_prefixo_reaproveitado=sessao` no argv, B igual à guarda vigente e o fnv igual ao dos ids
                guardados, como o HOST; com a opção, toda requisição corta a linha na guarda
                (plano_prefill_reaproveitado), guarda os ids [0, G) logo depois da linha que termina em G acima da
                base (linha `prefixo_KV guardado` no stderr) e a de base 0 descarta o prefixo ao aceitar a primeira
                linha. Com `recusar_linha`, ou com a primeira linha de tamanho diferente da primeira linha do plano,
                a primeira linha é recusada (o prefixo guardado fica intacto) e a requisição volta a fechada com o
                mesmo ordinal. Depois da primeira linha, as regras são as do `_servir` (mesmas respostas
                determinísticas).
        """
        resposta = [ord(c) for c in self.resposta] + [EOS] * 8
        opcoes = dict(a.split("=", 1) for a in troca["argv"][2:])
        m8b, pedaco = opcoes.get("prefill_M8B") == "sim", int(opcoes.get("prefill_pedaco_M8B", 0))
        reaproveitar = opcoes.get("prefill_prefixo_reaproveitado") == "sessao"
        contexto = int(opcoes.get("contexto", "32768"))
        troca["requisicoes"], troca["bases"] = [], []
        ordinal, total, consumidos, tamanho_prompt, rodizio = 0, None, 0, None, 0
        base, guardados, ids = 0, [], []

        def plano(total_: int, base_: int) -> list[int]:
            """Plano que o HOST espera: cortado na guarda com o reaproveitamento, o da sessão sem ele.

            @param total_ tokens do prompt. @param base_ base da requisição.
            @return list[int] tamanhos das linhas a partir da base.
            @llmdoc Mesmo cálculo do real.py (_plano_reaproveitado e plano_prefill).
            """
            if reaproveitar:
                return [n for _p, n in plano_prefill_reaproveitado(total_, base_, pedaco if m8b else 2048)]
            return plano_prefill(total_, 2048, m8b, pedaco)

        for bruta in leitor:
            linha = bruta.decode("ascii").strip()
            troca["linhas"].append(linha)
            partes = linha.split()
            if total is None:
                campos = linha.split(" ")
                valido = (len(campos) in (2, 3, 4) and campos[0] == "requisicao" and campos[1].isdecimal() and
                          1 <= int(campos[1]) < contexto)
                pedida = 0
                if valido and len(campos) >= 3:
                    valido = campos[2].startswith("reaproveitar=") and campos[2][13:].isdecimal()
                    pedida = int(campos[2][13:]) if valido else 0
                    valido = valido and (len(campos) == 4) == (pedida > 0) and pedida < int(campos[1])
                if valido and pedida:
                    valido = (reaproveitar and campos[3].startswith("fnv=") and pedida == len(guardados) and
                              int(campos[3][4:], 16) == fnv1a64_ids(guardados))
                if not valido or self.recusar_cabecalho:
                    escritor.write(b"recusado requisicao header outside the syntax or the saved prefix\n")
                    continue
                total, base, tamanho_prompt, rodizio = int(campos[1]), pedida, None, 0
                consumidos = base
                stderr.write(b"sessao_aberta request=%d total=%d base=%d state=open\n" % (ordinal, total, base))
                escritor.write(b"requisicao %d\n" % ordinal)
                continue
            primeira = consumidos == base and tamanho_prompt is None
            # Como o HOST: a primeira linha tem de ter exatamente o tamanho da primeira linha do plano.
            fora_do_plano = primeira and (partes[0] != "bloco" and plano(total, base)[0] > 1 or
                                          partes[0] == "bloco" and (len(partes) - 2 != plano(total, base)[0] or
                                                                    int(partes[1]) != base))
            if primeira and (self.recusar_linha or fora_do_plano):
                stderr.write(b"sessao_aberta request=%d state=rejected_in_first_row\n" % ordinal)
                escritor.write(b"recusado text bloco does not contain the tokens of the plan\n")
                total = None
                continue
            if primeira and reaproveitar:
                # Retomada (base > 0) ou descarte do prefixo (base 0), só depois das validações recusáveis.
                ids = list(guardados) if base else []
                if not base:
                    guardados = []
                troca["bases"].append(base)
            if partes[0] == "bloco":
                posicao, tokens = int(partes[1]), partes[2:]
                if posicao != consumidos or tamanho_prompt is not None or consumidos + len(tokens) > total:
                    return 1
                consumidos += len(tokens)
                ids.extend(int(t) for t in tokens)
                guarda = total // 2048 * 2048
                if reaproveitar and consumidos == guarda and guarda > base:
                    guardados = ids[:guarda]
                    stderr.write(b"prefix_KV saved position=%d fnv=%016x\n" % (guarda, fnv1a64_ids(guardados)))
                escritor.write(b"argmax %d\n" % resposta[0])
            elif partes[0] == "passo":
                posicao = int(partes[2])
                if tamanho_prompt is None:
                    if posicao != consumidos or consumidos >= total:
                        return 1
                    consumidos += 1
                    ids.append(int(partes[1]))
                    escritor.write(b"argmax %d\n" % resposta[0])
                else:
                    escritor.write(b"argmax %d\n" % resposta[posicao - tamanho_prompt + 1])
            elif partes[0] == "mtp":
                ancora, posicao, limite = map(int, partes[1:])
                if tamanho_prompt is None:
                    if consumidos != total:
                        return 1
                    tamanho_prompt = consumidos
                indice = posicao - tamanho_prompt
                if resposta[indice] != ancora:
                    return 1
                n = min(limite, (4, 2, 3, 1)[rodizio % 4])
                rodizio += 1
                tokens = resposta[indice + 1:indice + 1 + n]
                stderr.write(b"mtp verificado posicao=%d drafts_aceitos=%d comprometidos=%d limite=%d\n"
                             % (posicao, n - 1, n, limite))
                escritor.write(("aceitos %d %s\n" % (n, " ".join(map(str, tokens)))).encode())
            elif partes[0] == "fim":
                if consumidos != total:
                    return 1
                troca.setdefault("ids_requisicoes", []).append(list(ids))
                stderr.write(b"sessao_aberta request=%d total=%d state=completed\n" % (ordinal, total))
                escritor.write(b"fim\n")
                troca["requisicoes"].append(total)
                ordinal, total = ordinal + 1, None
            else:
                return 1
        return 1 if total is not None else 0


def pedido(conteudo: str = "Oi", **extra) -> dict:
    """Pedido mínimo do contrato.

    @param conteudo texto do usuário.
    @param extra campos substitutos.
    @return dict pedido.
    @llmdoc Auxiliar.
    """
    base = {"id": "req_01", "sistema": "", "mensagens": [{"papel": "user", "conteudo": conteudo}],
            "max_tokens": 256, "temperatura": 0.0, "modelo": "mk395"}
    base.update(extra)
    return base


def texto_de(eventos: list[dict]) -> str:
    """Concatena os deltas.

    @param eventos eventos de gerar.
    @return str resposta.
    @llmdoc Auxiliar.
    """
    return "".join(e["delta"] for e in eventos if e["tipo"] == "texto")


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
        self.residente = ResidenteFalso()
        self.registro = self.pasta / "compartilhado.json"
        self.gravar_registro("32768")
        self.caminho_trava = str(self.pasta / "gpu.lock")
        self.motores = []

    def gravar_registro(self, contexto: str) -> None:
        """Grava o registro compartilhado do residente falso com o contexto da carga pedido.

        @param contexto texto do `contexto` do contrato de carga (32768 ou 262144).
        @return None
        @llmdoc O contexto do contrato só vale para o argv que não declara `contexto=` (contexto_max do MotorReal).
        """
        self.registro.write_text(json.dumps({
            "controle": self.residente.controle, "identidade_servidor_controle": self.residente.identidade,
            "motor_dll": "C:\\mk395\\build\\X\\mk395_motor.dll",
            "contrato_carga": {"pesos": PESOS, "contexto": contexto}}), encoding="utf-8")

    def criar_262k(self, argv: list[str] | None = None, **extra) -> MotorReal:
        """Cria um MotorReal com a carga e o argv do contexto 262144 (executor M8B).

        @param argv argv já no par do 262k (padrão: ARGV_M8B_262K, troca por requisição).
        @param extra parâmetros extras do construtor, como em `criar`.
        @return MotorReal
        @llmdoc Mesmo argv da prova na GPU: contexto=262144, quente_linhas=16000000, prefill_M8B=sim e
                prefill_estacionamento_bancos=1; na troca por requisição o pedaço vem por requisição.
        """
        self.gravar_registro(str(CONTEXTO_262K))
        return self.criar(argv or ARGV_M8B_262K, **extra)

    def tearDown(self):
        """Desliga os motores e fecha o residente falso.

        @return None
        @llmdoc desligar() devolve a troca e a trava.
        """
        for motor in self.motores:
            try:
                motor.desligar()
            except ErroResidente:
                pass
        self.residente.fechar()
        self._pasta.cleanup()

    def criar(self, argv=None, **extra) -> MotorReal:
        """Cria um MotorReal ligado ao residente falso.

        @param argv argv do serve (padrão: sessão contínua).
        @param extra parâmetros extras do construtor (inclusive `tokenizador`, que substitui o falso padrão).
        @return MotorReal
        @llmdoc Transporte TCP, tokenizador falso e trava temporária.
        """
        opcoes = {"liberar_apos_ocioso_s": None, "tokenizador": TokenizadorFalso()}
        opcoes.update(extra)
        motor = MotorReal(compartilhado=str(self.registro), argv=list(argv or ARGV_CONTINUO),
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

    def test_sessao_continua_duas_requisicoes_numa_troca(self):
        """Duas requisições na mesma troca, eventos na ordem do contrato e texto completo."""
        motor = self.criar()
        self.assertEqual(motor.modo, "sessao_continua")
        self.assertEqual(motor.prefill_m, 64)
        for numero in range(2):
            eventos = list(motor.gerar(pedido("Conte algo %d" % numero)))
            tipos = [e["tipo"] for e in eventos]
            self.assertEqual(tipos[0], "inicio")
            self.assertEqual(tipos[-1], "fim", eventos[-1])
            self.assertIn("fase", tipos)
            self.assertLess(tipos.index("fase"), tipos.index("texto"))
            fases = [e for e in eventos if e["tipo"] == "fase"]
            self.assertEqual(fases[-1], {"tipo": "fase", "fase": "gerando"})
            self.assertEqual(fases[-2]["progresso"], 1.0)
            self.assertEqual(texto_de(eventos), RESPOSTA)
            fim = eventos[-1]
            self.assertEqual(fim["motivo"], "fim_turno")
            self.assertEqual(fim["tokens_saida"], len(RESPOSTA))
            self.assertEqual(set(fim["metricas"]), set(CHAVES_METRICAS))
            self.assertIsNotNone(fim["metricas"]["mtp_aceitacao"])
            self.assertIsNone(fim["metricas"]["engram_faltas"])
            inicio = eventos[0]
            self.assertEqual(inicio["tokens_prompt"], motor.contar_tokens(pedido("Conte algo %d" % numero)))
        self.assertEqual(len(self.residente.trocas), 1)
        linhas = self.residente.trocas[0]["linhas"]
        self.assertEqual(linhas.count("fim"), 2)
        self.assertEqual(motor.estado()["estado"], "ocioso")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "pronta")
        motor.desligar()
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertFalse(self.residente.contaminado)
        self.assertNotIn("encerrar", [p["comando"] for p in self.residente.pedidos])
        self.assertTrue(self.trava_livre())

    def test_troca_do_residente_101_com_hash_depois_encerra(self):
        """Residente das produções 10.1 (com `hash_antes` e `hash_depois`): a troca serve e encerra igual à da base B.

        @return None
        @llmdoc A volta para a produção 10.1 usa este mesmo servidor: os campos de hash chegam e não são lidos.
        """
        self.residente.hash_bancos_101 = True
        motor = self.criar()
        eventos = list(motor.gerar(pedido("Conte algo")))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(texto_de(eventos), RESPOSTA)
        motor.desligar()
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertFalse(self.residente.contaminado)
        self.assertTrue(self.trava_livre())

    def test_campo_pasta_pesos_recusado(self):
        """`pasta_pesos` na configuração é campo desconhecido: ValueError antes do residente e da trava.

        @return None
        @llmdoc A pasta lida pelo servidor é o `pesos=` do argv da troca; as configurações das produções 10.1 saem
                sem o campo, que só repetia esse `pesos=`.
        """
        with self.assertRaisesRegex(ValueError, "pasta_pesos"):
            MotorReal({"compartilhado": str(self.registro), "argv": list(ARGV_CONTINUO), "pasta_pesos": PESOS},
                      transporte=TransporteTCP(self.residente), trava_gpu=TravaGPU(self.caminho_trava),
                      tokenizador=TokenizadorFalso())
        self.assertEqual(self.residente.pedidos, [])
        self.assertTrue(self.trava_livre())

    def test_sem_contexto_no_argv_nem_no_registro_recusado(self):
        """Sem `contexto=` no argv e sem `contrato_carga` no registro: ValueError, nada de contexto padrão.

        @return None
        @llmdoc Com o `contrato_carga` presente, o `contexto` dele vale para o argv sem `contexto=`.
        """
        argv = [a for a in ARGV_CONTINUO if not a.startswith("contexto=")]
        self.assertEqual(self.criar(argv).contexto_max, 32768)
        self.registro.write_text(json.dumps({
            "controle": self.residente.controle, "identidade_servidor_controle": self.residente.identidade,
            "motor_dll": "C:\\mk395\\build\\X\\mk395_motor.dll"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "context missing"):
            self.criar(argv)
        self.assertEqual(self.residente.pedidos, [])

    def test_contexto_acima_de_262144_ate_o_limite_dos_pesos(self):
        """Uma vaga com 1.048.576 sobe; acima do `max_position_embeddings` ou sem `config.json`, recusa no start.

        @return None
        @llmdoc A ordem "antes da trava" é provada por um dublê de `_garantir_trava` que guarda cada motor que chegou a
                tomar a trava (a lista mantém a referência, então um motor recusado depois da trava não seria coletado
                e a trava ficaria presa): só o motor aceito aparece nela. O limite vem do `pesos=` do argv da troca, a
                mesma pasta que o catálogo lê, e não da carga do registro (o caso sem `config.json` no argv recusa
                mesmo com a carga apontando outra pasta). O lote nunca passa de 262.144 (CONTEXTOS_PERFIL_LOTE), então
                a recusa por vagas fica no teste da função da regra.
        """
        pesos = self.pasta / "pesos-1m"
        pesos.mkdir()
        (pesos / "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": 1048576}}),
                                           encoding="utf-8")

        def argv_com(contexto: int, pasta: Path) -> list[str]:
            """ARGV_CONTINUO com outro `contexto=` e outra pasta no `pesos=`.

            @param contexto contexto por vaga. @param pasta pasta dos pesos.
            @return list[str] argv do serve.
            @llmdoc Auxiliar do teste.
            """
            return [("pesos=%s" % pasta) if a.startswith("pesos=") else
                    ("contexto=%d" % contexto) if a.startswith("contexto=") else a for a in ARGV_CONTINUO]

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
            motor = self.criar(argv_com(1048576, pesos))
            self.assertEqual((motor.contexto_max, motor.estado()["vagas"]), (1048576, 1))
            self.assertEqual(com_trava, [motor])
            motor.desligar()
            self.motores.remove(motor)
            with self.assertRaises(ContextoForaDaRegra) as recusa:
                self.criar(argv_com(2097152, pesos))
            self.assertEqual(recusa.exception.limite_pesos, 1048576)
            registro = json.loads(self.registro.read_text(encoding="utf-8"))
            registro["contrato_carga"]["pesos"] = str(pesos)
            self.registro.write_text(json.dumps(registro), encoding="utf-8")
            with self.assertRaises(LimiteDosPesosIlegivel):
                self.criar(argv_com(1048576, self.pasta / "sem-pesos"))
        self.assertEqual(com_trava, [motor])
        self.assertEqual(self.residente.pedidos, [])
        self.assertTrue(self.trava_livre())

    def test_troca_por_requisicao_com_plano_textual(self):
        """Rota 2048: uma troca por requisição, prefill_prompt_tokens no argv e blocos 2048 mais cauda."""
        motor = self.criar(ARGV_POR_REQUISICAO)
        self.assertEqual(motor.modo, "troca_por_requisicao")
        conteudo = "x" * 5000
        eventos = list(motor.gerar(pedido(conteudo, max_tokens=10)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        total = eventos[0]["tokens_prompt"]
        troca = self.residente.trocas[0]
        self.assertIn("prefill_prompt_tokens=%d" % total, troca["argv"])
        tamanhos = [len(l.split()) - 2 for l in troca["linhas"] if l.startswith("bloco ")]
        self.assertEqual(tamanhos, plano_prefill(total, 2048))
        self.assertEqual(tamanhos[:2], [2048, 2048])
        self.assertEqual(troca["codigo"], 0)
        fim = eventos[-1]
        self.assertEqual(fim["motivo"], "max_tokens")
        self.assertEqual(fim["tokens_saida"], 10)
        self.assertEqual(texto_de(eventos), RESPOSTA[:10])
        self.assertEqual(fim["metricas"]["engram_faltas"], 200)
        self.assertAlmostEqual(fim["metricas"]["engram_espera_ms"], 4.0)
        self.assertEqual(fim["motor_real"]["final_troca"]["codigo"], 0)
        curto = list(motor.gerar(pedido("curto", max_tokens=5)))
        self.assertEqual(curto[-1]["tipo"], "fim", curto[-1])
        self.assertEqual(len(self.residente.trocas), 2)
        self.assertFalse(any(a.startswith("prefill_NPU") for a in self.residente.trocas[1]["argv"]))
        self.assertEqual(self.residente.sessoes_controle, 2)

    def test_parada_corta_o_texto(self):
        """Sequência de parada encerra com motivo parada e sem o texto da parada."""
        motor = self.criar()
        eventos = list(motor.gerar(pedido(parar=["Tudo"])))
        self.assertEqual(eventos[-1]["motivo"], "parada")
        self.assertEqual(texto_de(eventos), RESPOSTA[:RESPOSTA.index("Tudo")])

    def test_cancelamento_no_prefill_conclui_o_protocolo(self):
        """Fechar o gerador no meio do prefill ainda manda o prompt inteiro e o fim."""
        motor = self.criar()
        conteudo = "y" * 1000
        geracao = motor.gerar(pedido(conteudo))
        total = None
        for evento in geracao:
            if evento["tipo"] == "inicio":
                total = evento["tokens_prompt"]
            if evento["tipo"] == "fase" and evento.get("progresso", 0) > 0:
                break
        geracao.close()
        linhas = self.residente.trocas[0]["linhas"]
        consumidos = sum(len(l.split()) - 2 for l in linhas if l.startswith("bloco ")) + \
            sum(1 for l in linhas if l.startswith("passo "))
        self.assertEqual(consumidos, total)
        self.assertEqual(linhas[-1], "fim")
        self.assertEqual(motor.estado()["estado"], "ocioso")
        seguinte = list(motor.gerar(pedido("depois")))
        self.assertEqual(texto_de(seguinte), RESPOSTA)
        self.assertEqual(len(self.residente.trocas), 1)

    def test_estado_durante_a_geracao(self):
        """estado() acompanha lendo, gerando e ocioso."""
        motor = self.criar()
        vistos = []
        for evento in motor.gerar(pedido()):
            if evento["tipo"] in ("inicio", "texto"):
                vistos.append(motor.estado()["estado"])
        self.assertEqual(vistos[0], "lendo")
        self.assertEqual(vistos[-1], "gerando")
        estado = motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertEqual(estado["contexto_max"], 32768)
        self.assertIsNone(estado["requisicao_atual"])

    def test_liberacao_por_ociosidade_devolve_troca_canal_e_trava(self):
        """Ocioso, o motor encerra a troca com EOF, fecha o canal e solta a trava; a próxima requisição retoma."""
        motor = self.criar(liberar_apos_ocioso_s=0.3)
        list(motor.gerar(pedido()))
        limite = time.monotonic() + 5
        while self.residente.trocas[0]["codigo"] is None and time.monotonic() < limite:
            time.sleep(0.05)
        time.sleep(0.2)
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        eventos = list(motor.gerar(pedido("de novo")))
        self.assertEqual(texto_de(eventos), RESPOSTA)
        self.assertEqual(len(self.residente.trocas), 2)
        self.assertNotIn("encerrar", [p["comando"] for p in self.residente.pedidos])

    def test_residente_contaminado_nao_recebe_troca(self):
        """Residente contaminado: erro explícito e nenhum pedido motor."""
        self.residente.contaminado = True
        motor = self.criar()
        eventos = list(motor.gerar(pedido()))
        self.assertEqual(eventos[-1]["tipo"], "erro")
        self.assertIn("resident contaminated; no exchange requested", eventos[-1]["mensagem"])
        self.assertNotIn("motor", [p["comando"] for p in self.residente.pedidos])
        self.assertEqual(motor.estado()["estado"], "erro")

    def test_recusa_da_troca_vira_erro(self):
        """Recusa do residente vira evento erro, último da sequência."""
        self.residente.recusar = True
        motor = self.criar()
        eventos = list(motor.gerar(pedido()))
        self.assertEqual([e["tipo"] for e in eventos][-1], "erro")
        self.assertNotIn("fim", [e["tipo"] for e in eventos])

    def conferir_recusa_limpa(self, argv, **extra) -> None:
        """`recusado <motivo>` na primeira linha: nada mais é enviado, a troca fecha limpa e o motor fica ocioso.

        @param argv argv do serve (um dos dois modos).
        @param extra campos extras do pedido recusado (por exemplo, `ferramentas`).
        @return None
        @llmdoc O evento final é `erro` com `pedido_invalido` e `recusa_motor`, a troca termina com código 0 depois
                de uma única linha, o residente segue limpo e o pedido seguinte é atendido numa troca nova.
        """
        self.residente.recusar_linha = True
        motor = self.criar(argv)
        eventos = list(motor.gerar(pedido("x" * 3000, max_tokens=10, **extra)))
        self.assertEqual(eventos[0]["tipo"], "inicio")
        self.assertEqual(eventos[-1]["tipo"], "erro", eventos[-1])
        self.assertIs(eventos[-1]["pedido_invalido"], True)
        self.assertEqual(eventos[-1]["recusa"], "recusa_motor")
        self.assertIn("text bloco does not contain", eventos[-1]["mensagem"])
        troca = self.residente.trocas[0]
        self.assertEqual(len(troca["linhas"]), 1)
        self.assertEqual(troca["codigo"], 0)
        self.assertFalse(self.residente.contaminado)
        estado = motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertEqual(estado["motor_real"]["sessao"], "ausente")
        self.assertIs(estado["motor_real"]["contaminado"], False)
        self.residente.recusar_linha = False
        seguinte = list(motor.gerar(pedido("curto", max_tokens=5)))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])
        self.assertEqual(len(self.residente.trocas), 2)

    def test_recusa_limpa_na_troca_por_requisicao(self):
        """Recusa limpa do motor na rota 2048 (uma troca por requisição)."""
        self.conferir_recusa_limpa(ARGV_POR_REQUISICAO)

    def test_recusa_limpa_na_sessao_continua(self):
        """Recusa limpa do motor na sessão contínua: a troca recusada é encerrada e a seguinte abre outra."""
        self.conferir_recusa_limpa(ARGV_CONTINUO)

    def test_recusa_limpa_com_ferramentas(self):
        """Recusa limpa do motor com ferramentas: passa pelo envoltório de chamadas e sai igual."""
        self.conferir_recusa_limpa(ARGV_POR_REQUISICAO, ferramentas=FERRAMENTAS_REAL)

    def test_argv_nao_e_comparado_com_a_carga(self):
        """pesos diferentes do registro sobem igual; hsaco posicional sem `=` e plano textual no argv base são recusados.

        @return None
        @llmdoc O argv não é comparado com o `contrato_carga` do registro (ordem do usuário de 09/12/2026: confiar nos
                arquivos). Argumento posicional legado `.hsaco` e `prefill_prompt_tokens` são recusados no construtor.
        """
        with self.assertRaises(ValueError):
            self.criar([ARGV_CONTINUO[0], "C:\\outro\\persistente.hsaco", *ARGV_CONTINUO[1:]])
        argv = [a if not a.startswith("pesos=") else "pesos=C:/mk395/pesos" for a in ARGV_CONTINUO]
        self.criar(argv).desligar()
        with self.assertRaises(ValueError):
            self.criar(ARGV_CONTINUO + ["prefill_prompt_tokens=10"])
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
        eventos = list(self.criar().gerar(pedido()))
        self.assertEqual(eventos[-1]["tipo"], "erro")
        mensagem = eventos[-1]["mensagem"]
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
        self.assertEqual(texto_de(list(motor.gerar(pedido()))), RESPOSTA)
        logs = list((self.pasta / "trocas").glob("*/saida-fora-protocolo.txt"))
        self.assertEqual([log.read_text(encoding="utf-8") for log in logs],
                         ["RESULTADO resident load ok bancos_peso=3\n"])

    def test_trava_ocupada_depois_da_ociosidade_recusa_a_requisicao(self):
        """Recusa o pedido ocupado sem abrir troca ou substituir o estado saudável por erro persistente."""
        motor = self.criar(liberar_apos_ocioso_s=0.2)
        limite = time.monotonic() + 5
        while motor.estado()["motor_real"]["trava_gpu"] and time.monotonic() < limite:
            time.sleep(0.05)
        with open(self.caminho_trava, "a") as dono:
            fcntl.flock(dono.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            eventos = list(motor.gerar(pedido()))
        self.assertEqual(eventos[-1]["tipo"], "erro")
        self.assertIn("bench busy", eventos[-1]["mensagem"])
        self.assertEqual(motor.estado()["estado"], "ocioso")
        self.assertIsNone(motor.estado()["motor_real"]["ultimo_erro"])
        self.assertFalse(motor.estado()["motor_real"]["trava_gpu"])
        self.assertEqual(self.residente.pedidos, [])

    def conferir_recusa_de_contexto(self, motor: MotorReal, eventos: list[dict],
                                    recusa: str = "contexto_excedido") -> None:
        """Confere a recusa antes da troca: só o evento `erro` de pedido inválido e o motor ocioso e limpo.

        @param motor motor que recusou.
        @param eventos eventos devolvidos por `gerar`.
        @param recusa motivo esperado (`contexto_excedido` ou `saida_excedida`).
        @return None
        @llmdoc Nenhum pedido ao residente, sessão ausente e sem `ultimo_erro`. A mensagem começa pelo texto em inglês
                da recusa, sem o nome da classe Python.
        """
        self.assertEqual([e["tipo"] for e in eventos], ["erro"])
        self.assertIs(eventos[0]["pedido_invalido"], True)
        self.assertEqual(eventos[0]["recusa"], recusa)
        self.assertRegex(eventos[0]["mensagem"], r"^(prompt of|max_tokens) \d+ ")
        estado = motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertIsNone(estado["requisicao_atual"])
        self.assertIsNone(estado["motor_real"]["ultimo_erro"])
        self.assertEqual(estado["motor_real"]["sessao"], "ausente")
        self.assertEqual(self.residente.pedidos, [])

    def test_contexto_excedido_recusado_sem_troca(self):
        """Prompt mais max_tokens além do contexto: PedidoInvalido com os números, motor ocioso, sem troca."""
        motor = self.criar()
        eventos = list(motor.gerar(self.pedido_com_total(motor, 1000, max_tokens=SAIDA_MAXIMA)))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 1000 tokens + max_tokens 32000 = 33000 tokens, above the context of 32768 tokens",
                      eventos[0]["mensagem"])
        seguinte = list(motor.gerar(pedido()))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])

    def test_contexto_no_limite_aceito_e_um_acima_recusado(self):
        """Prompt mais max_tokens igual a 32768 é atendido; 32769 é recusado antes da troca."""
        motor = self.criar()
        exato = self.pedido_com_total(motor, 1000, max_tokens=32768 - 1000)
        eventos = list(motor.gerar(exato))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[0]["tokens_prompt"], 1000)
        motor.desligar()
        self.residente.pedidos.clear()
        acima = self.pedido_com_total(motor, 1000, max_tokens=32768 - 1000 + 1)
        eventos = list(motor.gerar(acima))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 1000 tokens + max_tokens 31769 = 32769 tokens", eventos[0]["mensagem"])

    def test_max_tokens_ausente_limitado_ao_contexto_livre(self):
        """Sem max_tokens, o prompt que deixa espaço é atendido; o que ocupa o contexto inteiro é recusado."""
        motor = self.criar()
        livre = self.pedido_com_total(motor, 32768 - 5, max_tokens=None)
        eventos = list(motor.gerar(livre))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertLessEqual(eventos[-1]["tokens_saida"], 5)
        motor.desligar()
        self.residente.pedidos.clear()
        cheio = self.pedido_com_total(motor, 32768, max_tokens=None)
        eventos = list(motor.gerar(cheio))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 32768 tokens leaves no room for output in the context of 32768 tokens", eventos[0]["mensagem"])

    def test_contexto_excedido_vira_400_pelos_tradutores_e_fila(self):
        """Anthropic e OpenAI, com e sem fluxo e com e sem ferramentas: 400 invalid_request_error, fila com 400.

        @return None
        @llmdoc Caminho inteiro sem HTTP: tradutor, FilaMultiplexada (fila) com Registro real e MotorReal contra o
                residente falso. A conferência prévia recusa antes de abrir a resposta, então em fluxo também sai
                400 JSON, sem SSE; a fila registra 400 em todos os casos e o residente não recebe nenhum pedido.
        """
        from llm_http_server.metrics.registry import Registro
        from llm_http_server.core.queue import FilaMultiplexada
        from llm_http_server.translators import anthropic, openai

        registro = Registro(str(self.pasta / "metricas.sqlite"), gravacao_automatica=False)
        self.addCleanup(registro.fechar)
        motor = self.criar()
        fila = FilaMultiplexada(motor, registro)
        mensagens = [{"role": "user", "content": "z" * 1000}]
        corpo_anthropic = {"model": "Qwen3.8-Flash-Next", "max_tokens": SAIDA_MAXIMA, "messages": mensagens}
        corpo_openai = {"model": "Qwen3.8-Flash-Next", "max_tokens": SAIDA_MAXIMA, "messages": mensagens}
        ferramenta_anthropic = {"name": "ler", "input_schema": FERRAMENTAS_REAL[0]["function"]["parameters"]}

        for fluxo in (False, True):
            for extra in ({}, {"tools": [ferramenta_anthropic]}):
                resposta = anthropic.tratar_mensagens(contexto_da_rota(dict(corpo_anthropic, stream=fluxo, **extra), fila))
                self.assertEqual(resposta["status"], 400, (fluxo, extra))
                self.assertNotIn("sse", resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertIn("+ max_tokens 32000 =", resposta["json"]["error"]["message"])
                self.assertIn("above the context of 32768 tokens", resposta["json"]["error"]["message"])

            for caminho, funcao, corpo in (("chat", openai.chat_completions, corpo_openai),
                                           ("chat with tools", openai.chat_completions,
                                            dict(corpo_openai, tools=FERRAMENTAS_REAL)),
                                           ("completions", openai.completions,
                                            {"model": "Qwen3.8-Flash-Next", "max_tokens": SAIDA_MAXIMA, "prompt": "z" * 1000})):
                resposta = funcao(contexto_da_rota(dict(corpo, stream=fluxo), fila))
                self.assertEqual(resposta["status"], 400, (caminho, fluxo))
                self.assertNotIn("sse", resposta)
                self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
                self.assertEqual(resposta["json"]["error"]["code"], "context_length_exceeded")
                self.assertIn("above the context of 32768 tokens", resposta["json"]["error"]["message"])

        self.assertEqual([linha["status"] for linha in registro.requisicoes(20)], [400] * 10)
        estado = motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertIsNone(estado["motor_real"]["ultimo_erro"])
        self.assertEqual(estado["motor_real"]["sessao"], "ausente")
        self.assertEqual(self.residente.pedidos, [])
        valida = anthropic.tratar_mensagens(contexto_da_rota(dict(corpo_anthropic, max_tokens=64), fila))
        self.assertEqual(valida["status"], 200, valida)
        self.assertEqual(registro.requisicoes(1)[0]["status"], 200)

    def test_chamada_de_ferramenta_com_historico(self):
        """Ferramentas e histórico chegam ao template; a chamada gerada vira evento `chamada` e motivo `chamada`.

        @return None
        @llmdoc O residente falso gera texto e chamada um caractere por token; o protocolo termina com `fim`.
        """
        self.residente.resposta = "Vou ver.\n" + CHAMADA_LER
        tokenizador = TokenizadorFalso()
        motor = self.criar(tokenizador=tokenizador)
        historico = [{"papel": "user", "conteudo": "leia"},
                     {"papel": "assistant", "conteudo": "", "chamadas": [
                         {"id": "c1", "nome": "ler", "argumentos": {"caminho": "/a"}}]},
                     {"papel": "tool", "conteudo": "conteúdo", "id_chamada": "c1"},
                     {"papel": "user", "conteudo": "e o outro?"}]
        eventos = list(motor.gerar(pedido(mensagens=historico, ferramentas=FERRAMENTAS_REAL)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        self.assertEqual(texto_de(eventos), "Vou ver.")
        chamada, = [e for e in eventos if e["tipo"] == "chamada"]
        self.assertEqual((chamada["nome"], chamada["argumentos"]), ("ler", {"caminho": "/b", "linhas": 3}))
        enviado = tokenizador.ultima_chamada
        self.assertEqual(enviado["ferramentas"], FERRAMENTAS_REAL)
        self.assertEqual(enviado["prefixo_resposta"], "")
        self.assertEqual(enviado["mensagens"][1]["tool_calls"], [
            {"id": "c1", "type": "function", "function": {"name": "ler", "arguments": {"caminho": "/a"}}}])
        self.assertEqual(enviado["mensagens"][2], {"role": "tool", "content": "conteúdo", "tool_call_id": "c1"})
        self.assertEqual(self.residente.trocas[0]["linhas"].count("fim"), 1)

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
        eventos = list(motor.gerar(pedido(ferramentas=FERRAMENTAS_REAL,
                                          escolha_ferramenta={"tipo": "especifica", "nome": "ler"})))
        self.assertEqual(eventos[-1]["motivo"], "chamada", eventos[-1])
        self.assertEqual([e["argumentos"] for e in eventos if e["tipo"] == "chamada"], [{"caminho": "/c"}])
        self.assertEqual(tokenizador.ultima_chamada["prefixo_resposta"], "<tool_call>\n<function=ler>\n")
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], {"enable_thinking": False})
        self.assertTrue(eventos[0]["tokens_prompt"] > len("<user>Oi<assistant>"))
        motor.desligar()
        self.residente.resposta = "Talvez <tool_call> ajude.\n</think>\n\n" + CHAMADA_LER
        eventos = list(motor.gerar(pedido(ferramentas=FERRAMENTAS_REAL)))
        self.assertEqual(texto_de(eventos), "")
        self.assertEqual("".join(e["delta"] for e in eventos if e["tipo"] == "raciocinio"), "Talvez <tool_call> ajude.")
        self.assertEqual([e["tipo"] for e in eventos if e["tipo"] in ("raciocinio", "chamada")][-1], "chamada")
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        motor.desligar()
        self.residente.resposta = "Vou ver.\n</think>\n\nPronto."
        eventos = list(motor.gerar(pedido(ferramentas=FERRAMENTAS_REAL)))
        self.assertEqual("".join(e["delta"] for e in eventos if e["tipo"] == "raciocinio"), "Vou ver.")
        self.assertEqual(texto_de(eventos), "Pronto.")
        self.assertEqual(eventos[-1]["motivo"], "fim_turno")
        motor.desligar()
        self.residente.resposta = "Vou ler.\n" + CHAMADA_LER
        eventos = list(motor.gerar(pedido(ferramentas=FERRAMENTAS_REAL,
                                          variaveis_template={"enable_thinking": False})))
        self.assertFalse(any(e["tipo"] == "raciocinio" for e in eventos))
        self.assertEqual(texto_de(eventos), "Vou ler.")
        self.assertEqual(eventos[-1]["motivo"], "chamada")

    def test_chamada_cortada_por_max_tokens_cai_para_texto(self):
        """Chamada sem fechar no fim volta como texto, com motivo max_tokens e diagnóstico no `fim`.

        @return None
        @llmdoc O texto devolvido é exatamente o que o motor gerou.
        """
        self.residente.resposta = CHAMADA_LER
        motor = self.criar()
        eventos = list(motor.gerar(pedido(ferramentas=FERRAMENTAS_REAL, max_tokens=20)))
        self.assertEqual(eventos[-1]["motivo"], "max_tokens", eventos[-1])
        self.assertEqual(texto_de(eventos), CHAMADA_LER[:20])
        self.assertEqual(eventos[-1]["diagnostico_ferramentas"], ["call without </tool_call> at the end of generation"])
        self.assertFalse(any(e["tipo"] == "chamada" for e in eventos))

    def test_contar_tokens_com_ferramentas(self):
        """contar_tokens repassa as ferramentas ao template.

        @return None
        @llmdoc Ferramentas inválidas são ValueError.
        """
        tokenizador = TokenizadorFalso()
        motor = self.criar(tokenizador=tokenizador)
        motor.contar_tokens(pedido("oi", ferramentas=FERRAMENTAS_REAL))
        self.assertEqual(tokenizador.ultima_chamada["ferramentas"], FERRAMENTAS_REAL)
        with self.assertRaises(ValueError):
            motor.contar_tokens(pedido("oi", ferramentas=[{"type": "web"}]))

    def test_contar_tokens_com_escolha_forcada(self):
        """contar_tokens com escolha específica monta o mesmo prompt da geração: prefixo e raciocínio desligado (A2).

        @return None
        @llmdoc A contagem é igual ao `tokens_prompt` do `inicio` da geração com a mesma escolha; escolha fora da
                lista é ValueError.
        """
        self.residente.resposta = "<parameter=caminho>\n/c\n</parameter>\n</function>\n</tool_call>"
        tokenizador = TokenizadorFalso(raciocinio=True)
        motor = self.criar(tokenizador=tokenizador)
        escolha = {"tipo": "especifica", "nome": "ler"}
        contado = motor.contar_tokens(pedido(ferramentas=FERRAMENTAS_REAL, escolha_ferramenta=escolha))
        self.assertEqual(tokenizador.ultima_chamada["prefixo_resposta"], "<tool_call>\n<function=ler>\n")
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], {"enable_thinking": False})
        self.assertGreater(contado, motor.contar_tokens(pedido(ferramentas=FERRAMENTAS_REAL)))
        self.assertIsNone(tokenizador.ultima_chamada["variaveis_template"])
        eventos = list(motor.gerar(pedido(ferramentas=FERRAMENTAS_REAL, escolha_ferramenta=escolha)))
        self.assertEqual(eventos[0]["tokens_prompt"], contado)
        with self.assertRaises(ValueError):
            motor.contar_tokens(pedido(ferramentas=FERRAMENTAS_REAL,
                                       escolha_ferramenta={"tipo": "especifica", "nome": "outra"}))

    def test_contar_tokens_com_variaveis_do_pedido(self):
        """contar_tokens leva ao template as mesmas variáveis do pedido que a geração leva (raciocínio desligado).

        @return None
        @llmdoc Com `enable_thinking` falso no pedido, a contagem e a geração montam o prompt com as mesmas variáveis;
                sem variáveis, a contagem segue o padrão do servidor (None ao template).
        """
        tokenizador = TokenizadorFalso(raciocinio=True)
        motor = self.criar(tokenizador=tokenizador)
        desligado = {"enable_thinking": False}
        contado = motor.contar_tokens(dict(pedido(), variaveis_template=desligado))
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], desligado)
        eventos = list(motor.gerar(dict(pedido(), variaveis_template=desligado)))
        self.assertEqual(tokenizador.ultima_chamada["variaveis_template"], desligado)
        self.assertEqual(eventos[0]["tokens_prompt"], contado)
        motor.contar_tokens(pedido())
        self.assertIsNone(tokenizador.ultima_chamada["variaveis_template"])

    def test_262k_ferramentas_em_pedacos(self):
        """Contexto 262144 com ferramentas: prompt de 30000 tokens vai nos pedaços de 8192 e a chamada sai no fim.

        @return None
        @llmdoc Substitui a recusa de 8192 da linha de 32768: com o 262k o prompt longo com ferramentas não é
                recusado; segue a mesma rota em pedaços do prompt sem ferramentas e o envoltório de chamadas age só na
                saída. O tokenizador falso não põe as ferramentas no texto, então o total é o do conteúdo.
        """
        self.residente.resposta = "Vou ver.\n" + CHAMADA_LER
        motor = self.criar_262k()
        longo = dict(self.pedido_com_total(motor, 30000, max_tokens=SAIDA_MAXIMA), ferramentas=FERRAMENTAS_REAL)
        eventos = list(motor.gerar(longo))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[-1]["motivo"], "chamada")
        self.assertEqual(eventos[0]["tokens_prompt"], 30000)
        self.assertEqual([e["argumentos"] for e in eventos if e["tipo"] == "chamada"], [{"caminho": "/b", "linhas": 3}])
        troca = self.residente.trocas[0]
        self.assertEqual(troca["argv"].count("prefill_pedaco_M8B=%d" % PEDACO_M8B), 1)
        self.assertEqual([len(l.split()) - 2 for l in troca["linhas"] if l.startswith("bloco ")],
                         [8192] * 3 + [5424])
        self.assertEqual(troca["codigo"], 0)
        self.assertFalse(self.residente.contaminado)

    def pedido_com_total(self, motor: MotorReal, total: int, max_tokens: int | None = 10) -> dict:
        """Pedido cujo prompt tem exatamente `total` tokens no tokenizador falso.

        @param motor motor que conta os tokens.
        @param total tokens desejados.
        @param max_tokens limite de saída do pedido; None tira o campo do pedido.
        @return dict pedido.
        @llmdoc Um caractere por token: desconta o que o template acrescenta em volta do conteúdo.
        """
        moldura = motor.contar_tokens(pedido(""))
        resultado = pedido("z" * (total - moldura), max_tokens=max_tokens)
        if max_tokens is None:
            del resultado["max_tokens"]
        self.assertEqual(motor.contar_tokens(resultado), total)
        return resultado

    def test_m8b_8000_vai_em_linha_unica(self):
        """Com prefill_M8B=sim, o prompt de 8000 tokens vai numa linha bloco única de 8000."""
        motor = self.criar(ARGV_M8B)
        eventos = list(motor.gerar(self.pedido_com_total(motor, 8000)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        troca = self.residente.trocas[0]
        self.assertIn("prefill_prompt_tokens=8000", troca["argv"])
        self.assertIn("prefill_M8B=sim", troca["argv"])
        tamanhos = [len(l.split()) - 2 for l in troca["linhas"] if l.startswith("bloco ")]
        self.assertEqual(tamanhos, [8000])
        self.assertFalse(any(a.startswith("prefill_pedaco_M8B=") for a in troca["argv"]))
        self.assertEqual(motor.estado()["estado"], "ocioso")

    def test_m8b_no_limite_aceito(self):
        """Prefixo de exatamente 19600 (o medido): linha única de 19600, nenhum passo e sem pedaço no argv."""
        motor = self.criar(ARGV_M8B)
        eventos = list(motor.gerar(self.pedido_com_total(motor, PREFIXO_MAXIMO_BLOCO_UNICO)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        troca = self.residente.trocas[0]
        linhas = troca["linhas"]
        self.assertEqual([len(l.split()) - 2 for l in linhas if l.startswith("bloco ")], [19600])
        self.assertEqual(sum(1 for l in linhas if l.startswith("passo ")), 0)
        self.assertFalse(any(a.startswith("prefill_pedaco_M8B=") for a in troca["argv"]))

    def test_m8b_cauda_curta_em_passos(self):
        """9 blocos de 2048 mais cauda de 10: linha única de 18432 e 10 passos."""
        motor = self.criar(ARGV_M8B)
        eventos = list(motor.gerar(self.pedido_com_total(motor, 18442)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        linhas = self.residente.trocas[0]["linhas"]
        self.assertEqual([len(l.split()) - 2 for l in linhas if l.startswith("bloco ")], [18432])
        self.assertEqual(sum(1 for l in linhas if l.startswith("passo ")), 10)

    def conferir_rota_longa(self, motor: MotorReal, total: int, tamanhos: list[int], passos: int = 0) -> None:
        """Atende um prompt acima de 19600 de prefixo e confere a rota em pedaços de 8192.

        @param motor motor com `prefill_M8B=sim` na troca por requisição.
        @param total tokens do prompt.
        @param tamanhos linhas `bloco` esperadas, na ordem.
        @param passos passos M1 esperados (cauda menor que 16).
        @return None
        @llmdoc A troca recebe `prefill_prompt_tokens=<total>` e `prefill_pedaco_M8B=8192` uma vez cada, as linhas
                vão nas posições seguidas do mesmo KV e a troca termina com código 0 e o residente limpo.
        """
        antes = len(self.residente.trocas)
        eventos = list(motor.gerar(self.pedido_com_total(motor, total)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        troca = self.residente.trocas[antes]
        self.assertEqual(troca["argv"].count("prefill_pedaco_M8B=%d" % PEDACO_M8B), 1)
        self.assertEqual(troca["argv"].count("prefill_prompt_tokens=%d" % total), 1)
        self.assertIn("prefill_M8B=sim", troca["argv"])
        blocos = [l.split() for l in troca["linhas"] if l.startswith("bloco ")]
        self.assertEqual([len(b) - 2 for b in blocos], tamanhos)
        self.assertEqual([int(b[1]) for b in blocos], [sum(tamanhos[:i]) for i in range(len(tamanhos))])
        self.assertEqual(sum(1 for l in troca["linhas"] if l.startswith("passo ")), passos)
        self.assertEqual(sum(tamanhos) + passos, total)
        self.assertEqual(troca["codigo"], 0)
        self.assertFalse(self.residente.contaminado)
        self.assertEqual(motor.estado()["estado"], "ocioso")

    def test_m8b_acima_do_limite_vai_em_pedacos(self):
        """Um token acima de 19600 e os 19640 da troca 45: pedaços de 8192 em vez da recusa de antes."""
        motor = self.criar(ARGV_M8B)
        self.conferir_rota_longa(motor, PREFIXO_MAXIMO_BLOCO_UNICO + 1, [8192, 8192, 3217])
        self.conferir_rota_longa(motor, 19640, [8192, 8192, 3256])
        seguinte = list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])
        self.assertFalse(any(a.startswith("prefill_pedaco_M8B=") for a in self.residente.trocas[-1]["argv"]))

    def test_262k_30000_e_257000_em_pedacos(self):
        """Contexto 262144: 30000 tokens em 3 pedaços e a cauda de 5424; 257000 em 31 pedaços e a cauda de 3048."""
        motor = self.criar_262k()
        self.assertEqual(motor.contexto_max, CONTEXTO_262K)
        self.conferir_rota_longa(motor, 30000, [8192] * 3 + [5424])
        self.conferir_rota_longa(motor, 257000, [8192] * 31 + [3048])
        self.assertIn("contexto=262144", self.residente.trocas[-1]["argv"])
        self.assertIn("quente_linhas=16000000", self.residente.trocas[-1]["argv"])
        self.assertIn("prefill_estacionamento_bancos=1", self.residente.trocas[-1]["argv"])

    def test_262k_8000_em_linha_unica(self):
        """Contexto 262144: o prompt de 8000 continua numa linha única, sem pedaço no argv."""
        motor = self.criar_262k()
        eventos = list(motor.gerar(self.pedido_com_total(motor, 8000)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        troca = self.residente.trocas[0]
        self.assertEqual([len(l.split()) - 2 for l in troca["linhas"] if l.startswith("bloco ")], [8000])
        self.assertFalse(any(a.startswith("prefill_pedaco_M8B=") for a in troca["argv"]))
        self.assertEqual(motor.estado()["contexto_max"], CONTEXTO_262K)

    def test_262k_limite_do_contexto_e_da_saida(self):
        """Contexto 262144: prompt mais 32000 igual a 262144 é atendido; um a mais e max_tokens 32001 são recusados."""
        motor = self.criar_262k()
        exato = self.pedido_com_total(motor, CONTEXTO_262K - SAIDA_MAXIMA, max_tokens=SAIDA_MAXIMA)
        eventos = list(motor.gerar(exato))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[0]["tokens_prompt"], CONTEXTO_262K - SAIDA_MAXIMA)
        self.assertIn("prefill_pedaco_M8B=%d" % PEDACO_M8B, self.residente.trocas[0]["argv"])
        motor.desligar()
        self.residente.pedidos.clear()
        acima = self.pedido_com_total(motor, CONTEXTO_262K - SAIDA_MAXIMA + 1, max_tokens=SAIDA_MAXIMA)
        eventos = list(motor.gerar(acima))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("= 262145 tokens, above the context of 262144 tokens", eventos[0]["mensagem"])
        acima_32k = list(motor.gerar(self.pedido_com_total(motor, 1000, max_tokens=SAIDA_MAXIMA + 1)))
        self.assertEqual(acima_32k[-1]["tipo"], "fim", acima_32k[-1])
        livre = list(motor.gerar(self.pedido_com_total(motor, CONTEXTO_262K - 5, max_tokens=None)))
        self.assertEqual(livre[-1]["tipo"], "fim", livre[-1])
        self.assertLessEqual(livre[-1]["tokens_saida"], 5)

    def test_262k_sessao_aberta_reaproveita_acima_de_19600(self):
        """Sessão aberta no 262144: 8232 (base 0), 30000 (base 8192, pedaços de 8192) e 40000 (base 28672).

        @return None
        @llmdoc Os turnos da prova E17-262K-R1 contra o residente falso: uma troca só, cabeçalhos com total acima de
                32767 aceitos (o falso confere contra o `contexto=` do argv, como o HOST), linhas a partir da base
                cortadas na guarda e as bases efetivas de volta em `tokens_reaproveitados`.
        """
        motor = self.criar_262k(ARGV_SESSAO_KV_262K)
        self.assertEqual(motor.modo, "sessao_aberta")
        self.assertEqual(motor.contexto_max, CONTEXTO_262K)
        totais = (8232, 30000, 40000)
        eventos = self.conversa(motor, totais)
        for lista in eventos:
            self.assertEqual(lista[-1]["tipo"], "fim", lista[-1])
        self.assertEqual([e[0]["tokens_reaproveitados"] for e in eventos], [0, 8192, 28672])
        self.assertEqual(len(self.residente.trocas), 1)
        troca = self.residente.trocas[0]
        self.assertIn("contexto=262144", troca["argv"])
        self.assertIn("quente_linhas=16000000", troca["argv"])
        self.assertIn("prefill_estacionamento_bancos=1", troca["argv"])
        self.assertEqual(troca["bases"], [0, 8192, 28672])
        grupos = self.requisicoes_da_troca(troca)
        self.assertEqual([g[0].split()[1] for g in grupos], [str(t) for t in totais])
        # turno de 30000 a partir de 8192: pedaços de 8192 até a guarda 28672 e a cauda de 1328 depois dela
        segundo = [len(l.split()) - 2 for l in grupos[1] if l.startswith("bloco ")]
        self.assertEqual(segundo, [8192, 8192, 4096, 1328])
        self.assertFalse(self.residente.contaminado)

    def test_saida_excedida_vira_400_em_fluxo_pelos_tradutores(self):
        """`max_tokens` acima de 32000 sofre clamp seguro (200 SSE); prompt >= contexto continua 400 JSON sem troca.

        @return None
        @llmdoc A conferência prévia (`conferir_pedido`) roda antes de o tradutor abrir o SSE: pedidos com
                `max_tokens: 32001` em prompt curto passam com clamp seguro ao contexto, enquanto prompts que ocupam
                o contexto inteiro continuam saindo como 400 `context_length_exceeded` sem abrir troca.
        """
        from llm_http_server.metrics.registry import Registro
        from llm_http_server.core.queue import FilaMultiplexada
        from llm_http_server.translators import anthropic, openai

        registro = Registro(str(self.pasta / "metricas.sqlite"), gravacao_automatica=False)
        self.addCleanup(registro.fechar)
        motor = self.criar_262k()
        fila = FilaMultiplexada(motor, registro)
        mensagens_curtas = [{"role": "user", "content": "Oi"}]
        # 1. max_tokens > 32000 sofre clamp seguro (não dá 400!)
        resp_ok = openai.chat_completions(contexto_da_rota({"model": "Qwen3.8-Flash-Next", "max_tokens": 64000,
                                                          "messages": mensagens_curtas, "stream": False}, fila))
        self.assertEqual(resp_ok["status"], 200, resp_ok)
        self.assertIn("timings", resp_ok["json"])
        motor.desligar()
        self.residente.pedidos.clear()
        # 2. Prompt ocupando o contexto inteiro continua 400 JSON em todas as rotas
        mensagens_cheias = [{"role": "user", "content": "z" * CONTEXTO_262K}]
        ferramenta_anthropic = {"name": "ler", "input_schema": FERRAMENTAS_REAL[0]["function"]["parameters"]}
        chamadas = ((anthropic.tratar_mensagens, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias}),
                    (anthropic.tratar_mensagens, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias,
                                                  "tools": [ferramenta_anthropic]}),
                    (openai.chat_completions, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias}),
                    (openai.chat_completions, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "messages": mensagens_cheias,
                                               "tools": FERRAMENTAS_REAL}),
                    (openai.completions, {"model": "Qwen3.8-Flash-Next", "max_tokens": 16, "prompt": "z" * CONTEXTO_262K}))
        for funcao, corpo in chamadas:
            resposta = funcao(contexto_da_rota(dict(corpo, stream=True), fila))
            self.assertEqual(resposta["status"], 400, (funcao.__name__, "tools" in corpo))
            self.assertNotIn("sse", resposta)
            self.assertEqual(resposta["json"]["error"]["type"], "invalid_request_error")
            if funcao is not anthropic.tratar_mensagens:
                self.assertEqual(resposta["json"]["error"]["code"], "context_length_exceeded")
        self.assertEqual(self.residente.pedidos, [])
        self.assertEqual(motor.estado()["estado"], "ocioso")

    def test_max_tokens_32000_cabe_no_contexto(self):
        """`max_tokens` 32000 com prompt de 768 tokens (soma 32768) é atendido; com 769 é recusado pelo contexto.

        @return None
        @llmdoc `max_tokens` igual à saída máxima (32000) é aceito; o limite seguinte é o contexto do residente. O
                fim chega pelo EOS da resposta do falso.
        """
        motor = self.criar()
        eventos = list(motor.gerar(self.pedido_com_total(motor, 768, max_tokens=32000)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[-1]["motivo"], "fim_turno")
        motor.desligar()
        self.residente.pedidos.clear()
        eventos = list(motor.gerar(self.pedido_com_total(motor, 769, max_tokens=32000)))
        self.conferir_recusa_de_contexto(motor, eventos)
        self.assertIn("prompt of 769 tokens + max_tokens 32000 = 32769 tokens", eventos[0]["mensagem"])

    def test_raciocinio_separado_sem_ferramentas(self):
        """Com raciocínio aberto no prompt, o texto antes de `</think>` vira `raciocinio` e o resto vira `texto`.

        @return None
        @llmdoc `enable_thinking=false` no pedido desliga a separação: a resposta inteira é texto, mesmo com a marca.
        """
        self.residente.resposta = "Pensei bem.\n</think>\n\nResposta final."
        motor = self.criar(tokenizador=TokenizadorFalso(raciocinio=True))
        eventos = list(motor.gerar(pedido()))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual("".join(e["delta"] for e in eventos if e["tipo"] == "raciocinio"), "Pensei bem.")
        self.assertEqual(texto_de(eventos), "Resposta final.")
        self.assertEqual(eventos[-1]["tokens_saida"], len(self.residente.resposta))
        eventos = list(motor.gerar(pedido(variaveis_template={"enable_thinking": False})))
        self.assertNotIn("raciocinio", [e["tipo"] for e in eventos])
        self.assertEqual(texto_de(eventos), self.residente.resposta)

    # ------------------------------------------------------------------ sessão aberta (FRENTE-SESSAO)

    def requisicoes_da_troca(self, troca: dict) -> list[list[str]]:
        """Separa as linhas de uma troca da sessão aberta por cabeçalho.

        @param troca registro da troca do residente falso.
        @return list[list[str]] linhas de cada requisição, começando pelo cabeçalho.
        @llmdoc Auxiliar dos testes da sessão aberta.
        """
        grupos = []
        for linha in troca["linhas"]:
            if linha.startswith("requisicao "):
                grupos.append([])
            grupos[-1].append(linha)
        return grupos

    def test_sessao_aberta_varias_requisicoes_numa_troca(self):
        """Três requisições de tamanhos diferentes numa troca só, cada uma com cabeçalho, plano 2048 e fim."""
        motor = self.criar(ARGV_SESSAO)
        self.assertEqual(motor.modo, "sessao_aberta")
        totais = []
        for total in (5000, 30, 2050):
            eventos = list(motor.gerar(self.pedido_com_total(motor, total)))
            self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
            self.assertEqual(texto_de(eventos), RESPOSTA[:10])
            self.assertIsNone(eventos[-1]["motor_real"]["final_troca"])
            totais.append(total)
        self.assertEqual(len(self.residente.trocas), 1)
        troca = self.residente.trocas[0]
        self.assertEqual(troca["argv"], ARGV_SESSAO)
        self.assertEqual(troca["requisicoes"], totais)
        for total, linhas in zip(totais, self.requisicoes_da_troca(troca)):
            self.assertEqual(linhas[0], "requisicao %d" % total)
            prefill = [len(l.split()) - 2 if l.startswith("bloco ") else 1 for l in linhas
                       if l.startswith("bloco ") or (l.startswith("passo ") and int(l.split()[2]) < total)]
            self.assertEqual(prefill, plano_prefill(total, 2048))
            self.assertEqual(linhas[-1], "fim")
        estado = motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertEqual(estado["motor_real"]["sessao"], "pronta")
        self.assertEqual(estado["motor_real"]["requisicoes_na_troca"], 3)
        self.assertEqual(self.residente.sessoes_controle, 1)
        motor.desligar()
        self.assertEqual(troca["codigo"], 0)
        self.assertFalse(self.residente.contaminado)
        self.assertTrue(self.trava_livre())

    def conferir_recusa_por_requisicao(self, atributo: str, linhas_recusadas: int) -> None:
        """Recusa do motor numa requisição da sessão aberta: 400 do pedido, troca viva e a seguinte atendida nela.

        @param atributo `recusar_cabecalho` ou `recusar_linha` do residente falso.
        @param linhas_recusadas linhas que a requisição recusada mandou (o cabeçalho e, na recusa da primeira
               linha, a própria linha).
        @return None
        @llmdoc Nada além da linha recusada sai: nem resto do prompt, nem `fim`, nem EOF.
        """
        motor = self.criar(ARGV_SESSAO)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        setattr(self.residente, atributo, True)
        eventos = list(motor.gerar(self.pedido_com_total(motor, 4000)))
        self.assertEqual(eventos[-1]["tipo"], "erro", eventos[-1])
        self.assertIs(eventos[-1]["pedido_invalido"], True)
        self.assertEqual(eventos[-1]["recusa"], "recusa_motor")
        self.assertIn("open session (the exchange continues)", eventos[-1]["mensagem"])
        troca = self.residente.trocas[0]
        self.assertEqual(len(self.requisicoes_da_troca(troca)[-1]), linhas_recusadas)
        self.assertIsNone(troca["codigo"])
        estado = motor.estado()
        self.assertEqual(estado["estado"], "ocioso")
        self.assertEqual(estado["motor_real"]["sessao"], "pronta")
        self.assertIsNone(estado["motor_real"]["ultimo_erro"])
        setattr(self.residente, atributo, False)
        seguinte = list(motor.gerar(self.pedido_com_total(motor, 2100)))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertEqual(troca["requisicoes"], [3000, 2100])
        motor.desligar()
        self.assertEqual(troca["codigo"], 0)
        self.assertFalse(self.residente.contaminado)

    def test_sessao_aberta_recusa_do_cabecalho_mantem_a_troca(self):
        """Cabeçalho recusado: só aquela requisição falha (400) e a troca segue para a próxima."""
        self.conferir_recusa_por_requisicao("recusar_cabecalho", 1)

    def test_sessao_aberta_recusa_da_primeira_linha_mantem_a_troca(self):
        """Primeira linha recusada: o ordinal não avança e a requisição seguinte é atendida na mesma troca."""
        self.conferir_recusa_por_requisicao("recusar_linha", 2)

    def test_sessao_aberta_cancelamento_conclui_e_mantem_a_troca(self):
        """Fechar o gerador no meio do prefill manda o resto do prompt e o fim; a troca continua aberta."""
        motor = self.criar(ARGV_SESSAO)
        geracao = motor.gerar(self.pedido_com_total(motor, 6000))
        for evento in geracao:
            if evento["tipo"] == "fase" and evento.get("progresso", 0) > 0:
                break
        geracao.close()
        troca = self.residente.trocas[0]
        self.assertEqual(troca["requisicoes"], [6000])
        self.assertEqual(motor.estado()["estado"], "ocioso")
        seguinte = list(motor.gerar(pedido("depois")))
        self.assertEqual(texto_de(seguinte), RESPOSTA)
        self.assertEqual(len(self.residente.trocas), 1)
        motor.desligar()
        self.assertEqual(troca["codigo"], 0)

    def test_sessao_aberta_ociosidade_fecha_pelo_eof_entre_requisicoes(self):
        """Ociosa, a sessão aberta fecha pelo EOF entre requisições (código 0) e a próxima abre troca nova."""
        motor = self.criar(ARGV_SESSAO, liberar_apos_ocioso_s=0.3)
        list(motor.gerar(self.pedido_com_total(motor, 2500)))
        limite = time.monotonic() + 5
        while (motor.estado()["motor_real"]["trava_gpu"] or self.residente.trocas[0]["codigo"] is None) and \
                time.monotonic() < limite:
            time.sleep(0.05)
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        eventos = list(motor.gerar(self.pedido_com_total(motor, 2500)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(len(self.residente.trocas), 2)
        self.assertEqual(self.residente.trocas[1]["requisicoes"], [2500])

    def test_sessao_aberta_m8b_em_pedacos_sem_limite_da_linha_unica(self):
        """M8B na sessão aberta: prefixo em linhas de até 8192 (19.640 tokens passam), cauda curta em passos."""
        motor = self.criar(ARGV_SESSAO_M8B)
        for total in (19640, 8202):
            eventos = list(motor.gerar(self.pedido_com_total(motor, total)))
            self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        grupos = self.requisicoes_da_troca(self.residente.trocas[0])
        self.assertEqual([len(l.split()) - 2 for l in grupos[0] if l.startswith("bloco ")], [8192, 8192, 3256])
        self.assertEqual([int(l.split()[1]) for l in grupos[0] if l.startswith("bloco ")], [0, 8192, 16384])
        self.assertEqual([len(l.split()) - 2 for l in grupos[1] if l.startswith("bloco ")], [8192])
        self.assertEqual(len(self.residente.trocas), 1)

    def test_sessao_aberta_linha_de_2048_no_m8b_vira_recusa_limpa(self):
        """O erro da troca 45 (linha de 2048 onde o plano pede 8192) recusa só a requisição; a sessão continua."""
        motor = self.criar(ARGV_SESSAO_M8B)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        sessao = motor._sessao
        self.assertEqual(sessao.abrir_requisicao(30000), 1)
        with self.assertRaises(RecusaMotor) as recusa:
            sessao.comando("bloco 0 " + " ".join(["7"] * 2048))
        self.assertTrue(recusa.exception.por_requisicao)
        self.assertIsNone(sessao.recusa)
        self.assertFalse(sessao.em_requisicao)
        eventos = list(motor.gerar(self.pedido_com_total(motor, 30000)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        troca = self.residente.trocas[0]
        self.assertEqual(troca["requisicoes"], [3000, 30000])
        motor.desligar()
        self.assertEqual(troca["codigo"], 0)

    def test_troca_por_requisicao_com_pedacos_braco_da_prova(self):
        """Troca nova com pedaços (braço B da prova): mesmo plano da sessão, prefill_prompt_tokens no argv."""
        motor = self.criar(ARGV_M8B + ["prefill_pedaco_M8B=8192"])
        self.assertEqual(motor.modo, "troca_por_requisicao")
        eventos = list(motor.gerar(self.pedido_com_total(motor, 19640)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        troca = self.residente.trocas[0]
        self.assertIn("prefill_prompt_tokens=19640", troca["argv"])
        self.assertEqual([len(l.split()) - 2 for l in troca["linhas"] if l.startswith("bloco ")], [8192, 8192, 3256])
        self.assertEqual(troca["codigo"], 0)

    def test_sessao_aberta_argv_invalido_recusado_antes_de_tudo(self):
        """Opções da sessão aberta fora do contrato: ValueError sem residente nem trava."""
        for argv in (ARGV_POR_REQUISICAO + ["prefill_sessao=fechada"],
                     ARGV_CONTINUO + ["prefill_sessao=aberta"],
                     ARGV_SESSAO + ["prefill_M8B=sim"],
                     ARGV_POR_REQUISICAO + ["prefill_pedaco_M8B=8192"],
                     ARGV_SESSAO + ["prefill_M8B=sim", "prefill_pedaco_M8B=5000"]):
            with self.assertRaises(ValueError, msg=argv[-1]):
                self.criar(argv)
        self.assertEqual(self.residente.pedidos, [])
        self.assertTrue(self.trava_livre())

    # ------------------------------------------------------------------ junção KV + sessão (JUNCAO-KV-SESSAO)

    def conversa(self, motor: MotorReal, totais: tuple[int, ...]) -> list[list[dict]]:
        """Pedidos da mesma conversa, um por total, cada um prefixo exato do seguinte até a moldura final.

        @param motor motor que conta os tokens.
        @param totais tamanhos dos prompts, em ordem.
        @return list[list[dict]] eventos de cada pedido.
        @llmdoc O tokenizador falso usa um ID por caractere e o conteúdo é só `z`: os ids de dois prompts coincidem
                até onde começa a moldura final do menor.
        """
        return [list(motor.gerar(self.pedido_com_total(motor, total))) for total in totais]

    def test_requisicao_atual_traz_consumidos_e_base_para_a_vazao(self):
        """No segundo turno, cada `fase lendo` vê `consumidos` andando a partir da base 8192 e `base` = 8192.

        @return None
        @llmdoc Campos lidos pelo amostrador da vazão ao vivo do painel (`consumidos − base` = tokens calculados).
        """
        motor = self.criar(ARGV_SESSAO_KV)
        list(motor.gerar(self.pedido_com_total(motor, 8232)))
        vistos = []
        for evento in motor.gerar(self.pedido_com_total(motor, 16684)):
            if evento["tipo"] == "fase" and evento.get("fase") == "lendo" and evento["progresso"] > 0:
                atual = motor.estado()["requisicao_atual"]
                vistos.append((atual["consumidos"], atual["base"]))
        self.assertEqual(vistos, [(8192 + n, 8192) for n in self.acumulados_do_plano(16684, 8192)])

    def test_sessao_com_motor_saido_prepara_em_fila(self):
        """Sessão aberta cujo motor saiu: o preparo da troca nova é `fila`, não `lendo` (achado A4 do review).

        @return None
        @llmdoc `motor_saiu` é forçado só até `_sessao_para`, que aqui devolve a mesma sessão (sem abrir troca de
                verdade); o que se confere é o estado publicado antes do preparo, lido pela vazão ao vivo.
        """
        motor = self.criar(ARGV_SESSAO_KV)
        list(motor.gerar(self.pedido_com_total(motor, 8232)))
        sessao = motor._sessao
        sessao.motor_saiu = lambda: True
        original = motor._sessao_para
        vistos = []

        def sessao_para(total: int, maximo: int):
            """Registra o estado no início do preparo e devolve a sessão de antes.

            @param total tamanho do prompt. @param maximo limite de saída.
            @return SessaoTroca a sessão já aberta.
            @llmdoc Auxiliar deste teste.
            """
            vistos.append(motor.estado()["estado"])
            del sessao.motor_saiu
            return original(total, maximo)

        motor._sessao_para = sessao_para
        eventos = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(vistos, ["fila"])

    def acumulados_do_plano(self, total: int, base: int) -> list[int]:
        """Tokens acumulados depois de cada comando do plano reaproveitado.

        @param total tamanho do prompt.
        @param base prefixo reaproveitado.
        @return list[int] soma dos tamanhos dos comandos até cada um.
        @llmdoc Mesmo plano (`plano_prefill_reaproveitado`, pedaço 8192) que o motor usa na sessão aberta.
        """
        soma, saida = 0, []
        for _posicao, n in plano_prefill_reaproveitado(total, base, 8192):
            soma += n
            saida.append(soma)
        return saida

    def test_juncao_tres_turnos_numa_sessao_reaproveitam_o_prefixo(self):
        """Os três turnos da KVPREFIXO-R1 (8232, 16684 e 30000) numa troca só: bases 0, 8192 e 16384."""
        motor = self.criar(ARGV_SESSAO_KV)
        self.assertTrue(motor.estado()["cache_prefixo"]["disponivel"])
        self.assertEqual((motor.estado()["cache_prefixo"]["modo"], motor.estado()["cache_prefixo"]["origem"]),
                         ("sessao", "argv prefill_prefixo_reaproveitado=sessao"))
        totais = (8232, 16684, 30000)
        eventos = self.conversa(motor, totais)
        for lista in eventos:
            self.assertEqual(lista[-1]["tipo"], "fim", lista[-1])
        self.assertEqual([e[0]["tokens_reaproveitados"] for e in eventos], [0, 8192, 16384])
        self.assertEqual([e[-1]["motor_real"]["tokens_reaproveitados"] for e in eventos], [0, 8192, 16384])
        self.assertEqual(len(self.residente.trocas), 1)
        troca = self.residente.trocas[0]
        self.assertEqual(troca["bases"], [0, 8192, 16384])
        grupos = self.requisicoes_da_troca(troca)
        self.assertEqual(grupos[0][0], "requisicao 8232")
        for (total, base), linhas, ids in zip(((16684, 8192), (30000, 16384)), grupos[1:],
                                              troca["ids_requisicoes"][1:]):
            self.assertEqual(linhas[0], "requisicao %d reaproveitar=%d fnv=%016x" % (total, base,
                                                                                    fnv1a64_ids(ids[:base])))
            blocos = [(int(l.split()[1]), len(l.split()) - 2) for l in linhas if l.startswith("bloco ")]
            self.assertEqual(blocos, [(p, n) for p, n in plano_prefill_reaproveitado(total, base, 8192) if n > 1])
        # Cada requisição reconstrói no residente falso os mesmos ids do prompt que o motor tokenizou.
        for total, ids in zip(totais, troca["ids_requisicoes"]):
            self.assertEqual(ids, motor._preparar_prompt(self.pedido_com_total(motor, total)).ids)
        estado = motor.estado()["cache_prefixo"]
        self.assertEqual((estado["posicao_guardada"], estado["reaproveitamentos"], estado["tokens_reaproveitados"]),
                         (28672, 2, 8192 + 16384))
        motor.desligar()
        self.assertEqual(troca["codigo"], 0)
        self.assertEqual(motor.estado()["cache_prefixo"]["posicao_guardada"], 0)

    def test_juncao_turno_curto_reaproveita_sem_avancar_a_guarda(self):
        """Turno com menos de 2048 tokens novos reaproveita a guarda vigente; a guarda só anda quando passa dela."""
        motor = self.criar(ARGV_SESSAO_KV)
        eventos = self.conversa(motor, (8232, 9000, 16684))
        self.assertEqual([e[-1]["tipo"] for e in eventos], ["fim"] * 3)
        troca = self.residente.trocas[0]
        self.assertEqual(troca["bases"], [0, 8192, 8192])
        grupos = self.requisicoes_da_troca(troca)
        self.assertEqual([(int(l.split()[1]), len(l.split()) - 2) for l in grupos[1] if l.startswith("bloco ")],
                         [(8192, 808)])
        self.assertEqual(motor.estado()["cache_prefixo"]["posicao_guardada"], 16384)

    def test_juncao_prompt_divergente_recalcula_desde_zero(self):
        """Prompt que não começa pelo prefixo guardado vai com base 0, sem o campo reaproveitar, e troca a guarda."""
        motor = self.criar(ARGV_SESSAO_KV)
        list(motor.gerar(self.pedido_com_total(motor, 8232)))
        outro = pedido("w" * 9000)
        eventos = list(motor.gerar(outro))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual(eventos[0]["tokens_reaproveitados"], 0)
        troca = self.residente.trocas[0]
        self.assertEqual(troca["bases"], [0, 0])
        self.assertTrue(self.requisicoes_da_troca(troca)[1][0].startswith("requisicao "))
        self.assertNotIn("reaproveitar", self.requisicoes_da_troca(troca)[1][0])
        self.assertEqual(motor.estado()["cache_prefixo"]["posicao_guardada"], 8192)

    def test_juncao_recusa_da_primeira_linha_esquece_o_prefixo_e_a_sessao_segue(self):
        """Recusa da primeira linha de um turno reaproveitado: 400, troca viva e o turno seguinte recalcula desde 0."""
        motor = self.criar(ARGV_SESSAO_KV)
        list(motor.gerar(self.pedido_com_total(motor, 8232)))
        self.residente.recusar_linha = True
        eventos = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual(eventos[-1]["tipo"], "erro", eventos[-1])
        self.assertEqual(eventos[-1]["recusa"], "recusa_motor")
        self.assertEqual(motor.estado()["cache_prefixo"]["posicao_guardada"], 0)
        self.residente.recusar_linha = False
        seguinte = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])
        troca = self.residente.trocas[0]
        self.assertEqual(troca["bases"], [0, 0])
        self.assertEqual(len(self.residente.trocas), 1)
        motor.desligar()
        self.assertEqual(troca["codigo"], 0)

    def test_juncao_cabecalho_com_fnv_errado_e_recusado_sem_fechar(self):
        """O residente recusa cabeçalho com fnv diferente do prefixo guardado; a sessão segue entre requisições."""
        motor = self.criar(ARGV_SESSAO_KV)
        list(motor.gerar(self.pedido_com_total(motor, 8232)))
        sessao = motor._sessao
        with self.assertRaises(RecusaMotor) as recusa:
            sessao.abrir_requisicao(16684, 8192, 12345)
        self.assertTrue(recusa.exception.por_requisicao)
        self.assertFalse(sessao.em_requisicao)
        with self.assertRaises(ErroResidente):
            sessao.abrir_requisicao(16684, 8192, None)
        seguinte = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])
        self.assertEqual(self.residente.trocas[0]["bases"], [0, 8192])

    def test_juncao_sem_opcao_cache_indisponivel_e_argv_fora_do_contrato(self):
        """Sem a opção o cache fica indisponível; a opção fora da sessão aberta ou com lista é recusada."""
        motor = self.criar(ARGV_SESSAO_M8B)
        self.assertFalse(motor.estado()["cache_prefixo"]["disponivel"])
        self.assertIn("prefill_prefixo_reaproveitado=sessao", motor.estado()["cache_prefixo"]["motivo"])
        motor.desligar()
        for argv in (ARGV_M8B + ["prefill_pedaco_M8B=8192", "prefill_prefixo_reaproveitado=sessao"],
                     ARGV_SESSAO_M8B + ["prefill_prefixo_reaproveitado=0,8192"]):
            with self.assertRaises(ValueError, msg=argv[-1]):
                self.criar(argv)

    # ------------------------------------------------------------------ sessão aberta em produção (E17)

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
        """MotorReal da sessão aberta com reaproveitamento, ociosidade longa e vigia rápido sobre uma sonda falsa.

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
        return self.criar(ARGV_SESSAO_KV, **opcoes)

    def test_sessao_sem_sinal_fica_viva_entre_turnos_e_reaproveita(self):
        """Sem rodada da GPU pedindo, a sessão sobrevive à pausa entre turnos: uma troca, base 8192 no segundo."""
        motor = self.motor_com_vigia([None])
        primeiro = list(motor.gerar(self.pedido_com_total(motor, 8232)))
        time.sleep(0.4)
        segundo = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual([primeiro[-1]["tipo"], segundo[-1]["tipo"]], ["fim", "fim"], segundo[-1])
        self.assertEqual(segundo[-1]["motor_real"]["tokens_reaproveitados"], 8192)
        self.assertEqual(len(self.residente.trocas), 1)
        detalhe = motor.estado()["motor_real"]
        self.assertEqual((detalhe["sessao"], detalhe["trava_gpu"], detalhe["cessao"]), ("pronta", True, None))
        self.assertEqual((detalhe["liberar_apos_ocioso_s"], detalhe["intervalo_cessao_s"]), (600.0, 0.05))

    def test_cessao_fecha_a_sessao_ociosa_e_recusa_troca_nova_enquanto_a_fila_pede(self):
        """Com a fila pedindo: EOF limpo, trava solta, estado do jeito que o http_ocioso das filas exige e 503 lógico."""
        sinais = [None]
        motor = self.motor_com_vigia(sinais)
        list(motor.gerar(self.pedido_com_total(motor, 8232)))
        sinais.append("GPU queue run ahead (TESTE, PID 1)")
        self.assertTrue(self.esperar(lambda: self.residente.trocas[0]["codigo"] == 0 and self.trava_livre()))
        estado = motor.estado()
        self.assertEqual((estado["estado"], estado["fila"], estado["requisicao_atual"]), ("ocioso", 0, None))
        self.assertEqual((estado["motor_real"]["sessao"], estado["motor_real"]["trava_gpu"]), ("ausente", False))
        self.assertNotEqual(estado["motor_real"]["contaminado"], True)
        self.assertIn("TESTE", estado["motor_real"]["cessao"]["motivo"])
        self.assertEqual(estado["cache_prefixo"]["posicao_guardada"], 0)
        recusado = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual(recusado[-1]["tipo"], "erro", recusado[-1])
        self.assertIn("bench yielded to the GPU queue", recusado[-1]["mensagem"])
        self.assertEqual(motor.estado()["estado"], "ocioso")
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertTrue(self.trava_livre())
        sinais.append(None)
        seguinte = list(motor.gerar(self.pedido_com_total(motor, 16684)))
        self.assertEqual(seguinte[-1]["tipo"], "fim", seguinte[-1])
        self.assertEqual(seguinte[-1]["motor_real"]["tokens_reaproveitados"], 0)
        self.assertEqual(len(self.residente.trocas), 2)
        self.assertIsNone(motor.estado()["motor_real"]["cessao"])

    def test_cessao_com_sonda_em_falha_cede_com_motivo_explicito(self):
        """Sonda que falha sempre (também na releitura) conta como pedido da fila: a sessão cede e o motivo diz a falha."""
        from napkin.server.motor.cessao import ErroSonda

        sinais = [None]
        motor = self.motor_com_vigia(sinais)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        sinais.append(ErroSonda("wsl.exe missing"))
        self.assertTrue(self.esperar(lambda: self.trava_livre() and motor.estado()["motor_real"]["cessao"]))
        self.assertIn("queue probe failed twice in a row (wsl.exe missing; reread: wsl.exe missing)",
                      motor.estado()["motor_real"]["cessao"]["motivo"])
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
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("TimeoutExpired"), None])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        self.assertEqual(list(motor.gerar(self.pedido_com_total(motor, 3000)))[-1]["tipo"], "fim")
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(len(chamadas), 3)
        detalhe = motor.estado()["motor_real"]
        self.assertEqual((detalhe["sessao"], detalhe["trava_gpu"], detalhe["cessao"]), ("pronta", True, None))

    def test_vigia_com_falha_unica_e_releitura_com_pedido_cede_pelo_pedido(self):
        """Falha uma vez e a releitura vê a fila pedindo: cede com o motivo da releitura, não com o da falha."""
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("TimeoutExpired"), "manual bench request (t)"])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertEqual(motor._ceder_se_preciso(), "manual bench request (t)")
        self.assertEqual(len(chamadas), 3)
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertTrue(self.trava_livre())

    def test_vigia_com_falha_dupla_da_sonda_cede(self):
        """Falha e a releitura falha de novo: a sessão cede, com os dois erros no motivo."""
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("TimeoutExpired 1"), ErroSonda("TimeoutExpired 2")])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        motivo = motor._ceder_se_preciso()
        self.assertEqual(motivo, "queue probe failed twice in a row (TimeoutExpired 1; reread: "
                                 "TimeoutExpired 2)")
        self.assertEqual(len(chamadas), 3)
        self.assertEqual(motor.estado()["motor_real"]["cessao"]["motivo"], motivo)
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertEqual(self.residente.trocas[0]["codigo"], 0)
        self.assertTrue(self.trava_livre())

    def test_vigia_com_falha_simples_em_sonda_com_retentativas_rele(self):
        """Sonda com 3 tentativas que falha sem passar por elas (código 2, saída fora do contrato) ainda é relida."""
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([None, ErroSonda("probe through wsl.exe exited with 2: b''"), None])
        sonda.tentativas = 3
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(len(chamadas), 3)
        detalhe = motor.estado()["motor_real"]
        self.assertEqual((detalhe["sessao"], detalhe["trava_gpu"], detalhe["cessao"]), ("pronta", True, None))

    def test_vigia_com_falha_apos_retentativas_cede_sem_reler(self):
        """Falha que já esgotou as retentativas do transporte não é relida: a sessão cede na hora, com o erro no motivo."""
        from napkin.server.motor.cessao import ErroSondaAposRetentativas

        erro = ErroSondaAposRetentativas("probe through wsl.exe failed after 3 attempts: TimeoutExpired")
        sonda, chamadas = self.sonda_roteirizada([None, erro])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertEqual(motor._ceder_se_preciso(),
                         "queue probe failed after retries (probe through wsl.exe failed after 3 attempts: "
                         "TimeoutExpired)")
        self.assertEqual(len(chamadas), 2)
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertTrue(self.trava_livre())

    def test_tique_do_vigia_com_excecao_inesperada_cede_e_registra(self):
        """Exceção que não é ErroSonda na sonda: o tique cede pela falha, sem reler, e a descrição vai ao estado."""
        erro = UnicodeDecodeError("ascii", b"\xff", 0, 1, "ordinal not in range(128)")
        sonda, chamadas = self.sonda_roteirizada([None, erro])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        motivo = motor._tique_vigia()
        self.assertTrue(motivo.startswith("yield watcher failed (UnicodeDecodeError: "), motivo)
        self.assertEqual(len(chamadas), 2)
        detalhe = motor.estado()["motor_real"]
        self.assertEqual((detalhe["sessao"], detalhe["cessao"]["motivo"], detalhe["ultimo_erro"]),
                         ("ausente", motivo, motivo))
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
        self.assertIn("forced yield failed (RuntimeError: broken yield", motor.estado()["motor_real"]["ultimo_erro"])
        motor._parar_vigia.set()
        motor._vigia.join(timeout=5.0)
        self.assertFalse(motor._vigia.is_alive())

    def test_troca_nova_depois_do_desligar_recusada_pela_sonda_fechada(self):
        """desligar() fecha a SondaFilaGPU de vez: a troca nova depois dele é BancadaOcupada, sem consultar nem abrir."""
        (self.pasta / "fila").mkdir()
        sonda = SondaFilaGPU(str(self.pasta), str(self.pasta / "fila"))
        motor = self.criar(ARGV_SESSAO_KV, liberar_apos_ocioso_s=600.0, intervalo_cessao_s=60.0, sonda_fila=sonda)
        self.assertEqual(list(motor.gerar(self.pedido_com_total(motor, 3000)))[-1]["tipo"], "fim")
        motor.desligar()
        recusado = list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertEqual(recusado[-1]["tipo"], "erro", recusado[-1])
        self.assertIn("bench yielded to the GPU queue: queue probe closed", recusado[-1]["mensagem"])
        self.assertEqual(len(self.residente.trocas), 1)
        self.assertTrue(self.trava_livre())

    def test_chaves_da_sonda_wsl_sem_sonda_ligada_recusadas(self):
        """sonda_wsl_* sem intervalo_cessao_s, ou com sonda injetada, é ValueError; com a sonda padrão ligada vale."""
        with self.assertRaisesRegex(ValueError, "sonda_wsl_modo, sonda_wsl_tentativas without intervalo_cessao_s"):
            self.criar(configuracao={"sonda_wsl_modo": "persistente", "sonda_wsl_tentativas": 5})
        with self.assertRaisesRegex(ValueError, "sonda_wsl_prazo_s with an injected sonda_fila"):
            self.criar(configuracao={"intervalo_cessao_s": 60.0, "sonda_wsl_prazo_s": 5.0}, sonda_fila=lambda: None)
        motor = self.criar(configuracao={"intervalo_cessao_s": 60.0, "sonda_wsl_modo": "persistente",
                                         "sonda_wsl_tentativas": 5})
        self.assertEqual((motor._sonda_fila.modo, motor._sonda_fila.tentativas), ("persistente", 5))

    def test_vigia_com_sonda_que_responde_nao_cede_nem_rele(self):
        """Sonda que responde sem pedido: nada muda e não há releitura (uma chamada por consulta)."""
        sonda, chamadas = self.sonda_roteirizada([None, None])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertIsNone(motor._ceder_se_preciso())
        self.assertEqual(chamadas, [None, None])
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "pronta")

    def test_admissao_com_falha_unica_da_sonda_abre_a_troca(self):
        """Na abertura de troca nova, falha uma vez e a releitura responde sem pedido: a troca abre e o pedido sai."""
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired"), None])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertEqual(eventos[-1]["tipo"], "fim", eventos[-1])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 1))
        self.assertIsNone(motor.estado()["motor_real"]["cessao"])

    def test_admissao_com_falha_dupla_da_sonda_recusa_a_troca(self):
        """Na abertura de troca nova, falha e a releitura falha: BancadaOcupada, motor ocioso, sem troca."""
        from napkin.server.motor.cessao import ErroSonda

        sonda, chamadas = self.sonda_roteirizada([ErroSonda("TimeoutExpired 1"), ErroSonda("TimeoutExpired 2")])
        motor = self.motor_com_vigia([], intervalo_cessao_s=60.0, sonda_fila=sonda)
        eventos = list(motor.gerar(self.pedido_com_total(motor, 3000)))
        self.assertEqual(eventos[-1]["tipo"], "erro", eventos[-1])
        self.assertIn("BancadaOcupada: bench yielded to the GPU queue: queue probe failed twice in a row",
                      eventos[-1]["mensagem"])
        self.assertEqual((len(chamadas), len(self.residente.trocas)), (2, 0))
        self.assertEqual(motor.estado()["estado"], "ocioso")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")

    def test_cessao_nao_interrompe_requisicao_em_curso(self):
        """Com a trava de geração tomada (requisição em curso) a cessão espera; livre, ela acontece."""
        sinais = [None]
        motor = self.motor_com_vigia(sinais, intervalo_cessao_s=60.0)
        list(motor.gerar(self.pedido_com_total(motor, 3000)))
        sinais.append("manual bench request (test)")
        with motor._trava_geracao:
            self.assertIsNone(motor._ceder_se_preciso())
            self.assertEqual(motor.estado()["motor_real"]["sessao"], "pronta")
        self.assertEqual(motor._ceder_se_preciso(), "manual bench request (test)")
        self.assertEqual(motor.estado()["motor_real"]["sessao"], "ausente")
        self.assertTrue(self.trava_livre())
        self.assertIsNone(motor._ceder_se_preciso())

    def test_vigia_so_liga_com_a_politica_de_ociosidade(self):
        """Construído sem política (partida autenticada do HTTP), o vigia não nasce; com ela nasce e para no desligar."""
        motor = self.motor_com_vigia([None], liberar_apos_ocioso_s=None)
        self.assertIsNone(motor._vigia)
        self.assertTrue(motor.estado()["motor_real"]["trava_gpu"])
        motor.liberar_apos_ocioso_s = 600.0
        motor._agendar_liberacao()
        self.assertTrue(motor._vigia.is_alive())
        self.assertEqual(motor.estado()["motor_real"]["liberar_apos_ocioso_s"], 600.0)
        motor.desligar()
        motor._vigia.join(2)
        self.assertFalse(motor._vigia.is_alive())
        with self.assertRaises(ValueError):
            self.criar(ARGV_SESSAO_KV, intervalo_cessao_s=0)

    def test_opcoes_acrescentadas_ligam_a_sessao_sobre_o_argv_de_producao(self):
        """O argv de produção (M8B por requisição) mais as três opções vira sessão aberta com reaproveitamento."""
        motor = self.criar(ARGV_M8B, opcoes_acrescentadas=["prefill_sessao=aberta", "prefill_pedaco_M8B=8192",
                                                           "prefill_prefixo_reaproveitado=sessao"])
        self.assertEqual((motor.modo, motor.pedaco, motor.reaproveitar_prefixo), ("sessao_aberta", 8192, True))
        self.assertEqual(motor.argv[-3:], ["prefill_sessao=aberta", "prefill_pedaco_M8B=8192",
                                           "prefill_prefixo_reaproveitado=sessao"])
        motor.desligar()
        for acrescentadas in (["prefill_M8B=sim"], ["prefill_sessao"], "prefill_sessao=aberta"):
            with self.assertRaises(ValueError, msg=repr(acrescentadas)):
                self.criar(ARGV_M8B, opcoes_acrescentadas=acrescentadas)
        self.assertEqual(self.residente.pedidos, [])


class TestesEncerrarTroca(unittest.TestCase):
    """`SessaoTroca.encerrar` com a resposta final das duas gerações do residente.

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
        sessao = SessaoTroca(None, {}, "C:\\mk395\\build\\X\\mk395_motor.dll", list(ARGV_CONTINUO),
                             Path(self._pasta.name) / "stderr.txt", "teste", 1.0)
        sessao.final = final
        return sessao.encerrar(prazo=1.0)

    def test_fim_sem_hash_depois_da_base_b(self):
        """Residente da base B (ROCm 10.2): `fim` sem `hash_depois` encerra sem erro."""
        final = {"etapa": "fim", "troca": 1, "codigo": 0, "executou": True, "descarregado": True,
                 "contaminado": False, "motivo": ""}
        self.assertEqual(self.encerrar_com(final), final)

    def test_hash_depois_do_residente_101_ignorado(self):
        """Residente 10.1: `hash_depois` vem e não é lido, com qualquer valor."""
        for valor in ("ok", "divergente"):
            final = {"etapa": "fim", "troca": 1, "codigo": 0, "contaminado": False, "hash_depois": valor}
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
        (self.pasta / "troca").mkdir(exist_ok=True)
        return SessaoTroca(TransporteTCP(None), {}, "C:\\mk395\\build\\X\\mk395_motor.dll", list(ARGV_CONTINUO),
                           self.pasta / "troca" / "stderr-HOST.bin", "teste", 1.0)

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
    """Funções sem residente: métricas do stderr e plano de prefill.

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

    def test_metricas_de_linhas_reais(self):
        """Faltas e espera do Engram e drafts aceitos do MTP."""
        metricas = extrair_metricas_stderr(LINHAS_REAIS)
        self.assertEqual(metricas["engram_faltas"], 24303 + 16831)
        self.assertAlmostEqual(metricas["engram_espera_ms"], 0.0047)
        self.assertEqual(metricas["mtp_drafts_aceitos"], 4)
        self.assertEqual(metricas["mtp_verificacoes"], 2)

    def test_metricas_ausentes_ficam_none(self):
        """Sem linhas, nada é inventado."""
        metricas = extrair_metricas_stderr("serve carga ok\n")
        self.assertIsNone(metricas["engram_faltas"])
        self.assertIsNone(metricas["engram_espera_ms"])
        self.assertIsNone(metricas["mtp_drafts_aceitos"])

    def test_plano_prefill(self):
        """Rota 2048 com cauda em bloco ou M1, e MKG1 64/32/16."""
        self.assertEqual(plano_prefill(5000, 2048), [2048, 2048, 904])
        self.assertEqual(plano_prefill(2050, 2048), [2048, 1, 1])
        self.assertEqual(plano_prefill(100, 64), [64, 32, 1, 1, 1, 1])
        self.assertEqual(plano_prefill(3, 1), [1, 1, 1])

    def test_plano_bloco_unico_e_limite(self):
        """Linha única do M8B até 19600 de prefixo (cauda de 16 ou mais incluída); acima, pedaços de 8192."""
        self.assertEqual(prefixo_grande_texto(8000), 8000)
        self.assertEqual(prefixo_grande_texto(8202), 8192)
        self.assertEqual(prefixo_grande_texto(8208), 8208)
        self.assertEqual(prefixo_grande_texto(19640), 19640)
        self.assertEqual(prefixo_grande_texto(10), 0)
        self.assertEqual(plano_prefill(8000, 2048, True), [8000])
        self.assertEqual(plano_prefill(8192, 2048, True), [8192])
        self.assertEqual(plano_prefill(8202, 2048, True), [8192] + [1] * 10)
        self.assertEqual(plano_prefill(8208, 2048, True), [8208])
        self.assertEqual(plano_prefill(19600, 2048, True), [19600])
        self.assertEqual(plano_prefill(18442, 2048, True), [18432] + [1] * 10)
        self.assertEqual(plano_prefill(2050, 2048, True), [2048, 1, 1])
        self.assertFalse(usa_pedacos_M8B(19600))
        self.assertTrue(usa_pedacos_M8B(19610))
        self.assertTrue(usa_pedacos_M8B(19616))
        self.assertEqual(plano_prefill(19610, 2048, True), [8192, 8192, 3226])
        self.assertEqual(plano_prefill(19601, 2048, True), [8192, 8192, 3217])
        self.assertEqual(plano_prefill(20480, 2048, True), [8192, 8192, 4096])
        self.assertEqual(plano_prefill(24576, 2048, True), [8192] * 3)
        self.assertEqual(plano_prefill(24586, 2048, True), [8192] * 3 + [1] * 10)
        self.assertEqual(plano_prefill(30000, 2048, True), [8192] * 3 + [5424])
        self.assertEqual(plano_prefill(257000, 2048, True), [8192] * 31 + [3048])
        # a rota longa automática é a mesma partição do pedaço explícito de 8192 (sessão aberta)
        for total in (19601, 30000, 257000):
            self.assertEqual(plano_prefill(total, 2048, True), plano_prefill(total, 2048, True, PEDACO_M8B))
        self.assertEqual(plano_prefill(19640, 2048)[:9], [2048] * 9)

    def test_plano_em_pedacos(self):
        """Pedaços do M8B: linhas de até P num múltiplo de 2048, cauda curta em passos, até 2048 igual à rota 2048."""
        self.assertEqual(plano_prefill(19640, 2048, True, 8192), [8192, 8192, 3256])
        self.assertEqual(plano_prefill(8202, 2048, True, 8192), [8192] + [1] * 10)
        self.assertEqual(plano_prefill(16400, 2048, True, 8192), [8192, 8192, 16])
        self.assertEqual(plano_prefill(32767, 2048, True, 32768), [32767])
        self.assertEqual(plano_prefill(2050, 2048, True, 8192), [2048, 1, 1])
        self.assertEqual(plano_prefill(1000, 2048, True, 8192), [1000])
        for pedaco in (2048, 5000, 34816):
            with self.assertRaises(ValueError):
                plano_prefill(4096, 2048, True, pedaco)
        with self.assertRaises(ValueError):
            plano_prefill(4096, 2048, False, 8192)

    def test_recusa_por_requisicao_diz_o_escopo(self):
        """A mensagem da recusa diz se a troca continua (sessão aberta) ou se foi a primeira linha da troca."""
        self.assertEqual(str(RecusaMotor("x", por_requisicao=True)),
                         "engine refused the request in the open session (the exchange continues) without changing "
                         "state: x")
        self.assertEqual(str(RecusaMotor("x")), "engine refused the first line of the exchange without changing state: x")
        self.assertIn("batch slot 3 (the exchange continues)", str(RecusaMotor("x", vaga=3)))
        self.assertEqual(RecusaMotor("x", vaga=1).evento()["mensagem"],
                         "engine refused the request in batch slot 1 (the exchange continues) without changing state: x")


if __name__ == "__main__":
    unittest.main()
