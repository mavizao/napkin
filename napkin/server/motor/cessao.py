"""Sonda da fila da GPU: diz se uma rodada da bancada está pedindo a GPU, para a sessão aberta do HTTP ceder.

Responsabilidades:
- Reconhecer, só por leitura no WSL, os três sinais de que a bancada precisa da GPU: o pedido manual
  `/tmp/mk395-pedido-bancada` (sessão principal, recuperação focal, janela de medição), a marca
  `/tmp/mk395-execucao-esperando.<pid>` de uma admissão com GPU esperando as travas (`admitir_CPU_sem_sinais.py`) e
  uma rodada à frente da fila da meta (`FILA-META-1900-20261123/pid-*.txt`, gravado pelo `lancar.sh` para cada
  rodada) que use o residente direto.
- Não contar como pedido da GPU a rodada encadeada que ainda espera a anterior (o último argumento dela é o PID de
  outra rodada viva da fila, contrato do `encadear_na_fila.sh`) nem a rodada cliente do próprio HTTP, que se declara
  pela marca `/tmp/mk395-cliente-http.<pid>` (PID da rodada, o `$$` do fila_*.sh).
- Rodar a mesma conferência a partir do Python do Windows, onde o servidor HTTP de produção vive, chamando este
  arquivo pelo `wsl.exe` (o `/tmp` e o `/proc` que importam são os do WSL).

@package napkin.server.motor
@llmdoc Módulo autocontido (só biblioteca padrão, sem import relativo) porque o Python do Windows o executa como
        script dentro do WSL (`wsl.exe -e python3 -I -B <este arquivo>`), que imprime uma linha JSON
        `{"motivo": <texto ou null>}`. Parte da definição de "rodada da GPU pedindo" da proposta E14 (marca de espera e
        PID vivo da fila; o PID reaproveitado é recusado pelo escopo `mk395-fila-<rótulo>.scope` do systemd, lido em
        `/proc/<pid>/cgroup`, e não pelo início do processo, cujo relógio deriva no WSL), mais o pedido manual, e
        refina a rodada viva: só conta a
        rodada à frente (a encadeada atrás de outra rodada viva só espera e não usa a GPU) e que não seja cliente do
        HTTP (a que manda pedidos ao 8080 seria recusada pela própria cessão). Nunca escreve nem sinaliza nada.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import string
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

PEDIDO_BANCADA = "mk395-pedido-bancada"
PREFIXO_ESPERANDO = "mk395-execucao-esperando."
# @llmdoc Marca da rodada cliente do HTTP: `touch /tmp/mk395-cliente-http.$$` no início do fila_*.sh (o `$$` é o PID
#   gravado no pid-*.txt, porque o lancar.sh faz exec do script). Vale com a rodada viva e a marca gravada até
#   FOLGA_PID_S antes do pid-*.txt dela, ou depois (marca velha de PID reaproveitado não conta); não precisa ser apagada.
PREFIXO_CLIENTE_HTTP = "mk395-cliente-http."
PASTA_FILA_PADRAO = os.environ.get("NAPKIN_QUEUE_DIR", "")
# @llmdoc Folga entre o mtime da marca de cliente e o do pid-*.txt: o lancar.sh grava o pid-*.txt logo antes do exec
#   do fila_*.sh, que faz o touch da marca no início; a folga cobre a resolução dos mtimes.
FOLGA_PID_S = 5.0
# @llmdoc Raiz do `/proc` lido pela sonda (ler_proc); os testes apontam para um `/proc` simulado.
RAIZ_PROC = "/proc"
# @llmdoc Prefixo da unidade de escopo do systemd que o `lancar.sh` da fila cria para cada rodada.
PREFIXO_ESCOPO_FILA = "mk395-fila-"
# @llmdoc Caracteres que o systemd aceita sem escape num nome de unidade (VALID_CHARS_WITH_AT do systemd).
CARACTERES_UNIDADE = frozenset(string.ascii_letters + string.digits + ":-_.\\@")
PREFIXOS_WSL = ("\\\\wsl.localhost\\", "\\\\wsl$\\")
# @llmdoc Prazo de cada `wait` depois do terminate e do kill do ajudante persistente (_encerrar_processo).
PRAZO_ENCERRAR_AJUDANTE_S = 2.0
# @llmdoc Prazo com que `fechar()` espera a trava da sonda tomada por uma consulta em curso. A consulta vê a marca de
#   fechada em até PASSO_LEITURA_S e fecha o ajudante sozinha; o prazo cobre esse fechamento (dois waits de
#   PRAZO_ENCERRAR_AJUDANTE_S) com folga.
PRAZO_FECHAR_S = 5.0
# @llmdoc Passo com que a leitura do ajudante persistente confere a marca de fechada enquanto espera a linha.
PASSO_LEITURA_S = 0.05


class ErroSonda(RuntimeError):
    """A sonda não conseguiu dizer se a fila da GPU está pedindo a bancada.

    @llmdoc Sempre explícita: quem chama decide (o MotorReal cede a sessão e recusa troca nova, a favor da fila).
    """


class ErroSondaAposRetentativas(ErroSonda):
    """A sonda falhou em todas as tentativas da política de retentativa do transporte (mais de uma tentativa).

    @llmdoc Só a SondaFilaGPU levanta, e só quando `tentativas > 1` e todas falharam no transporte. Diz ao chamador
            que a releitura já foi feita aqui dentro: o MotorReal não relê de novo (`_consultar_sonda`). As demais
            falhas (Linux direto, código 2, saída fora do contrato nos dois modos, `erro_sonda` do ajudante
            persistente, caminho fora do WSL e esgotamento com uma tentativa só) seguem como ErroSonda simples e ganham
            a releitura do chamador.
    """


class ErroSondaFechada(ErroSonda):
    """A sonda já foi fechada por `fechar()` e não consulta mais nada.

    @llmdoc `fechar()` é terminal: toda consulta depois dele, ou a que estava em curso, levanta este erro em vez de
            recriar o ajudante persistente. O MotorReal não relê (`_consultar_sonda`) e trata como pedido de cessão.
    """


class RodadaFila(NamedTuple):
    """Rodada viva da fila da meta, como rodadas_vivas a devolve.

    @llmdoc `rotulo` sai do nome do `pid-<rótulo>.txt`; `gravado_s` é o mtime desse arquivo, a referência da marca de
            cliente do HTTP (marca_cliente_valida).
    """

    rotulo: str
    gravado_s: float


def ler_proc(pid: int, nome: str) -> bytes | None:
    """Conteúdo de `<RAIZ_PROC>/<pid>/<nome>`, ou None se o processo não existe.

    @param pid PID do processo.
    @param nome arquivo dentro da pasta do processo (`cmdline`, `cgroup`).
    @return bytes|None conteúdo bruto; None sem processo.
    @throws ErroSonda leitura de `/proc` negada ou falha fora do caso de processo ausente.
    @llmdoc Ponto único de leitura do `/proc`: os testes trocam RAIZ_PROC por um `/proc` simulado.
    """
    try:
        return (Path(RAIZ_PROC) / str(pid) / nome).read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError as erro:
        raise ErroSonda("%s do PID %d ilegível: %s" % (nome, pid, erro)) from None


def argumentos_processo(pid: int) -> list[str] | None:
    """Argumentos de um processo do WSL, lidos de `/proc/<pid>/cmdline`, ou None se ele não existe.

    @param pid PID do processo.
    @return list[str]|None argumentos na ordem (o primeiro é o programa); None sem processo.
    @throws ErroSonda leitura de `/proc` negada ou falha fora do caso de processo ausente.
    @llmdoc Também é o teste de processo vivo da sonda. Processo zumbi tem cmdline vazio e devolve lista vazia.
            Bytes fora do UTF-8 viram U+FFFD: só se compara o último argumento com um PID decimal.
    """
    bruto = ler_proc(pid, "cmdline")
    if bruto is None:
        return None
    return [parte.decode("utf-8", errors="replace") for parte in bruto.split(b"\0")[:-1]]


def escopo_da_fila(rotulo: str) -> str:
    """Nome da unidade de escopo que o `lancar.sh` cria para a rodada (`systemd-run --scope --unit=mk395-fila-ROTULO`).

    @param rotulo rótulo da rodada, o mesmo do `pid-<rótulo>.txt`.
    @return str nome da unidade com o sufixo `.scope`, escapado como o systemd escapa o `--unit`.
    @llmdoc Mesma regra do `unit_name_mangle` do systemd (conferida com `systemd-escape --mangle` do systemd 257):
            `/` vira `-`, e todo byte UTF-8 fora de letras ASCII, dígitos e `:-_.\\@` vira `\\xNN` (hexadecimal
            minúsculo). É esse nome que aparece no fim da linha de `/proc/<pid>/cgroup`.
    """
    nome = []
    for byte in (PREFIXO_ESCOPO_FILA + rotulo).encode("utf-8"):
        caractere = chr(byte)
        if caractere == "/":
            nome.append("-")
        elif byte < 128 and caractere in CARACTERES_UNIDADE:
            nome.append(caractere)
        else:
            nome.append("\\x%02x" % byte)
    return "".join(nome) + ".scope"


def processo_no_escopo_da_fila(pid: int, rotulo: str) -> bool:
    """Diz se o processo vivo com esse PID roda no escopo do systemd da rodada `rotulo`.

    @param pid PID gravado no `pid-<rótulo>.txt`.
    @param rotulo rótulo tirado do nome do arquivo.
    @return bool verdadeiro com alguma linha de `/proc/<pid>/cgroup` terminando em `/<escopo_da_fila(rotulo)>`;
            falso sem processo ou com o processo em outro cgroup (PID reaproveitado).
    @throws ErroSonda leitura de `/proc` negada ou falha fora do caso de processo ausente.
    @llmdoc Substitui a regra do início do processo contra o mtime: o campo 22 do `stat` mais o `btime` deriva de
            centenas de segundos no WSL e cegava a sonda. O escopo some (`--collect`) quando a rodada acaba, então
            um PID reaproveitado por outro processo não cai nele.
    """
    bruto = ler_proc(pid, "cgroup")
    if bruto is None:
        return False
    sufixo = "/" + escopo_da_fila(rotulo)
    return any(linha.endswith(sufixo) for linha in bruto.decode("utf-8", errors="replace").splitlines())


def rodadas_vivas(pasta_fila: str | os.PathLike) -> dict[int, RodadaFila]:
    """Rodadas vivas da fila da meta: PID do processo da rodada, rótulo e mtime do pid-*.txt.

    @param pasta_fila pasta dos `pid-*.txt` (inexistente = nenhuma rodada).
    @return dict[int, RodadaFila] PID para a rodada, na ordem dos nomes dos arquivos.
    @throws ErroSonda leitura de `/proc` negada.
    @llmdoc O pid-*.txt conta só com o processo vivo dentro do escopo `mk395-fila-<rótulo>.scope`
            (processo_no_escopo_da_fila); PID reaproveitado não conta. Arquivo vazio, não numérico ou apagado no
            meio da leitura é ignorado.
    """
    pasta = Path(pasta_fila)
    vivas: dict[int, RodadaFila] = {}
    if not pasta.is_dir():
        return vivas
    for arquivo in sorted(pasta.glob("pid-*.txt")):
        try:
            texto = arquivo.read_text(encoding="ascii").strip()
            gravado = arquivo.stat().st_mtime
        except FileNotFoundError:
            continue
        rotulo = arquivo.name[4:-4]
        if texto.isdecimal() and processo_no_escopo_da_fila(int(texto), rotulo):
            vivas.setdefault(int(texto), RodadaFila(rotulo, gravado))
    return vivas


def marca_cliente_valida(marca: Path, rodada: RodadaFila) -> bool:
    """Diz se a marca de cliente do HTTP pertence à rodada viva com o mesmo PID.

    @param marca arquivo `mk395-cliente-http.<pid>` (o mtime conta).
    @param rodada rodada viva desse PID (rodadas_vivas já conferiu o processo vivo no escopo dela).
    @return bool verdadeiro com a marca presente e gravada até FOLGA_PID_S antes do pid-*.txt da rodada, ou depois.
    @llmdoc Os dois mtimes vêm do mesmo relógio de parede, sem o `/proc`: marca mais velha que o pid-*.txt é resto
            de uma rodada anterior com o mesmo PID e não vale.
    """
    try:
        gravado = marca.stat().st_mtime
    except FileNotFoundError:
        return False
    return gravado >= rodada.gravado_s - FOLGA_PID_S


def motivo_rodada_gpu_pendente(raiz_tmp: str | os.PathLike = "/tmp",
                               pasta_fila: str | os.PathLike = PASTA_FILA_PADRAO) -> str | None:
    """Diz, só lendo o WSL, por que a bancada precisa da GPU agora, ou None se nada está pedindo.

    @param raiz_tmp pasta das marcas (o `/tmp` do WSL; os testes passam uma pasta temporária).
    @param pasta_fila pasta dos `pid-*.txt` da fila da meta (inexistente = nenhuma rodada).
    @return str|None motivo legível do primeiro sinal encontrado, na ordem: pedido manual, admissão com GPU
            esperando, rodada à frente da fila que usa o residente direto; None sem sinal.
    @throws ErroSonda leitura de `/proc` negada.
    @llmdoc Marca de espera com PID morto é resto de admissão interrompida e não conta. Entre as rodadas vivas
            (rodadas_vivas), não contam: a encadeada, cujo último argumento é o PID de outra rodada viva (o
            `encadear_na_fila.sh` anexa o PID anterior por último e o fila_*.sh espera nele com `kill -0`; quando a
            anterior sai, a rodada passa a contar no tique seguinte), e a cliente do HTTP, com a marca
            `mk395-cliente-http.<pid>` válida (marca_cliente_valida). A admissão com GPU conta sempre, inclusive
            a de uma rodada cliente: é ela que vai segurar a trava da GPU.
    """
    raiz = Path(raiz_tmp)
    if (raiz / PEDIDO_BANCADA).exists():
        return "pedido manual da bancada (%s)" % (raiz / PEDIDO_BANCADA)
    for marca in sorted(raiz.glob(PREFIXO_ESPERANDO + "*")):
        sufixo = marca.name[len(PREFIXO_ESPERANDO):]
        if sufixo.isdecimal() and argumentos_processo(int(sufixo)) is not None:
            return "admissão com GPU esperando as travas (PID %s)" % sufixo
    vivas = rodadas_vivas(pasta_fila)
    for pid, rodada in vivas.items():
        argumentos = argumentos_processo(pid)
        if argumentos is None:
            continue
        ultimo = argumentos[-1] if argumentos else ""
        if ultimo.isdecimal() and int(ultimo) != pid and int(ultimo) in vivas:
            continue
        if marca_cliente_valida(raiz / (PREFIXO_CLIENTE_HTTP + str(pid)), rodada):
            continue
        return "rodada da fila da GPU à frente (%s, PID %d)" % (rodada.rotulo, pid)
    return None


def caminho_no_wsl(caminho_windows: str) -> str:
    """Converte o caminho UNC de um arquivo do WSL (`\\\\wsl.localhost\\<distro>\\...`) no caminho Linux.

    @param caminho_windows caminho como o Python do Windows vê o arquivo.
    @return str caminho absoluto dentro da distribuição.
    @throws ValueError caminho fora de `\\\\wsl.localhost\\` ou `\\\\wsl$\\`.
    @llmdoc A fonte do servidor de produção é `\\\\wsl.localhost\\Ubuntu\\root\\mk-cpu\\frentes\\servidor-http`
            (receita_HTTP.py), então o próprio `__file__` diz onde este script está no WSL.
    """
    for prefixo in PREFIXOS_WSL:
        if caminho_windows.lower().startswith(prefixo):
            resto = caminho_windows[len(prefixo):].split("\\", 1)
            if len(resto) == 2 and resto[1]:
                return "/" + resto[1].replace("\\", "/")
    raise ValueError("caminho fora do WSL: %r" % caminho_windows)


class SondaFilaGPU:
    """Sonda chamável que o MotorReal consulta: devolve o motivo da cessão ou None.

    @llmdoc No Linux (servidor no Python do WSL e testes) chama motivo_rodada_gpu_pendente direto. No Windows roda
            este arquivo pelo `wsl.exe` com prazo e política de retentativa explícita em falhas transitórias de
            transporte (`TimeoutExpired`, `OSError` ou código de saída != 0 e != 2; A1.7d). Falha interna do Linux
            (código 2) e motivo real da fila retornam na 1ª chamada sem atraso; falhas persistentes seguem fail-closed,
            como ErroSondaAposRetentativas quando houve mais de uma tentativa. Os dois modos têm o mesmo contrato:
            saída fora do contrato (linha que não é JSON UTF-8 ou não traz `motivo` texto ou nulo) é ErroSonda
            simples na hora, sem retentativa. `fechar()` é terminal (ErroSondaFechada daí em diante) e não espera a
            política de retentativa de uma consulta em curso.
    """

    def __init__(
        self,
        raiz_tmp: str = "/tmp",
        pasta_fila: str = PASTA_FILA_PADRAO,
        prazo_s: float = 15.0,
        tentativas: int = 3,
        espera_entre_tentativas_s: float = 0.5,
        modo: str = "processo",
    ):
        """Guarda onde procurar os sinais, prazo e política de retentativa pelo `wsl.exe`.

        @param raiz_tmp `/tmp` do WSL.
        @param pasta_fila pasta dos `pid-*.txt` da fila da meta.
        @param prazo_s prazo de cada tentativa pelo `wsl.exe` no Windows.
        @param tentativas número máximo de tentativas em falha transitória de transporte (>= 1).
        @param espera_entre_tentativas_s espera em segundos entre retentativas (>= 0.0).
        @param modo `"processo"` (padrão) ou `"persistente"` (ajudante linha-a-linha).
        @return None
        @throws ValueError parâmetros fora da faixa válida.
        @llmdoc Não consulta nada na construção.
        """
        if isinstance(prazo_s, bool) or not isinstance(prazo_s, (int, float)) or not math.isfinite(prazo_s) or prazo_s <= 0.0:
            raise ValueError("prazo_s da sonda deve ser finito e > 0.0")
        if type(tentativas) is not int or tentativas < 1:
            raise ValueError("tentativas da sonda deve ser inteiro >= 1")
        if (isinstance(espera_entre_tentativas_s, bool)
                or not isinstance(espera_entre_tentativas_s, (int, float))
                or not math.isfinite(espera_entre_tentativas_s)
                or espera_entre_tentativas_s < 0.0):
            raise ValueError("espera_entre_tentativas_s deve ser finito e >= 0.0")
        if modo not in ("processo", "persistente"):
            raise ValueError("modo da sonda deve ser 'processo' ou 'persistente'")
        self.raiz_tmp, self.pasta_fila, self.prazo_s = raiz_tmp, pasta_fila, float(prazo_s)
        self.tentativas = tentativas
        self.espera_entre_tentativas_s = float(espera_entre_tentativas_s)
        self.modo = modo
        self.falhas_transitorias = 0
        self.ultimo_erro_transitorio: str | None = None
        self.ajudantes_abandonados = 0
        self.ultimo_abandono: str | None = None
        self._processo_persistente: subprocess.Popen | None = None
        self._trava = threading.Lock()
        self._fechada = threading.Event()

    @staticmethod
    def _encerrar_processo(processo: subprocess.Popen) -> bool:
        """Encerra o processo do ajudante: terminate e, se não sair no prazo, kill, cada um com wait.

        @param processo ajudante persistente.
        @return bool True com o processo terminado; False se ele continua vivo depois do kill.
        @llmdoc Cada wait tem PRAZO_ENCERRAR_AJUDANTE_S; o pior caso volta em dois prazos. Não mexe nos pipes.
        """
        try:
            processo.terminate()
            processo.wait(timeout=PRAZO_ENCERRAR_AJUDANTE_S)
        except (OSError, subprocess.TimeoutExpired):
            try:
                processo.kill()
                processo.wait(timeout=PRAZO_ENCERRAR_AJUDANTE_S)
            except (OSError, subprocess.TimeoutExpired):
                pass
        return processo.poll() is not None

    def _fechar_sem_trava(self) -> None:
        """Encerra o ajudante persistente da sonda sem adquirir a trava (chamador já detém `self._trava`).

        @return None
        @llmdoc Ordem fixa: fecha o stdin, encerra o processo (_encerrar_processo) e só então fecha o stdout. A ordem
                importa porque, depois de um prazo vencido em `_ler_linha_com_prazo`, a thread leitora continua
                presa em `stdout.readline()` segurando a trava interna do `BufferedReader`; fechar o stdout antes de
                matar o processo bloquearia aqui, com `self._trava` tomada. Com o processo morto, o pipe fecha, o
                `readline` volta com EOF e o `close` passa. Se o processo continua vivo depois do kill (por exemplo
                o `wsl.exe` preso em I/O do driver), o stdout não é fechado, porque o `close` bloquearia sem prazo:
                o processo é abandonado, a falha fica em `ajudantes_abandonados` e `ultimo_abandono`, e a próxima
                consulta cria um ajudante novo, porque `_processo_persistente` já foi zerado.
        """
        processo = self._processo_persistente
        self._processo_persistente = None
        if processo is None:
            return
        if processo.stdin is not None:
            try:
                processo.stdin.close()
            except (OSError, ValueError):
                pass
        if not self._encerrar_processo(processo):
            self.ajudantes_abandonados += 1
            self.ultimo_abandono = ("ajudante persistente da sonda (PID %s) continua vivo depois de terminate e kill; "
                                    "abandonado com o stdout aberto" % processo.pid)
            return
        if processo.stdout is not None:
            try:
                processo.stdout.close()
            except OSError:
                pass

    def _conferir_aberta(self) -> None:
        """Recusa a consulta depois de `fechar()`.

        @return None
        @throws ErroSondaFechada a sonda já foi fechada.
        @llmdoc Chamado no início de cada consulta, de cada tentativa e logo depois de criar o ajudante persistente.
        """
        if self._fechada.is_set():
            raise ErroSondaFechada("sonda da fila fechada: nenhuma consulta depois de fechar()")

    def _esperar_entre_tentativas(self, tentativa: int) -> None:
        """Espera entre duas tentativas, interrompida por `fechar()`.

        @param tentativa número da tentativa que acabou de falhar (1 = a primeira).
        @return None
        @llmdoc Não espera depois da última tentativa nem com espera zero; `fechar()` acorda a espera na hora, e a
                tentativa seguinte recusa pelo `_conferir_aberta`.
        """
        if tentativa < self.tentativas and self.espera_entre_tentativas_s > 0.0:
            self._fechada.wait(self.espera_entre_tentativas_s)

    def _erro_tentativas_esgotadas(self, origem: str, ultimo_erro: str) -> ErroSonda:
        """Monta o erro de transporte depois de esgotar as tentativas configuradas.

        @param origem trecho inicial da mensagem (qual caminho da sonda falhou).
        @param ultimo_erro descrição da última falha transitória.
        @return ErroSonda ErroSondaAposRetentativas com mais de uma tentativa feita; ErroSonda simples com uma só.
        @llmdoc Com `tentativas == 1` nada foi relido, então o erro segue simples e o chamador faz a releitura dele.
        """
        mensagem = "%s falhou após %d tentativas: %s" % (origem, self.tentativas, ultimo_erro)
        if self.tentativas > 1:
            return ErroSondaAposRetentativas(mensagem)
        return ErroSonda(mensagem)

    def fechar(self) -> None:
        """Fecha a sonda de vez e encerra o ajudante persistente, se aberto.

        @return None
        @llmdoc Terminal e idempotente: marca a sonda como fechada antes de tudo, e daí em diante toda consulta
                levanta ErroSondaFechada sem recriar o ajudante. Não espera a política de retentativa de uma
                consulta em curso: manda kill ao ajudante vivo sem tomar a trava (o `readline` da consulta volta com
                EOF), acorda a espera entre tentativas e espera a trava só por PRAZO_FECHAR_S. A consulta em curso vê
                a marca em até PASSO_LEITURA_S, fecha o ajudante ela mesma e levanta ErroSondaFechada; se a trava
                não vier no prazo, o fechamento fica com ela e a demora vai para `ultimo_abandono`. O ajudante criado
                por uma consulta concorrente depois da marca é fechado por essa consulta, que confere a marca logo
                depois do Popen. No modo processo não há ajudante nem trava tomada: a chamada em curso termina no
                prazo dela e a tentativa seguinte é recusada.
        """
        self._fechada.set()
        processo = self._processo_persistente
        if processo is not None:
            try:
                processo.kill()
            except OSError:
                pass
        if not self._trava.acquire(timeout=PRAZO_FECHAR_S):
            self.ultimo_abandono = ("fechar() sem a trava da sonda em %.1f s: a consulta em curso fecha o ajudante"
                                    % PRAZO_FECHAR_S)
            return
        try:
            self._fechar_sem_trava()
        finally:
            self._trava.release()

    def _decodificar_saida(self, bruto: bytes) -> str | None:
        """Decodifica a linha JSON `{"motivo": ...}` devolvida pela sonda Linux.

        @param bruto bytes da linha stdout
        @return str|None motivo da cessão ou None
        @throws ErroSonda saída fora do contrato JSON
        @llmdoc Usado pelo modo processo; o modo persistente aplica o mesmo contrato em `_consultar_persistente`,
                com a chave `erro_sonda` a mais.
        """
        try:
            dados = json.loads(bruto.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as erro:
            raise ErroSonda("sonda pelo wsl.exe com saída fora do contrato: %r" % bruto[-300:]) from erro
        if not isinstance(dados, dict) or "motivo" not in dados:
            raise ErroSonda("sonda pelo wsl.exe com saída fora do contrato: %r" % bruto[-300:])
        motivo = dados["motivo"]
        if motivo is not None and not isinstance(motivo, str):
            raise ErroSonda("sonda pelo wsl.exe devolveu motivo que não é texto: %r" % motivo)
        return motivo

    def _ler_linha_com_prazo(self, fluxo) -> bytes:
        """Lê uma linha de `fluxo` respeitando `self.prazo_s` para impedir deadlock no modo persistente.

        @param fluxo stdout binário do subprocesso persistente
        @return bytes linha lida (vazia em EOF)
        @throws subprocess.TimeoutExpired se a leitura exceder `self.prazo_s`
        @throws ErroSondaFechada se `fechar()` for chamado durante a espera
        @throws OSError se a leitura falhar
        @llmdoc Usa thread daemon auxiliar pois `stdout.readline()` no Windows não aceita select/timeout nativo. A
                espera anda em passos de PASSO_LEITURA_S e confere a marca de fechada a cada passo, para `fechar()`
                não esperar o prazo inteiro de uma leitura presa.
        """
        resultado: list[bytes] = []
        erros: list[BaseException] = []

        def _leitor() -> None:
            try:
                resultado.append(fluxo.readline())
            except BaseException as erro:
                erros.append(erro)

        fio = threading.Thread(target=_leitor, name="mk395-sonda-leitura", daemon=True)
        fio.start()
        limite = time.monotonic() + self.prazo_s
        while fio.is_alive():
            self._conferir_aberta()
            restante = limite - time.monotonic()
            if restante <= 0.0:
                break
            fio.join(timeout=min(PASSO_LEITURA_S, restante))
        if fio.is_alive():
            raise subprocess.TimeoutExpired("wsl.exe --servidor-linha", self.prazo_s)
        if erros:
            raise erros[0]
        return resultado[0] if resultado else b""

    def _consultar_persistente(self, roteiro: str) -> str | None:
        """Consulta a sonda via ajudante persistente `wsl.exe ... --servidor-linha`.

        @param roteiro caminho Linux deste módulo no WSL
        @return str|None motivo da cessão ou None
        @throws ErroSondaAposRetentativas se todas as tentativas (mais de uma) falharem no transporte
        @throws ErroSondaFechada se `fechar()` vier antes ou durante a consulta
        @throws ErroSonda saída fora do contrato, `erro_sonda` do ajudante ou esgotamento com uma tentativa só; toda
                ErroSonda fecha o ajudante antes de subir (na saída fora do contrato, para a próxima linha não sair
                deslocada)
        @llmdoc Serializado por `self._trava`; reinicia o processo em EOF, OSError, ValueError de escrita no pipe
                fechado e prazo vencido, até `self.tentativas`. A linha lida que não é JSON UTF-8 não é falha de
                transporte: é ErroSonda simples na hora, como no modo processo (`_decodificar_saida`), e o chamador
                faz a releitura dele.
        """
        ultimo_erro = ""
        with self._trava:
            for tentativa in range(1, self.tentativas + 1):
                try:
                    self._conferir_aberta()
                    if self._processo_persistente is None or self._processo_persistente.poll() is not None:
                        self._fechar_sem_trava()
                        self._processo_persistente = subprocess.Popen(
                            ["wsl.exe", "-e", "python3", "-I", "-B", roteiro, "--servidor-linha",
                             self.raiz_tmp, self.pasta_fila],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        )
                        self._conferir_aberta()
                    assert self._processo_persistente.stdin is not None
                    assert self._processo_persistente.stdout is not None
                    self._processo_persistente.stdin.write(b"consultar\n")
                    self._processo_persistente.stdin.flush()
                    linha = self._ler_linha_com_prazo(self._processo_persistente.stdout)
                    if not linha:
                        raise OSError("EOF do ajudante persistente da sonda")
                    try:
                        dados = json.loads(linha.decode("utf-8"))
                    except ValueError as erro:
                        raise ErroSonda("sonda persistente com saída fora do contrato: %r" % linha[-300:]) from erro
                    if not isinstance(dados, dict):
                        raise ErroSonda("sonda persistente com JSON fora do contrato: %r" % (dados,))
                    if "erro_sonda" in dados:
                        raise ErroSonda("ErroSonda no ajudante persistente: %s" % dados["erro_sonda"])
                    if "motivo" not in dados:
                        raise ErroSonda("sonda persistente sem chave motivo: %r" % (dados,))
                    motivo = dados["motivo"]
                    if motivo is not None and not isinstance(motivo, str):
                        raise ErroSonda("sonda pelo wsl.exe devolveu motivo que não é texto: %r" % motivo)
                    return motivo
                except ErroSonda:
                    self._fechar_sem_trava()
                    raise
                except (OSError, ValueError, subprocess.TimeoutExpired) as erro:
                    self._fechar_sem_trava()
                    self.falhas_transitorias += 1
                    ultimo_erro = "%s: %s" % (type(erro).__name__, erro)
                    self.ultimo_erro_transitorio = ultimo_erro
                    self._esperar_entre_tentativas(tentativa)
        raise self._erro_tentativas_esgotadas("sonda persistente pelo wsl.exe", ultimo_erro)

    def __call__(self) -> str | None:
        """Consulta os sinais.

        @return str|None motivo da cessão ou None.
        @throws ErroSondaFechada depois de `fechar()`, em qualquer modo.
        @throws ErroSonda falha da leitura ou da chamada pelo `wsl.exe`.
        @llmdoc Ponto único usado pelo vigia da sessão e pela abertura de troca nova (A1.7d).
        """
        self._conferir_aberta()
        if os.name != "nt":
            return motivo_rodada_gpu_pendente(self.raiz_tmp, self.pasta_fila)
        try:
            roteiro = caminho_no_wsl(os.path.abspath(__file__))
        except ValueError as erro:
            raise ErroSonda("sonda pelo wsl.exe falhou: ValueError: %s" % erro) from None
        if self.modo == "persistente":
            return self._consultar_persistente(roteiro)
        ultimo_erro = ""
        for tentativa in range(1, self.tentativas + 1):
            self._conferir_aberta()
            try:
                feito = subprocess.run(
                    ["wsl.exe", "-e", "python3", "-I", "-B", roteiro, self.raiz_tmp, self.pasta_fila],
                    capture_output=True, timeout=self.prazo_s,
                )
            except (OSError, subprocess.TimeoutExpired) as erro:
                self.falhas_transitorias += 1
                ultimo_erro = "%s: %s" % (type(erro).__name__, erro)
                self.ultimo_erro_transitorio = ultimo_erro
                self._esperar_entre_tentativas(tentativa)
                continue
            if feito.returncode == 2:
                # Código 2 indica ErroSonda real dentro do Linux (ex.: /proc ilegível) — fail-closed imediato
                raise ErroSonda("sonda pelo wsl.exe saiu com 2: %r" % feito.stderr[-300:])
            if feito.returncode != 0:
                self.falhas_transitorias += 1
                ultimo_erro = "saiu com %d: %r" % (feito.returncode, feito.stderr[-300:])
                self.ultimo_erro_transitorio = ultimo_erro
                self._esperar_entre_tentativas(tentativa)
                continue
            return self._decodificar_saida(feito.stdout)
        raise self._erro_tentativas_esgotadas("sonda pelo wsl.exe", ultimo_erro)


def principal(argumentos: list[str]) -> int:
    """Ponto de entrada do script chamado pelo `wsl.exe`: imprime `{"motivo": ...}` (ou modo `--servidor-linha`).

    @param argumentos `[--servidor-linha] [raiz_tmp, pasta_fila]` opcionais.
    @return int 0 com a resposta impressa; 2 com ErroSonda (mensagem no stderr).
    @llmdoc Saída numa linha JSON ASCII, lida por SondaFilaGPU.__call__.
    """
    if argumentos and argumentos[0] == "--servidor-linha":
        restantes = argumentos[1:3]
        for _ in sys.stdin:
            try:
                motivo = motivo_rodada_gpu_pendente(*restantes)
                print(json.dumps({"motivo": motivo}, ensure_ascii=True), flush=True)
            except ErroSonda as erro:
                print(json.dumps({"erro_sonda": str(erro)}, ensure_ascii=True), flush=True)
        return 0
    try:
        motivo = motivo_rodada_gpu_pendente(*argumentos[:2])
    except ErroSonda as erro:
        print("ErroSonda: %s" % erro, file=sys.stderr)
        return 2
    print(json.dumps({"motivo": motivo}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(principal(sys.argv[1:]))
