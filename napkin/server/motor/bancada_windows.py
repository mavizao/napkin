"""Posse da GPU e pedido cooperativo de cessão entre processos Windows do MK395.

Responsabilidades: adquirir a exclusividade sem espera, sinalizar a fila à sessão ociosa e
liberar inclusive quando o Windows encerra o processo que detém o último HANDLE.
@package napkin.server.motor
@llmdoc Um objeto nomeado por recurso no espaço Global do Windows. A posse decorre da criação
atômica, não do estado sinalizado do evento nem da identidade da thread que o criou.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import os
import threading
import time

from .cessao import ErroSonda, ErroSondaFechada

NOME_GPU = r'Global\MK395.GPU'
NOME_PEDIDO = r'Global\MK395.PedidoGPU'
JA_EXISTIA = 183
NAO_ENCONTRADO = 2
SINCRONIZAR = 0x00100000

if os.name == 'nt':
    _nucleo = ctypes.WinDLL('kernel32', use_last_error=True)
    _criar = _nucleo.CreateEventW
    _criar.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    _criar.restype = wintypes.HANDLE
    _abrir = _nucleo.OpenEventW
    _abrir.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _abrir.restype = wintypes.HANDLE
    _fechar = _nucleo.CloseHandle
    _fechar.argtypes = [wintypes.HANDLE]
    _fechar.restype = wintypes.BOOL


def _liberar(identificador: int) -> None:
    """Fecha uma referência ao objeto nomeado.
    @param identificador HANDLE válido deste processo
    @return None
    @throws OSError se CloseHandle falhar
    @llmdoc Não há arquivo persistente nem processo auxiliar.
    """
    if not _fechar(identificador):
        raise ctypes.WinError(ctypes.get_last_error())


class PosseWindows:
    """Dono de um objeto nomeado não herdável.
    @llmdoc Criar e liberar podem ocorrer em threads diferentes do mesmo processo.
    """

    def __init__(self, nome: str = NOME_GPU):
        """Prepara a tentativa sem reservar o recurso.
        @param nome identificador global do recurso
        @return None
        @throws OSError fora do Windows
        @llmdoc O nome alternativo permite ensaio isolado sem tocar a GPU.
        """
        if os.name != 'nt':
            raise OSError('MK395 requires native Windows')
        self.nome = nome
        self._identificador = None
        self._acesso = threading.Lock()

    @property
    def tomada(self) -> bool:
        """Consulta a posse desta instância.
        @return bool verdadeiro quando há HANDLE retido
        @throws Não lança.
        @llmdoc Não consulta nem cria objetos do sistema.
        """
        return self._identificador is not None

    def tentar(self) -> bool:
        """Tenta criar o evento e retém apenas a primeira referência criadora.
        @return bool verdadeiro quando esta instância detém a posse
        @throws OSError em erro do Windows, inclusive falta de acesso
        @llmdoc ERROR_ALREADY_EXISTS devolve um HANDLE próprio que o perdedor fecha imediatamente.
        """
        with self._acesso:
            if self.tomada:
                return True
            ctypes.set_last_error(0)
            identificador = _criar(None, True, False, self.nome)
            erro = ctypes.get_last_error()
            if not identificador:
                raise ctypes.WinError(erro)
            if erro == JA_EXISTIA:
                _liberar(identificador)
                return False
            self._identificador = identificador
            return True

    def soltar(self) -> None:
        """Devolve o recurso se estiver tomado.
        @return None
        @throws OSError se a liberação falhar
        @llmdoc Idempotente. O kernel fecha a referência se o processo morrer.
        """
        with self._acesso:
            if self.tomada:
                _liberar(self._identificador)
                self._identificador = None


class SondaWindows:
    """Observa o pedido nativo sem criá-lo ou iniciar subprocesso.
    @llmdoc O vigia do servidor continua responsável por aguardar o fim das requisições.
    """

    def __init__(self, nome: str = NOME_PEDIDO):
        """Seleciona o sinal observado.
        @param nome nome do evento que dura enquanto houver uma admissão na bancada
        @return None
        @throws OSError fora de Windows
        @llmdoc A sonda não retém o evento entre consultas.
        """
        if os.name != 'nt':
            raise OSError('MK395 requires native Windows')
        self.nome = nome
        self._fechada = False

    def __call__(self) -> str | None:
        """Consulta a existência de um pedido de cessão.
        @return str motivo de cessão ou None na ausência do evento
        @throws ErroSondaFechada após desligamento; ErroSonda em falha de acesso
        @llmdoc Só ERROR_FILE_NOT_FOUND indica ausência, sem assumir fila vazia em falhas.
        """
        if self._fechada:
            raise ErroSondaFechada('queue probe closed')
        identificador = _abrir(SINCRONIZAR, False, self.nome)
        if not identificador:
            erro = ctypes.get_last_error()
            if erro == NAO_ENCONTRADO:
                return None
            raise ErroSonda(str(ctypes.WinError(erro)))
        try:
            _liberar(identificador)
        except OSError as erro:
            raise ErroSonda(str(erro)) from erro
        return 'native Windows bench waiting for the GPU'

    def fechar(self) -> None:
        """Finaliza a sonda de forma terminal.
        @return None
        @throws Não lança.
        @llmdoc Não altera a posse de quem pediu a cessão.
        """
        self._fechada = True


@contextmanager
def reservar_GPU(prazo_s: float = 120.0, *, nome_GPU: str = NOME_GPU, nome_pedido: str = NOME_PEDIDO):
    """Sinaliza a intenção, espera a sessão ceder e mantém a GPU na bancada.
    @param prazo_s prazo total, em segundos, para obter os dois recursos
    @param nome_GPU evento/trava da posse compartilhado com o HTTP
    @param nome_pedido evento/trava da solicitação de cessão
    @return gerenciador de contexto que só entra com a posse real da GPU
    @throws TimeoutError sem vaga no prazo; OSError em falha do sistema operacional
    @llmdoc A segunda bancada espera a primeira liberar o pedido. O pedido é liberado por último.
    """
    fim = time.monotonic() + prazo_s
    classe = PosseWindows if os.name == 'nt' else PossePOSIX
    pedido, GPU = classe(nome_pedido), classe(nome_GPU)
    try:
        for recurso in (pedido, GPU):
            while not recurso.tentar():
                restante = fim - time.monotonic()
                if restante <= 0:
                    raise TimeoutError(f'GPU busy: {recurso.nome}')
                time.sleep(min(restante, 0.25))
        yield
    finally:
        try:
            GPU.soltar()
        finally:
            pedido.soltar()


class PossePOSIX:
    """Dono de uma trava exclusiva `fcntl.flock` entre processos POSIX (equivalente a `PosseWindows`).

    @llmdoc Usa um arquivo em `$XDG_RUNTIME_DIR/napkin/` (modo `0700`); o kernel libera automaticamente o `flock`
            caso o processo encerre abruptamente.
    """

    def __init__(self, nome: str = NOME_GPU):
        """Prepara a tentativa sem reservar o recurso.

        @param nome Identificador lógico do recurso.
        @return None
        @throws OSError No Windows.
        """
        if os.name == 'nt':
            raise OSError('PossePOSIX is for POSIX platforms only')
        from napkin.plataforma import caminho_trava_posix
        self.nome = nome
        self._caminho = caminho_trava_posix(nome)
        self._arquivo = None
        self._acesso = threading.Lock()

    @property
    def tomada(self) -> bool:
        """Consulta a posse desta instância.

        @return bool Verdadeiro quando o descritor travado está aberto.
        """
        return self._arquivo is not None

    def tentar(self) -> bool:
        """Tenta adquirir `LOCK_EX | LOCK_NB` sem bloquear.

        @return bool Verdadeiro se esta instância obteve a posse exclusiva.
        @throws OSError Em falha de abertura ou `flock` que não seja contenção (`BlockingIOError`).
        """
        import fcntl
        with self._acesso:
            if self.tomada:
                return True
            arquivo = open(self._caminho, "a+b")
            try:
                fcntl.flock(arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                arquivo.close()
                return False
            except BaseException:
                arquivo.close()
                raise
            self._arquivo = arquivo
            return True

    def soltar(self) -> None:
        """Libera a trava se estiver tomada.

        @return None
        @llmdoc Idempotente. Fechar o arquivo libera automaticamente o `flock`.
        """
        with self._acesso:
            if self._arquivo is not None:
                try:
                    self._arquivo.close()
                finally:
                    self._arquivo = None


class SondaPOSIX:
    """Observa um pedido de cessão POSIX (`PossePOSIX`) sem reter a posse.

    @llmdoc Testa se o arquivo de pedido está travado por outro processo via `LOCK_EX | LOCK_NB`, soltando na hora se
            estiver livre.
    """

    def __init__(self, nome: str = NOME_PEDIDO):
        """Seleciona o recurso observado.

        @param nome Identificador lógico do pedido de cessão.
        @return None
        @throws OSError No Windows.
        """
        if os.name == 'nt':
            raise OSError('SondaPOSIX is for POSIX platforms only')
        from napkin.plataforma import caminho_trava_posix
        self.nome = nome
        self._caminho = caminho_trava_posix(nome)
        self._fechada = False

    def __call__(self) -> str | None:
        """Consulta se algum processo detém o pedido de cessão.

        @return str | None Motivo de cessão quando ocupado, ou None quando livre/ausente.
        @throws ErroSondaFechada Após `fechar()`; ErroSonda em falha de I/O.
        """
        if self._fechada:
            raise ErroSondaFechada('queue probe closed')
        if not self._caminho.exists():
            return None
        import fcntl
        try:
            with open(self._caminho, "a+b") as arquivo:
                try:
                    fcntl.flock(arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return 'POSIX bench waiting for the GPU'
                fcntl.flock(arquivo.fileno(), fcntl.LOCK_UN)
                return None
        except OSError as erro:
            raise ErroSonda(str(erro)) from erro

    def fechar(self) -> None:
        """Finaliza a sonda de forma terminal.

        @return None
        """
        self._fechada = True
