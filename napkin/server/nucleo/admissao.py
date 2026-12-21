"""Admissão das requisições e fechamento cooperativo do servidor HTTP.

Responsabilidades:
- Contar, sob uma trava só, as requisições admitidas e fechar a entrada no mesmo ponto que aprova o fechamento
  cooperativo. A composição de produção no Windows (`aplicacao_HTTP.py` da HTTP-ADOCAO-1226) instala a admissão
  com `instalar_admissao` e atende o `fechar` da `receita_HTTP.py` pelo pipe privado chamando `Admissao.fechar`.
- Registrar os fluxos SSE de acompanhamento (`FluxosAcompanhamento`): fluxos que só leem estado já publicado, não
  ocupam a fila nem o motor e que o navegador reabre sozinho (hoje só `GET /api/metricas`, do painel). Eles não
  impedem o fechamento; depois de o fechamento ser admitido, recebem o evento `fim` e terminam antes de o servidor
  parar.
- Manter a recusa do fechamento para qualquer outra requisição em curso: geração (SSE ou JSON dos tradutores),
  troca de modelo, partida do motor, extração de anexo, preflight e as consultas curtas.

@package napkin.server.nucleo.admissao
@llmdoc O critério é de inscrição, não de rota ou cabeçalho: só conta como acompanhamento o fluxo cujo gerador se
        inscreve em `FluxosAcompanhamento.inscrever` (o de `/api/metricas` em `nucleo.servidor`). Tudo que não se
        inscreve (inclusive um fluxo de acompanhamento antes do primeiro bloco) conta como trabalho e recusa o
        fechamento. Admissão e inscrição são casadas pela thread: o gerador SSE roda na thread da conexão que o
        núcleo atende, então uma requisição admitida só vale como acompanhamento se a mesma thread estiver inscrita.
        Inscrição de outra thread nunca compensa trabalho admitido.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from typing import Callable, Iterator

PRAZO_FIM_ACOMPANHAMENTO_S = 5.0
"""Espera máxima, depois de admitido o fechamento, para os fluxos de acompanhamento mandarem o `fim` e saírem. Cada
fluxo acorda do intervalo entre eventos assim que o fechamento é sinalizado e escreve um bloco só."""

BLOCO_FIM_ACOMPANHAMENTO = 'event: fim\ndata: {"reason": "server shutting down"}\n\n'
"""Último bloco de um fluxo de acompanhamento quando o servidor fecha; o painel trata o fim do fluxo como queda e
reconecta com a espera crescente dele."""


class FluxosAcompanhamento:
    """Inscrição dos fluxos SSE de acompanhamento abertos e sinal do fechamento para eles.

    @llmdoc Um por servidor (`ServidorMK395.acompanhamentos`). O sinal é único e não volta: depois de `encerrar`,
            todo fluxo inscrito, inclusive um que se inscreva depois, manda o `fim` no próximo intervalo e termina.
    """

    def __init__(self) -> None:
        """Cria o registro vazio e o sinal ainda não disparado.

        @return None
        @llmdoc A condição protege a contagem por thread e acorda quem espera em `encerrar` a cada saída.
        """
        self._condicao = threading.Condition()
        self._inscritos: Counter[int] = Counter()
        self.sinal_fim = threading.Event()

    @contextmanager
    def inscrever(self) -> Iterator[threading.Event]:
        """Inscreve o fluxo corrente, pela thread que o executa, enquanto o bloco `with` durar.

        @return Gerenciador de contexto que entrega o evento do fechamento, para o fluxo esperar nele no lugar de dormir.
        @llmdoc Usado dentro do gerador SSE, para a inscrição só existir enquanto o corpo dele roda: um gerador fechado
                antes do primeiro `next()` nunca se inscreve, e o `close()` do núcleo desinscreve pelo `finally`.
        """
        thread = threading.get_ident()
        with self._condicao:
            self._inscritos[thread] += 1
        try:
            yield self.sinal_fim
        finally:
            with self._condicao:
                self._inscritos[thread] -= 1
                if not self._inscritos[thread]:
                    del self._inscritos[thread]
                self._condicao.notify_all()

    def abertos(self) -> int:
        """Conta os fluxos de acompanhamento inscritos agora.

        @return Número de fluxos inscritos.
        @llmdoc Fotografia para estado e testes; o fechamento usa `inscritos_por_thread`.
        """
        with self._condicao:
            return self._inscritos.total()

    def inscritos_por_thread(self) -> Counter[int]:
        """Devolve uma cópia da contagem de inscrições por thread.

        @return Contador identificador da thread → fluxos inscritos.
        @llmdoc Lido por `Admissao.fechar` sob a trava da admissão, para casar inscrição com requisição admitida.
        """
        with self._condicao:
            return Counter(self._inscritos)

    def encerrar(self, prazo_s: float) -> dict:
        """Dispara o sinal do fechamento e espera os fluxos inscritos saírem.

        @param prazo_s Espera máxima em segundos.
        @return `{"sinalizados": n, "sem_fim_no_prazo": m, "espera_ms": t}`: quantos estavam inscritos no disparo,
                quantos ainda estavam inscritos no fim do prazo e quanto se esperou.
        @throws ValueError Com prazo não positivo.
        @llmdoc Fluxo que passa do prazo (cliente que não lê e trava a escrita) sai em `sem_fim_no_prazo` e no stderr;
                quem chama publica a contagem na resposta do fechamento. A conexão dele cai com o processo.
        """
        if not prazo_s > 0:
            raise ValueError(f"invalid deadline for ending the follow streams: {prazo_s!r}")
        inicio = time.monotonic()
        with self._condicao:
            sinalizados = self._inscritos.total()
            self.sinal_fim.set()
            self._condicao.wait_for(lambda: not self._inscritos, timeout=prazo_s)
            pendentes = self._inscritos.total()
        if pendentes:
            print(f"admissao: {pendentes} SSE follow stream(s) did not end within {prazo_s} s", file=sys.stderr,
                  flush=True)
        return {"sinalizados": sinalizados, "sem_fim_no_prazo": pendentes,
                "espera_ms": round((time.monotonic() - inicio) * 1000.0, 1)}


class Admissao:
    """Requisições admitidas e fechamento cooperativo sob uma trava indivisível.

    @llmdoc Fechada até a primeira prontidão autenticada (`ativar`); depois do fechamento admitido não reabre.
    """

    def __init__(self, acompanhamentos: FluxosAcompanhamento) -> None:
        """Cria a barreira fechada, ligada aos fluxos de acompanhamento do servidor.

        @param acompanhamentos Registro dos fluxos de acompanhamento do mesmo servidor.
        @return None
        @llmdoc Toda rota comum entra e sai, inclusive o SSE; os de acompanhamento também contam em `admitidas`, por
                thread da conexão.
        """
        self.trava = threading.Lock()
        self.admitidas: Counter[int] = Counter()
        self.aberta = False
        self.fechando = False
        self.acompanhamentos = acompanhamentos

    def ativar(self) -> None:
        """Abre a entrada somente no caminho de prontidão autenticado.

        @return None
        @throws RuntimeError Se o fechamento já foi admitido.
        @llmdoc A criação nativa do processo sozinha não disponibiliza o serviço.
        """
        with self.trava:
            if self.fechando:
                raise RuntimeError("admission does not reopen after closing")
            self.aberta = True

    def entrar(self) -> bool:
        """Registra uma admissão, salvo antes da prontidão ou depois do fechamento.

        @return Verdadeiro se admitida.
        @llmdoc A mesma trava impede a janela entre a inspeção do fechamento e a barreira. A admissão fica registrada
                na thread da conexão, a mesma em que o gerador SSE da rota roda.
        """
        with self.trava:
            if not self.aberta or self.fechando:
                return False
            self.admitidas[threading.get_ident()] += 1
            return True

    def sair(self) -> None:
        """Libera uma admissão já concedida pela thread corrente.

        @return None
        @throws RuntimeError Se a thread corrente não tem admissão registrada.
        @llmdoc Chamado ao terminar toda a resposta, inclusive SSE, na mesma thread que chamou `entrar`.
        """
        thread = threading.get_ident()
        with self.trava:
            if not self.admitidas[thread]:
                raise RuntimeError("exit without an admission recorded on this thread")
            self.admitidas[thread] -= 1
            if not self.admitidas[thread]:
                del self.admitidas[thread]

    def estado(self) -> dict:
        """Devolve uma fotografia da barreira, sem aprovar fechamento.

        @return `{"ativas", "acompanhamentos", "aberta", "fechando"}`.
        @llmdoc Só `fechar` combina esta inspeção com a exclusão de novas entradas.
        """
        with self.trava:
            return {"ativas": self.admitidas.total(), "acompanhamentos": self.acompanhamentos.abertos(),
                    "aberta": self.aberta, "fechando": self.fechando}

    def fechar(self, conferir: Callable[[], tuple]) -> tuple:
        """Aprova o fechamento e fecha a entrada sob a mesma trava, ou devolve o motivo da recusa.

        @param conferir Conferências da composição (motor ocioso, residente que saiu), chamadas sob a trava e só sem
               trabalho em curso; devolvem `(motivo, prova)`, com motivo None para aprovar.
        @return `(motivo, prova)`: motivo da recusa e None, ou None e a prova devolvida por `conferir`.
        @throws Exception O que `conferir` levantar, com a entrada ainda aberta.
        @llmdoc Recusa quando qualquer requisição admitida não tem inscrição de acompanhamento na mesma thread. A
                mensagem traz as admitidas e quantas delas são acompanhamento. Aprovado, nenhuma entrada nova passa;
                quem chama segue com `encerrar_e_parar`, que encerra os acompanhamentos e só então para o servidor.
        """
        with self.trava:
            if not self.aberta:
                return "authenticated readiness has not happened yet", None
            if self.fechando:
                return "closing already admitted", None
            inscritos = self.acompanhamentos.inscritos_por_thread()
            admitidas = self.admitidas.total()
            acompanhamento = sum(min(quantas, inscritos[thread]) for thread, quantas in self.admitidas.items())
            if admitidas != acompanhamento:
                return (f"there is an active request besides the SSE follow stream "
                        f"(admitted {admitidas}, follow streams {acompanhamento})"), None
            motivo, prova = conferir()
            if motivo is None:
                self.fechando = True
            return motivo, prova

    def encerrar_e_parar(self, parar: Callable[[], None], prazo_s: float = PRAZO_FIM_ACOMPANHAMENTO_S) -> dict:
        """Manda o `fim` aos fluxos de acompanhamento, espera eles saírem e só então para o servidor.

        @param parar Parada do servidor (o `shutdown` dele), chamada uma vez, depois da espera.
        @param prazo_s Espera máxima pelos fluxos, em segundos.
        @return Resultado de `FluxosAcompanhamento.encerrar`.
        @throws RuntimeError Se `fechar` não aprovou o fechamento antes.
        @throws ValueError Com prazo não positivo, antes de sinalizar e de parar.
        @throws Exception O que `parar` levantar.
        @llmdoc A ordem fica aqui, não em quem chama: a parada vem depois de os fluxos terem saído (ou do prazo, com os
                que sobraram em `sem_fim_no_prazo`), para o `fim` chegar antes de o processo encerrar. Roda fora da
                trava da admissão porque cada fluxo que termina passa por `sair`.
        """
        with self.trava:
            if not self.fechando:
                raise RuntimeError("encerrar_e_parar without a closing approved by fechar")
        resultado = self.acompanhamentos.encerrar(prazo_s)
        parar()
        return resultado


def instalar_admissao(servidor) -> Admissao:
    """Instala a barreira no ponto comum a todos os métodos implementados do manipulador.

    @param servidor `ServidorMK395` ainda sem `serve_forever`.
    @return A admissão do servidor, fechada até `ativar`.
    @llmdoc Envolve `_despachar` e `do_OPTIONS` da classe do núcleo, sem trocar rotas nem a escrita SSE. Conexão
            recusada responde 503 e não chega às rotas nem ao motor.
    """
    admissao = Admissao(servidor.acompanhamentos)
    base = servidor.RequestHandlerClass

    class ManipuladorAdmitido(base):
        """Aplica a mesma admissão às rotas normais e ao preflight.

        @llmdoc Subclasse criada por servidor, ligada à admissão dele.
        """

        def executar_admitido(self, funcao: Callable[[], None]) -> None:
            """Mantém a admissão até o fim da resposta.

            @param funcao Método original do manipulador.
            @return None
            @throws Exception O que o manipulador original levantar.
            @llmdoc Recusa com 503 e `Connection: close` quando a admissão está fechada.
            """
            if not admissao.entrar():
                self.close_connection = True
                self._escrever_json(503, {"Connection": "close"}, {"error": "admission closed"})
                return
            try:
                funcao()
            finally:
                admissao.sair()

        def _despachar(self) -> None:
            """Encaminha os métodos normais sob admissão.

            @return None
            @llmdoc O pai mantém o despacho original.
            """
            self.executar_admitido(super()._despachar)

        def do_OPTIONS(self) -> None:
            """Encaminha o preflight sob admissão.

            @return None
            @llmdoc O pai mantém os cabeçalhos CORS originais.
            """
            self.executar_admitido(super().do_OPTIONS)

    servidor.RequestHandlerClass = ManipuladorAdmitido
    return admissao
