"""Motor simulado em lote: o protocolo LOTE-MUX v1 inteiro, sem GPU, para desenvolver e testar a fila de vários
clientes.

Responsabilidades:
- `ResidenteLoteSimulado`: um motor em lote falso, em processo, que responde às linhas do protocolo
  (`protocolo_lote.py`) com as conferências e as recusas que a D15 fixou para o HOST (RESPOSTA-D15.md: vaga aberta,
  limite `total + maximo <= contexto`, plano por vaga, `fim` só depois do prompt, âncora igual ao último token
  comprometido), falha fatal fora do contrato e as linhas de stderr com ` seq=<s>` no fim.
- Tokens determinísticos POR SEQUÊNCIA: o texto e a aceitação de cada passo dependem só do prompt da sequência e da
  posição, nunca da vaga nem das outras sequências do lote. É a propriedade de bits iguais por construção do lote
  justaposto, que os testes conferem comparando lote e lote 1.
- Com `prefixo_vaga` (o HOST com `lote_prefixo_reaproveitado=vaga`): prontidão com ` prefixo=vaga` no fim
  (`linha_prontidao`), `entrar ... reaproveitar=<G> fnv=<hex>` conferido contra o prefixo guardado na vaga (recusa limpa
  com G ou fnv divergentes), plano de toda requisição pelo `plano_prefill_reaproveitado` (linha cortada na guarda),
  prefixo guardado depois da linha `bloco` que termina na guarda e descartado quando a primeira linha de uma
  requisição de base 0 é aceita.
- Com `respostas` (dublê dos testes), a resposta de uma sequência pode ser fixada por uma função do prompt, para o
  motor real em lote dos testes gerar um texto escolhido (por exemplo `<tool_call>`); continua função só do prompt.
- Com `imagem_linhas_max` (o HOST da V3 com `imagem_linhas_max=<N>` no argv; referência em Python do contrato de
  `/tmp/visao/CONTRATO-RESIDENTE-PREFILL-V3.md`): linha `imagem <s> <inicio> <t> <h> <w> <hash> <fonte>` entre o
  `entrou` e o prompt, com as recusas limpas do contrato (que devolvem a vaga a livre) e a resposta
  `imagem <s> <linhas>`; o prefixo guardado é a chave de identidade (`visao.chave_de_marcas`: IDs, imagens antes de G e
  d da requisição), o `fnv` do `reaproveitar` é o `fnv1a64_prefixo` dela e a primeira linha de uma requisição de base
  G recusa limpo a assinatura de imagens diferente da guardada. Os pixels não são lidos (a seção de memória é do
  Windows); as linhas `imagem` aceitas ficam em `imagens_recebidas` para os testes.
- Com `logprobs=<k>` no `entrar`: campo ` logprobs=` nas respostas com cabeça, de uma distribuição inventada com o token
  devolvido no topo, e decode por `passo`. Depois do EOS a resposta se repete, para as sequências que o ignoram.
- `TokenizadorSimuladoLote`: um ID por caractere no prompt e um ID por palavra na saída.
- `MotorLoteSimulado`: `Motor` com `capacidade` N sobre o `CondutorLote`, com conferência de contexto e o plano em
  pedaços do M8B igual ao do motor real em lote e telemetria por sequência no `state()`. Aceita o contrato de
  ferramentas (E21) como o `SimulatedEngine`: valida ferramentas, escolha e histórico, põe ferramentas e prefixo forçado
  no prompt serializado e passa os eventos de cada vaga pelo `parse_events` da própria requisição.

@package napkin.server.motor
@llmdoc Usado com `--simulated --slots N` (N 2 ou 4) e nos testes da fila multiplexada. Tempo simulado:
        `escala_tempo` 0 roda instantâneo; maior que 0 dorme por linha, só para dar forma ao painel (nada aqui é
        medida nem estimativa do motor real).
"""

from __future__ import annotations

import hashlib
import math
import random
import threading
import time
from typing import Callable, Iterator

from llm_http_server.contract import (REFUSAL_ENGINE, Capabilities, Engine, InvalidRequest, output_budget,
                                      thinking_active)
from llm_http_server.mock import SAMPLE_SENTENCES, SimulatedEngine, serialize_prompt
from llm_http_server.tools import PreparedTools, parse_events, prepare_tools

from .base import MODELO_PADRAO
from .condutor_lote import CondutorLote, ErroLote, conduzir_sequencia, estado_de_lote
from .prefixo_kv import (SUBBLOCO_PREFIXO, deve_guardar_fronteira_prefixo, fnv1a64_prefixo, guarda_prefixo,
                         plano_prefill_reaproveitado)
from .protocolo_lote import (FONTE_IMAGEM_PREFIXO, LIMITE_MTP_LOTE, LOGPROBS_MAXIMO, MARCA_PRONTO_LOTE, MARCA_PRONTO_PREFIXO,
                             TOKENS_TEXTO_DEPOIS_DA_IMAGEM, ErroProtocoloLote, ImagemLinha, RecusaLinha, RecusaSequencia)
from .visao import PIXELS_MAXIMOS, TAMANHO_PATCH, chave_de_marcas, ids_da_chave
from .real import BLOCO_EXTERNO, plano_prefill

EOS_SIMULADO = 0
BASE_PROMPT = 1_000_000
"""IDs do prompt simulado: BASE_PROMPT + ponto de código (fora do vocabulário da saída)."""
ACEITACOES_SIMULADAS = (1, 2, 3, 4, 4, 2, 3, 1)
"""Tokens comprometidos por passo MTP, sorteados por (prompt, posição) antes do corte pelo limite."""
CONTEXTO_VAGA = 32768
"""Contexto de cada vaga do motor em lote: `total + maximo` acima disso é recusado (RESPOSTA-D15.md item 4)."""
PEDACO_PADRAO = 8192
"""`prefill_pedaco_M8B` do motor falso quando o teste não escolhe outro."""
PATCHES_MAXIMOS_IMAGEM = PIXELS_MAXIMOS // (TAMANHO_PATCH * TAMANHO_PATCH)
"""Teto de patches por imagem da torre (65.536), o PATCHES_MAXIMOS_IMAGEM do HOST, conferido antes de tudo na fonte
`pixels`."""


def _pedacos_vocabulario() -> list[str]:
    """Vocabulário da saída simulada: cada palavra das frases de exemplo, com e sem espaço à frente.

    @return list[str] pedaços; o ID de um pedaço é a posição dele mais 1 (o 0 é o EOS).
    @llmdoc Ordem fixa (ordenada) para os IDs serem estáveis entre execuções.
    """
    palavras = sorted({p for frase in SAMPLE_SENTENCES for p in frase.split(" ")})
    return palavras + [" " + p for p in palavras]


PEDACOS = _pedacos_vocabulario()
_ID_DO_PEDACO = {pedaco: i + 1 for i, pedaco in enumerate(PEDACOS)}


class TokenizadorSimuladoLote:
    """Tokenizador do motor simulado em lote.

    @llmdoc Mesmo contrato do tokenizador do motor real usado pelo condutor: `decodificar(ids)` e `eos`.
    """

    eos = frozenset({EOS_SIMULADO})

    @staticmethod
    def ids_prompt(texto: str) -> list[int]:
        """IDs do prompt serializado.

        @param texto prompt serializado (`serialize_prompt`).
        @return list[int] um ID por caractere.
        @llmdoc O prompt nunca é decodificado.
        """
        return [BASE_PROMPT + ord(c) for c in texto]

    @staticmethod
    def decodificar(ids: list[int]) -> str:
        """Texto dos IDs gerados.

        @param ids IDs de saída (1..len(PEDACOS)).
        @return str texto.
        @throws IndexError ID fora do vocabulário da saída.
        @llmdoc Um pedaço por ID.
        """
        return "".join(PEDACOS[i - 1] for i in ids)

    @classmethod
    def texto_token(cls, token: int) -> str:
        """Texto de um token nas log-probabilidades.

        @param token ID da saída, ou o EOS.
        @return str pedaço, vazio no EOS.
        """
        return "" if token in cls.eos else cls.decodificar([token])


def semente_da_sequencia(ids_prompt: list[int]) -> str:
    """Semente determinística de uma sequência, só a partir do prompt.

    @param ids_prompt IDs do prompt.
    @return str hexadecimal SHA-256.
    @llmdoc Nem a vaga nem as outras sequências entram na semente.
    """
    return hashlib.sha256(",".join(map(str, ids_prompt)).encode("ascii")).hexdigest()


def resposta_da_sequencia(ids_prompt: list[int], tokens_resposta: tuple[int, int]) -> list[int]:
    """Tokens que o motor simulado gera para um prompt, terminados no EOS.

    @param ids_prompt IDs do prompt.
    @param tokens_resposta faixa (mínimo, máximo) do tamanho natural da resposta.
    @return list[int] resposta seguida de 8 EOS (folga para o MTP ler além do fim).
    @llmdoc Função só do prompt: é a referência de lote 1 dos testes de bits por sequência.
    """
    sorteio = random.Random(semente_da_sequencia(ids_prompt))
    tamanho = sorteio.randint(*tokens_resposta)
    resposta, primeiro = [], True
    while len(resposta) < tamanho:
        for palavra in sorteio.choice(SAMPLE_SENTENCES).split(" "):
            resposta.append(_ID_DO_PEDACO[palavra if primeiro else " " + palavra])
            primeiro = False
            if len(resposta) >= tamanho:
                break
    return resposta + [EOS_SIMULADO] * 8


def aceitos_no_passo(semente: str, posicao: int, limite: int) -> int:
    """Tokens comprometidos num passo MTP simulado.

    @param semente semente da sequência.
    @param posicao posição da âncora.
    @param limite limite do passo (1..4).
    @return int de 1 a `limite`.
    @llmdoc Depende só da sequência e da posição, como o MTP real depende só do estado da sequência.
    """
    return min(limite, random.Random("%s:%d" % (semente, posicao)).choice(ACEITACOES_SIMULADAS))


def faltas_simuladas(semente: str, posicao: int) -> int:
    """Faltas do Engram publicadas pelo motor falso numa linha `bloco`.

    @param semente semente da sequência.
    @param posicao posição do primeiro token da linha.
    @return int de 0 a 999.
    @llmdoc Só para os testes de telemetria por vaga conferirem a soma; não representa o Engram real.
    """
    return random.Random("faltas:%s:%d" % (semente, posicao)).randrange(1000)


class _RecusaVaga(Exception):
    """Recusa limpa por vaga (`recusado_seq <s> <motivo>`) dentro do motor falso.

    @llmdoc Interna: `_responder` levanta e `comando` transforma na linha de resposta e na linha de stderr.
    """

    def __init__(self, vaga: int, motivo: str):
        """Guarda a vaga e o motivo.

        @param vaga vaga recusada.
        @param motivo texto do motivo.
        @return None
        @llmdoc Mesma forma da resposta do HOST.
        """
        super().__init__(motivo)
        self.vaga, self.motivo = vaga, motivo


class _RecusaLinhaInteira(Exception):
    """Recusa da linha inteira (`recusado <motivo>`) dentro do motor falso.

    @llmdoc Interna, como `_RecusaVaga`.
    """


class ResidenteLoteSimulado:
    """Motor em lote falso que fala o protocolo LOTE-MUX v1 em processo.

    @llmdoc `comando(linha)` faz o papel do par de pipes da troca. Recusas limpas seguem a lista da RESPOSTA-D15.md
            item 5 e a divergência 3; fora do contrato o motor "sai" (como o HOST com código 1): a falha é fatal e
            toda linha seguinte também falha. Guarda as linhas recebidas e o tamanho de cada `mtp_lote` para os
            testes; com `stderr`, publica `mtp verificado`, `engram_leitura_linhas` e `recusa_protocolo` com
            ` seq=<s>` no fim, como a D15. Com `prefixo_vaga`, `prefixos[s]` são os ids guardados na vaga s (lista
            vazia = nada guardado), lidos pelos testes.
    """

    def __init__(self, capacidade: int, tokens_resposta: tuple[int, int] = (40, 220), escala_tempo: float = 0.0,
                 taxa_prefill: float = 1500.0, passos_por_segundo: float = 16.0, recusar_acima: int | None = None,
                 falhar_em: str | None = None, contexto: int = CONTEXTO_VAGA, pedaco: int = PEDACO_PADRAO,
                 stderr: Callable[[str], None] | None = None, prefixo_vaga: bool = False,
                 respostas: Callable[[list[int]], list[int] | None] | None = None,
                 imagem_linhas_max: int | None = None):
        """Configura o motor falso com todas as vagas livres.

        @param capacidade número de vagas.
        @param tokens_resposta faixa do tamanho natural das respostas.
        @param escala_tempo multiplicador do sono simulado (0 = instantâneo).
        @param taxa_prefill tokens por segundo simulados do prefill.
        @param passos_por_segundo passos `mtp_lote` por segundo simulados (um passo serve todas as vagas).
        @param recusar_acima recusa de admissão (`recusado_seq`, como o gancho `admitir` do HOST) de `entrar` com
               total acima deste valor; None = nunca.
        @param falhar_em prefixo de linha que derruba o motor (falha injetada); None = nunca.
        @param contexto contexto de cada vaga (`total + maximo` acima disso é recusado).
        @param pedaco `prefill_pedaco_M8B` do argv: o plano por vaga conferido é o `plano_prefill` em pedaços.
        @param stderr função que recebe cada linha de stderr (sem quebra); None = não publica.
        @param prefixo_vaga liga o prefixo reaproveitado por vaga (`lote_prefixo_reaproveitado=vaga` no argv).
        @param respostas função dos IDs do prompt que devolve os IDs fixos da resposta (sem EOS) ou None para a
               resposta sorteada (`resposta_da_sequencia`); None = sempre a sorteada.
        @param imagem_linhas_max N de `imagem_linhas_max=<N>` (tokens de imagem por requisição), ou None: sem ele,
               toda linha `imagem` é recusada.
        @return None
        @llmdoc O sono é só forma para o painel; não representa o motor real. `respostas` é dublê dos testes do tool
                use em lote: como só recebe o prompt, a resposta de cada sequência continua independente da vaga e
                das outras sequências.
        """
        self.capacidade, self.tokens_resposta, self.escala_tempo = capacidade, tokens_resposta, escala_tempo
        self.taxa_prefill, self.passos_por_segundo = taxa_prefill, passos_por_segundo
        self.recusar_acima, self.falhar_em = recusar_acima, falhar_em
        self.contexto, self.pedaco, self._stderr = contexto, pedaco, stderr
        self.prefixo_vaga = prefixo_vaga
        self.imagem_linhas_max = imagem_linhas_max
        self.imagens_recebidas: list[tuple[int, ImagemLinha]] = []
        self._respostas = respostas
        self.prefixos: list[list[int]] = [[] for _ in range(capacidade)]
        self._vagas: list[dict | None] = [None] * capacidade
        self._trava = threading.Lock()
        self.linhas: list[str] = []
        self.tamanhos_mtp: list[int] = []
        self.recusas: list[str] = []
        self.morto: str | None = None

    def linha_prontidao(self) -> str:
        """Linha de prontidão que este motor escreveria no stderr.

        @return str `serve MTP pronto k=3 prefill_formas=0 cap=16 lote=<N>`, com ` prefixo=vaga` no fim quando o
                prefixo por vaga está ligado.
        @llmdoc Mesma forma da prontidão do HOST em lote; o residente falso dos testes a publica.
        """
        linha = "%sprefill_formas=0 cap=16 lote=%d" % (MARCA_PRONTO_LOTE, self.capacidade)
        return linha + " " + MARCA_PRONTO_PREFIXO if self.prefixo_vaga else linha

    def comando(self, linha: str) -> str:
        """Recebe uma linha do protocolo e devolve a resposta.

        @param linha linha sem a quebra.
        @return str resposta, inclusive `recusado_seq <s> <motivo>` e `recusado <motivo>`.
        @throws ErroProtocoloLote linha fora do contrato, falha injetada ou motor já morto.
        @llmdoc Duas linhas ao mesmo tempo também é fora do contrato (o canal é de um condutor só). Toda recusa fica
                em `recusas` (resposta exata) para os testes.
        """
        if not self._trava.acquire(blocking=False):
            self._morrer("two lines at the same time on the session channel")
        try:
            if self.morto is not None:
                raise ErroProtocoloLote("simulated engine already exited: %s" % self.morto)
            self.linhas.append(linha)
            if self.falhar_em is not None and linha.startswith(self.falhar_em):
                self._morrer("failure injected at %r" % self.falhar_em)
            try:
                return self._responder(linha.split())
            except _RecusaVaga as recusa:
                self._publicar('recusa_protocolo estado=sem_mudanca seq=%d motivo="%s"' % (recusa.vaga, recusa.motivo))
                self.recusas.append("recusado_seq %d %s" % (recusa.vaga, recusa.motivo))
            except _RecusaLinhaInteira as recusa:
                self.recusas.append("recusado %s" % recusa)
            except (ValueError, IndexError, KeyError, TypeError) as erro:
                self._morrer("line outside the contract %r: %s" % (linha[:80], erro))
            return self.recusas[-1]
        finally:
            self._trava.release()

    def _morrer(self, motivo: str):
        """Marca o motor como saído e levanta a falha.

        @param motivo texto da falha.
        @return nunca.
        @throws ErroProtocoloLote sempre.
        @llmdoc Imita o HOST que sai com código 1 e contamina o residente.
        """
        self.morto = motivo
        raise ErroProtocoloLote("simulated engine exited: %s" % motivo)

    def _publicar(self, linha: str) -> None:
        """Escreve uma linha no stderr simulado, se houver.

        @param linha linha sem a quebra.
        @return None
        @llmdoc Chamada com a trava do canal: a ordem das linhas é a das respostas.
        """
        if self._stderr is not None:
            self._stderr(linha)

    def _dormir(self, segundos: float) -> None:
        """Dorme o tempo simulado vezes a escala.

        @param segundos tempo simulado.
        @return None
        @llmdoc Escala 0 não dorme.
        """
        if self.escala_tempo > 0 and segundos > 0:
            time.sleep(segundos * self.escala_tempo)

    def _resposta(self, ids_prompt: list[int]) -> list[int]:
        """Tokens da resposta de uma sequência com o prompt completo, terminados no EOS.

        @param ids_prompt IDs do prompt inteiro da sequência.
        @return list[int] a resposta fixa de `respostas` (quando ela devolve uma lista) ou a sorteada, seguida de 8 EOS.
        @throws ValueError resposta fixa vazia ou com ID que não é inteiro positivo (fora do contrato do dublê).
        @llmdoc Os 8 EOS são a mesma folga de `resposta_da_sequencia` para o MTP ler além do fim.
        """
        fixa = self._respostas(ids_prompt) if self._respostas is not None else None
        if fixa is None:
            return resposta_da_sequencia(ids_prompt, self.tokens_resposta)
        if not fixa or not all(isinstance(i, int) and not isinstance(i, bool) and i > 0 for i in fixa):
            raise ValueError("the double's fixed response must be a non-empty list of positive IDs")
        return list(fixa) + [EOS_SIMULADO] * 8

    def _vaga_legivel(self, partes: list[str]) -> int:
        """Vaga do segundo campo, legível e dentro do lote.

        @param partes campos da linha.
        @return int vaga.
        @throws _RecusaLinhaInteira campo ausente, não inteiro ou fora de 0..N-1.
        @llmdoc Sem vaga legível a recusa é da linha inteira (RESPOSTA-D15.md item 5).
        """
        if len(partes) < 2 or not partes[1].isdecimal():
            raise _RecusaLinhaInteira("line without a readable slot")
        vaga = int(partes[1])
        if vaga >= self.capacidade:
            raise _RecusaLinhaInteira("slot %d outside the batch of %d" % (vaga, self.capacidade))
        return vaga

    def _vaga_aberta(self, partes: list[str]) -> tuple[int, dict]:
        """Vaga legível e com sequência aberta (`bloco`, `passo` e `fim`).

        @param partes campos da linha.
        @return tuple (vaga, estado da vaga).
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga vaga livre.
        @llmdoc Auxiliar das linhas de sequência.
        """
        vaga = self._vaga_legivel(partes)
        if self._vagas[vaga] is None:
            raise _RecusaVaga(vaga, "free slot: entrar missing")
        return vaga, self._vagas[vaga]

    def _entrar(self, partes: list[str]) -> str:
        """Linha `entrar <s> <total> <maximo>`, com `reaproveitar=<G> fnv=<hex>` no prefixo por vaga.

        @param partes campos da linha.
        @return str `entrou <s>`.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga malformada (inclusive `reaproveitar` sem o prefixo por
                vaga), vaga ocupada, total ou máximo menor que 1, total + máximo acima do contexto, recusa de admissão
                (`recusar_acima`) ou G e fnv fora do prefixo guardado (G nulo, fora de múltiplo de 2048, não menor que
                total, diferente da posição guardada ou fnv diferente do dos ids guardados).
        @llmdoc Lista do item 5 da RESPOSTA-D15.md; nada muda no motor quando recusa (nem o prefixo guardado). Com o
                prefixo por vaga, o prompt da vaga já começa com os G ids guardados e o plano é o do
                `plano_prefill_reaproveitado` a partir de G (ou de 0). As imagens vêm depois, em linhas `imagem`
                (`_imagem`). O fnv do `reaproveitar` é o `fnv1a64_prefixo` da chave guardada.
        """
        vaga = self._vaga_legivel(partes)
        if len(partes) < 4 or not all(p.isdecimal() for p in partes[2:4]):
            raise _RecusaVaga(vaga, "malformed entrar")
        total, maximo = int(partes[2]), int(partes[3])
        extras_reap: list[str] = []
        vistas_am: set[str] = set()
        logprobs = 0
        for campo in partes[4:]:
            chave, sep, valor = campo.partition("=")
            if sep == "=" and chave in ("temp", "top_p", "top_k", "seed", "logprobs"):
                if chave in vistas_am or not valor:
                    raise _RecusaVaga(vaga, "malformed entrar")
                vistas_am.add(chave)
                try:
                    if chave == "temp":
                        v = float(valor)
                        if not (0.0 <= v <= 100.0):
                            raise ValueError
                    elif chave == "top_p":
                        v = float(valor)
                        if not (0.0 < v <= 1.0):
                            raise ValueError
                    elif chave == "top_k":
                        if not valor.isdecimal() or int(valor) > 0xFFFFFFFF:
                            raise ValueError
                    elif chave == "logprobs":
                        if not valor.isdecimal() or not 1 <= int(valor) <= LOGPROBS_MAXIMO:
                            raise ValueError
                        logprobs = int(valor)
                    else:
                        if not valor.isdecimal() or int(valor) >= (1 << 64):
                            raise ValueError
                except ValueError:
                    raise _RecusaVaga(vaga, "malformed entrar") from None
            else:
                extras_reap.append(campo)
        reaproveitar = bool(extras_reap)
        if reaproveitar and (not self.prefixo_vaga or len(extras_reap) != 2):
            raise _RecusaVaga(vaga, "malformed entrar")
        base, fnv = 0, None
        if reaproveitar:
            if (not extras_reap[0].startswith("reaproveitar=") or not extras_reap[0][13:].isdecimal()
                    or not extras_reap[1].startswith("fnv=") or len(extras_reap[1]) != 20):
                raise _RecusaVaga(vaga, "malformed entrar")
            base, fnv = int(extras_reap[0][13:]), extras_reap[1][4:]
        if self._vagas[vaga] is not None:
            raise _RecusaVaga(vaga, "slot occupied")
        if total < 1 or maximo < 1:
            raise _RecusaVaga(vaga, "total and maximo must be >= 1")
        if total + maximo > self.contexto:
            raise _RecusaVaga(vaga, "total+maximo=%d above the context %d" % (total + maximo, self.contexto))
        if self.recusar_acima is not None and total > self.recusar_acima:
            raise _RecusaVaga(vaga, "prompt of %d tokens above the simulated limit of %d" % (total, self.recusar_acima))
        guardados = self.prefixos[vaga]
        if reaproveitar and (base <= 0 or base % SUBBLOCO_PREFIXO or base >= total or base != len(guardados)):
            raise _RecusaVaga(vaga, "reaproveitar=%d outside the saved prefix (position %d)" % (base, len(guardados)))
        if reaproveitar and fnv != "%016x" % fnv1a64_prefixo(guardados):
            raise _RecusaVaga(vaga, "reuse fnv differs from the saved prefix")
        if self.prefixo_vaga:
            plano = [n for _posicao, n in plano_prefill_reaproveitado(total, base, self.pedaco)]
        else:
            plano = plano_prefill(total, BLOCO_EXTERNO, True, self.pedaco)
        self._vagas[vaga] = {"total": total, "maximo": maximo, "prompt": ids_da_chave(guardados[:base]),
                             "resposta": None, "linha": 0, "consumidos_linha": 0, "plano": plano, "base": base,
                             "guarda": guarda_prefixo(total) if self.prefixo_vaga else 0, "imagens": [],
                             "logprobs": logprobs}
        return "entrou %d" % vaga

    def _imagem(self, partes: list[str]) -> str:
        """Linha `imagem <s> <inicio> <t> <h> <w> <hash> <fonte> ...` (contrato da V3, seção 2).

        @param partes campos da linha.
        @return str `imagem <s> <linhas>`, as linhas de vetor declaradas até aqui na vaga.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga (a vaga volta a livre) sem `imagem_linhas_max`, fora da
                janela entre o `entrar` e o prompt, malformada, `t` diferente de 1, grade nula, fora de ordem ou
                sobreposta, que passa do prompt ou deixa menos de 4 tokens de texto depois, acima de N tokens de imagem
                ou com a fonte fora do contrato (`ids` com h·w IDs, `pixels <seção> <deslocamento> <bytes>` com
                h·w·4·1536·2 bytes, ou `prefixo` sem dado, só para a imagem inteira antes da base do `entrar` e antes
                de qualquer imagem com vetores), ou com fontes misturadas como o HOST recusa (`ids` com `pixels` em
                qualquer ordem, `ids` depois de `prefixo`, `prefixo` depois de imagem com vetores). Precedência do
                HOST: campos; por fonte, a forma (na `pixels`, antes o teto de patches da torre) e a mistura, e na
                `prefixo` a base; depois t, lados, ordem e texto depois; por fim a contagem de IDs ou de bytes e o teto
                de linhas.
        @llmdoc Os pixels da fonte `pixels` não são lidos: a seção de memória é do Windows. Os motivos dos tetos (tokens
                de imagem e patches) têm o texto do HOST, porque o condutor separa por eles a recusa do pedido (400) do
                defeito do servidor (`protocolo_lote.recusa_imagem_do_pedido`).
        """
        vaga, estado = self._vaga_aberta(partes)
        try:
            if self.imagem_linhas_max is None:
                raise ValueError("exchange without imagem_linhas_max")
            if estado["linha"] or estado["consumidos_linha"]:
                raise ValueError("imagem outside the window between entrar and the prompt")
            # Mesma ordem do HOST (lote_justaposto.h::atender_imagem e atender_imagem_pixels): campos; por fonte, a forma
            # dela e a mistura; depois a grade (acrescentar_imagem: t, lados, ordem, texto depois); por fim a conta da
            # fonte (IDs ou bytes) e o teto de linhas.
            valor = int(partes[6], 16) if len(partes) >= 8 and 1 <= len(partes[6]) <= 16 else None
            if valor is None or not all(p.isdecimal() for p in partes[2:6]):
                raise ValueError("malformed imagem")
            inicio, t, h, w = (int(p) for p in partes[2:6])
            fonte = partes[7:]
            anteriores = estado["imagens"]
            tipos = {i.fonte.split()[0] for i in anteriores}
            linhas = sum(i.t * i.h * i.w for i in anteriores) + t * h * w
            if fonte[0] == "pixels":
                if 4 * t * h * w > PATCHES_MAXIMOS_IMAGEM:
                    raise ValueError("image with %d patches above the tower cap (%d)"
                                     % (4 * t * h * w, PATCHES_MAXIMOS_IMAGEM))
                if len(fonte) != 4 or not fonte[2].isdecimal() or not fonte[3].isdecimal() or not int(fonte[3]):
                    raise ValueError("imagem pixels requires <secao> <deslocamento> <bytes>")
                if "ids" in tipos:
                    raise ValueError("image sources mixed in the same request")
            elif fonte[0] == FONTE_IMAGEM_PREFIXO:
                if len(fonte) != 1:
                    raise ValueError("imagem prefixo without fields after the source")
                if tipos - {FONTE_IMAGEM_PREFIXO}:
                    raise ValueError("image sources mixed in the same request")
                if inicio + t * h * w > estado["base"]:
                    raise ValueError("imagem prefixo outside the reused base")
            elif fonte[0] == "ids":
                if not all(p.isdecimal() for p in fonte[1:]):
                    raise ValueError("image with an unreadable ID in the ids source")
                if tipos - {"ids"}:
                    raise ValueError("image sources mixed in the same request")
            else:
                raise ValueError("unknown image vector source: %s" % fonte[0])
            if t != 1 or not h or not w:
                raise ValueError("image with t or grid outside the contract")
            if anteriores and inicio < anteriores[-1].inicio + anteriores[-1].h * anteriores[-1].w:
                raise ValueError("image out of order or overlapping")
            if inicio + h * w + TOKENS_TEXTO_DEPOIS_DA_IMAGEM > estado["total"]:
                raise ValueError("image goes past the prompt or leaves fewer than 4 text tokens after it")
            if ((fonte[0] == "ids" and len(fonte) != 1 + h * w)
                    or (fonte[0] == "pixels" and fonte[3] != str(h * w * 4 * 1536 * 2))):
                raise ValueError("image source outside the contract")
            if linhas > self.imagem_linhas_max:
                raise ValueError("image tokens above imagem_linhas_max (%d)" % self.imagem_linhas_max)
        except ValueError as erro:
            self._vagas[vaga] = None
            raise _RecusaVaga(vaga, str(erro)) from erro
        imagem = ImagemLinha(inicio, t, h, w, valor, " ".join(fonte))
        anteriores.append(imagem)
        self.imagens_recebidas.append((vaga, imagem))
        return "imagem %d %d" % (vaga, linhas)

    @staticmethod
    def _chave_da_vaga(estado: dict, limite: int) -> list:
        """Chave de identidade do trecho [0, limite) do prompt da vaga, pelas linhas `imagem` recebidas.

        @param estado estado da vaga.
        @param limite fim do trecho.
        @return list `visao.chave_de_marcas` dos IDs, das imagens e do d da requisição (os IDs puros sem imagem).
        @llmdoc O d é Σ (h·w − max(h, w)) de todas as imagens da requisição, inclusive as depois do trecho.
        """
        imagens = estado["imagens"]
        deslocamento = sum(i.h * i.w - max(i.h, i.w) for i in imagens)
        return chave_de_marcas(estado["prompt"][:limite], [(i.inicio, i.t, i.h, i.w, i.hash) for i in imagens],
                               deslocamento)

    @staticmethod
    def _tokens_da_resposta(estado: dict, inicio: int, quantidade: int) -> list[int]:
        """Tokens da resposta de uma vaga a partir de um índice, que recomeça depois do EOS.

        @param estado estado da vaga com o prompt completo.
        @param inicio índice do primeiro token na resposta.
        @param quantidade quantos tokens.
        @return list[int] tokens; o índice dá a volta no tamanho da resposta (a sequência que ignora o EOS segue).
        """
        resposta = estado["resposta"]
        return [resposta[i % len(resposta)] for i in range(inicio, inicio + quantidade)]

    @staticmethod
    def _campo_logprobs(estado: dict, token: int) -> str:
        """Campo ` logprobs=<id>:<lp>,...` de uma resposta, vazio sem o pedido no `entrar`.

        @param estado estado da vaga.
        @param token token devolvido.
        @return str campo com o token devolvido e os k mais prováveis de uma distribuição inventada: o devolvido com
                1/2, o seguinte do vocabulário com 1/4, e assim por diante.
        """
        if not estado["logprobs"]:
            return ""
        maiores = [((token + i) % (len(PEDACOS) + 1) if i else token, (i + 1) * math.log(0.5))
                   for i in range(estado["logprobs"])]
        return " logprobs=" + ",".join("%d:%.9g" % item for item in [maiores[0], *maiores])

    def _passo_decode(self, partes: list[str], vaga: int, estado: dict) -> str:
        """Linha `passo <s> <id> <posicao>` com o prompt já consumido: um token de decode sem MTP.

        @param partes campos da linha.
        @param vaga vaga da sequência.
        @param estado estado da vaga.
        @return str `argmax <s> <id>`, com o campo das log-probabilidades quando pedido.
        @throws ValueError linha malformada, posição antes do fim do prompt ou token diferente do último devolvido.
        """
        if len(partes) != 4 or not all(p.isdecimal() for p in partes[2:]):
            raise ValueError("malformed passo")
        ancora, indice = int(partes[2]), int(partes[3]) - estado["total"]
        if indice < 0 or self._tokens_da_resposta(estado, indice, 1) != [ancora]:
            raise ValueError("decode passo outside the contract in slot %d" % vaga)
        self._dormir(1.0 / self.passos_por_segundo)
        (token,) = self._tokens_da_resposta(estado, indice + 1, 1)
        return "argmax %d %d%s" % (vaga, token, self._campo_logprobs(estado, token))

    def _prefill(self, partes: list[str]) -> str:
        """Linhas `bloco <s> <posicao> <ids...>` e `passo <s> <id> <posicao>`.

        @param partes campos da linha.
        @return str `argmax <s> <id>`; no último comando, o primeiro token da resposta.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga vaga livre ou erro de plano/forma na primeira linha do
                prompt (a vaga volta a livre); ValueError erro de plano da segunda linha em diante (fatal).
        @llmdoc Plano conferido contra `plano_prefill(total, 2048, True, pedaco)`, a regra do `PlanoTextoLote` da D15
                (com o prefixo por vaga, contra o `plano_prefill_reaproveitado` montado no `entrar`). Comando
                intermediário responde um argmax qualquer (o condutor o descarta, como o do HOST). Cada `bloco`
                publica `engram_leitura_linhas ... faltas=N ... seq=<s>`. Prefixo por vaga: a primeira linha aceita
                de uma requisição de base 0 descarta o prefixo guardado; depois da linha `bloco` que termina na guarda
                (acima da base), o prefixo [0, G) da vaga passa a ser o desta requisição, guardado como chave de
                identidade (`_chave_da_vaga`). Na primeira linha de uma requisição de base G, a assinatura das imagens
                antes de G e do d tem de ser a do prefixo guardado (recusa limpa se divergir), como no contrato da V3.
        """
        vaga, estado = self._vaga_aberta(partes)
        if partes[0] == "passo" and estado["resposta"] is not None:
            return self._passo_decode(partes, vaga, estado)
        try:
            if partes[0] == "bloco":
                if len(partes) < 5 or not all(p.isdecimal() for p in partes[2:]):
                    raise ValueError("malformed bloco")
                posicao, tokens = int(partes[2]), [int(t) for t in partes[3:]]
            else:
                if len(partes) != 4 or not all(p.isdecimal() for p in partes[2:]):
                    raise ValueError("malformed passo")
                posicao, tokens = int(partes[3]), [int(partes[2])]
            indice = estado["linha"]
            restante_linha = (estado["plano"][indice] - estado["consumidos_linha"]) if indice < len(estado["plano"]) else -1
            subbloco_ok = (
                partes[0] == "bloco"
                and self.pedaco is not None
                and self.pedaco > BLOCO_EXTERNO
                and len(tokens) >= BLOCO_EXTERNO
                and len(tokens) < restante_linha
                and (len(tokens) % BLOCO_EXTERNO) == 0
                and ((restante_linha - len(tokens)) == 0 or (restante_linha - len(tokens)) >= 16)
            )
            if (indice >= len(estado["plano"]) or posicao != len(estado["prompt"])
                    or (len(tokens) != restante_linha and not subbloco_ok)):
                raise ValueError("prefill outside the plan: position %d, %d tokens, line %d of the plan %r"
                                 % (posicao, len(tokens), indice, estado["plano"][:4]))
            if (indice == 0 and estado["consumidos_linha"] == 0 and estado["base"]
                    and self._chave_da_vaga(estado, estado["base"]) != self.prefixos[vaga][:estado["base"]]):
                raise ValueError("image signature differs from the saved prefix")
        except ValueError as erro:
            if estado["linha"] == 0 and estado["consumidos_linha"] == 0:
                self._vagas[vaga] = None
                raise _RecusaVaga(vaga, str(erro)) from erro
            raise
        if self.prefixo_vaga and estado["linha"] == 0 and estado["consumidos_linha"] == 0 and estado["base"] == 0:
            self.prefixos[vaga] = []
        estado["consumidos_linha"] += len(tokens)
        if estado["consumidos_linha"] >= estado["plano"][indice]:
            estado["linha"] += 1
            estado["consumidos_linha"] = 0
        estado["prompt"].extend(tokens)
        if (self.prefixo_vaga and len(tokens) > 1
                and deve_guardar_fronteira_prefixo(len(estado["prompt"]), estado["base"], estado["guarda"])):
            self.prefixos[vaga] = self._chave_da_vaga(estado, len(estado["prompt"]))
        self._dormir(len(tokens) / self.taxa_prefill)
        completo = len(estado["prompt"]) == estado["total"]
        if completo:
            estado["semente"] = semente_da_sequencia(estado["prompt"])
            estado["resposta"] = self._resposta(estado["prompt"])
        if len(tokens) > 1:
            self._publicar("engram_leitura_linhas requisicao=0 posicao=%d faltas=%d fatias=16 seq=%d"
                           % (posicao, faltas_simuladas(semente_da_sequencia(tokens), posicao), vaga))
        if not completo and partes[0] == "bloco":
            return "argmax %d 1" % vaga
        token = estado["resposta"][0] if completo else 1
        return "argmax %d %d%s" % (vaga, token, self._campo_logprobs(estado, token))

    def _mtp_lote(self, partes: list[str]) -> str:
        """Linha `mtp_lote <s> <ancora> <posicao> <limite> [...]`.

        @param partes campos da linha.
        @return str `aceitos_lote <s> <n> <ids...> [...]` na ordem do pedido.
        @throws _RecusaLinhaInteira vaga ilegível, fora do lote, livre, repetida ou com o prompt incompleto (nada
                executado, divergência 3 da D15); ValueError campos malformados, limite fora de 1..4 ou âncora
                diferente do último token (fatais).
        @llmdoc Tudo é conferido antes de executar qualquer vaga: a resposta tem todas as vagas pedidas ou nenhuma.
                Cada entrada publica `mtp verificado ... seq=<s>`.
        """
        if len(partes) < 5 or (len(partes) - 1) % 4 or not all(p.isdecimal() for p in partes[1:]):
            raise ValueError("mtp_lote without groups of 4 integers")
        numeros = [int(p) for p in partes[1:]]
        grupos, vistas = [numeros[i:i + 4] for i in range(0, len(numeros), 4)], set()
        for vaga, ancora, posicao, limite in grupos:
            if vaga >= self.capacidade:
                raise _RecusaLinhaInteira("slot %d outside the batch in mtp_lote" % vaga)
            estado = self._vagas[vaga]
            if vaga in vistas or estado is None or estado["resposta"] is None:
                raise _RecusaLinhaInteira("slot %d free, repeated or with an incomplete prompt in mtp_lote" % vaga)
            vistas.add(vaga)
            indice = posicao - estado["total"]
            if (not 1 <= limite <= LIMITE_MTP_LOTE or indice < 0
                    or self._tokens_da_resposta(estado, indice, 1) != [ancora]):
                raise ValueError("mtp_lote entry outside the contract in slot %d" % vaga)
        respostas = []
        for vaga, ancora, posicao, limite in grupos:
            estado = self._vagas[vaga]
            indice = posicao - estado["total"]
            n = aceitos_no_passo(estado["semente"], posicao, limite)
            tokens = self._tokens_da_resposta(estado, indice + 1, n)
            respostas.append("%d %d %s" % (vaga, n, " ".join(map(str, tokens))))
            self._publicar("mtp verificado posicao=%d drafts_aceitos=%d comprometidos=%d limite=%d seq=%d"
                           % (posicao, n - 1, n, limite, vaga))
        self.tamanhos_mtp.append(len(respostas))
        self._dormir(1.0 / self.passos_por_segundo)
        return "aceitos_lote " + " ".join(respostas)

    def _fim(self, partes: list[str]) -> str:
        """Linha `fim <s>`.

        @param partes campos da linha.
        @return str `fim <s>`.
        @throws _RecusaLinhaInteira vaga ilegível; _RecusaVaga argumentos a mais, vaga livre ou prompt incompleto.
        @llmdoc `fim` antecipado fica fora da v1 (RESPOSTA-D15.md item 3): a vaga continua aberta.
        """
        vaga, estado = self._vaga_aberta(partes)
        if len(partes) != 2:
            raise _RecusaVaga(vaga, "fim with extra arguments")
        if estado["resposta"] is None:
            raise _RecusaVaga(vaga, "fim before consuming the prompt")
        self._vagas[vaga] = None
        return "fim %d" % vaga

    def _responder(self, partes: list[str]) -> str:
        """Interpreta uma linha já separada.

        @param partes campos da linha.
        @return str resposta do protocolo.
        @throws _RecusaVaga/_RecusaLinhaInteira recusas limpas; ValueError/IndexError/KeyError fora do contrato (o
                chamador transforma em falha fatal).
        @llmdoc Comando desconhecido ou linha vazia recusa a linha inteira e a troca segue.
        """
        acoes = {"entrar": self._entrar, "imagem": self._imagem, "bloco": self._prefill, "passo": self._prefill,
                 "mtp_lote": self._mtp_lote, "fim": self._fim}
        if not partes or partes[0] not in acoes:
            raise _RecusaLinhaInteira("unknown command %r" % (partes[0] if partes else ""))
        return acoes[partes[0]](partes)


class MotorLoteSimulado(Engine):
    """Motor simulado com N vagas sobre o condutor em lote.

    @llmdoc O servidor lê `capacidades.vagas` e admite até N gerações ao mesmo tempo. As recusas antes do `start` são as do
            motor real em lote: contexto (`output_budget`); o plano é o de pedaços do M8B (`plano_prefill` com
            pedaço).
    """

    def __init__(self, capacidade: int = 2, contexto_max: int = CONTEXTO_VAGA, modelo: str = MODELO_PADRAO,
                 tokens_resposta: tuple[int, int] = (40, 220), escala_tempo: float = 0.0,
                 recusar_acima: int | None = None, pedaco: int = PEDACO_PADRAO, raciocinio_padrao: bool = False,
                 residente: ResidenteLoteSimulado | None = None):
        """Monta o motor falso, o tokenizador e o condutor.

        @param capacidade vagas do lote (>= 1).
        @param contexto_max contexto por sequência (padrão: o de uma vaga do HOST, CONTEXTO_VAGA; o motor falso usa o
               mesmo valor no limite de `entrar`).
        @param modelo nome do modelo no estado.
        @param tokens_resposta faixa do tamanho natural das respostas.
        @param escala_tempo multiplicador do sono simulado (0 = instantâneo).
        @param recusar_acima recusa de admissão no motor falso acima deste prompt (teste da recusa limpa).
        @param pedaco `prefill_pedaco_M8B` do plano por vaga (múltiplo de 2048).
        @param raciocinio_padrao prompt abre `<think>` quando o pedido não decide (mesma regra do simulado).
        @param residente motor falso injetado (testes); None cria um.
        @return None
        @throws ValueError capacidade menor que 1.
        @llmdoc O condutor sobe já no construtor (não há troca a abrir no simulado).
        """
        if capacidade < 1:
            raise ValueError("batch capacity must be >= 1")
        self.capacidade = capacidade
        self.contexto_max = int(contexto_max)
        self.modelo = modelo
        self.pedaco = pedaco
        self.capabilities = Capabilities(slots=capacidade, max_context=self.contexto_max,
                                       default_thinking=raciocinio_padrao,
                                       parameters=frozenset({"ignore_eos", "cache_prompt"}), raw_prompt=True,
                                       max_logprobs=LOGPROBS_MAXIMO)
        self._regras = SimulatedEngine(self.capabilities)
        self.residente = residente or ResidenteLoteSimulado(capacidade, tokens_resposta, escala_tempo,
                                                            recusar_acima=recusar_acima, contexto=self.contexto_max,
                                                            pedaco=pedaco)
        self.tokenizador = TokenizadorSimuladoLote()
        self.condutor = CondutorLote(self.residente.comando, capacidade, self.tokenizador.eos,
                                     vocabulario=len(PEDACOS) + 1)

    def _ids_prompt(self, pedido: dict) -> tuple[list[int], PreparedTools]:
        """Tokeniza o prompt de um pedido já validado pelas regras do simulado.

        @param pedido dict do contrato.
        @return tuple (ids, ferramentas validadas); na conclusão crua, os IDs do texto como veio ou os próprios IDs.
        """
        preparo = prepare_tools(pedido)
        cru = pedido.get("prompt")
        if cru is not None:
            return self.tokenizador.ids_prompt(cru) if isinstance(cru, str) else list(cru), preparo
        return self.tokenizador.ids_prompt(serialize_prompt(pedido["messages"], pedido.get("system") or "",
                                                             preparo.tools, preparo.prefix)), preparo

    def _preparar(self, pedido: dict) -> tuple[list[int], int, list[int], list[str], PreparedTools]:
        """Valida, tokeniza e confere o pedido.

        @param pedido dict do contrato.
        @return tuple (ids, maximo, plano, paradas, ferramentas validadas do pedido).
        @throws ValueError pedido malformado, ferramentas, escolha ou histórico inválidos; InvalidRequest contexto
                excedido.
        @llmdoc Ponto único de `check_request` e `generate`. A validação e o texto do prompt são os do `SimulatedEngine`
                do pacote; ferramentas e prefixo forçado entram no prompt, como no motor real.
        """
        self._regras.check_request(pedido)
        ids, preparo = self._ids_prompt(pedido)
        maximo = output_budget(len(ids), pedido.get("max_tokens"), self.capabilities)
        return (ids, maximo, plano_prefill(len(ids), BLOCO_EXTERNO, True, self.pedaco),
                list(pedido.get("stop") or []), preparo)

    def check_request(self, request: dict) -> None:
        """Confere o pedido sem ocupar vaga.

        @param request dict do contrato.
        @return None
        @throws ValueError pedido malformado, ferramentas, escolha ou histórico inválidos; InvalidRequest recusa por
                tamanho.
        @llmdoc A mesma preparação de `generate`.
        """
        self._preparar(request)

    def count_tokens(self, request: dict) -> int:
        """Tokens do prompt simulado (um por caractere do prompt serializado).

        @param request dict do contrato; só os campos que formam o prompt são lidos.
        @return int tokens do prompt com ferramentas e o prefixo forçado.
        @throws ValueError ferramentas, escolha ou histórico inválidos; InvalidRequest `vision_missing` com imagem.
        """
        self._regras.count_tokens(request)
        return len(self._ids_prompt(request)[0])

    def generate(self, request: dict) -> Iterator[dict]:
        """Gera os eventos de um pedido numa vaga do lote.

        @param request dict do contrato.
        @return Iterator[dict] inicio, fase lendo, fase gerando, raciocinio, texto, chamada, fim; ou erro como último.
        @throws Nenhuma: falhas viram evento `error`.
        @llmdoc As recusas limpas do motor falso (`recusado_seq`, `recusado`) saem como `erro` com `pedido_invalido`
                depois do `inicio`, como a `engine_refusal` do lote 1. Os eventos da vaga passam pelo
                `parse_events` com o `preparo` desta requisição (sem estado compartilhado entre vagas).
        """
        try:
            ids, maximo, plano, paradas, preparo = self._preparar(request)
        except InvalidRequest as recusa:
            yield recusa.event()
            return
        except ValueError as erro:
            yield {"type": "error", "message": str(erro)}
            return
        id_requisicao = str(request.get("id") or "req_lote")
        yield {"type": "start", "id": id_requisicao, "prompt_tokens": len(ids), "reused_tokens": 0}
        yield {"type": "phase", "phase": "reading", "progress": 0.0}
        sequencia = None
        try:
            logprobs = request.get("logprobs")
            sequencia = self.condutor.admitir(id_requisicao, ids, plano, maximo,
                                              ignorar_eos=request.get("ignore_eos") is True,
                                              logprobs=0 if logprobs is None else max(1, logprobs),
                                              usar_prefixo=request.get("cache_prompt") is not False)
            eventos = conduzir_sequencia(self.condutor, sequencia, self.tokenizador, paradas, logprobs=logprobs)
            yield from (eventos if request.get("prompt") is not None else
                        parse_events(eventos, preparo, thinking_active(request, self.capabilities)))
        except (RecusaSequencia, RecusaLinha) as recusa:
            yield InvalidRequest(REFUSAL_ENGINE, str(recusa)).event()
        except ErroLote as erro:
            yield {"type": "error", "message": "%s: %s" % (type(erro).__name__, erro)}
        finally:
            if sequencia is not None and not sequencia.concluida:
                self.condutor.encerrar(sequencia)

    def state(self) -> dict:
        """Estado do motor com a telemetria por sequência e do lote.

        @return dict do contrato mais `sequencias` (lista de `CondutorLote.telemetria`) e `lote`.
        @llmdoc `estado` resume as vagas: erro com falha do condutor; gerando se alguma gera; lendo se alguma lê;
                senão ocioso. `requisicao_atual` é a sequência mais antiga, para o painel de lote 1.
        """
        retrato = self.condutor.telemetria()
        return estado_de_lote(retrato, self.condutor.falha, self.contexto_max, self.modelo)
