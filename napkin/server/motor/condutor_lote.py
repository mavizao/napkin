"""Condutor único do motor em lote justaposto: várias sequências multiplexadas numa troca só.

Responsabilidades:
- Ser o único dono do canal de linhas da troca em lote: uma thread envia as linhas do protocolo LOTE-MUX v1
  (`protocolo_lote.py`) e lê as respostas; as threads HTTP nunca escrevem no canal.
- Admitir sequências em vagas livres (`admitir`), fazer o prefill de cada uma (uma linha por vez, intercalada com os
  passos de decode das outras) e um `mtp_lote` por passo com todas as sequências em decode.
- Aplicar a cada sequência exatamente a regra do lote 1 (`real.py`): mesmo plano de prefill, mesma âncora, posição e
  limite em cada passo MTP e o mesmo corte por EOS e por `max_tokens`. É o que permite que os tokens de cada
  sequência sejam os do lote 1, desde que o motor cumpra o contrato por vaga.
- Recusar e encerrar por sequência: as recusas limpas da RESPOSTA-D15.md (`recusado_seq` no `entrar` e na primeira
  linha do prompt, `recusado` no `entrar` e no `mtp_lote`) só afetam as sequências da linha recusada; o
  encerramento antecipado (parada ou cliente desconectado) conclui o protocolo daquela vaga em segundo plano (prompt
  inteiro e `fim <s>`), sem segurar a thread HTTP nem as outras sequências.
- Entregar os resultados de cada sequência numa caixa própria (fila de itens) e montar o texto e os eventos do
  contrato do Motor para o cliente dela (`conduzir_sequencia`).
- Manter a telemetria por sequência e do lote (`telemetria`), lida pelo `state()` do motor e pelo painel.
- Falha fatal (resposta fora do protocolo, canal fechado) para o condutor e entrega o erro a todas as sequências.
- Com o prefixo por vaga ligado (`prefixo_por_vaga`, HOST com `lote_prefixo_reaproveitado=vaga`): lembrar, por vaga,
  os ids do prefixo que o HOST guardou; na admissão, escolher a vaga livre e a base (a vaga cujo prefixo é prefixo
  exato do prompt novo, com a maior base; sem reaproveitamento, a vaga livre sem prefixo ou a de prefixo usado há mais
  tempo); abrir a sequência com `entrar ... reaproveitar=<G> fnv=<hex>` e o plano de `plano_prefill_reaproveitado` a
  partir da base; anotar o prefixo depois da resposta à linha que termina na guarda; esquecer o prefixo da vaga em
  base 0, em recusa e em falha; contar reaproveitamentos, tokens reaproveitados e invalidações. O `entrar` com a base
  da árvore Radix compartilhada que o HOST recusa é refeito com base 0 na mesma vaga, sem recusa ao cliente.
- Opções por sequência: ignorar o EOS (`ignorar_eos`, saída até `max_tokens`), não reaproveitar prefixo
  (`usar_prefixo=False`, base 0) e log-probabilidades (`logprobs`, decode por `passo` em vez de `mtp_lote`, sem mudar
  as linhas das outras vagas).
- Pré-aquecimento Engram por sequência (E16, opcional): na admissão, entregar a base e o plano efetivos a quem pediu
  (`preaquecer`) e, antes de cada linha `bloco`, avisar o pré-aquecimento devolvido; nenhuma linha muda com ele.

@package napkin.server.motor
@llmdoc Independente de transporte: recebe `comando(linha) -> resposta`. Usado pelo motor real em lote
        (`real.py`, troca do residente) e pelo motor simulado em lote (`lote_simulado.py`). Tempos medidos no relógio
        do servidor (`time.perf_counter`), nunca estimados. Sem o prefixo por vaga, as linhas enviadas são as de
        antes dele, byte a byte.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace
from typing import Callable, Iterator

from .montador import MontadorTexto
from .prefixo_kv import (ArvorePrefixoRadix, chave_igual_prefixo, deve_guardar_fronteira_prefixo, empacotar_ids_i32,
                         fnv1a64_ids, fnv1a64_prefixo_com_ids, guarda_prefixo, plano_prefill_reaproveitado, tem_marcas,
                         ultima_fronteira_prefixo)
from .protocolo_lote import (FONTE_IMAGEM_PREFIXO, LIMITE_MTP_LOTE, ErroProtocoloLote, RecusaLinha,
                             RecusaSequencia, ler_aceitos_lote, ler_argmax, ler_argmax_logprobs,
                             ler_entrada, ler_fim, ler_imagem, linha_bloco, linha_entrar, linha_fim, linha_imagem,
                             linha_mtp_lote, linha_passo, recusa_imagem_do_pedido)

DRAFTS_MTP_LOTE = 3
"""Drafts propostos por passo MTP com limite 4 (mesma conta da aceitação pelo protocolo no lote 1)."""
ESTADOS_SEQUENCIA = ("admitting", "reading", "generating", "finishing")
POLITICA_LOTE_NPU_PADRAO = "sempre"
"""Política padrão de escalonamento NPU no lote (A4.4): fluxo normal sem alteração."""
POLITICAS_LOTE_NPU = ("sempre", "agrupar_prefill_d0")
"""Políticas aceitas em `prefill_NPU_politica_lote` (A4.4)."""
BLOCO_NPU_MINIMO = 2048
"""Tamanho mínimo (em tokens) de um comando `bloco` elegível à projeção NPU da camada 0."""
JANELA_NPU_D0_PADRAO_S = 4.0
"""Janela padrão (s) abaixo da transição D0→D3 (5-10 s medidos) para manter agrupamento em D0."""


def validar_politica_lote_npu(politica: str) -> str:
    """Valida o valor da opção `prefill_NPU_politica_lote` (A4.4).

    @param politica nome da política (`sempre` ou `agrupar_prefill_d0`).
    @return str política validada.
    @throws ValueError quando o valor está fora de POLITICAS_LOTE_NPU.
    @llmdoc A política altera somente o ordenamento temporal das linhas no condutor,
            nunca decidindo se um bloco vai à NPU ou à GPU.
    """
    if politica not in POLITICAS_LOTE_NPU:
        raise ValueError("prefill_NPU_politica_lote accepts only %s, got %r"
                         % ("|".join(POLITICAS_LOTE_NPU), politica))
    return politica


class ErroLote(RuntimeError):
    """Falha fatal do condutor em lote (canal, protocolo ou motor).

    @llmdoc Entregue a todas as sequências em curso; o motor que usa o condutor decide como encerrar a troca.
    """


class ErroSequenciaLote(RuntimeError):
    """Falha que derruba só uma sequência do lote, com a troca e as outras vagas seguindo.

    @llmdoc Hoje vem só do pré-aquecimento Engram refeito na readmissão sem prefixo (`_readmitir_sem_prefixo`): a
            mesma exceção, na admissão normal, sobe para a requisição dona sem tocar no condutor, e aqui também. A
            exceção original vai em `__cause__`. Não herda de ErroLote, que o motor trata como falha fatal da troca.
    """


class SequenciaLote:
    """Estado de uma sequência numa vaga do lote.

    @llmdoc Escrito só pelo condutor, sob a condição dele; a caixa é a única via de saída para o consumidor.
    """

    def __init__(self, id_requisicao: str, vaga: int, ids: list[int], plano: list[int], maximo: int, ordem: int,
                 agora: float, base: int = 0, fnv_base: int | None = None, guarda: int = 0,
                 fnv_guarda: int | None = None, via_radix: bool = False, chave: list[int] | None = None,
                 imagens: tuple = (), temperatura: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                 seed: int | None = None, chave_mv: memoryview | None = None, ignorar_eos: bool = False,
                 logprobs: int = 0):
        """Zera a sequência recém-admitida.

        @param id_requisicao ID do pedido.
        @param vaga vaga ocupada no lote.
        @param ids IDs do prompt (os enviados nas linhas `bloco` e `passo`).
        @param plano tamanhos dos comandos de prefill a partir da base (`plano_prefill` sem o prefixo por vaga,
               `plano_prefill_reaproveitado` com ele).
        @param maximo limite de saída já conferido.
        @param ordem número de admissão (prioridade do prefill).
        @param agora instante da admissão no relógio do condutor.
        @param base tokens do prefixo guardado na vaga que não são recalculados (0 sem reaproveitamento).
        @param fnv_base `fnv1a64_prefixo` dos `base` primeiros elementos da chave (None com base 0), que vai na linha
               `entrar`.
        @param guarda posição em que o HOST guarda o prefixo desta sequência (0 sem o prefixo por vaga).
        @param fnv_guarda `fnv1a64_prefixo` dos `guarda` primeiros elementos da chave (None sem guarda), lembrado com
               o prefixo.
        @param via_radix a base veio da árvore Radix compartilhada (outra vaga ou turno guardou o prefixo), não do
               prefixo local da vaga.
        @param chave chave de identidade do prompt (`visao.chave_identidade`: os ids com as marcas das imagens e do
               deslocamento do M-RoPE), ou None no prompt só de texto (a chave são os próprios ids).
        @param imagens linhas `imagem` (`ImagemLinha`) mandadas entre o `entrou` e o prompt, em ordem de slot; vazio
               sem imagens.
        @param ignorar_eos verdadeiro gera até `maximo` mesmo depois de um EOS.
        @param logprobs log-probabilidades por token pedidas ao motor (0 = nenhuma).
        @return None
        @llmdoc `estado` começa em `entrando` (a linha `entrar` ainda não saiu); `consumidos` começa na base. Toda
                comparação e todo hash de prefixo usam `chave`; as linhas do prompt usam `ids`.
                `preaquecimento` (E16) é o objeto devolvido pelo `preaquecer` da admissão (com
                `liberar_para_envio(indice)`), ou None; fica definido antes de a sequência ocupar a vaga, junto com
                `preaquecer`, a própria função da admissão (ou None), guardada para a readmissão sem prefixo.
                Imagens publicadas depois da admissão (`publicar`, a função da admissão que recebe a base e devolve a
                seção e as linhas): `imagens_prontas` fica falso até `CondutorLote.entregar_imagens`, e o `entrar` não
                sai antes disso; `secao` é a seção de memória dos pixels (objeto com `fechar()`), do condutor desde a
                entrega até o fim das linhas `imagem` da sequência ou a liberação dela.
        """
        self.id, self.vaga, self.ids, self.plano, self.maximo, self.ordem = (id_requisicao, vaga, list(ids),
                                                                              list(plano), maximo, ordem)
        self.base, self.fnv_base, self.guarda, self.fnv_guarda = base, fnv_base, guarda, fnv_guarda
        self.via_radix = via_radix
        self.chave = self.ids if chave is None else list(chave)
        self.chave_mv = chave_mv if chave_mv is not None else empacotar_ids_i32(self.chave)
        self.imagens = tuple(imagens)
        self.temperatura = float(temperatura)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = seed
        self.ignorar_eos = bool(ignorar_eos)
        self.logprobs = int(logprobs)
        self.publicar: Callable[[int], tuple[object, tuple]] | None = None
        self.imagens_prontas = True
        self.secao = None
        self.caixa: queue.Queue = queue.Queue()
        self.estado = "admitting"
        self.aguardando_pool_kv = False
        self.indice_plano = self.consumidos_item = self.emitidos = 0
        self.consumidos = base
        self.posicao = self.ancora = None
        self.encerrar = self.concluida = False
        self.passos = self.drafts_aceitos = self.drafts_propostos = 0
        self.admitida_em, self.entrou_em, self.primeiro_token_em, self.ultimo_token_em = agora, None, None, None
        self.preaquecimento = None
        self.preaquecer: Callable[[int, list[int]], object] | None = None
        self.fnv_ids_pos: int = base if (base and fnv_base is not None and not tem_marcas(self.chave)) else 0
        self.fnv_ids_acum: int | None = fnv_base if self.fnv_ids_pos else None

    def prompt_consumido(self) -> bool:
        """Diz se todos os comandos de prefill já saíram.

        @return bool
        @llmdoc Só com o prompt consumido o `fim <s>` é aceito pelo motor.
        """
        return self.indice_plano >= len(self.plano)


class CondutorLote:
    """Thread única que conduz o protocolo multiplexado de uma troca em lote.

    @llmdoc Escolha de cada linha sob a condição, E/S fora dela. Ordem de prioridade: descartar entradas
            encerradas antes de entrar, `entrar`, `fim` das sequências concluídas, e então prefill e decode
            alternados quando os dois existem (prefill pela ordem de admissão; decode com todas as sequências em
            `gerando` numa linha só). Com o prefixo por vaga, `_prefixos[v]` são a chave de identidade (os ids, com o
            hash de cada imagem na primeira posição dela) do prefixo que o HOST guarda na vaga
            v (lista vazia = nada guardado), `_fnv_prefixos[v]` o hash deles e `_uso_prefixos[v]` o número da
            admissão que guardou ou reaproveitou o prefixo pela última vez.
    """

    def __init__(self, comando: Callable[[str], str], capacidade: int, eos, *, vocabulario: int | None = None,
                 relogio: Callable[[], float] = time.perf_counter, nome: str = "mk395-condutor-lote",
                 prefixo_por_vaga: bool = False, capacidade_linha: int | None = None,
                 politica_lote_npu: str = POLITICA_LOTE_NPU_PADRAO,
                 janela_d0_s: float = JANELA_NPU_D0_PADRAO_S,
                 limite_blocos_d0_com_decode: int = 4,
                 fatiar_prefill_com_decode: bool = False,
                 radix_ativo: bool = True, guarda_no_bloco: bool = False):
        """Guarda o canal e sobe a thread do condutor.

        @param comando função que envia uma linha (sem quebra) e devolve a resposta (sem espaços nas pontas).
        @param capacidade número de vagas do lote (>= 1).
        @param eos IDs de fim de sequência do tokenizador.
        @param vocabulario tamanho do vocabulário para conferir o argmax, ou None.
        @param relogio relógio monotônico das métricas.
        @param nome nome da thread.
        @param prefixo_por_vaga liga o reaproveitamento do prefixo guardado por vaga (HOST com
               `lote_prefixo_reaproveitado=vaga`); desligado, o condutor é o de antes, linha a linha.
        @param capacidade_linha maior linha `bloco` do plano com o prefixo por vaga (o `prefill_pedaco_M8B` da troca);
               obrigatória com `prefixo_por_vaga` e ignorada sem ele.
        @param politica_lote_npu política de escalonamento temporal NPU (A4.4: `sempre` ou `agrupar_prefill_d0`;
               padrão `sempre`). Altera somente a ordem temporal, nunca a rota NPU vs GPU.
        @param janela_d0_s duração máxima (em segundos) após um bloco NPU durante a qual a NPU permanece em D0.
        @param limite_blocos_d0_com_decode máximo de blocos NPU agrupados enquanto há decode em curso.
        @param fatiar_prefill_com_decode fatiar blocos de prefill grandes quando há decode ativo em paralelo.
        @param radix_ativo quando falso (ex.: Mistral 5 Fase 1 sem pool Radix cross-vaga no HOST), mantém apenas o
               prefixo local por vaga sem popular o espelho `ArvorePrefixoRadix`.
        @param guarda_no_bloco verdadeiro quando o HOST guarda o prefixo no meio do bloco (Mistral 5), sem cortar a linha.
        @return None
        @throws ValueError capacidade < 1, prefixo por vaga sem capacidade de linha >= 2048, política inválida ou
                janela_d0_s <= 0.
        @llmdoc A thread é daemon e termina com `parar()` sem sequências ou na primeira falha fatal.
        """
        if capacidade < 1:
            raise ValueError("batch conductor requires capacity >= 1")
        if prefixo_por_vaga and (capacidade_linha is None or capacidade_linha < 2048):
            raise ValueError("per-slot prefix requires a row capacity (prefill_pedaco_M8B) >= 2048: %r"
                             % (capacidade_linha,))
        politica_validada = validar_politica_lote_npu(politica_lote_npu)
        if janela_d0_s <= 0:
            raise ValueError("janela_d0_s must be positive, got %r" % (janela_d0_s,))
        if limite_blocos_d0_com_decode < 1:
            raise ValueError("limite_blocos_d0_com_decode must be >= 1, got %r" % (limite_blocos_d0_com_decode,))
        self._comando = comando
        self.capacidade = capacidade
        self._eos = frozenset(eos)
        self._vocabulario = vocabulario
        self._relogio = relogio
        self._fatiar_prefill_com_decode = bool(fatiar_prefill_com_decode)
        self._condicao = threading.Condition()
        self._vagas: list[SequenciaLote | None] = [None] * capacidade
        self._ordem = 0
        self._parar = False
        self.falha: BaseException | None = None
        self._vez_prefill = True
        self._passos_decode_seguidos = 0
        self._limite_decode_entre_prefill = 4
        self._passos_lote = self._entradas_mtp = self._linhas = 0
        self.prefixo_por_vaga = prefixo_por_vaga
        self.capacidade_linha = capacidade_linha
        self.guarda_no_bloco = bool(guarda_no_bloco)
        self.politica_lote_npu = politica_validada
        self._janela_d0_s = float(janela_d0_s)
        self._limite_blocos_d0_com_decode = int(limite_blocos_d0_com_decode)
        self._ultimo_bloco_npu_em: float | None = None
        self._vaga_bloco_npu_ativa: int | None = None
        self._blocos_npu_seguidos_com_decode = 0
        self._blocos_agrupados_d0 = 0
        self._prefixos: list[list[int]] = [[] for _ in range(capacidade)]
        self._prefixos_mv: list[memoryview | None] = [None] * capacidade
        self._fnv_prefixos: list[int | None] = [None] * capacidade
        self._uso_prefixos = [0] * capacidade
        self._radix_ativo = bool(radix_ativo)
        self._radix = ArvorePrefixoRadix()
        self._hashes_ids: list[tuple[list[int], memoryview | None, int]] = []
        self._geracao_admissao = 0
        self._reaproveitamentos = self._tokens_reaproveitados = self._invalidacoes = 0
        self._reaproveitamentos_radix = 0
        self._esperas_pool_kv = 0
        self._ultimo_motivo_invalidacao: str | None = None
        self._fio = threading.Thread(target=self._laco, name=nome, daemon=True)
        self._fio.start()

    # ------------------------------------------------------------------ interface das threads HTTP

    def admitir(self, id_requisicao: str, ids: list[int], plano: list[int], maximo: int,
                preaquecer: Callable[[int, list[int]], object] | None = None, chave: list[int] | None = None,
                imagens: tuple = (), publicar: Callable[[int], tuple[object, tuple]] | None = None,
                temperatura: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                seed: int | None = None, ignorar_eos: bool = False, logprobs: int = 0,
                usar_prefixo: bool = True) -> SequenciaLote:
        """Ocupa uma vaga livre com uma sequência nova, esperando a vaga se todas estiverem ocupadas.

        @param id_requisicao ID do pedido.
        @param ids IDs do prompt (não vazio).
        @param plano plano de prefill já conferido; com o prefixo por vaga é o da base 0 (só conferência de quem
               chama) e o condutor usa o plano da base escolhida.
        @param maximo limite de saída já conferido.
        @param preaquecer (E16) função chamada com a base e o plano efetivos da sequência, que devolve o
               pré-aquecimento dela (objeto com `liberar_para_envio(indice)`) ou None; None = sem pré-aquecimento.
               Chamada uma vez na admissão e de novo, pela thread do condutor e sob a condição, se o `entrar` pela
               árvore Radix for recusado e a sequência voltar com base 0 (`_readmitir_sem_prefixo`).
        @param chave chave de identidade do prompt com imagens (`visao.chave_identidade`), ou None (a chave são os
               ids). É ela que decide a vaga, a base e o fnv: duas imagens diferentes com a mesma grade nunca
               reaproveitam o mesmo KV.
        @param imagens linhas `imagem` da sequência (`ImagemLinha`) já prontas, vazio sem imagens ou com `publicar`.
        @param publicar função (base) → (seção dos pixels ou None, linhas `imagem`), chamada pela thread de quem conduz
               a sequência (`conduzir_sequencia`, item `publicar` da caixa) com a base efetiva, depois da admissão e de
               novo na readmissão sem prefixo; None quando as linhas já vêm em `imagens`. Ela só publica os pixels das
               imagens que não estão inteiras antes da base (as outras vão com a fonte `prefixo`).
        @param ignorar_eos verdadeiro gera até `maximo` mesmo depois de um EOS.
        @param logprobs log-probabilidades por token pedidas ao motor (0 = nenhuma).
        @param usar_prefixo falso calcula o prompt inteiro: base 0, sem esperar o prefill do mesmo prefixo noutra vaga.
        @return SequenciaLote cuja caixa recebe os resultados.
        @throws ErroLote condutor parado ou em falha; ValueError `publicar` com `imagens`; o que `preaquecer` levantar
                (nada do condutor muda nesse caso).
        @llmdoc A espera só acontece quando uma vaga ainda conclui uma sequência encerrada antes do fim (o núcleo
                não admite mais requisições que a capacidade). Sem o prefixo por vaga, a vaga é a primeira livre. Com
                ele, vaga e base saem de `_escolher_vaga`; o fnv da guarda do prompt é calculado aqui, na thread de
                quem chama e fora da condição, para não segurar o condutor, continuando do maior prefixo de hash já
                conhecido (`_hash_conhecido`, consultado num trecho curto sob a condição), de modo que só os ids
                depois dele entram no laço; o da base é o lembrado com o prefixo. Com imagens, o hash dos IDs puros
                continua do `_hash_ids_conhecido` e só a cauda do contrato (d e imagens) é recalculada inteira.
                `preaquecer` roda sob a condição, depois da escolha e antes de qualquer mudança de estado, porque a base
                só existe ali; tem de ser curto (o pré-aquecimento só cria e inicia a thread dele) e não pode chamar o
                condutor. As linhas enviadas não dependem dele.
        """
        chave = ids if chave is None else chave
        if len(chave) != len(ids):
            raise ValueError("identity key with %d positions for %d ids" % (len(chave), len(ids)))
        if publicar is not None and imagens:
            raise ValueError("admission with ready image rows and publicar at the same time")
        ids_mv = empacotar_ids_i32(ids)
        com_marcas = tem_marcas(chave)
        chave_mv = None if com_marcas else ids_mv
        guarda = fnv_guarda = None
        if self.prefixo_por_vaga:
            guarda = guarda_prefixo(len(ids))
            if guarda:
                if com_marcas:
                    # O fnv com imagens é o dos IDs [0, G) seguido da cauda (d e imagens antes de G): o dos IDs continua
                    # o do maior prefixo de IDs já conhecido (comparado fora de self._condicao sobre retrato raso).
                    with self._condicao:
                        retrato_h = self._retrato_hashes_ids()
                    conhecido, fnv_conhecido = self._buscar_hash_em_retrato(ids, guarda, ids_mv, retrato_h)
                    fnv_ids = fnv1a64_ids(ids[conhecido:guarda], fnv_conhecido)
                    fnv_guarda = fnv1a64_prefixo_com_ids(chave[:guarda], fnv_ids)
                    ids_guarda = list(ids[:guarda])
                    ids_guarda_mv = ids_mv[:guarda] if ids_mv is not None else empacotar_ids_i32(ids_guarda)
                    with self._condicao:
                        self._lembrar_hash_ids(ids_guarda, fnv_ids, ids_guarda_mv)
                else:
                    with self._condicao:
                        retrato_h = self._retrato_hashes_chave()
                    conhecido, fnv_conhecido = self._buscar_hash_em_retrato(chave, guarda, chave_mv, retrato_h)
                    fnv_guarda = fnv1a64_ids(chave[conhecido:guarda], fnv_conhecido)
        while True:
            if self.prefixo_por_vaga:
                with self._condicao:
                    if self.falha is not None:
                        raise ErroLote("batch conductor failed: %s: %s" % (type(self.falha).__name__, self.falha))
                    if self._parar:
                        raise ErroLote("batch conductor stopped")
                    geracao = self._geracao_admissao
                    livres = [v for v, s in enumerate(self._vagas) if s is None]
                    vagas_prefill = [
                        (s.guarda or 0, s.consumidos, s.chave, s.chave_mv)
                        for s in self._vagas
                        if s is not None and s.estado in ("admitting", "reading")
                    ] if self._radix_ativo else []
                    nos_radix = self._radix.retrato_nos() if self._radix_ativo else ()
                    prefixos_livres = [
                        (v, self._prefixos[v], self._prefixos_mv[v], self._fnv_prefixos[v], self._uso_prefixos[v])
                        for v in livres
                    ]
                    retrato_ids_base = self._retrato_hashes_ids() if com_marcas else None
                # Todas as varreduras O(N) de prefixo/Radix rodam fora de self._condicao para não causar jitter no decode.
                em_curso, escolha = self._avaliar_admissao_retrato(
                    chave, chave_mv, vagas_prefill, prefixos_livres, nos_radix, usar_prefixo
                )
                pos_c, fnv_c = (0, None)
                if not em_curso and escolha is not None and escolha[1] and com_marcas and retrato_ids_base is not None:
                    pos_c, fnv_c = self._buscar_hash_em_retrato(ids, escolha[1], ids_mv, retrato_ids_base)
                with self._condicao:
                    if self.falha is not None:
                        raise ErroLote("batch conductor failed: %s: %s" % (type(self.falha).__name__, self.falha))
                    if self._parar:
                        raise ErroLote("batch conductor stopped")
                    if self._geracao_admissao != geracao:
                        continue
                    if em_curso or escolha is None:
                        self._condicao.wait()
                        continue
                    livre, base, fnv_escolhido, via_radix = escolha
                    plano_base = [n for _posicao, n in plano_prefill_reaproveitado(
                        len(ids), base, self.capacidade_linha, self.guarda_no_bloco)]
                    preaquecimento = preaquecer(base, plano_base) if preaquecer is not None else None
                    self._ordem += 1
                    if base:
                        fnv_base = fnv_escolhido
                        if via_radix:
                            self._radix.marcar_uso(base, fnv_escolhido)
                            self._esquecer_prefixo(livre, "external_radix")
                        else:
                            self._uso_prefixos[livre] = self._ordem
                    else:
                        fnv_base = None
                        # O HOST descarta o prefixo da vaga ao aceitar a primeira linha de uma requisição de base 0.
                        self._esquecer_prefixo(livre, "base_zero")
                    sequencia = SequenciaLote(id_requisicao, livre, ids, plano_base, maximo, self._ordem, self._relogio(),
                                              base, fnv_base, guarda, fnv_guarda, via_radix=bool(base) and via_radix,
                                              chave=chave, imagens=imagens, temperatura=temperatura, top_p=top_p,
                                              top_k=top_k, seed=seed, chave_mv=chave_mv, ignorar_eos=ignorar_eos,
                                              logprobs=logprobs)
                    if base and com_marcas and pos_c > 0:
                        sequencia.fnv_ids_pos, sequencia.fnv_ids_acum = pos_c, fnv_c
                    sequencia.preaquecimento, sequencia.preaquecer = preaquecimento, preaquecer
                    if publicar is not None:
                        sequencia.publicar, sequencia.imagens_prontas = publicar, False
                        sequencia.caixa.put(("publicar", sequencia.base))
                    self._vagas[livre] = sequencia
                    self._geracao_admissao += 1
                    self._condicao.notify_all()
                    return sequencia
            else:
                with self._condicao:
                    while True:
                        if self.falha is not None:
                            raise ErroLote("batch conductor failed: %s: %s" % (type(self.falha).__name__, self.falha))
                        if self._parar:
                            raise ErroLote("batch conductor stopped")
                        livre = next((i for i, s in enumerate(self._vagas) if s is None), None)
                        if livre is not None:
                            break
                        self._condicao.wait()
                    plano_base = list(plano)
                    preaquecimento = preaquecer(0, plano_base) if preaquecer is not None else None
                    self._ordem += 1
                    sequencia = SequenciaLote(id_requisicao, livre, ids, plano, maximo, self._ordem, self._relogio(),
                                              chave=chave, imagens=imagens, temperatura=temperatura, top_p=top_p,
                                              top_k=top_k, seed=seed, chave_mv=chave_mv, ignorar_eos=ignorar_eos,
                                              logprobs=logprobs)
                    sequencia.preaquecimento, sequencia.preaquecer = preaquecimento, preaquecer
                    if publicar is not None:
                        sequencia.publicar, sequencia.imagens_prontas = publicar, False
                        sequencia.caixa.put(("publicar", sequencia.base))
                    self._vagas[livre] = sequencia
                    self._geracao_admissao += 1
                    self._condicao.notify_all()
                    return sequencia

    def prever_base(self, ids: list[int]) -> int:
        """Base que a admissão daria agora a este prompt, sem mudar nada.

        @param ids IDs do prompt, ou a chave de identidade dele quando tem imagens (`visao.chave_identidade`).
        @return int a maior base entre as vagas livres neste instante (a regra de `_escolher_vaga`), ou 0 sem o
                prefixo por vaga, sem vaga livre ou sem prefixo aproveitável.
        @llmdoc Só informativo (`reused_tokens` do evento `start`): a admissão pode decidir outra base se
                uma vaga mudar entre a consulta e a admissão; a base efetiva sai no `end`.
        """
        if not self.prefixo_por_vaga:
            return 0
        ids_mv = empacotar_ids_i32(ids)
        with self._condicao:
            livres = [v for v, s in enumerate(self._vagas) if s is None]
            if not livres:
                return 0
            prefixos_livres = [
                (v, self._prefixos[v], self._prefixos_mv[v], self._fnv_prefixos[v], self._uso_prefixos[v])
                for v in livres
            ]
            nos_radix = self._radix.retrato_nos()
        _em_curso, escolha = self._avaliar_admissao_retrato(ids, ids_mv, (), prefixos_livres, nos_radix)
        return escolha[1] if escolha is not None else 0

    def esquecer_prefixos(self, motivo: str) -> None:
        """Esquece os prefixos de todas as vagas (fim da troca ou falha).

        @param motivo texto curto do estado (`fim_troca`, `erro`).
        @return None
        @llmdoc O KV dos prefixos mora na troca: quem encerra a troca chama isto antes de ler os contadores finais.
        """
        with self._condicao:
            for vaga in range(self.capacidade):
                self._esquecer_prefixo(vaga, motivo)
            self._radix.limpar()
            self._geracao_admissao += 1

    def telemetria_prefixo(self) -> dict | None:
        """Retrato do prefixo por vaga e dos contadores.

        @return dict com `positions_per_slot` (posição guardada em cada vaga, 0 sem prefixo), `reuses`,
                `reused_tokens`, `invalidations` e `last_invalidation_reason`; None sem o prefixo por vaga.
        @llmdoc Contadores desta troca; o motor real soma os das trocas anteriores.
        """
        if not self.prefixo_por_vaga:
            return None
        with self._condicao:
            return self._retrato_prefixo()

    def encerrar(self, sequencia: SequenciaLote) -> None:
        """Pede o encerramento da sequência: o condutor conclui o protocolo dela em segundo plano.

        @param sequencia sequência admitida.
        @return None
        @llmdoc Idempotente. Antes do `entrar`, a vaga é só liberada; com o prompt incompleto, o prefill segue até o
                fim (o motor só aceita `fim <s>` depois dele); depois, sai o `fim <s>` no próximo ciclo.
        """
        with self._condicao:
            if not sequencia.concluida:
                sequencia.encerrar = True
                self._condicao.notify_all()

    def entregar_imagens(self, sequencia: SequenciaLote, base: int, secao, linhas: tuple) -> None:
        """Entrega ao condutor as linhas `imagem` e a seção dos pixels publicadas para a base dada.

        @param sequencia sequência admitida com `publicar`.
        @param base base para a qual a publicação foi feita (a do item `publicar` da caixa).
        @param secao seção de memória dos pixels (objeto com `fechar()`), ou None quando nenhuma imagem leva pixels.
        @param linhas `ImagemLinha` de cada imagem, em ordem de slot.
        @return None
        @throws ErroLote base diferente da vigente na sequência ou sequência sem publicação pendente (erro de quem
                conduz); a seção é fechada antes de levantar.
        @llmdoc Daqui em diante a seção é do condutor: ele a fecha depois das linhas `imagem` da sequência
                (`_enviar_imagens`) ou na liberação dela (`_liberar`, `_falhar`), inclusive com o cliente fora antes do
                `entrar`. Sequência já concluída ou com o encerramento pedido: a seção fecha aqui, porque nenhuma linha
                dela vai sair.
        """
        with self._condicao:
            if sequencia.concluida or sequencia.encerrar:
                if secao is not None:
                    secao.fechar()
                return
            if sequencia.imagens_prontas or sequencia.base != base:
                if secao is not None:
                    secao.fechar()
                raise ErroLote("image delivery out of time on slot %d (base %d, published for %d, ready %s)"
                               % (sequencia.vaga, sequencia.base, base, sequencia.imagens_prontas))
            self._soltar_secao(sequencia)
            sequencia.secao, sequencia.imagens, sequencia.imagens_prontas = secao, tuple(linhas), True
            self._condicao.notify_all()

    def ocupadas(self) -> int:
        """Número de vagas ocupadas, inclusive as que ainda concluem o protocolo.

        @return int
        @llmdoc Zero quer dizer que a troca pode ser encerrada sem sequência aberta no motor.
        """
        with self._condicao:
            return sum(1 for s in self._vagas if s is not None)

    def parar(self, prazo: float | None = None) -> None:
        """Para a thread quando não houver sequência; espera até `prazo`.

        @param prazo segundos de espera pela thread; None espera sem limite.
        @return None
        @throws ErroLote ainda há sequência em curso ou a thread não terminou no prazo.
        @llmdoc Chamado pelo motor antes de encerrar a troca (EOF da entrada): nenhuma vaga pode estar aberta.
        """
        with self._condicao:
            if any(s is not None for s in self._vagas) and self.falha is None:
                raise ErroLote("stop with a sequence in progress in the batch")
            self._parar = True
            self._condicao.notify_all()
        self._fio.join(prazo)
        if self._fio.is_alive():
            raise ErroLote("batch conductor did not finish in %s s" % prazo)

    def telemetria(self) -> dict:
        """Retrato da telemetria por sequência e do lote.

        @return dict {"sequences": [...], "batch": {...}}; cada sequência traz `id`, `slot`, `state`,
                `prompt_tokens`, `consumed`, `base`, `progress`, `output_tokens`, `steps`, `accepted_drafts`,
                `acceptance`, `tok_s`, `ttft_ms` e `age_ms`; o lote traz `capacity`, `occupied`, `batch_steps`,
                `sequences_per_step` e `rows`, e, com o prefixo por vaga, `prefix` (`telemetria_prefixo`).
        @llmdoc Valor sem amostra fica None (por exemplo `tok_s` antes de dois tokens), nunca 0. Sem o prefixo por
                vaga o retrato é o de antes dele, chave a chave.
        """
        with self._condicao:
            agora = self._relogio()
            sequencias = [self._retrato(s, agora) for s in self._vagas if s is not None]
            lote = {"capacity": self.capacidade, "occupied": len(sequencias), "batch_steps": self._passos_lote,
                    "sequences_per_step": (self._entradas_mtp / self._passos_lote) if self._passos_lote else None,
                    "rows": self._linhas, "failure": None if self.falha is None else str(self.falha)}
            if self.prefixo_por_vaga:
                lote["prefix"] = self._retrato_prefixo()
            if self.politica_lote_npu != POLITICA_LOTE_NPU_PADRAO:
                lote["npu_batch_policy"] = self.politica_lote_npu
                lote["grouped_blocks_d0"] = self._blocos_agrupados_d0
            return {"sequences": sequencias, "batch": lote}

    # ------------------------------------------------------------------ prefixo por vaga (retratos e helpers)

    def _retrato_hashes_chave(self) -> list[tuple[list[int], memoryview | None, int]]:
        """Captura retrato raso dos prefixos com FNV conhecido (árvore Radix + vagas), sob `self._condicao`.

        @return list[tuple[list[int], memoryview | None, int]] tuplas `(prefixo_ids, prefixo_mv, fnv)`.
        @llmdoc O(nós + vagas), ~1 µs; permite comparar prefixos fora da trava de decode.
        """
        itens = [(prefixo_ids, prefixo_mv, fnv) for _pos, fnv, prefixo_ids, prefixo_mv in self._radix.retrato_nos()]
        for guardados, mv, fnv in zip(self._prefixos, self._prefixos_mv, self._fnv_prefixos):
            if fnv is not None and guardados:
                itens.append((guardados, mv, fnv))
        return itens

    def _retrato_hashes_ids(self) -> list[tuple[list[int], memoryview | None, int]]:
        """Captura retrato raso dos prefixos de IDs puros (árvore Radix + vagas + `_hashes_ids`), sob `self._condicao`.

        @return list[tuple[list[int], memoryview | None, int]] tuplas `(prefixo_ids, prefixo_mv, fnv)`.
        @llmdoc Usado para continuar `fnv1a64_ids` de prompts com imagem fora de `self._condicao`.
        """
        itens = self._retrato_hashes_chave()
        itens.extend(self._hashes_ids)
        return itens

    @staticmethod
    def _buscar_hash_em_retrato(alvo: list[int], limite: int, alvo_mv: memoryview | None,
                                retrato: list[tuple[list[int], memoryview | None, int]]) -> tuple[int, int | None]:
        """Encontra o maior prefixo de `alvo` até `limite` dentro de um retrato já capturado (fora de trava).

        @param alvo chave ou lista de IDs do prompt.
        @param limite maior posição aceita.
        @param alvo_mv `memoryview` opcional de `alvo`.
        @param retrato tuplas `(prefixo_ids, prefixo_mv, fnv)`.
        @return tuple[int, int | None] `(melhor_posicao, melhor_fnv)` ou `(0, None)`.
        @llmdoc Comparação zero-copy via `chave_igual_prefixo`, sem segurar `self._condicao`.
        """
        melhor_posicao, melhor_fnv = 0, None
        for guardados, pref_mv, fnv in retrato:
            g = len(guardados)
            if melhor_posicao < g <= limite and chave_igual_prefixo(alvo, guardados, g, alvo_mv, pref_mv):
                melhor_posicao, melhor_fnv = g, fnv
        return melhor_posicao, melhor_fnv

    @staticmethod
    def _avaliar_admissao_retrato(
        ids: list[int],
        ids_mv: memoryview | None,
        vagas_prefill,
        prefixos_livres,
        nos_radix,
        usar_prefixo: bool = True,
    ) -> tuple[bool, tuple[int, int, int | None, bool] | None]:
        """Avalia coalescência Radix e escolha de vaga/base fora de `self._condicao` sobre um retrato imutável.

        @param ids chave de identidade do novo prompt.
        @param ids_mv `memoryview` int32 de `ids` (ou None com imagens).
        @param vagas_prefill tuplas `(guarda, consumidos, chave_vaga, chave_vaga_mv)` das vagas em prefill.
        @param prefixos_livres tuplas `(vaga, guardados, guardados_mv, fnv, uso)` das vagas livres.
        @param nos_radix tuplas `(pos, fnv, prefixo_ids, prefixo_mv)` de `ArvorePrefixoRadix.retrato_nos()`.
        @param usar_prefixo falso escolhe só a vaga, com base 0 e sem espera (a livre sem prefixo ou a de uso mais
               antigo).
        @return tuple `(em_curso, escolha)` onde `em_curso` indica espera por coalescência e `escolha` é
                `(vaga, base, fnv_base, via_radix)` ou None sem vaga livre.
        @llmdoc Preserva exatamente a política anterior (`_prefill_mesmo_prefixo_em_curso` + `_escolher_vaga`), sem
                alocar fatias `ids[:pos]` e sem bloquear o laço de decode durante a comparação.
        """
        total = len(ids) if usar_prefixo else 0  # com total 0 nenhum prefixo serve (todos exigem total > posição)
        base_radix, fnv_radix = 0, None
        for pos, fnv, prefixo_ids, prefixo_mv in nos_radix:
            if pos > base_radix and total > pos and chave_igual_prefixo(ids, prefixo_ids, pos, ids_mv, prefixo_mv):
                base_radix, fnv_radix = pos, fnv
        for g, consumidos, chave_vaga, chave_vaga_mv in vagas_prefill:
            if g > base_radix and total > g and consumidos < g and chave_igual_prefixo(ids, chave_vaga, g, ids_mv, chave_vaga_mv):
                return True, None
        if not prefixos_livres:
            return False, None
        melhor_local, base_local, fnv_local = None, 0, None
        for vaga, guardados, guardados_mv, fnv, _uso in prefixos_livres:
            g = len(guardados)
            if g > base_local and total > g and chave_igual_prefixo(ids, guardados, g, ids_mv, guardados_mv):
                melhor_local, base_local, fnv_local = vaga, g, fnv
        if base_radix > base_local and fnv_radix is not None:
            sem_prefixo = [v for v, guardados, *_ in prefixos_livres if not guardados]
            alvo = sem_prefixo[0] if sem_prefixo else min(prefixos_livres, key=lambda item: (item[4], item[0]))[0]
            return False, (alvo, base_radix, fnv_radix, True)
        if melhor_local is not None:
            return False, (melhor_local, base_local, fnv_local, False)
        sem_prefixo = [v for v, guardados, *_ in prefixos_livres if not guardados]
        if sem_prefixo:
            return False, (sem_prefixo[0], 0, None, False)
        alvo_lru = min(prefixos_livres, key=lambda item: (item[4], item[0]))[0]
        return False, (alvo_lru, 0, None, False)

    def _prefill_mesmo_prefixo_em_curso(self, ids: list[int]) -> bool:
        """Indica se alguma vaga ativa está calculando um prefixo G>=2048 que também é prefixo exato de `ids`.

        @param ids chave de identidade do novo prompt (os IDs, com o hash de cada imagem na primeira posição dela).
        @return bool True se compensa aguardar essa vaga finalizar a guarda G para reaproveitar via Radix.
        @llmdoc Evita que requisições concorrentes com o mesmo system prompt/documento façam prefill frio duplicado.
        """
        if not self._radix_ativo:
            return False
        ids_mv = empacotar_ids_i32(ids)
        total = len(ids)
        base_radix, _ = self._radix.consultar_melhor(ids, ids_mv)
        for s in self._vagas:
            if s is None or s.estado not in ("admitting", "reading"):
                continue
            g = s.guarda or 0
            if g > base_radix and total > g and s.consumidos < g and chave_igual_prefixo(ids, s.chave, g, ids_mv, s.chave_mv):
                return True
        return False

    def _hash_conhecido(self, ids: list[int], limite: int) -> tuple[int, int | None]:
        """Maior prefixo de `ids` (até `limite`) cujo hash já é conhecido, nas vagas ou na árvore Radix.

        @param ids chave de identidade do prompt (os IDs, com o hash de cada imagem na primeira posição dela).
        @param limite maior posição aceita (a guarda do prompt).
        @return tuple (posição, fnv) ou (0, None) sem prefixo conhecido.
        @llmdoc Chamada sob a condição; só leitura (não mexe em uso nem no LRU da árvore).
        """
        ids_mv = empacotar_ids_i32(ids)
        return self._buscar_hash_em_retrato(ids, limite, ids_mv, self._retrato_hashes_chave())

    def _hash_ids_conhecido(self, ids: list[int], limite: int) -> tuple[int, int | None]:
        """Maior prefixo dos IDs puros de um prompt com imagens (até `limite`) cujo `fnv1a64_ids` já é conhecido.

        @param ids IDs do prompt (sem as marcas da chave).
        @param limite maior posição aceita (a guarda do prompt).
        @return tuple (posição, `fnv1a64_ids(ids[:posição])`) ou (0, None).
        @llmdoc Chamada sob a condição; só leitura.
        """
        ids_mv = empacotar_ids_i32(ids)
        return self._buscar_hash_em_retrato(ids, limite, ids_mv, self._retrato_hashes_ids())

    def _lembrar_hash_ids(self, ids: list[int], fnv: int, ids_mv: memoryview | None = None) -> None:
        """Lembra o `fnv1a64_ids` dos IDs [0, G) de uma guarda com imagem (chamada sob a condição).

        @param ids IDs puros [0, G).
        @param fnv `fnv1a64_ids(ids)`.
        @param ids_mv `memoryview` opcional já empacotado fora da condição.
        @return None
        @llmdoc Lista curta, a mais recente por último, com no máximo `2 × capacidade` entradas: o hash é função só dos
                IDs, então nunca fica velho, nem entre trocas; a mais antiga sai quando a lista enche.
        """
        copia = list(ids)
        mv = ids_mv if ids_mv is not None else empacotar_ids_i32(copia)
        self._hashes_ids = [
            (l, l_mv, f)
            for l, l_mv, f in self._hashes_ids
            if len(l) != len(copia) or not chave_igual_prefixo(l, copia, len(copia), l_mv, mv)
        ]
        self._hashes_ids.append((copia, mv, fnv))
        del self._hashes_ids[:-2 * self.capacidade]
        self._geracao_admissao += 1

    def _escolher_vaga(self, ids: list[int]) -> tuple[int, int, int | None, bool] | None:
        """Vaga livre e base para um prompt, combinando cache local por vaga e árvore Radix compartilhada.

        @param ids chave de identidade do prompt (os IDs, com o hash de cada imagem na primeira posição dela).
        @return tuple (vaga, base, fnv_base, via_radix) ou None sem vaga livre.
        @llmdoc Prefere cache local da vaga quando empata ou vence a árvore Radix (zero cópia QSA); quando a árvore
                Radix compartilhada oferece prefixo maior (ex.: calculado por outra vaga ou turno anterior), escolhe
                vaga livre sem prefixo ou LRU com `via_radix=True`.
        """
        ids_mv = empacotar_ids_i32(ids)
        livres = [v for v, s in enumerate(self._vagas) if s is None]
        if not livres:
            return None
        prefixos_livres = [
            (v, self._prefixos[v], self._prefixos_mv[v], self._fnv_prefixos[v], self._uso_prefixos[v])
            for v in livres
        ]
        _em_curso, escolha = self._avaliar_admissao_retrato(ids, ids_mv, (), prefixos_livres, self._radix.retrato_nos())
        if escolha is not None and escolha[3] and escolha[1] and escolha[2] is not None:
            self._radix.marcar_uso(escolha[1], escolha[2])
        return escolha

    def _esquecer_prefixo(self, vaga: int, motivo: str) -> None:
        """Esquece o prefixo de uma vaga, contando a invalidação se havia algum (chamada sob a condição).

        @param vaga vaga do lote.
        @param motivo texto curto (`base_zero`, `recusa`, `erro`, `fim_troca`).
        @return None
        @llmdoc Vaga sem prefixo não conta nem muda o último motivo.
        """
        if self._prefixos[vaga]:
            self._invalidacoes += 1
            self._ultimo_motivo_invalidacao = motivo
        self._prefixos[vaga], self._prefixos_mv[vaga], self._fnv_prefixos[vaga] = [], None, None
        self._geracao_admissao += 1

    def _readmitir_sem_prefixo(self, s: SequenciaLote) -> None:
        """Devolve a `entrando`, com base 0, a sequência cujo `entrar` com prefixo (`base > 0`) foi recusado (sob a condição).

        @param s sequência admitida com `base > 0` (local ou Radix), ainda sem `entrou` e sem encerramento pedido
               (quem chama confere `s.encerrar` sob a mesma condição).
        @return None
        @throws o que o `preaquecer` da admissão levantar (antes de qualquer mudança na sequência).
        @llmdoc O espelho Python não acompanha despejos assíncronos do HOST (nem na árvore Radix nem no prefixo local
                da vaga sob pressão do pool KV compartilhado), então o `entrar` com `reaproveitar > 0` pode voltar
                recusado sem culpa do cliente. A sequência fica na mesma vaga e com a mesma ordem e é tratada como uma
                admissão de base 0: plano `plano_prefill_reaproveitado` da base 0, sem fnv na linha `entrar`, e o
                pré-aquecimento E16 refeito com a base e o plano novos (o antigo fica com quem o criou, que o junta no
                encerramento). Como `_reaproveitamentos_radix` só é contado quando `entrar` e imagens são aceitos, não
                há desconto a desfazer aqui. Com imagens publicadas para a base antiga (alguma com a fonte `prefixo`,
                sem pixels na seção), a seção é solta e a sequência volta a esperar a publicação para a base 0.
        """
        plano = [n for _posicao, n in plano_prefill_reaproveitado(
            len(s.ids), 0, self.capacidade_linha, self.guarda_no_bloco)]
        preaquecimento = s.preaquecer(0, plano) if s.preaquecer is not None else None
        s.base, s.fnv_base, s.consumidos, s.consumidos_item, s.via_radix, s.plano = 0, None, 0, 0, False, plano
        s.fnv_ids_pos, s.fnv_ids_acum = 0, None
        s.preaquecimento = preaquecimento
        self._geracao_admissao += 1
        if s.publicar is not None and any(i.fonte == FONTE_IMAGEM_PREFIXO for i in s.imagens):
            # Com base 0 toda imagem leva pixels: quem conduz publica de novo, e o `entrar` espera a entrega.
            self._soltar_secao(s)
            s.imagens, s.imagens_prontas = (), False
            s.caixa.put(("publicar", 0))
        self._condicao.notify_all()

    def _retrato_prefixo(self) -> dict:
        """Posições guardadas por vaga e contadores (chamada sob a condição).

        @return dict no formato de `telemetria_prefixo`.
        @llmdoc Cópia: quem lê não vê mudanças posteriores.
        """
        return {"positions_per_slot": [len(p) for p in self._prefixos], "reuses": self._reaproveitamentos,
                "radix_cross_slot_reuses": self._reaproveitamentos_radix,
                "radix_nodes": self._radix.quantidade_nos,
                "reused_tokens": self._tokens_reaproveitados, "invalidations": self._invalidacoes,
                "last_invalidation_reason": self._ultimo_motivo_invalidacao}

    # ------------------------------------------------------------------ internos (thread do condutor)

    def _retrato(self, s: SequenciaLote, agora: float) -> dict:
        """Telemetria de uma sequência (chamada sob a condição).

        @param s sequência.
        @param agora instante do retrato.
        @return dict campos de `telemetria`.
        @llmdoc Progresso do prefill em `lendo`, da saída em `gerando`. `base` é o prefixo reaproveitado da vaga
                (`consumidos` começa nela); `consumidos − base` são os tokens calculados, lidos pela vazão ao vivo.
        """
        total = len(s.ids)
        decorrido = (s.ultimo_token_em - s.primeiro_token_em) if s.primeiro_token_em is not None else 0.0
        return {
            "id": s.id, "slot": s.vaga, "state": s.estado, "prompt_tokens": total, "consumed": s.consumidos,
            "base": s.base,
            "progress": (s.consumidos / total) if s.estado in ("admitting", "reading") else min(1.0, s.emitidos / s.maximo),
            "output_tokens": s.emitidos, "steps": s.passos, "accepted_drafts": s.drafts_aceitos,
            "acceptance": (s.drafts_aceitos / s.drafts_propostos) if s.drafts_propostos else None,
            "tok_s": ((s.emitidos - 1) / decorrido) if s.emitidos > 1 and decorrido > 0 else None,
            "ttft_ms": ((s.primeiro_token_em - s.entrou_em) * 1000) if s.primeiro_token_em is not None else None,
            "age_ms": (agora - s.admitida_em) * 1000, "closing": s.encerrar,
        }

    def _ordenadas(self) -> list[SequenciaLote]:
        """Sequências ocupando vagas, pela ordem de admissão.

        @return list[SequenciaLote]
        @llmdoc Chamada sob a condição.
        """
        return sorted((s for s in self._vagas if s is not None), key=lambda s: s.ordem)

    def _proximo_eh_bloco_npu(self, s: SequenciaLote) -> bool:
        """Indica se o próximo comando do plano da sequência é um bloco >= 2048 (elegível à NPU).

        @param s sequência em prefill.
        @return bool True se o próximo comando tem tamanho >= BLOCO_NPU_MINIMO.
        @llmdoc Somente inspeção do plano já decidido; nunca altera o plano nem a rota NPU/GPU.
        """
        return s.estado == "reading" and not s.prompt_consumido() and s.plano[s.indice_plano] >= BLOCO_NPU_MINIMO

    def _npu_em_d0(self) -> bool:
        """Indica se a NPU recebeu um bloco recentemente e permanece em estado D0 (sob a condição).

        @return bool True quando o último bloco >= 2048 concluiu dentro de `_janela_d0_s`.
        @llmdoc Usa exclusivamente `self._relogio()` monotônico.
        """
        return (self._ultimo_bloco_npu_em is not None
                and (self._relogio() - self._ultimo_bloco_npu_em) <= self._janela_d0_s)

    def _escolher(self):
        """Escolhe a próxima ação (chamada sob a condição).

        @return tuple (ação, argumento) ou None quando não há o que fazer.
        @llmdoc Ações: `descartar` (encerrada antes do `entrar`), `entrar` (só com as imagens prontas: a sequência que
                espera a publicação dos pixels fica para depois, sem segurar as outras), `fim`, `prefill` e `mtp` (lista
                das sequências em decode). Em `politica_lote_npu == "sempre"`, prefill e decode se alternam quando
                ambos existem. Em `agrupar_prefill_d0` (A4.4), com a NPU em D0 ou um agrupamento de blocos NPU
                da vaga atual já em curso, completa os blocos >= 2048 daquela vaga sem intercalar `bloco` de
                duas vagas nem ceder janelas de decode que devolvam a NPU a D3; nunca altera o plano nem a rota.
        """
        ordenadas = self._ordenadas()
        for s in ordenadas:
            if s.estado == "admitting" and s.encerrar:
                return "descartar", s
        for s in ordenadas:
            if s.estado != "admitting":
                continue
            if s.aguardando_pool_kv:
                break
            if s.imagens_prontas:
                return "entrar", s
        for s in ordenadas:
            if s.prompt_consumido() and (s.estado == "finishing" or s.encerrar):
                return "fim", s
        prefill = [s for s in ordenadas if s.estado == "reading"]
        decode = [s for s in ordenadas if s.estado == "generating" and not s.encerrar]
        if self.politica_lote_npu == "agrupar_prefill_d0" and prefill:
            if not decode:
                self._blocos_npu_seguidos_com_decode = 0
            if self._vaga_bloco_npu_ativa is not None:
                ativa = next((s for s in prefill if s.vaga == self._vaga_bloco_npu_ativa), None)
                if ativa is not None and self._proximo_eh_bloco_npu(ativa):
                    if decode and self._blocos_npu_seguidos_com_decode >= self._limite_blocos_d0_com_decode:
                        self._blocos_npu_seguidos_com_decode = 0
                        return "mtp", decode
                    if decode:
                        self._blocos_agrupados_d0 += 1
                        self._blocos_npu_seguidos_com_decode += 1
                    return "prefill", ativa
                self._vaga_bloco_npu_ativa = None
            if decode and self._vaga_bloco_npu_ativa is None and self._blocos_npu_seguidos_com_decode > 0:
                self._blocos_npu_seguidos_com_decode = 0
                return "mtp", decode
            prefill_npu = [s for s in prefill if self._proximo_eh_bloco_npu(s)]
            if prefill_npu and (not decode or self._npu_em_d0()):
                alvo = prefill_npu[0]
                self._vaga_bloco_npu_ativa = alvo.vaga
                if decode:
                    self._blocos_agrupados_d0 += 1
                    self._blocos_npu_seguidos_com_decode += 1
                return "prefill", alvo
        if prefill and decode:
            if self._vez_prefill:
                self._vez_prefill = False
                self._passos_decode_seguidos = 0
                alvo = prefill[0]
                if self.politica_lote_npu == "agrupar_prefill_d0" and self._proximo_eh_bloco_npu(alvo):
                    self._vaga_bloco_npu_ativa = alvo.vaga
                    self._blocos_npu_seguidos_com_decode = 1
                return "prefill", alvo
            self._blocos_npu_seguidos_com_decode = 0
            self._passos_decode_seguidos += 1
            if self._passos_decode_seguidos >= self._limite_decode_entre_prefill:
                self._vez_prefill = True
                self._passos_decode_seguidos = 0
            return "mtp", decode
        if prefill:
            self._vez_prefill = True
            self._passos_decode_seguidos = 0
            alvo = prefill[0]
            if self.politica_lote_npu == "agrupar_prefill_d0" and self._proximo_eh_bloco_npu(alvo):
                self._vaga_bloco_npu_ativa = alvo.vaga
            return "prefill", alvo
        if decode:
            self._vez_prefill = True
            self._passos_decode_seguidos = 0
            self._blocos_npu_seguidos_com_decode = 0
            return "mtp", decode
        return None

    def _laco(self) -> None:
        """Laço da thread: escolhe sob a condição, executa fora dela, até parar ou falhar.

        @return None
        @llmdoc Qualquer exceção fora da recusa por sequência é fatal (`_falhar`).
        """
        while True:
            with self._condicao:
                while True:
                    if self.falha is not None:
                        return
                    acao = self._escolher()
                    if acao is not None:
                        break
                    if self._parar:
                        return
                    self._condicao.wait()
            try:
                self._executar(*acao)
            except BaseException as erro:
                self._falhar(erro)
                return

    def _enviar(self, linha: str) -> str:
        """Envia uma linha pelo canal e conta.

        @param linha linha do protocolo.
        @return str resposta.
        @llmdoc Único ponto de E/S do condutor.
        """
        self._linhas += 1
        return self._comando(linha)

    def _executar(self, acao: str, alvo) -> None:
        """Executa uma ação escolhida.

        @param acao nome da ação de `_escolher`.
        @param alvo sequência (ou lista de sequências no `mtp`).
        @return None
        @throws ErroProtocoloLote/ErroResidente/OSError do canal (fatais); RecusaSequencia ou RecusaLinha no `fim`
                ou depois da primeira linha do prompt (fatais: o estado da vaga no motor deixa de ser conhecido);
                ErroLote do `recusado` a uma linha `imagem` (`_enviar_imagens`, fatal pelo mesmo motivo).
        @llmdoc A ação `entrar` manda o `entrar` e, depois do `entrou`, uma linha `imagem` por imagem da sequência
                (contrato da V3, `_enviar_imagens`, que trata as recusas dessas linhas à parte das do `entrar`). A
                recusa de `entrar` (`recusado_seq` ou `recusado`, nada tocado no motor) libera a vaga e vai
                à caixa da sequência como item `recusa`. As outras recusas limpas ficam em `_prefill` e `_mtp`. Com o prefixo
                por vaga, a recusa de `entrar` também esquece o prefixo da vaga (o HOST o mantém, mas esquecer é a
                escolha conservadora: a próxima requisição nela recalcula desde 0), e o `entrou` de uma base positiva
                conta o reaproveitamento. A recusa de um `entrar` cuja base veio da árvore Radix (o espelho anunciou um
                nó que o HOST já despejou ou nunca guardou) não vai à caixa: a chave é esquecida e a mesma sequência
                volta a `entrando` com base 0 (`_readmitir_sem_prefixo`); uma segunda recusa, já sem prefixo, segue o
                caminho de sempre. Com o encerramento já pedido (cliente desconectado durante a ida e volta do
                `entrar`), não há readmissão nem novo pré-aquecimento: a vaga é liberada como em toda recusa. A
                marca `encerrar` é lida sob a condição, a mesma que `encerrar` toma para escrevê-la, e quem encerra o
                pré-aquecimento da requisição só o faz depois de `encerrar` voltar. Se o `preaquecer` da readmissão
                levantar, a vaga é liberada (o HOST recusou o `entrar`, nada dela ficou no motor), o reaproveitamento
                cross-vaga contado na admissão é descontado e a caixa recebe `falha_sequencia` com a exceção: só a
                requisição dona cai (ErroSequenciaLote em `conduzir_sequencia`), sem falha fatal do condutor.
        """
        if acao == "descartar":
            with self._condicao:
                self._liberar(alvo)
            return
        if acao == "entrar":
            linha = linha_entrar(alvo.vaga, len(alvo.ids), alvo.maximo, alvo.base, alvo.fnv_base,
                                 temperatura=alvo.temperatura, top_p=alvo.top_p, top_k=alvo.top_k, seed=alvo.seed,
                                 logprobs=alvo.logprobs)
            try:
                ler_entrada(self._enviar(linha), alvo.vaga)
            except (RecusaSequencia, RecusaLinha) as recusa:
                with self._condicao:
                    if (isinstance(recusa, RecusaSequencia) and recusa.motivo.startswith("pool_kv_cheio")
                            and not alvo.encerrar
                            and any(outra is not None and outra is not alvo
                                    and outra.estado in ("reading", "generating", "finishing")
                                    for outra in self._vagas)):
                        alvo.aguardando_pool_kv = True
                        self._esperas_pool_kv += 1
                        return
                    if self.prefixo_por_vaga:
                        self._esquecer_prefixo(alvo.vaga, "refusal")
                        if alvo.base:
                            self._radix.esquecer_chave(alvo.base, alvo.fnv_base)
                        recusa_prefixo_salvo = (
                            isinstance(recusa, RecusaSequencia)
                            and ("outside the saved prefix" in recusa.motivo
                                 or "differs from the saved prefix" in recusa.motivo)
                        )
                        if (alvo.via_radix or (alvo.base > 0 and recusa_prefixo_salvo)) and not alvo.encerrar:
                            try:
                                self._readmitir_sem_prefixo(alvo)
                                return
                            except Exception as erro:
                                # Só a requisição dona cai, como na admissão normal: o HOST não aceitou linha dela.
                                self._liberar(alvo)
                                alvo.caixa.put(("falha_sequencia", erro))
                                return
                    self._liberar(alvo)
                    alvo.caixa.put(("recusa", recusa))
                return
            if not self._enviar_imagens(alvo):
                return
            with self._condicao:
                alvo.estado, alvo.entrou_em = "reading", self._relogio()
                if alvo.base:
                    self._reaproveitamentos += 1
                    self._tokens_reaproveitados += alvo.base
                    if alvo.via_radix:
                        self._reaproveitamentos_radix += 1
            return
        if acao == "prefill":
            self._prefill(alvo)
            return
        if acao == "mtp":
            for s in alvo:
                if s.logprobs:
                    self._passo_logprobs(s)
            com_mtp = [s for s in alvo if not s.logprobs]
            if com_mtp:
                self._mtp(com_mtp)
            return
        if acao == "fim":
            ler_fim(self._enviar(linha_fim(alvo.vaga)), alvo.vaga)
            with self._condicao:
                metricas, detalhe = self._metricas_finais(alvo)
                self._liberar(alvo)
                alvo.caixa.put(("concluida", metricas, detalhe))
            return
        raise ErroLote("unknown conductor action: %r" % acao)

    def _enviar_imagens(self, s: SequenciaLote) -> bool:
        """Manda as linhas `imagem` da sequência, depois do `entrou` e antes da primeira linha do prompt.

        @param s sequência cujo `entrar` o HOST acabou de aceitar.
        @return bool verdadeiro com todas as imagens aceitas (ou sem imagem); falso quando o HOST respondeu
                `recusado_seq` a uma delas e a recusa já foi à caixa da sequência.
        @throws ErroLote `recusado <motivo>` (RecusaLinha) a uma linha `imagem`: fatal para o condutor; imagem sem
                pixels publicados fora da base (erro de quem publicou); também os erros de canal de `_enviar` e o
                ErroProtocoloLote de `ler_imagem`.
        @llmdoc A imagem que termina inteira antes da base confirmada pelo `entrou` (`s.base`) vai com a fonte
                FONTE_IMAGEM_PREFIXO, sem dado: o KV dela já está no prefixo reaproveitado, e a torre do residente roda
                só para as imagens a partir de G (a que cruza G vai inteira com os pixels). Na readmissão sem prefixo a
                base volta a 0 e as imagens são publicadas de novo, todas com os pixels (`_readmitir_sem_prefixo`).
                Contrato da V3: `recusado_seq` a uma linha `imagem` devolve a vaga a livre no HOST sem mudar nada, então
                a vaga é liberada aqui, sem readmissão sem prefixo e sem esquecer o nó Radix (a recusa é da imagem, não
                do prefixo, e repetir a requisição daria a mesma recusa). O prefixo local da vaga é esquecido, a escolha
                conservadora de toda recusa, e o reaproveitamento cross-vaga contado na admissão é descontado, porque
                não aconteceu. A causa separa o código: recusa pelo tamanho do pedido
                (`protocolo_lote.recusa_imagem_do_pedido`: teto de tokens de imagem, de patches ou da memória da torre)
                vai à caixa como `recusa` (400 ao cliente); qualquer outra (seção que o residente não abre, tamanho ou
                CRC dos pixels diferente, fonte indisponível) é defeito do servidor ou da troca e vai como
                `falha_sequencia` (erro do servidor só desta requisição). A seção dos pixels é solta no fim, com
                sucesso, recusa ou falha: o HOST já copiou os pixels ao atender cada linha. `recusado <motivo>` não
                executa nada, mas chega depois do `entrou`: a vaga está aberta no HOST e o prompt não pode ser concluído
                com `fim`, então o estado dela deixa de ser conhecido e o condutor falha (`_falhar`: todas as sequências
                em curso recebem o erro e o motor encerra a troca pelo caminho de falha).
        """
        linhas_vetor = 0
        try:
            for imagem in s.imagens:
                tokens = imagem.t * imagem.h * imagem.w
                linhas_vetor += tokens
                if s.base and imagem.fim_prompt <= s.base:
                    # Imagem inteira no prefixo reaproveitado: o KV dela já está no motor, a torre não roda de novo.
                    imagem = replace(imagem, fonte=FONTE_IMAGEM_PREFIXO)
                elif imagem.fonte == FONTE_IMAGEM_PREFIXO:
                    raise ErroLote("image at %d without published pixels and outside base %d of slot %d"
                                   % (imagem.inicio, s.base, s.vaga))
                try:
                    ler_imagem(self._enviar(linha_imagem(s.vaga, imagem)), s.vaga, linhas_vetor)
                except RecusaSequencia as recusa:
                    with self._condicao:
                        if self.prefixo_por_vaga:
                            self._esquecer_prefixo(s.vaga, "refusal")
                        self._liberar(s)
                        if recusa_imagem_do_pedido(recusa.motivo):
                            s.caixa.put(("recusa", recusa))
                        else:
                            s.caixa.put(("falha_sequencia", recusa))
                    return False
                except RecusaLinha as recusa:
                    raise ErroLote("the HOST answered 'recusado' to the image line of slot %d after entrou (%s): the "
                                   "slot stayed open in the engine in an unknown state" % (s.vaga, recusa)) from recusa
            return True
        finally:
            with self._condicao:
                self._soltar_secao(s)

    def _prefill(self, s: SequenciaLote) -> None:
        """Envia o próximo comando do plano de prefill de uma sequência.

        @param s sequência em `lendo`.
        @return None
        @throws RecusaSequencia da segunda linha do prompt em diante (fatal); RecusaLinha (fatal).
        @llmdoc O último comando devolve o primeiro token gerado, que passa pelo mesmo corte do decode. `recusado_seq`
                na PRIMEIRA linha do prompt (erro de plano ou de forma) devolve a vaga do motor a livre
                (RESPOSTA-D15.md item 5): a vaga é liberada aqui e a recusa vai à caixa como item `recusa`; com o
                prefixo por vaga, o prefixo dela é esquecido (escolha conservadora, como na recusa do `entrar`). Com o
                prefixo por vaga, a resposta à linha `bloco` que termina na guarda (acima da base) quer dizer que o
                HOST guardou o prefixo [0, G) da vaga antes de atender a linha seguinte: o condutor anota esses ids,
                com o fnv calculado na admissão; com `guarda_no_bloco`, basta a linha passar por G. E16: antes de cada linha `bloco`, o pré-aquecimento da sequência (se
                houver) libera o pedaço seguinte; a chamada só atualiza o limite da thread dele e nunca bloqueia. Os
                passos M1 vêm só na cauda do plano, então o índice no plano de uma linha `bloco` é o índice do pedaço.
        """
        restante_item = s.plano[s.indice_plano] - s.consumidos_item
        m = restante_item
        if (self._fatiar_prefill_com_decode and self.politica_lote_npu != "agrupar_prefill_d0"
                and restante_item > BLOCO_NPU_MINIMO):
            with self._condicao:
                ha_decode = any(
                    o is not None and o is not s and o.estado == "generating" and not o.encerrar
                    for o in self._vagas
                )
            if ha_decode:
                sobra = restante_item - BLOCO_NPU_MINIMO
                if sobra == 0 or sobra >= 16:
                    if (not self.prefixo_por_vaga or self.guarda_no_bloco or s.consumidos >= s.guarda
                            or s.consumidos + BLOCO_NPU_MINIMO <= s.guarda):
                        m = BLOCO_NPU_MINIMO
        trecho = s.ids[s.consumidos:s.consumidos + m]
        linha = linha_passo(s.vaga, trecho[0], s.consumidos) if m == 1 else linha_bloco(s.vaga, s.consumidos, trecho)
        if m > 1 and s.consumidos_item == 0 and s.preaquecimento is not None:
            s.preaquecimento.liberar_para_envio(s.indice_plano)
        intermediario = (s.consumidos + m) < len(s.ids)
        logprobs = None
        try:
            resposta = self._enviar(linha)
            if s.logprobs and not intermediario:
                token, logprobs = ler_argmax_logprobs(resposta, s.vaga, self._vocabulario, s.logprobs)
            else:
                # O `passo` intermediário da cauda também roda a cabeça e traz o campo; só o último token interessa.
                token = ler_argmax(resposta.partition(" logprobs=")[0] if s.logprobs else resposta, s.vaga,
                                   self._vocabulario, aceitar_omitido=intermediario)
        except RecusaSequencia as recusa:
            if s.indice_plano or s.consumidos_item:
                raise
            with self._condicao:
                if self.prefixo_por_vaga:
                    self._esquecer_prefixo(s.vaga, "refusal")
                self._liberar(s)
                s.caixa.put(("recusa", recusa))
            return
        pos_novo = s.consumidos + m
        fronteira = 0
        if self.prefixo_por_vaga and m > 1 and s.guarda:
            if self.guarda_no_bloco:
                fronteira = ultima_fronteira_prefixo(s.consumidos, pos_novo, s.base, s.guarda)
            elif deve_guardar_fronteira_prefixo(pos_novo, s.base, s.guarda):
                fronteira = pos_novo
        novo_cursor_pos = s.fnv_ids_pos
        novo_cursor_acum = s.fnv_ids_acum
        fnv_pos = None
        pos_hash = fronteira or pos_novo
        if self.prefixo_por_vaga and s.guarda and pos_hash <= s.guarda:
            # Avança o FNV-1a dos IDs incrementalmente O(m) fora de self._condicao (total O(N) sem bloquear decode/HTTP).
            if pos_hash > novo_cursor_pos:
                novo_cursor_acum = fnv1a64_ids(s.ids[novo_cursor_pos:pos_hash], novo_cursor_acum)
                novo_cursor_pos = pos_hash
            if fronteira:
                if fronteira == s.guarda and s.fnv_guarda is not None:
                    fnv_pos = s.fnv_guarda
                elif tem_marcas(s.chave):
                    fnv_pos = fnv1a64_prefixo_com_ids(s.chave[:fronteira], novo_cursor_acum)
                else:
                    fnv_pos = novo_cursor_acum
        with self._condicao:
            if m >= BLOCO_NPU_MINIMO:
                self._ultimo_bloco_npu_em = self._relogio()
            s.consumidos = pos_novo
            s.consumidos_item += m
            s.fnv_ids_pos, s.fnv_ids_acum = novo_cursor_pos, novo_cursor_acum
            if s.consumidos_item >= s.plano[s.indice_plano]:
                s.indice_plano += 1
                s.consumidos_item = 0
            if self._vaga_bloco_npu_ativa == s.vaga and not self._proximo_eh_bloco_npu(s):
                self._vaga_bloco_npu_ativa = None
            if fronteira:
                self._prefixos[s.vaga] = s.chave[:fronteira]
                self._prefixos_mv[s.vaga] = s.chave_mv[:fronteira] if s.chave_mv is not None else None
                self._fnv_prefixos[s.vaga] = fnv_pos
                self._uso_prefixos[s.vaga] = s.ordem
                if self._radix_ativo and fnv_pos is not None:
                    self._radix.registrar(s.chave[:fronteira], fronteira, fnv_pos)
                self._geracao_admissao += 1
                self._condicao.notify_all()
            if not s.prompt_consumido():
                s.caixa.put(("progresso", s.consumidos / len(s.ids)))
                return
            if token is None:
                raise ErroProtocoloLote("last prompt command returned an omitted argmax")
            agora = self._relogio()
            s.posicao, s.ancora, s.primeiro_token_em = len(s.ids), token, agora
            s.estado = "generating"
            self._geracao_admissao += 1
            self._condicao.notify_all()
            s.caixa.put(("progresso", 1.0))
            self._comprometer(s, [token], agora, None if logprobs is None else [logprobs])

    def _passo_logprobs(self, s: SequenciaLote) -> None:
        """Um token de decode de uma sequência com log-probabilidades, pela linha `passo`.

        @param s sequência em `gerando`, sem encerramento pedido, com `logprobs`.
        @return None
        @throws RecusaSequencia, RecusaLinha ou ErroProtocoloLote (fatais: o prompt já foi consumido).
        @llmdoc O `mtp_lote` não devolve logits; o `passo` devolve o token seguinte com o campo `logprobs`. Não conta
                passo MTP nem drafts. A âncora e a posição seguem a mesma regra do `_mtp`.
        """
        token, logprobs = ler_argmax_logprobs(self._enviar(linha_passo(s.vaga, s.ancora, s.posicao)), s.vaga,
                                              self._vocabulario, s.logprobs)
        with self._condicao:
            s.passos += 1
            s.posicao += 1
            s.ancora = token
            self._comprometer(s, [token], self._relogio(), [logprobs])

    def _mtp(self, decode: list[SequenciaLote]) -> None:
        """Um passo `mtp_lote` com todas as sequências em decode.

        @param decode sequências em `gerando`, sem encerramento pedido.
        @return None
        @llmdoc Limite de cada entrada igual ao do lote 1: min(4, maximo - emitidos). `recusado <motivo>` recusa a
                linha inteira sem executar nada (RESPOSTA-D15.md, divergência 3): cada sequência da linha recebe o
                item `recusa` e fica marcada para encerrar, e o condutor conclui a vaga com `fim <s>` (o prompt dela
                já foi consumido). Repetir a linha não serve: a recusa vem de um estado que o servidor não conhece.
        """
        entradas = [(s.vaga, s.ancora, s.posicao, min(LIMITE_MTP_LOTE, s.maximo - s.emitidos)) for s in decode]
        try:
            listas = ler_aceitos_lote(self._enviar(linha_mtp_lote(entradas)), entradas)
        except RecusaLinha as recusa:
            with self._condicao:
                for s in decode:
                    s.encerrar = True
                    s.caixa.put(("recusa", recusa))
            return
        with self._condicao:
            agora = self._relogio()
            self._passos_lote += 1
            self._entradas_mtp += len(decode)
            for s, entrada, tokens in zip(decode, entradas, listas):
                s.passos += 1
                s.drafts_aceitos += len(tokens) - 1
                s.drafts_propostos += min(DRAFTS_MTP_LOTE, entrada[3] - 1)
                s.posicao += len(tokens)
                s.ancora = tokens[-1]
                self._comprometer(s, tokens, agora)

    def _comprometer(self, s: SequenciaLote, tokens: list[int], agora: float, logprobs: list | None = None) -> None:
        """Entrega tokens à caixa com o corte do lote 1 (EOS ou `max_tokens`) e marca a conclusão.

        @param s sequência.
        @param tokens tokens comprometidos pelo motor.
        @param agora instante da resposta.
        @param logprobs lista de `(ID, log-probabilidade)` de cada token (`ler_argmax_logprobs`), ou None sem elas.
        @return None
        @llmdoc Chamada sob a condição. A parada por texto é do consumidor, que pede `encerrar`. Com `ignorar_eos`, o
                EOS não encerra: só `max_tokens`.
        """
        entregues = []
        for token in tokens:
            s.emitidos += 1
            entregues.append(token)
            if (token in self._eos and not s.ignorar_eos) or s.emitidos >= s.maximo:
                s.estado = "finishing"
                break
        s.ultimo_token_em = agora
        s.caixa.put(("tokens", entregues, logprobs))

    def _metricas_finais(self, s: SequenciaLote) -> tuple[dict, dict]:
        """Métricas do evento `end` e detalhe do lote de uma sequência concluída (sob a condição).

        @param s sequência cujo `fim <s>` foi confirmado.
        @return tuple (metricas com as chaves de CHAVES_METRICAS, detalhe do lote).
        @llmdoc TTFT conta da entrada da sequência no motor ao primeiro token (inclui a espera pelos passos das
                outras sequências intercaladas); a espera pela vaga vai em `entry_wait_ms`. O condutor não lê o
                stderr: Engram fica None e a aceitação vem do protocolo; o motor real completa as duas pelas linhas
                com ` seq=<vaga>` (`MotorReal._metricas_stderr_lote`). `prefill_tok_s` conta só os tokens calculados
                (total − base); com o prefixo por vaga, o detalhe leva `reused_tokens` (a base efetiva).
        """
        agora = self._relogio()
        prefill_s = (s.primeiro_token_em - s.entrou_em) if s.primeiro_token_em is not None else None
        decode_s = (s.ultimo_token_em - s.primeiro_token_em) if s.primeiro_token_em is not None else None
        passos_decode = s.emitidos - 1
        metricas = {
            "prefill_tok_s": (len(s.ids) - s.base) / prefill_s if prefill_s else None,
            "decode_tok_s": passos_decode / decode_s if passos_decode > 0 and decode_s else None,
            "ttft_ms": prefill_s * 1000 if prefill_s is not None else None,
            "time_per_token_ms": decode_s * 1000 / passos_decode if passos_decode > 0 and decode_s else None,
            "mtp_acceptance": s.drafts_aceitos / s.drafts_propostos if s.drafts_propostos else None,
            "engram_misses": None,
            "engram_wait_ms": None,
            "duration_ms": (agora - s.admitida_em) * 1000,
        }
        detalhe = {"slot": s.vaga, "steps": s.passos, "accepted_drafts": s.drafts_aceitos,
                   "tokens_emitidos_motor": s.emitidos, "fonte_mtp_aceitacao": "protocolo",
                   "entry_wait_ms": ((s.entrou_em - s.admitida_em) * 1000) if s.entrou_em is not None else None}
        if self.prefixo_por_vaga:
            detalhe["reused_tokens"] = s.base
        return metricas, detalhe

    def _liberar(self, s: SequenciaLote) -> None:
        """Libera a vaga da sequência (sob a condição).

        @param s sequência.
        @return None
        @llmdoc Acorda quem espera vaga em `admitir`. Solta a seção dos pixels que ainda for da sequência.
        """
        s.concluida = True
        self._soltar_secao(s)
        if self._vaga_bloco_npu_ativa == s.vaga:
            self._vaga_bloco_npu_ativa = None
        if self._vagas[s.vaga] is s:
            self._vagas[s.vaga] = None
        for outra in self._vagas:
            if outra is not None:
                outra.aguardando_pool_kv = False
        self._geracao_admissao += 1
        self._condicao.notify_all()

    def _falhar(self, erro: BaseException) -> None:
        """Registra a falha fatal e a entrega a todas as sequências em curso.

        @param erro exceção do canal ou do protocolo.
        @return None
        @llmdoc Depois disso `admitir` recusa; o motor encerra a troca pelo caminho de falha. A falha fatal mata a
                troca e todos os prefixos guardados: com o prefixo por vaga, todos são esquecidos (`erro`).
        """
        with self._condicao:
            self.falha = erro
            if self.prefixo_por_vaga:
                for vaga in range(self.capacidade):
                    self._esquecer_prefixo(vaga, "error")
            for i, s in enumerate(self._vagas):
                if s is not None:
                    s.concluida = True
                    self._soltar_secao(s)
                    s.caixa.put(("erro", erro))
                    self._vagas[i] = None
            self._geracao_admissao += 1
            self._condicao.notify_all()

    def _soltar_secao(self, s: SequenciaLote) -> None:
        """Fecha a seção dos pixels da sequência, se ela ainda tem uma (chamada sob a condição).

        @param s sequência.
        @return None
        @throws o que o `fechar` da seção levantar (o do transporte Win32 só solta o HANDLE).
        @llmdoc Idempotente: a referência sai da sequência antes de fechar.
        """
        secao, s.secao = s.secao, None
        if secao is not None:
            secao.fechar()


def estado_de_lote(retrato: dict, falha: BaseException | None, contexto_max: int, modelo: str) -> dict:
    """Dicionário `state()` do contrato a partir da telemetria do condutor.

    @param retrato saída de `CondutorLote.telemetria()` (ou {"sequences": [], "batch": None} sem condutor).
    @param falha falha fatal do condutor, ou None.
    @param contexto_max contexto por sequência.
    @param modelo nome do modelo.
    @return dict com `state`, `queue` (0; o núcleo soma a dele), `context_used` (maior entre as sequências),
            `max_context`, `model`, `current_request` (a sequência mais antiga, para o painel de lote 1),
            `sequences` e `batch`.
    @llmdoc Comum ao motor simulado em lote e ao motor real em lote. `state`: erro com falha do condutor; gerando
            se alguma sequência gera ou conclui; lendo se alguma entra ou lê; senão ocioso.
    """
    sequencias = retrato["sequences"]
    estados = {s["state"] for s in sequencias}
    if falha is not None:
        nome = "error"
    elif "generating" in estados or "finishing" in estados:
        nome = "generating"
    elif estados:
        nome = "reading"
    else:
        nome = "idle"
    atual = None
    if sequencias:
        primeira = max(sequencias, key=lambda s: s["age_ms"])
        atual = {"id": primeira["id"], "tokens": primeira["prompt_tokens"], "progress": primeira["progress"],
                 "output_tokens": primeira["output_tokens"]}
    usado = max((s["consumed"] + s["output_tokens"] for s in sequencias), default=0)
    return {"state": nome, "queue": 0, "context_used": usado, "max_context": contexto_max, "model": modelo,
            "current_request": atual, "sequences": sequencias, "batch": retrato["batch"]}


def conduzir_sequencia(condutor: CondutorLote, sequencia: SequenciaLote, tokenizador, paradas: list[str], *,
                       anti_loop: bool = False, thinking_budget: int | None = None,
                       raciocinio_aberto: bool = False, fim_raciocinio: str = "</think>",
                       logprobs: int | None = None) -> Iterator[dict]:
    """Eventos do contrato do Motor para uma sequência já admitida, a partir da caixa dela.

    @param condutor condutor dono da sequência.
    @param sequencia sequência admitida (`admitir`).
    @param tokenizador objeto com `decodificar(ids)` e `eos`.
    @param paradas sequências de parada do pedido.
    @param anti_loop quando verdadeiro, interrompe loops repetitivos degenerados em decodificação greedy.
    @param thinking_budget teto opcional de tokens dentro do bloco de raciocínio antes de `fim_raciocinio`.
    @param raciocinio_aberto verdadeiro quando o prompt abriu `<think>` / `[THINK]`.
    @param fim_raciocinio marca de fechamento do bloco de raciocínio (`"</think>"` ou `"[/THINK]"`).
    @param logprobs quantos tokens mais prováveis vão em cada item do evento `logprobs` (0 = só o token gerado), ou
           None sem o evento; exige a sequência admitida com `logprobs` e um tokenizador com `texto_token(id)`.
    @return Iterator[dict] `phase reading` (progresso), `phase generating`, `logprobs` (antes do texto do token),
            `text` e `end` (com `batch` no lugar de `real_engine`).
    @throws RecusaSequencia ou RecusaLinha recusa limpa da vaga (`recusado_seq` no `entrar` ou na primeira linha do
            prompt, `recusado` no `entrar` ou no `mtp_lote`), que quem conduz transforma no 400 `engine_refusal`;
            ErroSequenciaLote falha só desta sequência (pré-aquecimento da readmissão sem prefixo), com a troca
            seguindo; ErroLote falha fatal do condutor.
    @llmdoc Mesmo corte de texto do lote 1 (`MontadorTexto`, EOS, parada, `max_tokens`). Tokens que chegam depois
            da parada são descartados. Fechar o gerador antes do fim (cliente desconectado) pede `encerrar` e
            volta na hora: o condutor conclui o protocolo da vaga em segundo plano. A recusa sai com a exceção
            original do protocolo para o motor real montar a `RecusaMotor` da vaga e o simulado, o `InvalidRequest`.
            O item `publicar` (admissão com `publicar` e readmissão sem prefixo) roda a publicação dos pixels aqui, na
            thread de quem conduz, e entrega a seção e as linhas ao condutor; a exceção da publicação sobe como está,
            e o `finally` encerra a sequência, que o condutor descarta sem mandar o `entrar`. Com `ignorar_eos` na
            sequência, o EOS conta como token de saída e não acrescenta texto, e o detector de repetição fica
            desligado, porque o pedido quer a saída inteira.
    """
    from .detector_loop import DetectorLoopGreedy

    montador = MontadorTexto(tokenizador, paradas)
    detector_loop = DetectorLoopGreedy() if anti_loop and not sequencia.ignorar_eos else None
    eos_ignorados = 0
    no_raciocinio = bool(raciocinio_aberto and thinking_budget is not None and thinking_budget > 0)
    buf_raciocinio = ""
    tokens_raciocinio = 0
    loop_detectado = False
    raciocinio_truncado = False
    emitidos, motivo, gerando = 0, None, False
    try:
        while True:
            item = sequencia.caixa.get()
            tipo = item[0]
            if tipo == "progresso":
                if not gerando:
                    yield {"type": "phase", "phase": "reading", "progress": item[1]}
            elif tipo == "tokens":
                if not gerando:
                    gerando = True
                    yield {"type": "phase", "phase": "generating"}
                if motivo is not None:
                    continue
                for indice, token in enumerate(item[1]):
                    emitidos += 1
                    if logprobs is not None:
                        (_, valor), *maiores = item[2][indice]
                        yield {"type": "logprobs", "tokens": [{
                            "token": tokenizador.texto_token(token), "logprob": valor,
                            "top": [(tokenizador.texto_token(i), v) for i, v in maiores[:logprobs]]}]}
                    if token in tokenizador.eos and sequencia.ignorar_eos:
                        eos_ignorados += 1
                        delta = ""
                        if emitidos >= sequencia.maximo:
                            delta, motivo = montador.concluir(), "max_tokens"
                    elif token in tokenizador.eos:
                        delta, motivo = montador.concluir(), "end_turn"
                    else:
                        delta, parou = montador.adicionar(token)
                        if no_raciocinio:
                            tokens_raciocinio += 1
                            if delta:
                                buf_raciocinio += delta
                                if fim_raciocinio in buf_raciocinio:
                                    no_raciocinio = False
                                    buf_raciocinio = ""
                                elif len(buf_raciocinio) > len(fim_raciocinio) * 2:
                                    buf_raciocinio = buf_raciocinio[-(len(fim_raciocinio) * 2):]
                        if parou:
                            motivo = "stop_sequence"
                        elif emitidos >= sequencia.maximo:
                            delta, motivo = delta + montador.concluir(), "max_tokens"
                        elif no_raciocinio and thinking_budget is not None and tokens_raciocinio >= thinking_budget:
                            delta, motivo = delta + montador.concluir(), "max_tokens"
                            raciocinio_truncado = True
                        elif detector_loop is not None and detector_loop.alimentar(int(token)):
                            delta, motivo = delta + montador.concluir(), "max_tokens"
                            loop_detectado = True
                    if delta:
                        yield {"type": "text", "delta": delta}
                    if motivo is not None:
                        condutor.encerrar(sequencia)
                        break
            elif tipo == "concluida":
                if motivo is None:
                    raise ErroLote("conductor finished slot %d without EOS, stop or max_tokens" % sequencia.vaga)
                metricas = dict(item[1]) if isinstance(item[1], dict) else item[1]
                if isinstance(metricas, dict):
                    if loop_detectado:
                        metricas["loop_detectado"] = True
                    if raciocinio_truncado:
                        metricas["raciocinio_truncado"] = True
                yield {"type": "end", "reason": motivo, "output_tokens": len(montador.ids) + eos_ignorados,
                       "metrics": metricas,
                       "batch": item[2]}
                return
            elif tipo == "publicar":
                if sequencia.publicar is None:
                    raise ErroLote("publish request on slot %d without a publish function" % sequencia.vaga)
                secao, linhas = sequencia.publicar(item[1])
                condutor.entregar_imagens(sequencia, item[1], secao, linhas)
            elif tipo == "recusa":
                raise item[1]
            elif tipo == "falha_sequencia":
                raise ErroSequenciaLote("failure only on slot %d: %s: %s"
                                        % (sequencia.vaga, type(item[1]).__name__, item[1])) from item[1]
            elif tipo == "erro":
                raise ErroLote("batch conductor failed: %s: %s" % (type(item[1]).__name__, item[1])) from item[1]
            else:
                raise ErroLote("unknown item in the sequence mailbox: %r" % (tipo,))
    finally:
        if not sequencia.concluida:
            condutor.encerrar(sequencia)
